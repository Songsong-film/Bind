// nr_metal.mm - Metal 백엔드 (macOS). 커널은 nr_kernels.h 를 런타임에 MSL 로 컴파일한다.
//  - 파이프라인/버퍼 캐시를 장치(MTLDevice)별로 둔다 (eGPU/다중 GPU Mac 에서 다른 장치의 버퍼를 쓰는 문제 방지)
//  - 스레드 그룹 크기를 파이프라인의 threadExecutionWidth / maxTotalThreadsPerThreadgroup 으로 정한다
//    (레지스터를 많이 쓰는 커널은 16x16 = 256 을 허용하지 않을 수 있다)
//  - 명령 버퍼 오류를 finish 에서 돌려준다
#import <Metal/Metal.h>
#include "nr_api.h"
#include "nr_bufcache.h"
#include <map>
#include <mutex>
#include "nr_kernels_src.inc"   // static const char kKernelSrc[]
namespace nr {
namespace {
const char* kNames[K_COUNT] = { "k_load", "k_stats", "k_statfin", "k_dust", "k_ds", "k_mec", "k_mef", "k_temporal", "k_blur", "k_sub", "k_shrink", "k_struct", "k_nlm", "k_finish", "k_wien2", "k_mvpred", "k_dctw", "k_dbstat", "k_dbfin", "k_deblock", "k_ai", "k_light", "k_flow", "k_dense" };
struct DevCache { id<MTLComputePipelineState> pso[K_COUNT]; };
struct DevPool { FreeList<void*> freeB; };   // 캐시 정책: nr_bufcache.h
std::mutex gMtx; std::map<void*, DevCache> gCache; std::map<void*, DevPool> gPools;
std::map<void*, id<MTLBuffer>> gBufs; std::map<void*, size_t> gSize;

class MetalBackend : public Backend {
public:
  MetalBackend(id<MTLCommandQueue> queue, std::string& err) : q(queue) {
    dev = q.device; devKey = (__bridge void*)dev;
    { std::lock_guard<std::mutex> g(gMtx);
      auto it = gCache.find(devKey);
      if (it == gCache.end()) {
        NSError* e = nil;
        NSString* src = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n%s", kKernelSrc];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
        if (!lib) { err = std::string("Metal compile failed: ") + (e ? [[e localizedDescription] UTF8String] : "?"); return; }
        DevCache dc;
        for (int i = 0; i < K_COUNT; ++i) {
          id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kNames[i]]];
          dc.pso[i] = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
          if (!dc.pso[i]) { err = std::string("Metal pipeline failed: ") + kNames[i]; return; }
        }
        it = gCache.emplace(devKey, dc).first;
      }
      for (int i = 0; i < K_COUNT; ++i) pso[i] = it->second.pso[i]; }
    for (int i = 0; i < K_COUNT; ++i) {
      NSUInteger tw = std::max<NSUInteger>(1, pso[i].threadExecutionWidth), mx = std::max<NSUInteger>(1, pso[i].maxTotalThreadsPerThreadgroup);
      tgx[i] = std::min<NSUInteger>(tw, mx); tgy[i] = std::max<NSUInteger>(1, std::min<NSUInteger>(16, mx / tgx[i]));
    }
    cb = [q commandBuffer]; ok = true;
  }
  bool ok = false;
  const char* name() const override { return "Metal"; }
  size_t maxAllocBytes() const override { return (size_t)[dev maxBufferLength]; }
  void* alloc(size_t n) override {
    size_t bytes = n * sizeof(float); std::lock_guard<std::mutex> g(gMtx); auto& fl = gPools[devKey].freeB;
    void* p = nullptr; if (fl.take(bytes, p)) return p;
    dropCached(fl);      // 크기가 맞는 캐시가 없으면 먼저 돌려줘 메모리 피크를 줄인다
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; if (!b) return nullptr;
    p = (__bridge void*)b; gBufs[p] = b; gSize[p] = bytes; return p;
  }
  // finish 에서 명령 버퍼 완료를 기다린 뒤에만 호출된다
  void release(void* p) override {
    if (!p) return; std::lock_guard<std::mutex> g(gMtx); auto& fl = gPools[devKey].freeB;
    fl.put(p, gSize[p], [](void* q) { gSize.erase(q); gBufs.erase(q); });   // ARC 가 MTLBuffer 해제
  }
  void trim() override { std::lock_guard<std::mutex> g(gMtx); dropCached(gPools[devKey].freeB); }
  bool finish(std::string& err) override {
    [cb commit]; [cb waitUntilCompleted];
    bool good = cb.status != MTLCommandBufferStatusError && !uploadFailed;
    if (uploadFailed) { err = "Metal: out of memory (AI weights)"; uploadFailed = false; }
    else if (!good) err = std::string("Metal command buffer failed: ") + (cb.error ? [[cb.error localizedDescription] UTF8String] : "?");
    cb = [q commandBuffer];
    return good;
  }
  void upload(void* buf, size_t off, const float* src, size_t n) override {   // 작업 버퍼는 GPU 전용(private)이라 임시 공유 버퍼를 거쳐 복사한다. 명령 버퍼가 임시 버퍼를 끝날 때까지 잡고 있다
    id<MTLBuffer> t = [dev newBufferWithBytes:src length:n * sizeof(float) options:MTLResourceStorageModeShared]; if (!t) { uploadFailed = true; return; }
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    [enc copyFromBuffer:t sourceOffset:0 toBuffer:(__bridge id<MTLBuffer>)buf destinationOffset:off * sizeof(float) size:n * sizeof(float)];
    [enc endEncoding];
  }
  void launch(int kid, int w, int h, KArgs& a, void* arena, void* sC, void* sF, void* dst) override {
    if (w <= 0 || h <= 0) return;
    a.i[I_W] = w; a.i[I_H] = h;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso[kid]];
    [enc setBuffer:(__bridge id<MTLBuffer>)arena offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sC offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sF offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:3];
    [enc setBytes:&a length:sizeof(KArgs) atIndex:4];
    const NSUInteger x = tgx[kid], y = tgy[kid];
    [enc dispatchThreadgroups:MTLSizeMake((w + x - 1) / x, (h + y - 1) / y, 1) threadsPerThreadgroup:MTLSizeMake(x, y, 1)];
    [enc endEncoding];
  }
private:
  static void dropCached(FreeList<void*>& fl) { fl.clear([](void* q) { gSize.erase(q); gBufs.erase(q); }); }
  id<MTLCommandQueue> q; id<MTLDevice> dev; void* devKey = nullptr; id<MTLCommandBuffer> cb; id<MTLComputePipelineState> pso[K_COUNT];
  NSUInteger tgx[K_COUNT] = {}, tgy[K_COUNT] = {}; bool uploadFailed = false;
};
}  // namespace
std::unique_ptr<Backend> make_metal_backend(void* queue, std::string& err) {
  std::unique_ptr<MetalBackend> b(new MetalBackend((__bridge id<MTLCommandQueue>)queue, err));
  if (!b->ok) return nullptr;
  return std::unique_ptr<Backend>(b.release());
}
}  // namespace nr
