// cli_metal.mm - bind_cli 용 Metal 실행 도우미 (macOS). 장치 선택: 환경변수 BIND_MTL_INDEX (GPU 장치 번호, 기본 = 시스템 기본 GPU)
// 플러그인과 같은 방식으로 이미지를 MTLBuffer 로 넘긴다 (ImgRef.data = (__bridge void*)id<MTLBuffer>).
#import <Metal/Metal.h>
#include "kernel_times.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace nr;
bool cli_render_metal(const RenderJob& J0, std::string& err, int iters, std::vector<double>& ms) {
  @autoreleasepool {
    id<MTLDevice> dev = nil;
    NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
    const char* idx = std::getenv("BIND_MTL_INDEX");
    if (idx && all.count > 0) { NSUInteger di = (NSUInteger)std::atoi(idx); if (di < all.count) dev = all[di]; }
    if (!dev) dev = MTLCreateSystemDefaultDevice();
    if (!dev) { err = "no Metal device"; return false; }
    std::printf("METAL device: %s (%lu available)\n", [[dev name] UTF8String], (unsigned long)all.count);
    id<MTLCommandQueue> q = [dev newCommandQueue]; if (!q) { err = "newCommandQueue failed"; return false; }

    RenderJob J = J0; std::vector<id<MTLBuffer>> bufs; bool ok = true;   // ARC 가 벡터 안의 버퍼를 해제
    for (int i = 0; i < J.nFrames && ok; ++i) if (J.frames[i].data) {
      size_t bytes = (size_t)J.frames[i].rowBytes * (J.frames[i].y2 - J.frames[i].y1);
      id<MTLBuffer> b = [dev newBufferWithBytes:J.frames[i].data length:bytes options:MTLResourceStorageModeShared];
      if (!b) { ok = false; err = "GPU out of memory (frame)"; break; }
      bufs.push_back(b); J.frames[i].data = (__bridge void*)b;
    }
    size_t dbytes = (size_t)J.dst.rowBytes * (J.dst.y2 - J.dst.y1); id<MTLBuffer> dm = nil;
    if (ok) { dm = [dev newBufferWithLength:dbytes options:MTLResourceStorageModeShared]; if (!dm) { ok = false; err = "GPU out of memory (output)"; } else { bufs.push_back(dm); J.dst.data = (__bridge void*)dm; } }

    std::unique_ptr<Backend> be; if (ok) { be = make_metal_backend((__bridge void*)q, err); ok = be != nullptr; }
    TimedBackend* tm = nullptr; if (ok && kernel_times_on()) { Backend* raw = be.get(); tm = new TimedBackend(std::move(be), [raw] { std::string e; raw->finish(e); }); be.reset(tm); }
    for (int i = -1; i < std::max(1, iters) && ok; ++i) {                    // i == -1: 워밍업 (MSL 컴파일 포함)
      auto t0 = std::chrono::steady_clock::now(); ok = run_pipeline(*be, J, err);   // 백엔드 finish() 가 완료까지 기다린다
      if (i < 0 && tm) tm->reset();
      if (i >= 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (ok) std::printf("METAL_MEM allocated_by_process_mb=%.0f recommended_working_set_mb=%.0f (프레임 + 출력 + 작업 버퍼)\n", (double)[dev currentAllocatedSize] / 1048576.0, (double)[dev recommendedMaxWorkingSetSize] / 1048576.0);
    if (ok && tm) tm->print();
    if (ok) std::memcpy(J0.dst.data, [dm contents], dbytes);
    be.reset(); bufs.clear();
    return ok;
  }
}
