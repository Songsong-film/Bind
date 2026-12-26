// nr_cuda.cu - CUDA 백엔드 (NVIDIA GPU). nr_kernels.h 의 CUDA 버전 커널을 그대로 사용한다.
//
// 메모리: 디바이스별 전용 스트림 순서(stream-ordered) 메모리 풀(cudaMallocFromPoolAsync / cudaFreeAsync).
//  - 해제가 스트림 순서를 따르므로 호스트 스트림에서 작업이 끝나기 전에 버퍼를 돌려줘도 안전하다
//    -> OFX 규약대로 호스트 스트림이 있으면 동기화하지 않는다.
//  - 풀은 디바이스마다 따로 만든다(다중 GPU 에서 다른 GPU 의 메모리를 쓰는 문제 방지). Resolve 등이 쓰는 기본 풀은 건드리지 않는다.
//  - 풀을 지원하지 않는 장치는 cudaMalloc/cudaFree + 동기화로 처리한다.
#include "nr_api.h"
#include "nr_kernels.h"
#include <cuda_runtime.h>
#include <mutex>
#include <map>
#include <cstdint>
namespace nr {
namespace {
struct DevPools {
  std::mutex m; std::map<int, cudaMemPool_t> pools; std::map<int, bool> supported;
  // 현재 디바이스의 풀 (지원하지 않으면 nullptr)
  cudaMemPool_t get(int dev) {
    std::lock_guard<std::mutex> g(m);
    auto s = supported.find(dev);
    if (s != supported.end()) return s->second ? pools[dev] : nullptr;
    int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMemoryPoolsSupported, dev); cudaGetLastError();
    cudaMemPool_t p = nullptr;
    if (v) {
      cudaMemPoolProps props = {}; props.allocType = cudaMemAllocationTypePinned; props.location.type = cudaMemLocationTypeDevice; props.location.id = dev;
      if (cudaMemPoolCreate(&p, &props) == cudaSuccess) {
        uint64_t keep = (uint64_t)3 << 30;     // 최대 3 GB 까지는 OS 에 돌려주지 않고 다음 프레임에 재사용
        cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &keep);
      } else { cudaGetLastError(); p = nullptr; }
    }
    supported[dev] = p != nullptr; if (p) pools[dev] = p;
    return p;
  }
};
DevPools& pools() { static DevPools d; return d; }

class CudaBackend : public Backend {
public:
  CudaBackend(cudaStream_t s, bool hostStream) : st(s), hostStream(hostStream) {
    cudaGetDevice(&dev); pool = pools().get(dev);
  }
  const char* name() const override { return "CUDA"; }
  void* alloc(size_t n) override {
    void* p = nullptr; cudaError_t e;
    if (pool) e = cudaMallocFromPoolAsync(&p, n * sizeof(float), pool, st); else e = cudaMalloc(&p, n * sizeof(float));
    if (e != cudaSuccess) { cudaGetLastError(); return nullptr; }
    return p;
  }
  void release(void* p) override {
    if (!p) return;
    if (pool) cudaFreeAsync(p, st);                 // 스트림 순서: 앞선 커널이 끝난 뒤에 해제된다
    else { cudaStreamSynchronize(st); cudaFree(p); }
  }
  void trim() override { if (pool) { cudaStreamSynchronize(st); cudaMemPoolTrimTo(pool, 0); } cudaGetLastError(); }
  bool finish(std::string& err) override {
    cudaError_t e = firstErr;
    if (e == cudaSuccess) e = cudaGetLastError();
    // 호스트가 스트림을 줬으면 기다리지 않는다(OFX 1.5 규약). 스트림이 없으면 반환 전에 완료를 보장해야 한다.
    if (e == cudaSuccess && !hostStream) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e); cudaGetLastError(); return false; }
    return true;
  }
  // 동시에 다른 렌더(다른 프레임/노드)가 같은 GPU 를 쓰므로 남은 메모리의 절반만 한 번에 쓴다
  size_t maxAllocBytes() const override { size_t f = 0, t = 0; if (cudaMemGetInfo(&f, &t) != cudaSuccess) { cudaGetLastError(); return (size_t)1 << 30; } return f / 2; }
  void upload(void* buf, size_t off, const float* src, size_t n) override {
    cudaError_t e = cudaMemcpyAsync((float*)buf + off, src, n * sizeof(float), cudaMemcpyHostToDevice, st); if (e != cudaSuccess && firstErr == cudaSuccess) firstErr = e;
  }
  void launch(int kid, int w, int h, KArgs& a, void* arena, void* sC, void* sF, void* dst) override {
    if (w <= 0 || h <= 0) return;
    a.i[I_W] = w; a.i[I_H] = h; dim3 b(16, 16), g((w + 15) / 16, (h + 15) / 16);
    float* ar = (float*)arena; const char* c = (const char*)sC; const char* f = (const char*)sF; char* d = (char*)dst;
    switch (kid) {
      case K_LOAD:     k_load<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_STATS:    k_stats<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_STATFIN:  k_statfin<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DUST:     k_dust<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DS:       k_ds<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_MEC:      k_mec<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_MEF:      k_mef<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_TEMPORAL: k_temporal<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_BLUR:     k_blur<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_SUB:      k_sub<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_SHRINK:   k_shrink<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_STRUCT:   k_struct<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_NLM:      k_nlm<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_FINISH:   k_finish<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_WIEN2:    k_wien2<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_MVPRED:   k_mvpred<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DCTW:     k_dctw<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DBSTAT:   k_dbstat<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DBFIN:    k_dbfin<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DEBLOCK:  k_deblock<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_AI:       k_ai<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_LIGHT:    k_light<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_FLOW:     k_flow<<<g, b, 0, st>>>(ar, c, f, d, a); break;
      case K_DENSE:    k_dense<<<g, b, 0, st>>>(ar, c, f, d, a); break;
    }
    // 실행 설정 오류(리소스 부족 등)는 즉시 보고된다. 첫 오류를 기억해 finish 에서 돌려준다.
    cudaError_t e = cudaGetLastError(); if (e != cudaSuccess && firstErr == cudaSuccess) firstErr = e;
  }
private:
  cudaStream_t st; bool hostStream; int dev = 0; cudaMemPool_t pool = nullptr; cudaError_t firstErr = cudaSuccess;
};
}  // namespace
std::unique_ptr<Backend> make_cuda_backend(void* stream, std::string& err) {
  int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { cudaGetLastError(); err = "No CUDA device"; return nullptr; }
  return std::unique_ptr<Backend>(new CudaBackend((cudaStream_t)stream, stream != nullptr));
}
}  // namespace nr
