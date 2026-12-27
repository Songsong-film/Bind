// cli_cuda.cu - bind_cli 용 CUDA 실행 도우미: 호스트 프레임을 GPU 로 올려 엔진을 실행하고 결과를 내려받는다 (측정 시간은 GPU 연산만)
#include "kernel_times.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
using namespace nr;
bool cli_render_cuda(const RenderJob& J0, std::string& err, int iters, std::vector<double>& ms) {
  int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { err = "no CUDA device"; return false; }
  size_t freeBefore = 0, totalMem = 0; cudaMemGetInfo(&freeBefore, &totalMem); cudaGetLastError();
  { cudaDeviceProp pr; if (cudaGetDeviceProperties(&pr, 0) == cudaSuccess) std::printf("CUDA device: %s, %.0f MB total, %.0f MB free\n", pr.name, totalMem / 1048576.0, freeBefore / 1048576.0); cudaGetLastError(); }
  cudaStream_t st; cudaStreamCreate(&st); RenderJob J = J0; std::vector<void*> bufs; bool ok = true;
  auto up = [&](ImgRef& r, bool copy) { size_t bytes = (size_t)r.rowBytes * (r.y2 - r.y1); void* d = nullptr; if (cudaMalloc(&d, bytes) != cudaSuccess) { ok = false; return; } if (copy) cudaMemcpy(d, r.data, bytes, cudaMemcpyHostToDevice); bufs.push_back(d); r.data = d; };
  for (int i = 0; i < J.nFrames && ok; ++i) if (J.frames[i].data) up(J.frames[i], true);
  if (ok) up(J.dst, false);
  if (!ok) { err = "GPU out of memory"; for (void* b : bufs) cudaFree(b); return false; }
  std::unique_ptr<Backend> be = make_cuda_backend(st, err); if (!be) { for (void* b : bufs) cudaFree(b); return false; }
  TimedBackend* tm = nullptr; if (kernel_times_on()) { tm = new TimedBackend(std::move(be), [st] { cudaStreamSynchronize(st); }); be.reset(tm); }
  for (int i = -1; i < std::max(1, iters) && ok; ++i) {                    // i == -1: 워밍업(커널 로드/메모리 할당) 제외
    auto t0 = std::chrono::steady_clock::now(); ok = run_pipeline(*be, J, err); cudaStreamSynchronize(st);
    if (i < 0 && tm) tm->reset();
    if (i >= 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
  cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("CUDA: ") + cudaGetErrorString(e); ok = false; }
  if (ok) { size_t freeAfter = 0, t2 = 0; cudaMemGetInfo(&freeAfter, &t2); cudaGetLastError();   // 프레임 + 출력 + 작업 버퍼(메모리 풀에 남아 있음) 의 합. 다른 프로그램이 동시에 쓰면 부정확하다.
    std::printf("CUDA_MEM used_by_run_mb=%.0f (free %.0f -> %.0f of %.0f MB)\n", ((double)freeBefore - (double)freeAfter) / 1048576.0, freeBefore / 1048576.0, freeAfter / 1048576.0, t2 / 1048576.0); }
  if (ok && tm) tm->print();
  if (ok) cudaMemcpy(J0.dst.data, J.dst.data, (size_t)J.dst.rowBytes * (J.dst.y2 - J.dst.y1), cudaMemcpyDeviceToHost);
  be.reset(); for (void* b : bufs) cudaFree(b); cudaStreamDestroy(st); return ok;
}
