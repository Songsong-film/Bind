// nr_opencl.cpp - OpenCL 백엔드 (AMD/Intel 등 NVIDIA 외 GPU). 커널은 nr_kernels.h 를 런타임에 컴파일한다.
//  - 프로그램은 (컨텍스트, 장치)마다 빌드해 캐시한다 (한 컨텍스트에 장치가 여럿인 경우 대비)
//  - 커널별 최대 작업 그룹 크기를 조회해 16x16 이 허용되지 않으면 더 작은 그룹을 쓴다 (레지스터가 많은 커널에서 CL_INVALID_WORK_GROUP_SIZE 방지)
//  - 모든 API 오류를 기록해 finish 에서 돌려준다 (예전에는 무시되어 깨진 결과가 성공으로 보고될 수 있었다)
#define CL_TARGET_OPENCL_VERSION 120
#include "nr_api.h"
#include "nr_bufcache.h"
#include <CL/cl.h>
#include <mutex>
#include <map>
#include <cstdio>
#include "nr_kernels_src.inc"   // static const char kKernelSrc[] (빌드 시 nr_kargs.h + nr_kernels.h 로 생성)
namespace nr {
namespace {
const char* kNames[K_COUNT] = { "k_load", "k_stats", "k_statfin", "k_dust", "k_ds", "k_mec", "k_mef", "k_temporal", "k_blur", "k_sub", "k_shrink", "k_struct", "k_nlm", "k_finish", "k_wien2", "k_mvpred", "k_dctw", "k_dbstat", "k_dbfin", "k_deblock", "k_ai", "k_light", "k_flow", "k_dense" };
std::mutex gMtx;
std::map<std::pair<cl_context, cl_device_id>, cl_program> gProgs;
std::map<cl_context, FreeList<cl_mem>> gFree; std::map<cl_mem, size_t> gSize;   // 캐시 정책: nr_bufcache.h

class OclBackend : public Backend {
public:
  OclBackend(cl_command_queue queue, std::string& err) : q(queue) {
    clGetCommandQueueInfo(q, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr);
    clGetCommandQueueInfo(q, CL_QUEUE_DEVICE, sizeof(dev), &dev, nullptr);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(maxAlloc), &maxAlloc, nullptr);
    cl_program prog = nullptr;
    { std::lock_guard<std::mutex> g(gMtx);
      auto key = std::make_pair(ctx, dev); auto it = gProgs.find(key);
      if (it != gProgs.end()) prog = it->second;
      else {
        const char* src = kKernelSrc; size_t len = sizeof(kKernelSrc) - 1; cl_int e = 0;
        prog = clCreateProgramWithSource(ctx, 1, &src, &len, &e);
        if (e == CL_SUCCESS) e = clBuildProgram(prog, 1, &dev, "-cl-mad-enable", nullptr, nullptr);
        if (e != CL_SUCCESS) {
          size_t n = 0; if (prog) clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
          std::string log(n, '\0'); if (n) clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
          err = "OpenCL build failed (" + std::to_string(e) + "): " + log; if (prog) clReleaseProgram(prog); return;
        }
        gProgs[key] = prog;
      } }
    for (int i = 0; i < K_COUNT; ++i) {
      cl_int e = 0; k[i] = clCreateKernel(prog, kNames[i], &e); if (e != CL_SUCCESS) { err = std::string("clCreateKernel ") + kNames[i]; return; }
      size_t wg = 256; clGetKernelWorkGroupInfo(k[i], dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(wg), &wg, nullptr);
      lx[i] = 16; ly[i] = wg >= 256 ? 16 : wg >= 128 ? 8 : wg >= 64 ? 4 : wg >= 32 ? 2 : 1; if (wg < 16) lx[i] = wg > 0 ? wg : 1;
    }
    ok = true;
  }
  ~OclBackend() override { for (int i = 0; i < K_COUNT; ++i) if (k[i]) clReleaseKernel(k[i]); }
  bool ok = false;
  const char* name() const override { return "OpenCL"; }
  size_t maxAllocBytes() const override { return (size_t)maxAlloc; }
  void* alloc(size_t n) override {
    size_t bytes = n * sizeof(float); std::lock_guard<std::mutex> g(gMtx);
    auto& fl = gFree[ctx]; cl_mem m = nullptr;
    if (fl.take(bytes, m)) return m;
    dropCached(fl);      // 크기가 맞는 캐시가 없으면 먼저 돌려줘 VRAM 피크를 줄인다
    cl_int e = 0; m = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, nullptr, &e);
    if (e != CL_SUCCESS) return nullptr;
    gSize[m] = bytes; return m;
  }
  // finish 에서 clFinish 로 작업이 끝난 뒤에만 호출되므로 바로 재사용해도 안전하다
  void release(void* p) override {
    if (!p) return; std::lock_guard<std::mutex> g(gMtx); auto& fl = gFree[ctx];
    fl.put((cl_mem)p, gSize[(cl_mem)p], [](cl_mem m) { gSize.erase(m); clReleaseMemObject(m); });
  }
  void trim() override { clFinish(q); std::lock_guard<std::mutex> g(gMtx); dropCached(gFree[ctx]); }
  bool finish(std::string& err) override {
    cl_int e = clFinish(q); if (e != CL_SUCCESS && firstErr == CL_SUCCESS) firstErr = e;
    if (firstErr != CL_SUCCESS) { err = "OpenCL error " + std::to_string(firstErr) + (firstKernel >= 0 ? std::string(" in ") + kNames[firstKernel] : std::string()); return false; }
    return true;
  }
  void upload(void* buf, size_t off, const float* src, size_t n) override {
    cl_int e = clEnqueueWriteBuffer(q, (cl_mem)buf, CL_FALSE, off * sizeof(float), n * sizeof(float), src, 0, nullptr, nullptr);
    if (e != CL_SUCCESS && firstErr == CL_SUCCESS) firstErr = e;
  }
  void launch(int kid, int w, int h, KArgs& a, void* arena, void* sC, void* sF, void* dst) override {
    if (w <= 0 || h <= 0) return;
    a.i[I_W] = w; a.i[I_H] = h; cl_kernel kn = k[kid];
    cl_mem m[4] = { (cl_mem)arena, (cl_mem)sC, (cl_mem)sF, (cl_mem)dst }; cl_int e = CL_SUCCESS;
    for (int ai = 0; ai < 4 && e == CL_SUCCESS; ++ai) e = clSetKernelArg(kn, ai, sizeof(cl_mem), &m[ai]);
    if (e == CL_SUCCESS) e = clSetKernelArg(kn, 4, sizeof(KArgs), &a);
    size_t local[2] = { lx[kid], ly[kid] }, global[2] = { (size_t)((w + lx[kid] - 1) / lx[kid]) * lx[kid], (size_t)((h + ly[kid] - 1) / ly[kid]) * ly[kid] };
    if (e == CL_SUCCESS) e = clEnqueueNDRangeKernel(q, kn, 2, nullptr, global, local, 0, nullptr, nullptr);
    if (e != CL_SUCCESS && firstErr == CL_SUCCESS) { firstErr = e; firstKernel = kid; }
  }
private:
  static void dropCached(FreeList<cl_mem>& fl) { fl.clear([](cl_mem m) { gSize.erase(m); clReleaseMemObject(m); }); }
  cl_command_queue q; cl_context ctx = nullptr; cl_device_id dev = nullptr; cl_ulong maxAlloc = 0; cl_kernel k[K_COUNT] = {};
  size_t lx[K_COUNT] = {}, ly[K_COUNT] = {}; cl_int firstErr = CL_SUCCESS; int firstKernel = -1;
};
}  // namespace
std::unique_ptr<Backend> make_opencl_backend(void* queue, std::string& err) {
  std::unique_ptr<OclBackend> b(new OclBackend((cl_command_queue)queue, err));
  if (!b->ok) return nullptr;
  return std::unique_ptr<Backend>(b.release());
}
}  // namespace nr
