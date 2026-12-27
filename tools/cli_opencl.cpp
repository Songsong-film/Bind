// cli_opencl.cpp - bind_cli 용 OpenCL 실행 도우미. 장치 선택: 환경변수 BIND_CL_INDEX (장치 번호, 기본 0)
//  BIND_CL_TYPE=gpu(기본)|cpu|all  : CI 처럼 GPU 가 없는 환경에서 pocl 같은 CPU 구현으로 커널을 검증할 때 cpu/all 사용
#define CL_TARGET_OPENCL_VERSION 120
#include "kernel_times.h"
#include <CL/cl.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
using namespace nr;
bool cli_render_opencl(const RenderJob& J0, std::string& err, int iters, std::vector<double>& ms) {
  cl_uint np = 0; clGetPlatformIDs(0, nullptr, &np); if (!np) { err = "no OpenCL platform"; return false; }
  std::vector<cl_platform_id> ps(np); clGetPlatformIDs(np, ps.data(), nullptr); std::vector<cl_device_id> devs;
  const char* ty = std::getenv("BIND_CL_TYPE"); cl_device_type dtype = CL_DEVICE_TYPE_GPU;
  if (ty && std::string(ty) == "cpu") dtype = CL_DEVICE_TYPE_CPU; else if (ty && std::string(ty) == "all") dtype = CL_DEVICE_TYPE_ALL;
  for (auto p : ps) { cl_uint nd = 0; if (clGetDeviceIDs(p, dtype, 0, nullptr, &nd) == CL_SUCCESS && nd) { std::vector<cl_device_id> d(nd); clGetDeviceIDs(p, dtype, nd, d.data(), nullptr); devs.insert(devs.end(), d.begin(), d.end()); } }
  if (devs.empty()) { err = "no OpenCL device (type set by BIND_CL_TYPE: gpu|cpu|all)"; return false; }
  const char* idx = std::getenv("BIND_CL_INDEX"); size_t di = idx ? (size_t)std::atoi(idx) : 0; if (di >= devs.size()) di = 0; cl_device_id dev = devs[di];
  char name[256] = {}; clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr); std::printf("OPENCL device[%zu/%zu]: %s\n", di, devs.size(), name);
  { cl_ulong gm = 0, ma = 0; clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gm, &gm, nullptr); clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof ma, &ma, nullptr);
    std::printf("OPENCL memory: global=%.0f MB, max_single_alloc=%.0f MB (타일 작업 버퍼의 상한)\n", gm / 1048576.0, ma / 1048576.0); }
  cl_int e = 0; cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); if (e) { err = "clCreateContext"; return false; }
  cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &e); if (e) { err = "clCreateCommandQueue"; return false; }
  RenderJob J = J0; std::vector<cl_mem> bufs; bool ok = true;
  for (int i = 0; i < J.nFrames && ok; ++i) if (J.frames[i].data) { size_t bytes = (size_t)J.frames[i].rowBytes * (J.frames[i].y2 - J.frames[i].y1);
    cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, J.frames[i].data, &e); if (e) { ok = false; err = "GPU out of memory (frame)"; break; } bufs.push_back(m); J.frames[i].data = m; }
  size_t dbytes = (size_t)J.dst.rowBytes * (J.dst.y2 - J.dst.y1); cl_mem dm = nullptr;
  if (ok) { dm = clCreateBuffer(ctx, CL_MEM_READ_WRITE, dbytes, nullptr, &e); if (e) { ok = false; err = "GPU out of memory (output)"; } else { bufs.push_back(dm); J.dst.data = dm; } }
  std::unique_ptr<Backend> be; if (ok) { be = make_opencl_backend(q, err); ok = be != nullptr; }
  TimedBackend* tm = nullptr; if (ok && kernel_times_on()) { tm = new TimedBackend(std::move(be), [q] { clFinish(q); }); be.reset(tm); }
  for (int i = -1; i < std::max(1, iters) && ok; ++i) {                    // i == -1: 워밍업(프로그램 빌드 포함)
    auto t0 = std::chrono::steady_clock::now(); ok = run_pipeline(*be, J, err); clFinish(q);
    if (i < 0 && tm) tm->reset();
    if (i >= 0) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
  if (ok && tm) tm->print();
  if (ok) clEnqueueReadBuffer(q, dm, CL_TRUE, 0, dbytes, J0.dst.data, 0, nullptr, nullptr);
  be.reset(); for (auto m : bufs) clReleaseMemObject(m); clReleaseCommandQueue(q); clReleaseContext(ctx); return ok;
}
