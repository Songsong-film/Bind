// bind_cli - Resolve 없이 엔진을 직접 실행하는 도구: 화질 평가, CPU/CUDA/OpenCL 결과 일치 검사, 속도 측정
// 사용:
//   (BIND_KERNEL_TIMES=1 을 주면 커널별 시간을 KTIME 줄로 출력한다: kernel_times.h)
//   bind_cli --frames f0.rimg,f1.rimg,f2.rimg,f3.rimg,f4.rimg --center-index 2 --out out.rimg --backend cuda --iters 5 [--compare cpu]
//               [--profile auto|auto-t|none|FILE] [--auto-tune] [--save-profile FILE] [--roi x,y,w,h] [key=value ...]
// 프레임은 rimg(half RGBA, 위->아래). 변환은 tools/convert.py 참고. 출력의 PROFILE/TIME/COMPARE 줄은 evaluate.py 가 파싱한다.
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include "kernel_times.h"
#include <chrono>
#include <cstdio>
#include <algorithm>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#else
#include <sys/resource.h>
#endif
using namespace nr;

// 이 프로세스의 최대 상주 메모리(MB). 호스트 메모리 기준이라 GPU 백엔드에서는 프레임 원본/출력 사본과 드라이버 사용분만 보인다.
static double peak_rss_mb() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc; if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return (double)pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
  return -1.0;
#else
  struct rusage ru; if (getrusage(RUSAGE_SELF, &ru) != 0) return -1.0;
#if defined(__APPLE__)
  return (double)ru.ru_maxrss / (1024.0 * 1024.0);      // macOS 는 바이트 단위
#else
  return (double)ru.ru_maxrss / 1024.0;                 // Linux 는 KB 단위
#endif
#endif
}
#ifdef NR_HAVE_CUDA
bool cli_render_cuda(const RenderJob& J, std::string& err, int iters, std::vector<double>& ms);
#endif
#ifdef NR_HAVE_OPENCL
bool cli_render_opencl(const RenderJob& J, std::string& err, int iters, std::vector<double>& ms);
#endif
#ifdef NR_HAVE_METAL
bool cli_render_metal(const RenderJob& J, std::string& err, int iters, std::vector<double>& ms);
#endif

static std::vector<std::string> split(const std::string& s, char c) { std::vector<std::string> v; std::string cur; for (char ch : s) { if (ch == c) { v.push_back(cur); cur.clear(); } else cur += ch; } if (!cur.empty()) v.push_back(cur); return v; }
static bool write_topdown(const std::string& path, const std::vector<float>& rgba, int w, int h) {
  FILE* f = std::fopen(path.c_str(), "wb"); if (!f) return false; RimgHeader hd; std::memcpy(hd.magic, "RIMG", 4); hd.version = 1; hd.w = w; hd.h = h; hd.fmt = 1; hd.flags = 1; std::fwrite(&hd, sizeof hd, 1, f);
  std::vector<uint16_t> row((size_t)w * 4); for (int y = 0; y < h; ++y) { for (size_t i = 0; i < row.size(); ++i) row[i] = f2h(rgba[(size_t)y * w * 4 + i]); std::fwrite(row.data(), 2, row.size(), f); } std::fclose(f); return true;
}
static bool run_backend(const std::string& name, const RenderJob& J, std::string& err, int iters, std::vector<double>& ms) {
  ms.clear();
  if (name == "cpu") {
    auto be = make_cpu_backend(); TimedBackend* tm = nullptr;
    if (kernel_times_on()) { tm = new TimedBackend(std::move(be), [] {}); be.reset(tm); }
    for (int i = 0; i < std::max(1, iters); ++i) { auto t0 = std::chrono::steady_clock::now(); if (!run_pipeline(*be, J, err)) return false; ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
    if (tm) tm->print();
    return true;
  }
#ifdef NR_HAVE_CUDA
  if (name == "cuda") return cli_render_cuda(J, err, iters, ms);
#endif
#ifdef NR_HAVE_OPENCL
  if (name == "opencl") return cli_render_opencl(J, err, iters, ms);
#endif
#ifdef NR_HAVE_METAL
  if (name == "metal") return cli_render_metal(J, err, iters, ms);
#endif
  err = "backend '" + name + "' is not available in this build"; return false;
}

int main(int argc, char** argv) {
  std::vector<std::string> framePaths; int ci = -1, iters = 1; std::string out, backend = "cpu", compare, profile = "none", saveProfile; bool autoTuneOn = false; int roi[4] = { 0, 0, 0, 0 }; bool hasRoi = false; KV kv;
  for (int i = 1; i < argc; ++i) { std::string a = argv[i];
    auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--frames") framePaths = split(next(), ','); else if (a == "--center-index") ci = std::atoi(next().c_str()); else if (a == "--out") out = next();
    else if (a == "--backend") backend = next(); else if (a == "--iters") iters = std::atoi(next().c_str()); else if (a == "--compare") compare = next();
    else if (a == "--profile") profile = next(); else if (a == "--save-profile") saveProfile = next(); else if (a == "--auto-tune") autoTuneOn = true;
    else if (a == "--roi") { std::vector<std::string> p = split(next(), ','); if (p.size() == 4) { roi[0] = std::atoi(p[0].c_str()); roi[1] = std::atoi(p[1].c_str()); roi[2] = roi[0] + std::atoi(p[2].c_str()); roi[3] = roi[1] + std::atoi(p[3].c_str()); hasRoi = true; } }
    else { size_t e = a.find('='); if (e != std::string::npos) kv[a.substr(0, e)] = a.substr(e + 1); } }
  if (framePaths.empty() || out.empty()) { std::fprintf(stderr, "usage: bind_cli --frames a.rimg,b.rimg,... --center-index N --out out.rimg [--backend cpu|cuda|opencl|metal] [--iters N] [--compare cpu] [--profile auto|none|FILE] [key=value ...]\n"); return 2; }
  if (ci < 0) ci = (int)framePaths.size() / 2;
  if (framePaths.size() > (size_t)kMaxFrames || ci >= (int)framePaths.size()) { std::fprintf(stderr, "bad frame list\n"); return 2; }
  std::vector<std::vector<float>> imgs(framePaths.size()); int W = 0, H = 0; std::string err;
  for (size_t i = 0; i < framePaths.size(); ++i) { int w, h; if (!read_rimg(framePaths[i], w, h, imgs[i], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; } if (i == 0) { W = w; H = h; } else if (w != W || h != H) { std::fprintf(stderr, "frame size mismatch\n"); return 3; } }
  if (!kv.count("temporal")) kv["temporal"] = std::to_string(std::min(ci, (int)framePaths.size() - 1 - ci));
  if (profile == "auto" || profile == "auto-t") { float sg[3][kBands], cv[8]; std::vector<int> used; ImgRef c{ imgs[ci].data(), W * 16, 0, 0, W, H };
    // auto-t: 플러그인의 Quick Auto Profile 처럼 가까운 이웃 프레임(센터에서 가까운 순 최대 4장)과의 차이로 노이즈를 잰다. auto 는 단일 프레임(공간) 추정.
    std::vector<ImgRef> nbs; ProfileInfo pinfo;
    if (profile == "auto-t") { std::vector<int> ord; for (int i = 0; i < (int)imgs.size(); ++i) if (i != ci) ord.push_back(i);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return std::abs(a - ci) < std::abs(b - ci); });
      for (size_t k = 0; k < ord.size() && k < 4; ++k) nbs.push_back(ImgRef{ imgs[ord[k]].data(), W * 16, 0, 0, W, H }); }
    if (!analyze_cpu(c, (int)kv_d(kv, "gamma", 0), sg, cv, err, hasRoi ? roi : nullptr, &used, nbs.empty() ? nullptr : nbs.data(), (int)nbs.size(), &pinfo)) { std::fprintf(stderr, "analyze: %s\n", err.c_str()); return 4; }
    kv["hasProfile"] = "1"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8); kv["curveC"] = floats_to_str(pinfo.curveC, 8); if (pinfo.temporal) kv["profTemporal"] = "1"; if (pinfo.tripod && !kv.count("locked")) kv["locked"] = "1";
    if (autoTuneOn) {   // 플러그인의 Quick Auto Profile 과 같은 자동 설정 (명령줄에 직접 준 key=value 가 우선)
      AutoTune at = auto_tune(sg, !nbs.empty(), AutoTuneCoef(), pinfo.tripod); KV def; def["lumaNR"] = std::to_string(at.lumaNR); def["chromaNR"] = std::to_string(at.chromaNR); def["detail"] = std::to_string(at.detail);
      for (auto& e : def) if (!kv.count(e.first)) kv[e.first] = e.second;
      std::printf("AUTOTUNE lumaNR=%.0f chromaNR=%.0f detail=%.0f temporal=%d\n", at.lumaNR, at.chromaNR, at.detail, at.temporal); }
    std::printf("SIGMA15 %s\n", floats_to_str(&sg[0][0], 15).c_str());   // Y[5] Cb[5] Cr[5] (비율). nr_bench 의 NR_BENCH_SIGMA 에 그대로 쓸 수 있다
    std::printf("PROFILE blocks=%zu sigmaY_bands%%=%.3f,%.3f,%.3f,%.3f,%.3f curve=%s curveC=%s%s\n", used.size() / 2, sg[0][0] * 100, sg[0][1] * 100, sg[0][2] * 100, sg[0][3] * 100, sg[0][4] * 100, floats_to_str(cv, 8).c_str(), floats_to_str(pinfo.curveC, 8).c_str(), pinfo.temporal ? " temporal=1" : ""); if (pinfo.temporal) std::printf("CAMERA %s moved=%.2fpx still=%.2f\n", pinfo.tripod ? "locked" : "moving or undecided", pinfo.moved, pinfo.still);
  } else if (profile != "none") { KV p = read_kv(profile); for (auto& e : p) kv[e.first] = e.second; }
  if (!saveProfile.empty()) { KV p; for (const char* k : { "hasProfile", "profTemporal", "locked", "sigma", "curve", "curveC" }) if (kv.count(k)) p[k] = kv[k]; write_kv(saveProfile, p); }
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = (int)framePaths.size(); J.centerIdx = ci; J.tileBytes = (size_t)(kv.count("tileMB") ? std::max(64.0, kv_d(kv, "tileMB", 1536)) : 1536.0) << 20;   // tileMB: 플러그인의 Tile Memory 와 같은 값
  TilePlanInfo plan; J.planOut = &plan;
  for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ImgRef{ imgs[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> outA((size_t)W * H * 4, 0.f), outB; J.rx1 = 0; J.ry1 = 0; J.rx2 = W; J.ry2 = H; J.dst = ImgRef{ outA.data(), W * 16, 0, 0, W, H };
  std::vector<double> ms; if (!run_backend(backend, J, err, iters, ms)) { std::fprintf(stderr, "%s failed: %s\n", backend.c_str(), err.c_str()); return 5; }
  double sum = 0, mn = 1e30; for (double v : ms) { sum += v; mn = std::min(mn, v); }
  std::printf("TIME backend=%s size=%dx%d frames=%d iters=%zu avg_ms=%.2f min_ms=%.2f mpix_per_s=%.1f\n", backend.c_str(), W, H, J.nFrames, ms.size(), sum / ms.size(), mn, (double)W * H / 1e6 / (mn / 1000.0));
  { const double MB = 1024.0 * 1024.0; double io = (double)J.dst.rowBytes * (J.dst.y2 - J.dst.y1); for (int i = 0; i < J.nFrames; ++i) io += (double)J.frames[i].rowBytes * (J.frames[i].y2 - J.frames[i].y1);
    // PLAN: 타일 계획과 장치 메모리 추정 (입력 프레임 + 출력 + 작업 버퍼). MEM: 이 프로세스의 호스트 최대 메모리.
    std::printf("PLAN size=%dx%d frames=%d halo=%d planes=%d tile=%dx%d tiles=%dx%d overlap=%.2f arena_mb=%.0f budget_mb=%.0f alloc_attempts=%d io_mb=%.0f est_device_mb=%.0f\n",
                W, H, plan.nFrames, plan.halo, plan.planes, plan.coreW, plan.coreH, plan.tilesX, plan.tilesY, plan.overlap, plan.arenaBytes / MB, plan.budgetBytes / MB, plan.allocAttempts, io / MB, io / MB + plan.arenaBytes / MB);
    std::printf("MEM backend=%s host_peak_rss_mb=%.0f\n", backend.c_str(), peak_rss_mb()); }
  if (!write_topdown(out, outA, W, H)) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 6; }
  if (!compare.empty()) {
    outB.assign(outA.size(), 0.f); RenderJob K = J; K.planOut = nullptr; K.dst = ImgRef{ outB.data(), W * 16, 0, 0, W, H }; std::vector<double> ms2;
    if (!run_backend(compare, K, err, 1, ms2)) { std::fprintf(stderr, "%s failed: %s\n", compare.c_str(), err.c_str()); return 5; }
    // 판정: 모든 값의 차이가 2e-3 미만이면 OK. 큰 이미지(8K 등)에서는 임계값 근처에서 부동소수 반올림 차이로 분기가 갈리는 고립된 픽셀이
    // 드물게 생기므로(8K 3300만 픽셀 중 9개, 최대 0.009 - pocl 대 CPU 에서 확인), 2e-3 이상인 값이 전체의 0.001% 이하이고 최대 차이가 0.05 미만이면 OK 로 본다.
    // 타일 이음매나 커널 오류는 훨씬 많은 값이 어긋나므로 여전히 MISMATCH 로 잡힌다.
    double mx = 0, sa = 0; size_t n = 0, outl = 0; for (size_t i = 0; i < outA.size(); ++i) { if (i % 4 == 3) continue; double d = std::fabs(outA[i] - outB[i]); mx = std::max(mx, d); sa += d; ++n; if (d >= 2e-3) ++outl; }
    const bool same = mx < 2e-3 || ((double)outl <= 1e-5 * (double)n && mx < 0.05);
    std::printf("COMPARE %s vs %s: max_abs_diff=%.6f mean_abs_diff=%.8f outliers(>=2e-3)=%zu of %zu %s\n", backend.c_str(), compare.c_str(), mx, sa / n, outl, n, same ? "OK" : "MISMATCH");
    if (!same) return 7;
  }
  return 0;
}
