// bind_cli - Resolve 없이 엔진을 직접 실행하는 도구: 화질 평가, CPU/CUDA/OpenCL 결과 일치 검사, 속도 측정
// 사용:
//   bind_cli --frames f0.rimg,f1.rimg,f2.rimg,f3.rimg,f4.rimg --center-index 2 --out out.rimg --backend cuda --iters 5 [--compare cpu]
//               [--profile auto|none|FILE] [--save-profile FILE] [--roi x,y,w,h] [key=value ...]
// 프레임은 rimg(half RGBA, 위->아래). 변환은 tools/convert.py 참고. 출력의 PROFILE/TIME/COMPARE 줄은 evaluate.py 가 파싱한다.
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <chrono>
#include <cstdio>
#include <algorithm>
using namespace nr;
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
    auto be = make_cpu_backend();
    for (int i = 0; i < std::max(1, iters); ++i) { auto t0 = std::chrono::steady_clock::now(); if (!run_pipeline(*be, J, err)) return false; ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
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
  std::vector<std::string> framePaths; int ci = -1, iters = 1; std::string out, backend = "cpu", compare, profile = "none", saveProfile; int roi[4] = { 0, 0, 0, 0 }; bool hasRoi = false; KV kv;
  for (int i = 1; i < argc; ++i) { std::string a = argv[i];
    auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--frames") framePaths = split(next(), ','); else if (a == "--center-index") ci = std::atoi(next().c_str()); else if (a == "--out") out = next();
    else if (a == "--backend") backend = next(); else if (a == "--iters") iters = std::atoi(next().c_str()); else if (a == "--compare") compare = next();
    else if (a == "--profile") profile = next(); else if (a == "--save-profile") saveProfile = next();
    else if (a == "--roi") { std::vector<std::string> p = split(next(), ','); if (p.size() == 4) { roi[0] = std::atoi(p[0].c_str()); roi[1] = std::atoi(p[1].c_str()); roi[2] = roi[0] + std::atoi(p[2].c_str()); roi[3] = roi[1] + std::atoi(p[3].c_str()); hasRoi = true; } }
    else { size_t e = a.find('='); if (e != std::string::npos) kv[a.substr(0, e)] = a.substr(e + 1); } }
  if (framePaths.empty() || out.empty()) { std::fprintf(stderr, "usage: bind_cli --frames a.rimg,b.rimg,... --center-index N --out out.rimg [--backend cpu|cuda|opencl|metal] [--iters N] [--compare cpu] [--profile auto|none|FILE] [key=value ...]\n"); return 2; }
  if (ci < 0) ci = (int)framePaths.size() / 2;
  if (framePaths.size() > (size_t)kMaxFrames || ci >= (int)framePaths.size()) { std::fprintf(stderr, "bad frame list\n"); return 2; }
  std::vector<std::vector<float>> imgs(framePaths.size()); int W = 0, H = 0; std::string err;
  for (size_t i = 0; i < framePaths.size(); ++i) { int w, h; if (!read_rimg(framePaths[i], w, h, imgs[i], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; } if (i == 0) { W = w; H = h; } else if (w != W || h != H) { std::fprintf(stderr, "frame size mismatch\n"); return 3; } }
  if (!kv.count("temporal")) kv["temporal"] = std::to_string(std::min(ci, (int)framePaths.size() - 1 - ci));
  if (profile == "auto") { float sg[3][kBands], cv[8]; std::vector<int> used; ImgRef c{ imgs[ci].data(), W * 16, 0, 0, W, H };
    if (!analyze_cpu(c, (int)kv_d(kv, "gamma", 0), sg, cv, err, hasRoi ? roi : nullptr, &used)) { std::fprintf(stderr, "analyze: %s\n", err.c_str()); return 4; }
    kv["hasProfile"] = "1"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8);
    std::printf("PROFILE blocks=%zu sigmaY_bands%%=%.3f,%.3f,%.3f,%.3f,%.3f curve=%s\n", used.size() / 2, sg[0][0] * 100, sg[0][1] * 100, sg[0][2] * 100, sg[0][3] * 100, sg[0][4] * 100, floats_to_str(cv, 8).c_str());
  } else if (profile != "none") { KV p = read_kv(profile); for (auto& e : p) kv[e.first] = e.second; }
  if (!saveProfile.empty()) { KV p; for (const char* k : { "hasProfile", "sigma", "curve" }) if (kv.count(k)) p[k] = kv[k]; write_kv(saveProfile, p); }
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = (int)framePaths.size(); J.centerIdx = ci; J.tileBytes = (size_t)1536 << 20;
  for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ImgRef{ imgs[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> outA((size_t)W * H * 4, 0.f), outB; J.rx1 = 0; J.ry1 = 0; J.rx2 = W; J.ry2 = H; J.dst = ImgRef{ outA.data(), W * 16, 0, 0, W, H };
  std::vector<double> ms; if (!run_backend(backend, J, err, iters, ms)) { std::fprintf(stderr, "%s failed: %s\n", backend.c_str(), err.c_str()); return 5; }
  double sum = 0, mn = 1e30; for (double v : ms) { sum += v; mn = std::min(mn, v); }
  std::printf("TIME backend=%s size=%dx%d frames=%d iters=%zu avg_ms=%.2f min_ms=%.2f mpix_per_s=%.1f\n", backend.c_str(), W, H, J.nFrames, ms.size(), sum / ms.size(), mn, (double)W * H / 1e6 / (mn / 1000.0));
  if (!write_topdown(out, outA, W, H)) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 6; }
  if (!compare.empty()) {
    outB.assign(outA.size(), 0.f); RenderJob K = J; K.dst = ImgRef{ outB.data(), W * 16, 0, 0, W, H }; std::vector<double> ms2;
    if (!run_backend(compare, K, err, 1, ms2)) { std::fprintf(stderr, "%s failed: %s\n", compare.c_str(), err.c_str()); return 5; }
    double mx = 0, sa = 0; size_t n = 0; for (size_t i = 0; i < outA.size(); ++i) { if (i % 4 == 3) continue; double d = std::fabs(outA[i] - outB[i]); mx = std::max(mx, d); sa += d; ++n; }
    std::printf("COMPARE %s vs %s: max_abs_diff=%.6f mean_abs_diff=%.8f %s\n", backend.c_str(), compare.c_str(), mx, sa / n, mx < 2e-3 ? "OK" : "MISMATCH");
    if (mx >= 2e-3) return 7;
  }
  return 0;
}
