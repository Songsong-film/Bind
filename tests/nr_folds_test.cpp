// 실사진에서 발견된 손상(어두운 배경의 저대비 커튼 주름이 노이즈로 오인되어 지워짐)의 회귀 테스트
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <random>
#include <cstdio>
using namespace nr;
static std::vector<std::vector<float>> bandsG(const std::vector<float>& rgba, int W, int H, int L) {
  std::vector<float> cur((size_t)W * H), nx(cur.size()), tmp(cur.size()); for (size_t i = 0; i < cur.size(); ++i) cur[i] = rgba[i * 4 + 1]; std::vector<std::vector<float>> out; const float k[5] = { 1, 4, 6, 4, 1 };
  for (int j = 1; j <= L; ++j) { int st = 1 << (j - 1);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q+2] * cur[(size_t)y*W + std::min(W-1, std::max(0, x + q*st))]; tmp[(size_t)y*W+x] = a / 16.f; }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q+2] * tmp[(size_t)std::min(H-1, std::max(0, y + q*st))*W + x]; nx[(size_t)y*W+x] = a / 16.f; }
    std::vector<float> d(cur.size()); for (size_t i = 0; i < d.size(); ++i) d[i] = cur[i] - nx[i]; out.push_back(d); cur = nx; }
  return out; }
static float hash(int x, int y) { unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return ((h ^ (h >> 16)) & 0xFFFF) / 65535.f; }
static float vnoise(float x, float y) { int xi = (int)std::floor(x), yi = (int)std::floor(y); float fx = x - xi, fy = y - yi; fx = fx*fx*(3-2*fx); fy = fy*fy*(3-2*fy);
  return (hash(xi,yi)*(1-fx)+hash(xi+1,yi)*fx)*(1-fy)+(hash(xi,yi+1)*(1-fx)+hash(xi+1,yi+1)*fx)*fy - 0.5f; }
int main() {
  const int W = 1024, H = 512; std::vector<float> clean((size_t)W * H * 4, 1.f), noisy;
  const float cx[4] = { 150, 380, 620, 860 }, cw[4] = { 18, 45, 30, 60 }, ca[4] = { -0.008f, -0.005f, -0.012f, -0.004f };
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float v = 0.09f + 0.04f * x / W + 0.010f * vnoise(x / 6.f, y / 40.f) + 0.010f * vnoise(x / 12.f, y / 80.f) + 0.012f * vnoise(x / 28.f, y / 120.f);   // 세로로 긴 다중 스케일 미세 주름 for (int k = 0; k < 4; ++k) { float d = (x + 0.05f * y - cx[k]) / cw[k]; v += ca[k] * std::exp(-d * d); }
    for (int c = 0; c < 3; ++c) clean[((size_t)y*W+x)*4+c] = v * (c == 0 ? 0.9f : c == 1 ? 1.f : 1.1f); }
  noisy = clean; std::mt19937 g(5); std::normal_distribution<float> n(0.f, 0.0025f); for (size_t i = 0; i < (size_t)W * H; ++i) for (int c = 0; c < 3; ++c) noisy[i*4+c] += n(g);
  // 자동 프로파일(주름 때문에 평탄 블록이 거의 없는 실사진과 같은 상황) -> Balanced 기본값
  float sg[3][kBands], cv[8]; std::string e; ImgRef src{ noisy.data(), W * 16, 0, 0, W, H }; std::vector<int> used;
  if (!analyze_cpu(src, 0, sg, cv, e, nullptr, &used)) { printf("analyze failed %s\n", e.c_str()); return 1; }
  KV kv; kv["temporal"] = "0"; kv["motion"] = "0"; kv["quality"] = "1"; kv["lumaNR"] = "40"; kv["chromaNR"] = "100"; kv["hasProfile"] = "1"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8);
  printf("profile bands(%%): %.3f %.3f %.3f %.3f %.3f  (white-noise expectation from band 1: %.3f %.3f %.3f %.3f %.3f)\n", sg[0][0]*100, sg[0][1]*100, sg[0][2]*100, sg[0][3]*100, sg[0][4]*100,
    sg[0][0]*100, sg[0][0]*100*0.2007/0.8907, sg[0][0]*100*0.0856/0.8907, sg[0][0]*100*0.0413/0.8907, sg[0][0]*100*0.0203/0.8907);
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = 1; J.frames[0] = src; std::vector<float> out((size_t)W * H * 4); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx2 = W; J.ry2 = H;
  { auto be = make_cpu_backend(); if (!run_pipeline(*be, J, e)) { printf("render failed %s\n", e.c_str()); return 1; } }
  auto bo = bandsG(out, W, H, 5), bc = bandsG(clean, W, H, 5), bn = bandsG(noisy, W, H, 5); int m = 40; double keep[5], err[5];
  printf("band:  keep(signal)   error out/in\n");
  for (int j = 0; j < 5; ++j) { double num = 0, den = 0, eo = 0, ei = 0; size_t cnt = 0;
    for (int y = m; y < H - m; ++y) for (int x = m; x < W - m; ++x) { size_t i = (size_t)y * W + x; num += bo[j][i] * bc[j][i]; den += bc[j][i] * bc[j][i]; double d = bo[j][i] - bc[j][i], dn = bn[j][i] - bc[j][i]; eo += d*d; ei += dn*dn; ++cnt; }
    keep[j] = num / den; err[j] = std::sqrt(eo / cnt) / std::sqrt(ei / cnt); printf("  b%d    %.2f          %.2f\n", j + 1, keep[j], err[j]); }
  int fails = 0;
  if (keep[2] < 0.85 || keep[3] < 0.95 || keep[4] < 0.97) { printf("FAIL: low-contrast large structures (folds) were removed\n"); ++fails; }
  if (err[0] > 0.85) { printf("FAIL: fine noise was not reduced\n"); ++fails; }
  return fails ? 1 : 0;
}
