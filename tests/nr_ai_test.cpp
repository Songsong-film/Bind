// AI 보정(ai=1) 검증: 엔진 결과에 작은 U-Net 잔차를 더하는 단계가 안전하게 켜지고 꺼지는지 본다.
//  - ai=1 aiAmt=0 은 ai=0 과 같은 결과 (보정 0 을 더해도 차이 없음)
//  - ai=1 결과는 모두 유한하고 ai=0 과 다르며, 정답(노이즈 없는 영상)과의 오차가 크게 나빠지지 않는다
//  - 일부 영역만 렌더해도(타일 경계, halo) 전체 렌더의 같은 영역과 같은 결과
//  - 앞이나 뒤 프레임이 없어도(클립 양 끝, 한 장짜리 영상) 유한하고 나빠지지 않는다
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <random>
#include <cstdio>
#include <cmath>
using namespace nr;
static int fails = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++fails; }
static const int W = 256, H = 160, NF = 5, CI = 2;

static std::vector<float> render(const std::vector<std::vector<float>>& fr, const char* ai, const char* amt, int rx1 = 0, int ry1 = 0, int rx2 = W, int ry2 = H, int nf = NF, int ci = CI) {
  KV kv; kv["lumaNR"] = "60"; kv["chromaNR"] = "80"; kv["temporal"] = "2"; kv["ai"] = ai; kv["aiAmt"] = amt;
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = nf; J.centerIdx = ci;
  for (int i = 0; i < nf; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> out((size_t)W * H * 4, 0.f); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx1 = rx1; J.ry1 = ry1; J.rx2 = rx2; J.ry2 = ry2;
  auto be = make_cpu_backend(); std::string e; if (!run_pipeline(*be, J, e)) { std::printf("render error: %s\n", e.c_str()); ++fails; }
  return out;
}
static double mse(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0; long n = 0;
  for (int y = 8; y < H - 8; ++y) for (int x = 8; x < W - 8; ++x) for (int c = 0; c < 3; ++c) { double d = a[((size_t)y * W + x) * 4 + c] - b[((size_t)y * W + x) * 4 + c]; s += d * d; ++n; }
  return s / n;
}
int main() {
  // 정답: 기울기 + 줄무늬 + 경계가 부드러운 원 (카메라 영상처럼 대역 제한; 계단 경계의 합성 영상은 학습 분포 밖이라 경계 주변이 나빠진다) (같은 장면이 모든 프레임에 있음), 프레임마다 다른 노이즈
  std::vector<float> truth((size_t)W * H * 4);
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
    float v = 0.25f + 0.3f * x / W + 0.06f * std::sin(x * 0.35f) * (y > H / 2) + 0.2f / (1.0f + std::exp((std::sqrt((float)((x - 180) * (x - 180) + (y - 50) * (y - 50))) - 30.0f) * 1.5f));
    float* p = &truth[((size_t)y * W + x) * 4]; p[0] = v * 1.05f; p[1] = v; p[2] = v * 0.9f + 0.02f; p[3] = 1.f; }
  std::vector<std::vector<float>> fr(NF, truth);
  for (int t = 0; t < NF; ++t) { std::mt19937 g(11 + t); std::normal_distribution<float> n(0.f, 0.035f);
    for (size_t i = 0; i < truth.size(); ++i) if (i % 4 != 3) fr[t][i] += n(g); }
  const std::vector<float> off = render(fr, "0", "70"), zero = render(fr, "1", "0"), on = render(fr, "1", "100");
  long bad = 0, diffZero = 0; double dOn = 0;
  for (size_t i = 0; i < on.size(); ++i) { if (!std::isfinite(on[i])) ++bad; if (zero[i] != off[i]) ++diffZero; dOn = std::max(dOn, (double)std::abs(on[i] - off[i])); }
  const double mOff = mse(off, truth), mOn = mse(on, truth), mIn = mse(fr[CI], truth);
  std::printf("mse vs truth: input %.3e, engine %.3e, engine+AI %.3e; max |AI - engine| %.3e; aiAmt=0 differing values %ld\n", mIn, mOff, mOn, dOn, diffZero);
  check(diffZero == 0, "ai=1 aiAmt=0 gives the same result as ai=0");
  check(bad == 0, "ai=1 output is finite everywhere");
  check(dOn > 1e-4, "ai=1 changes the result");
  check(mOn < mOff * 1.1, "ai=1 does not make the error against the clean image worse");
  // 일부 영역 렌더: 같은 영역의 전체 렌더 결과와 같아야 한다
  const int rx1 = 61, ry1 = 37, rx2 = 203, ry2 = 131;
  const std::vector<float> part = render(fr, "1", "100", rx1, ry1, rx2, ry2);
  double dPart = 0;
  for (int y = ry1; y < ry2; ++y) for (int x = rx1; x < rx2; ++x) for (int c = 0; c < 3; ++c) { size_t i = ((size_t)y * W + x) * 4 + c; dPart = std::max(dPart, (double)std::abs(part[i] - on[i])); }
  std::printf("region render vs full render, max diff %.3e\n", dPart);
  check(dPart < 2e-3, "a region render matches the full render in that region");
  // 클립의 첫/마지막 프레임과 한 장짜리 영상: AI 가 함께 보는 앞 또는 뒤 프레임이 없다
  const struct { int nf, ci; const char* what; } edge[3] = { { 3, 0, "first frame" }, { 3, 2, "last frame" }, { 1, 0, "single frame" } };
  for (const auto& e : edge) {
    const std::vector<float> eOff = render(fr, "0", "70", 0, 0, W, H, e.nf, e.ci), eOn = render(fr, "1", "100", 0, 0, W, H, e.nf, e.ci);
    long nb = 0; for (float v : eOn) if (!std::isfinite(v)) ++nb;
    const double a = mse(eOff, truth), b = mse(eOn, truth); std::printf("%s: engine %.3e, engine+AI %.3e\n", e.what, a, b);
    check(nb == 0 && b < a * 1.1, e.what);
  }
  std::printf(fails ? "AI TEST FAILED\n" : "AI TEST OK\n");
  return fails ? 1 : 0;
}
