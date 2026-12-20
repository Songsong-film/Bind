// NaN / Inf 입력 검증: 호스트 노드가 만든 비정상 화소(NaN, +-Inf) 하나가 프레임 전체(통계, 시간 필터 가중치)를 망가뜨리지 않아야 한다.
//  - 센터 프레임 / 이웃 프레임에 NaN, +Inf, -Inf 한 화소를 넣어도 출력은 모두 유한하다
//  - 그 화소에서 먼 곳은 비정상 화소가 없는 입력의 결과와 같은 수준이다 (오차가 노이즈 감소 후 수준 이하)
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <random>
#include <cstdio>
#include <cmath>
using namespace nr;
static int fails = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++fails; }
static const int W = 192, H = 108, NF = 5, CI = 2, BX = 96, BY = 54;

static std::vector<float> render(const std::vector<std::vector<float>>& fr) {
  KV kv; kv["lumaNR"] = "60"; kv["chromaNR"] = "80"; kv["temporal"] = "2"; kv["quality"] = "1";
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = NF; J.centerIdx = CI;
  for (int i = 0; i < NF; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> out((size_t)W * H * 4, 0.f); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx1 = 0; J.ry1 = 0; J.rx2 = W; J.ry2 = H;
  auto be = make_cpu_backend(); std::string e; if (!run_pipeline(*be, J, e)) { std::printf("render error: %s\n", e.c_str()); ++fails; }
  return out;
}
int main() {
  std::vector<std::vector<float>> clean(NF, std::vector<float>((size_t)W * H * 4));
  for (int t = 0; t < NF; ++t) { std::mt19937 g(7 + t); std::normal_distribution<float> n(0.f, 0.03f);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { for (int c = 0; c < 3; ++c) clean[t][((size_t)y * W + x) * 4 + c] = 0.3f + 0.3f * x / W + n(g); clean[t][((size_t)y * W + x) * 4 + 3] = 1.f; } }
  const std::vector<float> ref = render(clean);
  const struct { const char* name; float v; int frame; } cases[] = {
    { "NaN in the centre frame", NAN, CI }, { "+Inf in the centre frame", INFINITY, CI }, { "-Inf in the centre frame", -INFINITY, CI },
    { "NaN in a neighbour frame", NAN, 1 }, { "+Inf in a neighbour frame", INFINITY, 4 } };
  for (auto& cs : cases) {
    auto fr = clean; fr[cs.frame][((size_t)BY * W + BX) * 4 + 1] = cs.v;
    const std::vector<float> out = render(fr);
    long bad = 0; double far = 0; long nfar = 0;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) for (int c = 0; c < 3; ++c) {
      float o = out[((size_t)y * W + x) * 4 + c]; if (!std::isfinite(o)) ++bad;
      if (std::abs(x - BX) > 24 && std::abs(y - BY) > 24) { double d = o - ref[((size_t)y * W + x) * 4 + c]; far += d * d; ++nfar; } }
    double rms = std::sqrt(far / nfar); std::printf("%s: non-finite %ld, rms diff to the clean-input result far from the pixel %.2e\n", cs.name, bad, rms);
    check(bad == 0, "output is finite everywhere");
    check(rms < 2e-3, "far from the bad pixel the result matches the clean-input result");
  }
  std::printf(fails ? "NONFINITE TEST FAILED\n" : "NONFINITE TEST OK\n");
  return fails ? 1 : 0;
}
