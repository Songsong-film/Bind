// 채널 노이즈 보기(View 4..7: Y / Cr / Cb Noise (Enhanced), Y | Cr | Cb 세 패널) 검증
//  - 평탄한 회색 + 노이즈: Y 보기의 평균 = 원래 밝기, 노이즈가 대비 배율만큼 커진다 / Cr 은 빨강, Cb 는 파랑 계열
//  - 세 패널 = 같은 원본 띠의 Y / Cr / Cb 단일 보기와 같은 값, 출력 전체를 덮는다
//  - 타일 분할과 무관, 입력 기준 보기는 이웃 프레임을 쓰지 않는다, 글자는 오른쪽 아래(OFX 아래쪽 = 작은 y)에만
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <random>
#include <cstdio>
#include <cmath>
using namespace nr;
static int fails = 0;
static void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++fails; }

static std::vector<float> render(const std::vector<std::vector<float>>& fr, int ci, const KV& kv, int W, int H, size_t tileBytes = (size_t)1536 << 20, int* tiles = nullptr) {
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = (int)fr.size(); J.centerIdx = ci; J.tileBytes = tileBytes; TilePlanInfo plan; J.planOut = &plan;
  for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> out((size_t)W * H * 4, -1.f); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx1 = 0; J.ry1 = 0; J.rx2 = W; J.ry2 = H;
  auto be = make_cpu_backend(); std::string e; if (!run_pipeline(*be, J, e)) { std::printf("render error: %s\n", e.c_str()); ++fails; }
  if (tiles) *tiles = plan.tilesX * plan.tilesY;
  return out;
}
struct Stat { double mean[3], sd[3]; };
static Stat stats(const std::vector<float>& o, int W, int x1, int y1, int x2, int y2) {
  Stat s{}; double n = 0, a[3] = {}, b[3] = {};
  for (int y = y1; y < y2; ++y) for (int x = x1; x < x2; ++x) { for (int c = 0; c < 3; ++c) { double v = o[((size_t)y * W + x) * 4 + c]; a[c] += v; b[c] += v * v; } n += 1; }
  for (int c = 0; c < 3; ++c) { s.mean[c] = a[c] / n; s.sd[c] = std::sqrt(std::max(0.0, b[c] / n - s.mean[c] * s.mean[c])); }
  return s;
}

int main() {
  const int W = 480, H = 270; const float sg = 0.01f;
  std::vector<std::vector<float>> fr(5);
  for (int t = 0; t < 5; ++t) { fr[t].resize((size_t)W * H * 4); std::mt19937 g(100 + t); std::normal_distribution<float> n(0.f, sg);
    for (size_t i = 0; i < fr[t].size(); ++i) fr[t][i] = (i % 4 == 3) ? 1.f : 0.5f + n(g); }
  float gw[kBands]; white_band_gain(gw); std::vector<float> sv(15); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) sv[c * kBands + b] = sg * gw[b];
  KV base; base["hasProfile"] = "1"; base["profTemporal"] = "1"; base["sigma"] = floats_to_str(sv.data(), 15); base["temporal"] = "2"; base["lumaNR"] = "60"; base["chromaNR"] = "100"; base["nvLabel"] = "0";
  auto with = [&](std::initializer_list<std::pair<const char*, const char*>> l) { KV k = base; for (auto& e : l) k[e.first] = e.second; return k; };

  // 1) 단일 채널 보기: 평균과 노이즈 대비
  { auto y = render(fr, 2, with({ { "view", "4" } }), W, H); Stat s = stats(y, W, 16, 16, W - 16, H - 16);
    std::printf("Y view: mean %.4f  sd %.4f  (input Y noise sd %.4f)\n", s.mean[0], s.sd[0], sg * std::sqrt(0.2126 * 0.2126 + 0.7152 * 0.7152 + 0.0722 * 0.0722));
    check(std::fabs(s.mean[0] - 0.5) < 0.01 && std::fabs(s.mean[1] - s.mean[0]) < 1e-6, "Y view keeps the brightness and is grey");
    check(s.sd[0] > 0.05 && s.sd[0] < 0.14, "Y view amplifies the noise to a visible level (sd 0.05..0.14)");
    auto y2 = render(fr, 2, with({ { "view", "4" }, { "nvGain", "200" } }), W, H); Stat s2 = stats(y2, W, 16, 16, W - 16, H - 16);
    check(s2.sd[0] > s.sd[0] * 1.2, "Noise View Contrast 200% shows more noise than 100%");
    auto cr = render(fr, 2, with({ { "view", "5" } }), W, H), cb = render(fr, 2, with({ { "view", "6" } }), W, H);
    Stat a = stats(cr, W, 16, 16, W - 16, H - 16), b = stats(cb, W, 16, 16, W - 16, H - 16);
    std::printf("Cr view mean rgb %.3f %.3f %.3f sd %.3f | Cb view mean rgb %.3f %.3f %.3f sd %.3f\n", a.mean[0], a.mean[1], a.mean[2], a.sd[0], b.mean[0], b.mean[1], b.mean[2], b.sd[2]);
    check(a.mean[0] > a.mean[1] + 0.1 && a.mean[0] > a.mean[2] + 0.1, "Cr view is tinted red");
    check(b.mean[2] > b.mean[0] + 0.1 && b.mean[2] > b.mean[1] + 0.1, "Cb view is tinted blue");
    check(a.sd[0] > 0.04 && b.sd[2] > 0.04, "Cr / Cb views show the chroma noise");
    // 입력 기준 보기는 이웃 프레임과 무관 (노이즈 처리 단계를 건너뛴다)
    auto y1 = render({ fr[2] }, 0, with({ { "view", "4" } }), W, H); double md = 0; for (size_t i = 0; i < y.size(); ++i) md = std::max(md, (double)std::fabs(y[i] - y1[i]));
    check(md == 0.0 && effective_radius(with({ { "view", "4" } })) == 0 && effective_radius(with({ { "view", "4" }, { "nvSrc", "1" } })) == 2, "input-source view needs no neighbouring frames");
    // 결과 기준: 노이즈 리덕션 뒤라 노이즈가 줄어 보인다
    auto yr = render(fr, 2, with({ { "view", "4" }, { "nvSrc", "1" } }), W, H); Stat sr = stats(yr, W, 16, 16, W - 16, H - 16);
    std::printf("Y view of the result: sd %.4f (input %.4f)\n", sr.sd[0], s.sd[0]);
    check(sr.sd[0] < 0.5 * s.sd[0], "result-source view shows less noise than the input view");

    // 2) 세 패널 = 같은 띠의 단일 보기 (가운데 띠: 폭 W/3, x = W/3 .. 2W/3)
    auto p = render(fr, 2, with({ { "view", "7" } }), W, H); const int pw = W / 3, x0 = (W - pw) / 2; double d = 0; bool covered = true;
    const std::vector<float>* single[3] = { &y, &cr, &cb };
    for (int k = 0; k < 3; ++k) for (int yy = 0; yy < H; ++yy) for (int lx = 0; lx < pw; ++lx) for (int c = 0; c < 4; ++c) {
      float v = p[((size_t)yy * W + k * pw + lx) * 4 + c]; if (v < 0.f) covered = false;
      if (k > 0 && lx == 0) continue;   // 패널 구분선
      d = std::max(d, (double)std::fabs(v - (*single[k])[((size_t)yy * W + x0 + lx) * 4 + c]));
    }
    std::printf("panels vs single views: max |diff| %.3g\n", d);
    check(covered, "panels cover the whole output");
    check(d < 1e-6, "each panel equals the single-channel view of the same source strip");
    auto pl = render(fr, 2, with({ { "view", "7" }, { "nvPos", "0" } }), W, H); double dl = 0;
    for (int yy = 0; yy < H; ++yy) for (int lx = 1; lx < pw; ++lx) dl = std::max(dl, (double)std::fabs(pl[((size_t)yy * W + lx) * 4] - y[((size_t)yy * W + lx) * 4]));
    check(dl < 1e-6, "Strip Position 0% shows the left edge of the frame");
  }
  // 3) 타일 분할과 무관 (결과 기준 + 세 패널, 시간 필터와 공간 필터 모두 동작)
  { int t1 = 0, t2 = 0, t3 = 0;
    auto a = render(fr, 2, with({ { "view", "7" }, { "nvSrc", "1" } }), W, H), b = render(fr, 2, with({ { "view", "7" }, { "nvSrc", "1" } }), W, H, (size_t)4 << 20, &t1);
    double md = 0; for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double)std::fabs(a[i] - b[i]));
    std::printf("tile-seam (%d tiles vs 1 tile), panels of the result: %.3g\n", t1, md); check(t1 > 1 && md < 1e-5, "noise view does not depend on tiling");
    auto c1 = render(fr, 2, with({ { "view", "5" } }), W, H, (size_t)1536 << 20, &t2), c2 = render(fr, 2, with({ { "view", "5" } }), W, H, (size_t)200 << 10, &t3); md = 0;
    for (size_t i = 0; i < c1.size(); ++i) md = std::max(md, (double)std::fabs(c1[i] - c2[i]));
    std::printf("input-source view: %d tiles vs %d tile(s), max |diff| %.3g\n", t3, t2, md); check(t3 > 1 && md < 1e-6, "input-source view does not depend on tiling"); }
  // 4) 글자: 오른쪽 아래(OFX 는 y 가 위로 증가하므로 작은 y)에만, 나머지는 같다
  { auto a = render(fr, 2, with({ { "view", "4" } }), W, H), b = render(fr, 2, with({ { "view", "4" }, { "nvLabel", "1" } }), W, H);
    int changed = 0, outside = 0; const int s = std::max(2, (int)std::lround(H / 216.0));
    for (int yy = 0; yy < H; ++yy) for (int x = 0; x < W; ++x) if (a[((size_t)yy * W + x) * 4] != b[((size_t)yy * W + x) * 4]) { ++changed; if (x < W - 12 * s || yy > 12 * s) ++outside; }
    std::printf("label pixels: %d changed, %d outside the bottom-right corner\n", changed, outside);
    check(changed > 0 && outside == 0, "label is drawn only at the bottom right"); }
  std::printf(fails ? "%d FAILED\n" : "all passed\n", fails);
  return fails ? 1 : 0;
}
