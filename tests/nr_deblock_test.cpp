// 압축 블록 디블로킹(deblock) 검증: 인트라 코덱의 색차 8x8 DCT 블록처럼 16x8 격자마다 프레임별 색차 오프셋을 넣은 합성 영상
//  - 색차 PSNR 이 0.5 dB 이상 오르고, 루마 PSNR 은 떨어지지 않는다 (0.05 dB 허용)
//  - 격자 경계의 색차 계단(출력 - 정답의 경계 계단 에너지 - 경계가 아닌 곳 수준)이 늘지 않는다
//  - 격자가 없는 영상(흰 노이즈)에서는 결과가 거의 그대로다 (격자 자동 감지가 꺼짐)
//  - 타일 분할과 무관하다 (격자 위상은 절대 좌표, 타일 헤일로 안에서만 읽는다)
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
static float clean(int x, int y, int W, int H, int c) {   // 완만한 색 그라디언트 + 격자와 무관한 위치의 색 경계(대각선 원)
  float u = (float)x / W, v = (float)y / H;
  float val = 0.3f + 0.25f * u * (c == 0 ? 1.f : c == 1 ? 0.5f : 0.2f) + 0.15f * v * (c == 2 ? 1.f : 0.4f);
  float dx = u - 0.55f, dy = v - 0.5f; if (dx * dx + dy * dy < 0.04f) val += c == 0 ? 0.12f : (c == 1 ? -0.05f : 0.02f);
  return val;
}
// 노이즈: 화소별 흰 노이즈(sg) + 16x8 블록(위상 ox, oy)마다 프레임별 색차 오프셋(sb). 색차 오프셋은 루마를 바꾸지 않는 방향 (R-B, R-2G+B)
static void makeFrame(std::vector<float>& f, int W, int H, int t, float sg, float sb, int ox, int oy) {
  f.resize((size_t)W * H * 4); std::mt19937 g(1000 + 31 * t); std::normal_distribution<float> n(0.f, 1.f);
  const int bw = (W + 32) / 16, bh = (H + 16) / 8; std::vector<float> o1((size_t)bw * bh), o2((size_t)bw * bh);
  for (size_t i = 0; i < o1.size(); ++i) { o1[i] = sb * n(g); o2[i] = sb * n(g); }
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
    int bx = (x - ox + 32) / 16, by = (y - oy + 16) / 8; float c1 = o1[(size_t)by * bw + bx], c2 = o2[(size_t)by * bw + bx];
    float d[3] = { c1 * 0.70710678f + c2 * 0.40824829f, -c2 * 0.81649658f, -c1 * 0.70710678f + c2 * 0.40824829f };
    for (int c = 0; c < 3; ++c) f[((size_t)y * W + x) * 4 + c] = clean(x, y, W, H, c) + d[c] + sg * n(g);
    f[((size_t)y * W + x) * 4 + 3] = 1.f;
  }
}
static void ycc(const float* p, double* o) { o[0] = (p[0] + p[1] + p[2]) * 0.57735027; o[1] = (p[0] - p[2]) * 0.70710678; o[2] = (p[0] - 2 * p[1] + p[2]) * 0.40824829; }
// 출력 - 정답의 색차 계단 에너지: 세로 경계(x = ox + 16k) 와 가로 경계(y = oy + 8k) 에서 / 경계가 아닌 곳(x = ox + 8 + 16k, y = oy + 4 + 8k)에서
static double grid_excess(const std::vector<float>& o, int W, int H, int ox, int oy) {
  auto err = [&](int x, int y, int c) { double a[3], b[3]; ycc(&o[((size_t)y * W + x) * 4], a); float r[3] = { clean(x, y, W, H, 0), clean(x, y, W, H, 1), clean(x, y, W, H, 2) }; ycc(r, b); return a[c] - b[c]; };
  double on = 0, off = 0; long n1 = 0, n2 = 0;
  for (int y = 16; y < H - 16; ++y) for (int x = 16; x < W - 16; ++x) for (int c = 1; c < 3; ++c) {
    double dx = err(x, y, c) - err(x - 1, y, c), dy = err(x, y, c) - err(x, y - 1, c);
    int px = ((x - ox) % 16 + 16) % 16, py = ((y - oy) % 8 + 8) % 8;
    if (px == 0) { on += dx * dx; ++n1; } else if (px == 8) { off += dx * dx; ++n2; }
    if (py == 0) { on += dy * dy; ++n1; } else if (py == 4) { off += dy * dy; ++n2; }
  }
  return on / n1 - off / n2;
}
static double psnr_ch(const std::vector<float>& o, int W, int H, bool chroma) {
  double e = 0; long n = 0;
  for (int y = 16; y < H - 16; ++y) for (int x = 16; x < W - 16; ++x) {
    double a[3], b[3]; ycc(&o[((size_t)y * W + x) * 4], a); float r[3] = { clean(x, y, W, H, 0), clean(x, y, W, H, 1), clean(x, y, W, H, 2) }; ycc(r, b);
    if (chroma) { e += (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]); n += 2; } else { e += (a[0] - b[0]) * (a[0] - b[0]); ++n; }
  }
  return 10 * std::log10(1.0 / (e / n));
}

int main() {
  const int W = 512, H = 288, ox = 5, oy = 3; const float sg = 0.012f, sb = 0.006f;
  std::vector<std::vector<float>> fr(5), wn(5);
  for (int t = 0; t < 5; ++t) { makeFrame(fr[t], W, H, t, sg, sb, ox, oy); makeFrame(wn[t], W, H, t, sg, 0.f, ox, oy); }
  // 프로파일: 블록 오프셋까지 포함한 실제 노이즈량 (Auto Profile 이 재는 것과 같은 총량)
  float gw[kBands]; white_band_gain(gw); std::vector<float> sv(15);
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) sv[c * kBands + b] = (c == 0 ? sg : std::sqrt(sg * sg + sb * sb)) * gw[b];
  KV base; base["hasProfile"] = "1"; base["profTemporal"] = "1"; base["sigma"] = floats_to_str(sv.data(), 15); base["temporal"] = "2"; base["lumaNR"] = "60"; base["chromaNR"] = "90";
  auto with = [&](const char* k, const char* v) { KV kv = base; kv[k] = v; return kv; };

  const double in = grid_excess(fr[2], W, H, ox, oy);
  auto o0 = render(fr, 2, with("deblock", "0"), W, H), o1 = render(fr, 2, with("deblock", "1"), W, H);
  const double g0 = grid_excess(o0, W, H, ox, oy), g1 = grid_excess(o1, W, H, ox, oy);
  const double y0 = psnr_ch(o0, W, H, false), y1 = psnr_ch(o1, W, H, false), c0 = psnr_ch(o0, W, H, true), c1 = psnr_ch(o1, W, H, true);
  std::printf("grid step excess (x1e-6): input %.3f, deblock off %.3f, on %.3f | luma PSNR %.2f -> %.2f, chroma PSNR %.2f -> %.2f\n", in * 1e6, g0 * 1e6, g1 * 1e6, y0, y1, c0, c1);
  check(c1 > c0 + 0.5, "chroma PSNR improves by 0.5 dB or more");
  check(y1 > y0 - 0.05, "luma PSNR does not drop");
  check(g1 <= g0, "chroma block-grid steps do not grow");

  // 격자 없는 영상: 디블로킹을 켜도 거의 같아야 한다
  { auto a = render(wn, 2, with("deblock", "0"), W, H), b = render(wn, 2, with("deblock", "1"), W, H);
    double md = 0, sd = 0; for (size_t i = 0; i < a.size(); ++i) { double d = std::fabs(a[i] - b[i]); md = std::max(md, d); sd += d; }
    std::printf("no grid: max |diff| %.2e, mean %.2e\n", md, sd / a.size());
    check(sd / a.size() < 2e-4, "no grid in the input: (almost) no change"); }

  // 타일 분할과 무관
  { int t1 = 0, t2 = 0; auto a = render(fr, 2, base, W, H, (size_t)1536 << 20, &t1), b = render(fr, 2, base, W, H, (size_t)6 << 20, &t2);
    double md = 0; for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double)std::fabs(a[i] - b[i]));
    std::printf("tiles %d vs %d: max |diff| %.3g\n", t1, t2, md);
    check(t2 > 1 && md < 1e-5, "tile seams: same result with many tiles"); }

  std::printf(fails ? "DEBLOCK TEST FAILED (%d)\n" : "DEBLOCK TEST OK\n", fails);
  return fails ? 1 : 0;
}
