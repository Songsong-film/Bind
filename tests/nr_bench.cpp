// nr_bench - 노이즈 리덕션 종합 벤치마크 (알고리즘 개선 전후 비교용)
//  장면 x 노이즈 모델 x 움직임 조합 7개를 만들고, 노이즈 프레임에서 자동 프로파일 -> 플러그인과 같은 설정 경로(params_from_settings)로 처리한다.
//  지표: PSNR(정답 대비), 대역별 디테일 보존율 keep(정답 신호와의 상관, 1.0 = 손상 없음), 대역1 노이즈 잔류 err(입력 대비 비율).
//  사용: nr_bench [W H] [key=value ...]     예) nr_bench 640 360 quality=2 detail=30
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include "../src/rimg.h"
#include <iterator>
#include <random>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
using namespace nr;

static float hash2(int x, int y, int s) { unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)s * 2246822519u; h = (h ^ (h >> 13)) * 1274126177u; return ((h ^ (h >> 16)) & 0xFFFF) / 65535.f; }
static float vnoise(float x, float y, int s) {
  int xi = (int)std::floor(x), yi = (int)std::floor(y); float fx = x - xi, fy = y - yi; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
  return (hash2(xi, yi, s) * (1 - fx) + hash2(xi + 1, yi, s) * fx) * (1 - fy) + (hash2(xi, yi + 1, s) * (1 - fx) + hash2(xi + 1, yi + 1, s) * fx) * fy - 0.5f;
}
typedef std::function<void(float x, float y, float* rgb)> SceneFn;

// ---- 장면 (x,y 는 장면 좌표; 이동은 호출하는 쪽에서 좌표를 옮긴다)
static void sc_textured(float x, float y, float* o, float W, float H) {
  float v = 0.12f + 0.7f * (x / W) + 0.05f * (y / H);
  if (y < 0.7f * H) v += 0.06f * vnoise(x / 2.5f, y / 2.5f, 1) + 0.08f * vnoise(x / 7.f, y / 7.f, 2) + 0.12f * vnoise(x / 22.f, y / 22.f, 3);
  if (y > 0.45f * H && y < 0.6f * H && (((int)std::floor(x / 9.f) + (int)std::floor(y / 9.f)) & 1)) v += 0.12f;
  o[0] = v; o[1] = v * 0.92f + 0.02f; o[2] = v * 0.78f + 0.05f;
}
static void sc_folds(float x, float y, float* o, float W, float) {
  float v = 0.08f + 0.04f * x / W + 0.010f * vnoise(x / 6.f, y / 40.f, 4) + 0.010f * vnoise(x / 12.f, y / 80.f, 5) + 0.012f * vnoise(x / 28.f, y / 120.f, 6);
  const float cx[4] = { 0.15f, 0.38f, 0.62f, 0.86f }, cw[4] = { 18, 45, 30, 60 }, ca[4] = { -0.008f, -0.005f, -0.012f, -0.004f };
  for (int k = 0; k < 4; ++k) { float d = (x + 0.05f * y - cx[k] * W) / cw[k]; v += ca[k] * std::exp(-d * d); }
  o[0] = v * 0.9f; o[1] = v; o[2] = v * 1.15f;
}
// 실사진 장면: NR_BENCH_IMAGE=파일.rimg 를 3x3 평균으로 축소(원래 노이즈를 1/3 로)해 정답으로 쓴다. 실제 질감(천 주름, 어두운 배경)을 담는다.
static std::vector<float> gImg; static int gIW = 0, gIH = 0, gOX = 0, gOY = 0;
static std::vector<float> gSrc; static int gSW = 0, gSH = 0, gBoxF = 0;   // NR_BENCH_BOX 용 원본
static bool load_real(const char* path) {
  std::vector<float> src; int w, h; std::string err; if (!read_rimg(path, w, h, src, err)) { std::printf("NR_BENCH_IMAGE: %s\n", err.c_str()); return false; }
  const char* dsE = std::getenv("NR_BENCH_IMAGE_DS"); const int F = dsE ? std::max(1, std::atoi(dsE)) : 4;
  gIW = w / F; gIH = h / F; gImg.assign((size_t)gIW * gIH * 3, 0.f);
  if (std::getenv("NR_BENCH_BOX")) {   // 상자 적분 이동: 원본(해상도 F 배)에서 F x F 상자를 정수 원본 화소 위치에 맞춰 평균한다. 이동은 1/F 화소 단위가 되고, 양선형 보간처럼 이웃 프레임만 흐려지는 일이 없다.
    gBoxF = F; gSrc.assign((size_t)w * h * 3, 0.f); gSW = w; gSH = h;
    for (size_t i = 0; i < (size_t)w * h; ++i) for (int c = 0; c < 3; ++c) gSrc[i * 3 + c] = src[i * 4 + c]; }
  for (int y = 0; y < gIH; ++y) for (int x = 0; x < gIW; ++x) for (int c = 0; c < 3; ++c) { float a = 0; for (int j = 0; j < F; ++j) for (int k = 0; k < F; ++k) a += src[((size_t)(F * y + j) * w + F * x + k) * 4 + c]; gImg[((size_t)y * gIW + x) * 3 + c] = a / (F * F); }
  std::printf("real image %dx%d -> /%d = %dx%d\n", w, h, F, gIW, gIH);
  const char* o = std::getenv("NR_BENCH_IMAGE_OFS"); if (o) std::sscanf(o, "%d,%d", &gOX, &gOY); else { gOX = std::max(0, (gIW - 640) / 2); gOY = 0; }
  return true;
}
static void sc_real(float x, float y, float* o) {
  x += gOX; y += gOY;
  if (gBoxF > 0) { const int F = gBoxF; int X0 = (int)std::lround(x * F), Y0 = (int)std::lround(y * F); X0 = std::min(gSW - F, std::max(0, X0)); Y0 = std::min(gSH - F, std::max(0, Y0));
    for (int c = 0; c < 3; ++c) { float a = 0; for (int j = 0; j < F; ++j) for (int k = 0; k < F; ++k) a += gSrc[((size_t)(Y0 + j) * gSW + X0 + k) * 3 + c]; o[c] = a / (F * F); } return; } x = std::min((float)gIW - 1.001f, std::max(0.f, x)); y = std::min((float)gIH - 1.001f, std::max(0.f, y));
  int xi = (int)x, yi = (int)y; float fx = x - xi, fy = y - yi;
  for (int c = 0; c < 3; ++c) { auto P = [&](int xx, int yy) { return gImg[((size_t)yy * gIW + xx) * 3 + c]; };
    o[c] = (P(xi, yi) * (1 - fx) + P(xi + 1, yi) * fx) * (1 - fy) + (P(xi, yi + 1) * (1 - fx) + P(xi + 1, yi + 1) * fx) * fy; }
}
static void sc_fine(float x, float y, float* o, float W, float H) {
  // 저대비 미세 패턴: 2.5~4 px 주기 줄무늬, 작은 글자처럼 생긴 블록, 머리카락 같은 가는 사선
  float v = 0.35f + 0.2f * (y / H);
  if (x < W * 0.33f) v += 0.035f * std::sin(x * 2.51f);
  else if (x < W * 0.66f) v += 0.03f * std::sin((x + y) * 1.6f);
  else { int cx = (int)std::floor(x / 6.f), cy = (int)std::floor(y / 8.f); if (hash2(cx, cy, 9) > 0.55f && std::fmod(x, 6.f) < 4.f && std::fmod(y, 8.f) < 6.f) v -= 0.08f; }
  for (int k = 0; k < 6; ++k) { float d = std::fabs(x - (0.1f + 0.15f * k) * W - 0.35f * y); if (d < 0.8f) v += 0.06f * (0.8f - d); }
  o[0] = v; o[1] = v * 0.97f; o[2] = v * 0.9f;
}

struct Scenario { const char* name; int scene; int noise; int motion; int frames; float strength; };
// noise: 0 = 흰 노이즈(Poisson-Gaussian: sigma^2 = a + b*L), 1 = 카메라형(공간 상관 루마 + 저주파 색 얼룩, 밝기 의존)
// motion: 0 = 정지, 1 = 전역 이동(2.6, 0.7 px/frame, 서브픽셀) + 따로 움직이는 물체
static const Scenario kScen[] = {
  { "static/textured/white",  0, 0, 0, 5, 1.f },
  { "pan/textured/white",     0, 0, 1, 5, 1.f },
  { "static/textured/camera", 0, 1, 0, 5, 1.f },
  { "pan/textured/camera",    0, 1, 1, 5, 1.f },
  { "single/dark-folds/white",1, 0, 0, 1, 0.12f },
  { "static/fine/white",      2, 0, 0, 5, 0.8f },
  { "pan/textured/high-iso",  0, 1, 1, 5, 2.2f },
};
static const Scenario kReal[] = {
  { "real/single/camera",     3, 1, 0, 1, 0.35f },
  { "real/static/camera",     3, 1, 0, 5, 0.35f },
  { "real/pan/camera",        3, 1, 1, 5, 0.35f },
};

// 클립 노이즈 재현: NR_BENCH_SIGMA="Y1..Y5 Cb1..Cb5 Cr1..Cr5"(밴드별 sigma, 비율 단위: 0.026 = 2.6%)를 주면 실촬영 영상에서 잰 프로파일(bind_cli --profile auto-t 의 출력/100)과
// 같은 스펙트럼의 노이즈(밝기 무관, 프레임마다 독립)를 만든다. NR_BENCH_IMAGE(영상에서 뽑은 장면) 와 함께 쓴다. 만든 노이즈를 같은 분석기로 재면 입력한 값이 나와야 한다.
static std::vector<float> gClipSigma;
static float gPanX = 2.6f, gPanY = 0.7f;   // 이동 장면의 프레임당 이동량(px). NR_BENCH_PAN="x,y" 로 바꿔 서브픽셀 영향을 본다
static const Scenario kClip[] = {
  { "clip/single",            3, 2, 0, 1, 1.f },
  { "clip/static",            3, 2, 0, 5, 1.f },
  { "clip/pan",               3, 2, 1, 5, 1.f },
  { "clip/pan9",              3, 2, 1, 9, 1.f },
};
static void make_band_noise(int W, int H, std::mt19937& g, std::vector<float>& out /* W*H*3 RGB-add */) {
  std::normal_distribution<float> nd(0.f, 1.f); float gw[kBands]; white_band_gain(gw); const float k1[5] = { 1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16 };
  std::vector<float> ycc[3]; std::vector<float> cur((size_t)W * H), nxt(cur.size()), tmp(cur.size());
  for (int c = 0; c < 3; ++c) { ycc[c].assign(cur.size(), 0.f); for (auto& v : cur) v = nd(g);
    for (int j = 0; j < kBands; ++j) { int st = 1 << j; float sc = gClipSigma[c * kBands + j] / std::max(1e-12f, gw[j]);
      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k1[q + 2] * cur[(size_t)y * W + std::min(W - 1, std::max(0, x + q * st))]; tmp[(size_t)y * W + x] = a; }
      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k1[q + 2] * tmp[(size_t)std::min(H - 1, std::max(0, y + q * st)) * W + x]; nxt[(size_t)y * W + x] = a; }
      for (size_t i = 0; i < cur.size(); ++i) ycc[c][i] += (cur[i] - nxt[i]) * sc;
      cur.swap(nxt); }
    float s5 = gClipSigma[c * kBands + kBands - 1] / std::max(1e-12f, gw[kBands - 1]); for (size_t i = 0; i < cur.size(); ++i) ycc[c][i] += cur[i] * s5; }
  out.assign((size_t)W * H * 3, 0.f);
  for (size_t i = 0; i < (size_t)W * H; ++i) { const float y = ycc[0][i], c1 = ycc[1][i], c2 = ycc[2][i]; const float r = y * 0.57735027f + c1 * 0.70710678f + c2 * 0.40824829f, gg = y * 0.57735027f - c2 * 0.81649658f, b = y * 0.57735027f - c1 * 0.70710678f + c2 * 0.40824829f;   /* nr_ycc2rgb (직교 변환) */ out[i * 3] = r; out[i * 3 + 1] = gg; out[i * 3 + 2] = b; }
}

static void make_frames(const Scenario& s, int W, int H, std::vector<std::vector<float>>& clean, std::vector<std::vector<float>>& noisy) {
  clean.assign(s.frames, {}); noisy.assign(s.frames, {}); const int c = s.frames / 2;
  for (int t = 0; t < s.frames; ++t) {
    std::vector<float>& f = clean[t]; f.assign((size_t)W * H * 4, 1.f); int dt = t - c;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
      float sx = (float)x, sy = (float)y; if (s.motion) { sx += gPanX * dt; sy += gPanY * dt; }
      float rgb[3];
      if (s.scene == 0) sc_textured(sx, sy, rgb, (float)W, (float)H); else if (s.scene == 1) sc_folds(sx, sy, rgb, (float)W, (float)H); else if (s.scene == 3) sc_real(sx, sy, rgb); else sc_fine(sx, sy, rgb, (float)W, (float)H);
      if (s.motion) { int bx = (int)(0.3f * W) + 6 * dt, by = (int)(0.12f * H); if (x >= bx && x < bx + W / 8 && y >= by && y < by + H / 6) { float v = 0.25f + 0.5f * (((x - bx) / 6 + (y - by) / 6) & 1); rgb[0] = v; rgb[1] = v * 0.8f; rgb[2] = v * 0.6f; } }
      float* p = &f[((size_t)y * W + x) * 4]; p[0] = rgb[0]; p[1] = rgb[1]; p[2] = rgb[2];
    }
    std::mt19937 g(1000 + 17 * t + 131 * (int)(s.strength * 100) + 7 * s.scene + 3 * s.noise); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> nz((size_t)W * H * 3); for (auto& v : nz) v = nd(g);
    if (s.noise == 1) {   // 카메라형: 디모자이크/압축으로 인한 공간 상관 + 저주파 색 얼룩
      std::vector<float> tmp(nz.size());
      auto blur = [&](std::vector<float>& a, int r) { for (int pass = 0; pass < 2; ++pass) { for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) for (int ch = 0; ch < 3; ++ch) { float acc = 0; int n = 0;
            for (int k = -r; k <= r; ++k) { int xx = pass == 0 ? std::min(W - 1, std::max(0, x + k)) : x, yy = pass == 1 ? std::min(H - 1, std::max(0, y + k)) : y; acc += a[((size_t)yy * W + xx) * 3 + ch]; ++n; }
            tmp[((size_t)y * W + x) * 3 + ch] = acc / n; } a.swap(tmp); } };
      std::vector<float> lo = nz; blur(lo, 5);                       // 저주파 성분(색 얼룩)
      std::vector<float> mid = nz; blur(mid, 1);                     // 1px 상관
      for (size_t i = 0; i < (size_t)W * H; ++i) {
        float m = (mid[i * 3] + mid[i * 3 + 1] + mid[i * 3 + 2]) / 3.f;   // 루마 성분은 상관된 노이즈, 색 성분에는 얼룩 노이즈를 더한다
        for (int ch = 0; ch < 3; ++ch) nz[i * 3 + ch] = 1.6f * (0.75f * m + 0.35f * (mid[i * 3 + ch] - m)) + 4.5f * (lo[i * 3 + ch] - (lo[i * 3] + lo[i * 3 + 1] + lo[i * 3 + 2]) / 3.f);
      }
    }
    noisy[t] = f;
    if (s.noise == 2) { std::vector<float> an; make_band_noise(W, H, g, an); for (size_t i = 0; i < (size_t)W * H; ++i) for (int ch = 0; ch < 3; ++ch) noisy[t][i * 4 + ch] += s.strength * an[i * 3 + ch]; continue; }
    for (size_t i = 0; i < (size_t)W * H; ++i) { float L = (f[i * 4] + f[i * 4 + 1] + f[i * 4 + 2]) / 3.f; float sg = s.strength * std::sqrt(0.00025f + 0.0028f * std::max(0.f, L));
      for (int ch = 0; ch < 3; ++ch) noisy[t][i * 4 + ch] += sg * nz[i * 3 + ch]; }
  }
}

static std::vector<std::vector<float>> bandsG(const std::vector<float>& rgba, int W, int H, int L) {
  std::vector<float> cur((size_t)W * H), nx(cur.size()), tmp(cur.size()); for (size_t i = 0; i < cur.size(); ++i) cur[i] = 0.2126f * rgba[i * 4] + 0.7152f * rgba[i * 4 + 1] + 0.0722f * rgba[i * 4 + 2];
  std::vector<std::vector<float>> out; const float k[5] = { 1, 4, 6, 4, 1 };
  for (int j = 0; j < L; ++j) { int st = 1 << j;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q + 2] * cur[(size_t)y * W + std::min(W - 1, std::max(0, x + q * st))]; tmp[(size_t)y * W + x] = a / 16.f; }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q + 2] * tmp[(size_t)std::min(H - 1, std::max(0, y + q * st)) * W + x]; nx[(size_t)y * W + x] = a / 16.f; }
    std::vector<float> d(cur.size()); for (size_t i = 0; i < d.size(); ++i) d[i] = cur[i] - nx[i]; out.push_back(d); cur = nx; }
  return out;
}
static double psnr(const std::vector<float>& a, const std::vector<float>& b, int W, int H, int m) {
  double e = 0; size_t n = 0; for (int y = m; y < H - m; ++y) for (int x = m; x < W - m; ++x) for (int c = 0; c < 3; ++c) { double d = a[((size_t)y * W + x) * 4 + c] - b[((size_t)y * W + x) * 4 + c]; e += d * d; ++n; }
  return 10 * std::log10(1.0 / (e / n));
}

int main(int argc, char** argv) {
  int W = 640, H = 360, ai = 1; if (argc > 2 && std::isdigit((unsigned char)argv[1][0])) { W = std::atoi(argv[1]); H = std::atoi(argv[2]); ai = 3; }
  KV user; AutoTuneCoef coef;   // at.이름=값 : auto_tune 계수 덮어쓰기 (예: at.sRef=0.004 at.lumaStill0=50)
  for (int i = ai; i < argc; ++i) { std::string a = argv[i]; size_t e = a.find('=');
    if (e != std::string::npos && a.compare(0, 3, "at.") == 0) { if (!set_auto_tune_coef(coef, a.substr(3, e - 3), std::atof(a.c_str() + e + 1))) { std::printf("unknown coef %s\n", a.c_str()); return 2; } }
    else if (e != std::string::npos) user[a.substr(0, e)] = a.substr(e + 1); }
  const int M = 40; double sumD = 0, sumK1 = 0, sumK2 = 0, sumK3 = 0, sumE1 = 0, ms = 0, minFoldK1 = 1; int n = 0;
  std::printf("%-26s %7s %7s %6s | %5s %5s %5s | %5s\n", "scenario", "in dB", "out dB", "gain", "keep1", "keep2", "keep3", "err1");
  std::vector<Scenario> scen(std::begin(kScen), std::end(kScen));
  if (const char* ri = std::getenv("NR_BENCH_IMAGE")) { if (!load_real(ri)) return 1; if (std::getenv("NR_BENCH_REAL_ONLY")) scen.clear(); if (!std::getenv("NR_BENCH_SIGMA")) for (const Scenario& r : kReal) scen.push_back(r); }
  if (const char* pe = std::getenv("NR_BENCH_PAN")) std::sscanf(pe, "%f,%f", &gPanX, &gPanY);
  if (const char* se = std::getenv("NR_BENCH_SIGMA")) { std::istringstream is(se); float v; while (is >> v) gClipSigma.push_back(v);
    if (gClipSigma.size() != 15) { std::printf("NR_BENCH_SIGMA needs 15 values\n"); return 1; }
    if (!std::getenv("NR_BENCH_IMAGE")) { std::printf("NR_BENCH_SIGMA needs NR_BENCH_IMAGE\n"); return 1; }
    for (const Scenario& r : kClip) scen.push_back(r); }
  for (const Scenario& s : scen) {
    std::vector<std::vector<float>> clean, noisy; make_frames(s, W, H, clean, noisy); const int c = s.frames / 2;
    float sg[3][kBands], cv[8]; std::string err; ImgRef cen{ noisy[c].data(), W * 16, 0, 0, W, H };
    std::vector<ImgRef> nbs; if (!std::getenv("NR_BENCH_SPATIAL")) for (int t = 0; t < s.frames; ++t) if (t != c) nbs.push_back(ImgRef{ noisy[t].data(), W * 16, 0, 0, W, H });
    ProfileInfo pinfo;
    if (!analyze_cpu(cen, 0, sg, cv, err, nullptr, nullptr, nbs.empty() ? nullptr : nbs.data(), (int)nbs.size(), &pinfo)) { std::printf("analyze failed: %s\n", err.c_str()); return 1; }
    if (std::getenv("NR_BENCH_DIAG")) {   // 프로파일 추정 vs 실제 노이즈(노이즈 = noisy - clean) 대역별 sigma (처리 도메인 YCC)
      std::vector<float> nzi((size_t)W * H * 4, 0.f); for (size_t i = 0; i < nzi.size(); ++i) nzi[i] = (i % 4 == 3) ? 1.f : noisy[c][i] - clean[c][i];
      float tsg[3][kBands], tcv[8]; std::string e2; ImgRef nr0{ nzi.data(), W * 16, 0, 0, W, H }; analyze_cpu(nr0, 0, tsg, tcv, e2);
      if (s.scene == 3) { float rs[3][kBands], rc[8]; std::string e2; ImgRef cr{ clean[c].data(), W * 16, 0, 0, W, H }; if (analyze_cpu(cr, 0, rs, rc, e2)) { std::printf("   reference's own noise (spatial est) Y:"); for (int b = 0; b < kBands; ++b) std::printf(" %.4f", rs[0][b] * 100); std::printf("\n"); } }
      for (int ch = 0; ch < 3; ++ch) { std::printf("   ch%d est:", ch); for (int b = 0; b < kBands; ++b) std::printf(" %.4f", sg[ch][b] * 100); std::printf("   true(noise-only):"); for (int b = 0; b < kBands; ++b) std::printf(" %.4f", tsg[ch][b] * 100); std::printf("\n"); }
    }
    AutoTune at = auto_tune(sg, !nbs.empty(), coef);
    if (std::getenv("NR_BENCH_DIAG")) std::printf("   auto_tune: lumaNR %.0f chromaNR %.0f detail %.0f temporal %d\n", at.lumaNR, at.chromaNR, at.detail, at.temporal);
    KV kv; kv["temporal"] = std::to_string(std::min(at.temporal, c)); kv["lumaNR"] = std::to_string(at.lumaNR); kv["chromaNR"] = std::to_string(at.chromaNR); kv["detail"] = std::to_string(at.detail); kv["hasProfile"] = "1"; kv["profTemporal"] = pinfo.temporal ? "1" : "0"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8); kv["curveC"] = floats_to_str(pinfo.curveC, 8);
    for (auto& p : user) kv[p.first] = p.second;
    RenderJob J; params_from_settings(kv, J.P); J.nFrames = s.frames; J.centerIdx = c;
    for (int t = 0; t < s.frames; ++t) J.frames[t] = ImgRef{ noisy[t].data(), W * 16, 0, 0, W, H };
    std::vector<float> out((size_t)W * H * 4); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx2 = W; J.ry2 = H;
    auto be = make_cpu_backend(); auto t0 = std::chrono::steady_clock::now();
    if (!run_pipeline(*be, J, err)) { std::printf("render failed: %s\n", err.c_str()); return 1; }
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (const char* dp = std::getenv("NR_BENCH_DUMP")) { std::string base = std::string(dp) + "_" + std::to_string(&s - &scen[0]);   // 장면별 RGBA float 덤프 (분석용): _out/_clean/_noisy .f32 (W*H*4)
      auto dump = [&](const char* n, const std::vector<float>& v) { FILE* f = std::fopen((base + "_" + n + ".f32").c_str(), "wb"); if (f) { std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); } };
      dump("out", out); dump("clean", clean[c]); dump("noisy", noisy[c]); }
    double pi = psnr(noisy[c], clean[c], W, H, M), po = psnr(out, clean[c], W, H, M);
    auto bo = bandsG(out, W, H, 5), bc = bandsG(clean[c], W, H, 5), bn = bandsG(noisy[c], W, H, 5); double keep[5], e1 = 0;
    for (int j = 0; j < (std::getenv("NR_BENCH_DIAG") ? 5 : 3); ++j) { double num = 0, den = 0, eo = 0, ei = 0;
      for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) { size_t i = (size_t)y * W + x; num += bo[j][i] * bc[j][i]; den += bc[j][i] * bc[j][i]; double d = bo[j][i] - bc[j][i], dn = bn[j][i] - bc[j][i]; eo += d * d; ei += dn * dn; }
      keep[j] = num / std::max(den, 1e-30); if (j == 0) e1 = std::sqrt(eo / ei);
      if (std::getenv("NR_BENCH_DIAG")) std::printf("   band%d residual-noise ratio %.2f\n", j + 1, std::sqrt(eo / ei)); }
    std::printf("%-26s %7.2f %7.2f %+6.2f | %5.2f %5.2f %5.2f | %5.2f\n", s.name, pi, po, po - pi, keep[0], keep[1], keep[2], e1);
    sumD += po - pi; sumK1 += keep[0]; sumK2 += keep[1]; sumK3 += keep[2]; sumE1 += e1; ++n; if (std::strstr(s.name, "fold")) minFoldK1 = std::min(minFoldK1, (double)keep[0]);
  }
  std::printf("%-26s %7s %7s %+6.2f | %5.2f %5.2f %5.2f | %5.2f   (%.0f ms total, CPU)\n", "MEAN", "", "", sumD / n, sumK1 / n, sumK2 / n, sumK3 / n, sumE1 / n, ms);
  if (std::getenv("NR_BENCH_CHECK")) {   // CI 회귀 기준 (기본 파라미터 기준)
    int f = 0;
    if (sumD / n < 9.0) { std::printf("FAIL: mean gain %.2f < 9.0 dB\n", sumD / n); ++f; }
    if (sumK1 / n < 0.95) { std::printf("FAIL: mean keep1 %.3f < 0.95\n", sumK1 / n); ++f; }
    if (minFoldK1 < 0.90) { std::printf("FAIL: folds keep1 %.3f < 0.90\n", minFoldK1); ++f; }
    std::printf(f ? "BENCH FAILED\n" : "BENCH OK\n"); return f ? 1 : 0;
  }
  return 0;
}
