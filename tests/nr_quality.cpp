// 실제 영상에 가까운 조건(전역 이동 + 움직이는 물체 + 다중 스케일 텍스처 + 밝기 의존 노이즈)에서 개선 효과를 정량 비교
#include "../src/nr_api.h"
#include <random>
#include <chrono>
#include <cstdio>
#include <cstring>
using namespace nr;
static bool render_cpu(const RenderJob& J, std::string& e) { auto be = make_cpu_backend(); return run_pipeline(*be, J, e); }
static float hash(int x, int y) { unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u; h = (h ^ (h >> 13)) * 1274126177u; return ((h ^ (h >> 16)) & 0xFFFF) / 65535.f; }
static float vnoise(float x, float y) { int xi = (int)std::floor(x), yi = (int)std::floor(y); float fx = x - xi, fy = y - yi; fx = fx*fx*(3-2*fx); fy = fy*fy*(3-2*fy);
  float a = hash(xi,yi), b = hash(xi+1,yi), c = hash(xi,yi+1), d = hash(xi+1,yi+1); return (a*(1-fx)+b*fx)*(1-fy)+(c*(1-fx)+d*fx)*fy - 0.5f; }
static int gH = 720; static float gAmp = 1.f;
static float scene(float x, float y, int W) {
  float v = 0.12f + 0.76f * (x / W);
  if (y < 0.72f * gH) v += gAmp * (0.05f * vnoise(x / 3.f, y / 3.f) + 0.08f * vnoise(x / 8.f, y / 8.f)) + 0.12f * vnoise(x / 24.f, y / 24.f);   // 하단은 평탄
  if (y > 200 && y < 300 && (((int)std::floor(x / 10.f) + (int)std::floor(y / 10.f)) & 1)) v += 0.12f;      // 선명한 체커 에지
  return v;
}
static void makeClean(std::vector<float>& f, int W, int H, int t) {
  f.assign((size_t)W * H * 4, 1.f); int sx = 3 * (t - 2), sy = 1 * (t - 2);
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
    float v = scene(x + sx, y + sy, W);
    int bx = 150 + 5 * (t - 2), by = 60;                                       // 따로 움직이는 물체
    if (x >= bx && x < bx + 70 && y >= by && y < by + 50) v = 0.25f + 0.5f * (((x - bx) / 7 + (y - by) / 7) & 1);
    float* p = &f[((size_t)y * W + x) * 4]; p[0] = v; p[1] = v * 0.92f + 0.02f; p[2] = v * 0.8f + 0.04f;
  }
}
static void addNoise(std::vector<float>& f, const std::vector<float>& clean, int W, int H, unsigned seed) {
  std::mt19937 g(seed); std::normal_distribution<float> n(0.f, 1.f); f = clean;
  for (size_t i = 0; i < (size_t)W * H; ++i) { float L = (clean[i*4] + clean[i*4+1] + clean[i*4+2]) / 3.f, s = std::sqrt(0.0003f + 0.0030f * std::max(0.f, L));
    for (int c = 0; c < 3; ++c) f[i*4+c] += s * n(g); }
}
static double psnr(const std::vector<float>& a, const std::vector<float>& b, int W, int H, int m) {
  double e = 0; size_t n = 0; for (int y = m; y < H - m; ++y) for (int x = m; x < W - m; ++x) for (int c = 0; c < 3; ++c) { double d = a[((size_t)y*W+x)*4+c] - b[((size_t)y*W+x)*4+c]; e += d*d; ++n; }
  return 10 * std::log10(1.0 / (e / n)); }
static double detailRetention(const std::vector<float>& out, const std::vector<float>& ref, int W, int H, int m) {   // 1.0 = 고주파 성분이 정답과 동일
  auto hp = [&](const std::vector<float>& f, int x, int y) { float c = f[((size_t)y*W+x)*4+1], s = 0; for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) s += f[((size_t)(y+j)*W+x+i)*4+1]; return c - s / 9.f; };
  double num = 0, den = 0; for (int y = m; y < H - m; ++y) for (int x = m; x < W - m; ++x) { double a = hp(out, x, y), b = hp(ref, x, y); num += a * b; den += b * b; } return num / den; }

static std::vector<std::vector<float>> atrousBands(const std::vector<float>& rgba, int W, int H, int L) {
  std::vector<float> cur((size_t)W * H), nx((size_t)W * H), tmp((size_t)W * H); for (size_t i = 0; i < cur.size(); ++i) cur[i] = rgba[i * 4 + 1]; std::vector<std::vector<float>> out;
  const float k[5] = { 1, 4, 6, 4, 1 };
  for (int j = 1; j <= L; ++j) { int st = 1 << (j - 1);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q + 2] * cur[(size_t)y * W + std::min(W - 1, std::max(0, x + q * st))]; tmp[(size_t)y * W + x] = a / 16.f; }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q + 2] * tmp[(size_t)std::min(H - 1, std::max(0, y + q * st)) * W + x]; nx[(size_t)y * W + x] = a / 16.f; }
    std::vector<float> d(cur.size()); for (size_t i = 0; i < d.size(); ++i) d[i] = cur[i] - nx[i]; out.push_back(d); cur = nx; }
  return out; }
static double gLastB1 = 0;
static void bandReport(const char* name, const std::vector<float>& out, const std::vector<float>& clean, const std::vector<float>& noisy, int W, int H, int m) {
  auto bo = atrousBands(out, W, H, 4), bc = atrousBands(clean, W, H, 4), bn = atrousBands(noisy, W, H, 4);
  printf("  %-30s", name);
  for (int j = 0; j < 4; ++j) { double num = 0, den = 0, e = 0, en = 0; size_t n = 0;
    for (int y = m; y < H - m; ++y) for (int x = m; x < W - m; ++x) { size_t i = (size_t)y * W + x; num += bo[j][i] * bc[j][i]; den += bc[j][i] * bc[j][i]; double d = bo[j][i] - bc[j][i], dn = bn[j][i] - bc[j][i]; e += d * d; en += dn * dn; ++n; }
    if (j == 0) gLastB1 = num / den; printf("  b%d: keep %.2f err %.4f/%.4f", j + 1, num / den, std::sqrt(e / n), std::sqrt(en / n)); }
  printf("\n"); }
static std::vector<float> run(const std::vector<std::vector<float>>& fr, Params P, int W, int H) {
  RenderJob J; J.nFrames = (int)fr.size(); J.centerIdx = (int)fr.size() / 2;
  for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> out((size_t)W * H * 4); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx2 = W; J.ry2 = H; J.P = P; std::string e;
  if (!render_cpu(J, e)) printf("ERR %s\n", e.c_str()); return out; }

int main(int argc, char** argv) {
  int W = argc > 1 ? atoi(argv[1]) : 640, H = argc > 2 ? atoi(argv[2]) : 360; gH = H; if (argc > 3) gAmp = (float)atof(argv[3]); float sigScale = argc > 4 ? (float)atof(argv[4]) : 1.f;
  std::vector<std::vector<float>> clean(5), noisy(5); for (int t = 0; t < 5; ++t) { makeClean(clean[t], W, H, t); addNoise(noisy[t], clean[t], W, H, 100 + t); }
  const int M = 40;
  printf("noisy center            : PSNR %.2f dB  detail 1.00 (reference)\n", psnr(noisy[2], clean[2], W, H, M));
  // 프로파일은 실제 사용 흐름처럼 노이즈 있는 센터 프레임에서 자동 추정
  float sg[3][kBands], cv[8]; std::string e; ImgRef c2{ noisy[2].data(), W * 16, 0, 0, W, H };
  if (!analyze_cpu(c2, 0, sg, cv, e)) { printf("analyze failed: %s\n", e.c_str()); return 1; }
  printf("auto profile: Y sigma total %.4f, curve:", std::sqrt(sg[0][0]*sg[0][0]+sg[0][1]*sg[0][1]+sg[0][2]*sg[0][2]+sg[0][3]*sg[0][3]+sg[0][4]*sg[0][4])); for (int i = 0; i < 8; ++i) printf(" %.2f", cv[i]);
  printf("\n(truth curve ~ sigma(L)/sigma(0.5):"); for (int i = 0; i < 8; ++i) { float L = i / 7.f; printf(" %.2f", std::sqrt(0.0003f + 0.003f * L) / std::sqrt(0.0003f + 0.0015f)); } printf(")\n");
  struct Cfg { const char* name; int mr; float detail, yAmt; int nlm; float nlmH; int skip; int high; float sharp; } cfgs[] = {
    { "old pipeline (v1 defaults, Y 40%)", 0, 0.f, 0.4f, 0, 1.f, 0, 0, 0.f },
    { "Fast   (ME + brightness curve)",    16, 0.4f, 0.8f, 0, 1.f, 0, 0, 0.f },
    { "Balanced detail 40",                16, 0.4f, 0.8f, 3, 1.f / (1.f - 0.75f * 0.4f), 2, 0, 0.f },
    { "Balanced detail 0",                 16, 0.0f, 0.8f, 3, 1.f, 2, 0, 0.f },
    { "Balanced detail 70",                16, 0.7f, 0.8f, 3, 1.f / (1.f - 0.75f * 0.7f), 2, 0, 0.f },
    { "Balanced detail 100",               16, 1.0f, 0.8f, 3, 1.f / (1.f - 0.75f * 1.0f), 2, 0, 0.f },
    { "Balanced detail 40, Y 60%",         16, 0.4f, 0.6f, 3, 1.f / (1.f - 0.75f * 0.4f), 2, 0, 0.f },
    { "Balanced detail 40 + sharpen 40",   16, 0.4f, 0.8f, 3, 1.f / (1.f - 0.75f * 0.4f), 2, 0, 0.4f },
  };
  double base[2] = { 0, 0 }, bal[2] = { 0, 0 }, b1[8] = {};
  for (int ci2 = 0; ci2 < (int)(sizeof(cfgs) / sizeof(cfgs[0])); ++ci2) { auto& c = cfgs[ci2];
    Params P{}; for (int ch = 0; ch < 3; ++ch) for (int b = 0; b < kBands; ++b) P.sigma[ch][b] = sg[ch][b] * sigScale;
    if (c.mr > 0) for (int i = 0; i < 8; ++i) P.curve[i] = cv[i];
    P.radius = 2; P.searchR = c.high ? 2 : 1; P.tLevel = 1; P.tAmount = 1; P.spatial = 1; P.spatialHigh = c.high; P.motionRange = c.mr; P.detail = c.detail; if (c.sharp > 0) { P.sharpen = 1; P.noOver = 1; P.shB[0] = P.shB[1] = c.sharp; P.shB[2] = c.sharp * 0.5f; P.shC[0] = 1.f; } P.nlm = c.nlm; P.nlmH = c.nlmH; P.nlmSkipBands = c.skip;
    for (int ch = 0; ch < 3; ++ch) { P.sLevelC[ch] = 1; P.sAmtC[ch] = ch == 0 ? c.yAmt : 1.f; P.mixC[ch] = 1; }
    for (int b = 0; b < kBands; ++b) { P.sLevelB[b] = 1; P.sAmtB[b] = b < 3 ? 1.f : (b == 3 ? 0.6f : 0.18f); P.sAmtBC[b] = 1.f; } P.mix = 1; finalize_params(P);
    auto t0 = std::chrono::steady_clock::now(); auto o = run(noisy, P, W, H); double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double ps = psnr(o, clean[2], W, H, M), dr = detailRetention(o, clean[2], W, H, M);
    printf("%-36s: PSNR %.2f dB  detail %.2f  (%.0f ms, 1 CPU core)\n", c.name, ps, dr, ms); bandReport("per-band keep / err(out)/err(in)", o, clean[2], noisy[2], W, H, M);
    b1[ci2] = gLastB1; if (ci2 == 0) { base[0] = ps; base[1] = dr; } if (ci2 == 2) { bal[0] = ps; bal[1] = dr; } }
  printf("Balanced(detail 40) vs old: %+.2f dB PSNR, %+.2f detail retention, band-1 keep %.2f -> %.2f\n", bal[0] - base[0], bal[1] - base[1], b1[0], b1[2]);
  printf("Preserve Detail slider effect on band-1 keep: 0%% -> %.2f, 40%% -> %.2f, 100%% -> %.2f\n", b1[3], b1[2], b1[5]);
  int fails = 0;
  if (bal[0] < base[0] + 1.0 || bal[1] < base[1] + 0.04) { printf("FAIL: Balanced must beat the old pipeline in both PSNR and detail\n"); ++fails; }
  if (b1[5] < b1[3] + 0.05) { printf("FAIL: Preserve Detail slider has no effect (regression)\n"); ++fails; }
  return fails ? 1 : 0;
}
