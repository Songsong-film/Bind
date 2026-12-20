// 합성 영상으로 코어 파이프라인 검증: PSNR 개선, 프로파일 추정 정확도, 대형 프레임 처리 시간
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <random>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstring>
using namespace nr;
static bool render_cpu(const RenderJob& J, std::string& e){ auto be = make_cpu_backend(); return run_pipeline(*be, J, e); }
static const int W0 = 512, H0 = 384;
static float clean(int x, int y, int t, int W, int H, int c) {
  float u = (float)x / W, v = (float)y / H;
  float val = 0.25f + 0.5f * u * (c == 0 ? 1.f : c == 1 ? 0.6f : 0.3f) + 0.15f * v;
  val += 0.05f * std::sin(40.f * u) * std::sin(30.f * v);                       // 텍스처
  int mx = (int)(0.3f * W + 6 * t); if (x > mx && x < mx + W / 6 && y > H / 3 && y < H / 2) val = 0.9f - 0.2f * c;   // 움직이는 사각형
  return val;
}
static void makeFrame(std::vector<float>& f, int W, int H, int t, float sigma, unsigned seed, bool noisy) {
  f.resize((size_t)W * H * 4); std::mt19937 g(seed + t * 7919); std::normal_distribution<float> n(0.f, sigma);
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) for (int c = 0; c < 4; ++c)
    f[((size_t)y * W + x) * 4 + c] = c == 3 ? 1.f : clean(x, y, t, W, H, c) + (noisy ? n(g) : 0.f);
}
static double psnr(const std::vector<float>& a, const std::vector<float>& b, int W, int H) {
  double e = 0; size_t cnt = 0;
  for (int y = 8; y < H - 8; ++y) for (int x = 8; x < W - 8; ++x) for (int c = 0; c < 3; ++c) { double d = a[((size_t)y*W+x)*4+c] - b[((size_t)y*W+x)*4+c]; e += d*d; ++cnt; }
  return 10 * std::log10(1.0 / (e / cnt));
}
static Params defaults(float sigmaWhite) {
  Params P{}; float g[kBands]; white_band_gain(g);
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) P.sigma[c][b] = sigmaWhite * g[b];
  P.radius = 2; P.searchR = 1; P.tLevel = 1; P.tAmount = 1; P.spatial = 1;
  for (int c = 0; c < 3; ++c) { P.sLevelC[c] = 1; P.sAmtC[c] = c == 0 ? 0.4f : 1.f; P.shB[c] = 1.f; P.shC[c] = c == 0 ? 1.f : 0.f; P.mixC[c] = 1; }
  for (int b = 0; b < kBands; ++b) { P.sLevelB[b] = 1; P.sAmtB[b] = b == 4 ? 0.f : 1.f; P.sAmtBC[b] = P.sAmtB[b]; }
  P.mix = 1; finalize_params(P); return P;
}
static std::vector<float> run(const std::vector<std::vector<float>>& fr, int ci, Params P, int W, int H, double* ms = nullptr) {
  RenderJob J; J.nFrames = (int)fr.size(); J.centerIdx = ci;
  for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> out((size_t)W * H * 4); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H };
  J.rx1 = 0; J.ry1 = 0; J.rx2 = W; J.ry2 = H; J.P = P;
  auto t0 = std::chrono::steady_clock::now(); std::string err;
  if (!render_cpu(J, err)) { printf("ERR %s\n", err.c_str()); }
  if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}
int main(int argc, char** argv) {
  int fails = 0;
  const float sg = 0.04f;
  std::vector<std::vector<float>> fr(5); for (int t = 0; t < 5; ++t) makeFrame(fr[t], W0, H0, t, sg, 1, true);
  std::vector<float> ref; makeFrame(ref, W0, H0, 2, 0, 0, false);
  printf("noisy input PSNR        : %.2f dB\n", psnr(fr[2], ref, W0, H0));
  { Params P = defaults(sg); P.radius = 0; P.spatial = 1; printf("spatial only            : %.2f dB\n", psnr(run({fr[2]}, 0, P, W0, H0), ref, W0, H0)); }
  { Params P = defaults(sg); P.spatial = 0; printf("temporal R=2 only       : %.2f dB\n", psnr(run(fr, 2, P, W0, H0), ref, W0, H0)); }
  { Params P = defaults(sg); double v = psnr(run(fr, 2, P, W0, H0), ref, W0, H0); printf("temporal R=2 + spatial  : %.2f dB\n", v); if (v < 36.0) { printf("FAIL: PSNR regression\n"); ++fails; } }
  { Params P = defaults(sg); P.spatialHigh = 1; P.searchR = 3; printf("R=2 + spatial High, S=3 : %.2f dB\n", psnr(run(fr, 2, P, W0, H0), ref, W0, H0)); }
  { Params P = defaults(sg); P.sAmtC[0] = 1.f; printf("R=2 + spatial, Y amt=100: %.2f dB\n", psnr(run(fr, 2, P, W0, H0), ref, W0, H0)); }
  { Params P = defaults(sg); P.sharpen = 1; P.shB[0]=P.shB[1]=P.shB[2]=1.f; printf("with sharpen 100%%       : %.2f dB\n", psnr(run(fr, 2, P, W0, H0), ref, W0, H0)); }
  // 먼지/스크래치, 프레임 플리커, 반복 프레임 (프레임 통계는 커널에서 계산)
  { auto fd = fr; for (int y = 150; y < 153; ++y) for (int x = 200; x < 203; ++x) for (int c = 0; c < 3; ++c) fd[2][((size_t)y*W0+x)*4+c] = 1.0f;
    Params P = defaults(sg); P.spatial = 0; auto o0 = run(fd, 2, P, W0, H0); P.dust = 1; P.dustThr = 0.5f; P.dustAmt = 1.f; auto o1 = run(fd, 2, P, W0, H0);
    size_t i = ((size_t)151*W0+201)*4; printf("dust speck px: clean %.3f  noisy-in %.3f  dust off %.3f  dust on %.3f\n", ref[i], fd[2][i], o0[i], o1[i]); }
  { auto ff = fr; for (int t = 0; t < 5; ++t) if (t != 2) for (size_t i = 0; i < ff[t].size(); ++i) if (i % 4 != 3) ff[t][i] += 0.06f * (t % 2 ? 1 : -1);
    Params P = defaults(sg); P.spatial = 0; P.frameFlicker = 0.f; double a = psnr(run(ff, 2, P, W0, H0), ref, W0, H0); P.frameFlicker = 1.f; double b = psnr(run(ff, 2, P, W0, H0), ref, W0, H0);
    printf("brightness-flicker neighbours: frameFlicker 0%% %.2f dB -> 100%% %.2f dB\n", a, b); }
  { auto rp = fr; rp[1] = rp[2]; rp[3] = rp[2];           // 이웃 프레임이 센터의 정확한 복사본
    Params P = defaults(sg); P.spatial = 0; printf("exact-copy neighbours (must not add bias/benefit): %.2f dB (input %.2f)\n", psnr(run(rp, 2, P, W0, H0), ref, W0, H0), psnr(fr[2], ref, W0, H0)); }
  // 타일 경계 일관성: 작은 메모리 예산(다중 타일)과 단일 타일 결과가 같아야 한다
  { Params P = defaults(sg); P.spatialHigh = 1; P.dust = 1; RenderJob J; J.nFrames = 5; J.centerIdx = 2;
    for (int i = 0; i < 5; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W0 * 16, 0, 0, W0, H0 };
    std::vector<float> a((size_t)W0*H0*4), b((size_t)W0*H0*4); J.P = P; J.rx2 = W0; J.ry2 = H0; std::string e;
    J.dst = ImgRef{ a.data(), W0*16, 0,0,W0,H0 }; render_cpu(J, e);
    J.tileBytes = (size_t)6 << 20; J.dst = ImgRef{ b.data(), W0*16, 0,0,W0,H0 }; render_cpu(J, e);
    double md = 0; for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double)std::fabs(a[i]-b[i]));
    printf("tile-seam max |diff| (6MB tiles vs 1 tile): %.3g\n", md); if (md > 1e-6) { printf("FAIL: tile seam\n"); ++fails; } }
  // 모션 추정 + NLM 활성 상태에서도 타일 분할과 무관해야 한다 (타일 원점을 32px 격자에 정렬하는 설계 검증)
  { Params P = defaults(sg); P.motionRange = 16; P.nlm = 3; P.nlmH = 1.4f; P.nlmSkipBands = 2; P.detail = 0.4f; finalize_params(P);
    RenderJob J; J.nFrames = 5; J.centerIdx = 2; for (int i = 0; i < 5; ++i) J.frames[i] = ImgRef{ (void*)fr[i].data(), W0 * 16, 0, 0, W0, H0 };
    std::vector<float> a((size_t)W0*H0*4), b((size_t)W0*H0*4); J.P = P; J.rx2 = W0; J.ry2 = H0; std::string e;
    J.dst = ImgRef{ a.data(), W0*16, 0,0,W0,H0 }; render_cpu(J, e);
    J.tileBytes = (size_t)10 << 20; J.dst = ImgRef{ b.data(), W0*16, 0,0,W0,H0 }; render_cpu(J, e);
    double md = 0; for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double)std::fabs(a[i]-b[i]));
    printf("tile-seam with motion+NLM (10MB tiles vs 1 tile): %.3g\n", md); if (md > 1e-5) { printf("FAIL: tile seam (ME/NLM)\n"); ++fails; } }
  // 빠른 패닝: 프레임당 10px 이동하는 장면에서 센터와 4프레임 떨어진 이웃은 40px 이동한다. 거친 탐색을 프레임당 속도로 쓰면(mvDt) 이전보다 좋아야 하고, 타일 분할과도 무관해야 한다
  { const int NF = 9, CI = 4, SP = 10; std::vector<std::vector<float>> fp(NF); std::vector<float> refp;
    auto mk = [&](std::vector<float>& f, int t, bool noisy) { f.resize((size_t)W0 * H0 * 4); std::mt19937 g(5 + t * 7919); std::normal_distribution<float> n(0.f, sg);
      for (int y = 0; y < H0; ++y) for (int x = 0; x < W0; ++x) for (int c = 0; c < 4; ++c) f[((size_t)y * W0 + x) * 4 + c] = c == 3 ? 1.f : clean(x - SP * (t - CI), y, 0, W0, H0, c) + (noisy ? n(g) : 0.f); };
    for (int t = 0; t < NF; ++t) mk(fp[t], t, true); mk(refp, CI, false);
    Params P = defaults(sg); P.radius = 4; P.motionRange = 16; P.spatial = 0; P.mvDt = 0; finalize_params(P);
    double a0 = psnr(run(fp, CI, P, W0, H0), refp, W0, H0); P.mvDt = 3; double a1 = psnr(run(fp, CI, P, W0, H0), refp, W0, H0);
    printf("fast pan %d px/frame, R=4 temporal only: mvDt off %.2f dB, mvDt=3 %.2f dB\n", SP, a0, a1); if (a1 < a0 + 0.3) { printf("FAIL: fast pan must gain with mvDt\n"); ++fails; }
    RenderJob J; J.nFrames = NF; J.centerIdx = CI; for (int i = 0; i < NF; ++i) J.frames[i] = ImgRef{ (void*)fp[i].data(), W0 * 16, 0, 0, W0, H0 };
    std::vector<float> a((size_t)W0*H0*4), b((size_t)W0*H0*4); P.spatial = 1; P.nlm = 2; P.nlmH = 1.4f; P.nlmSkipBands = 2; finalize_params(P); J.P = P; J.rx2 = W0; J.ry2 = H0; std::string e;
    J.dst = ImgRef{ a.data(), W0*16, 0,0,W0,H0 }; render_cpu(J, e);
    TilePlanInfo plan; J.planOut = &plan; J.tileBytes = (size_t)9 << 20; J.dst = ImgRef{ b.data(), W0*16, 0,0,W0,H0 }; render_cpu(J, e);
    double md = 0; for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double)std::fabs(a[i]-b[i]));
    printf("tile-seam fast pan (9MB tiles vs 1 tile, %dx%d tiles, halo %d): %.3g\n", plan.tilesX, plan.tilesY, plan.halo, md); if (plan.tilesX * plan.tilesY < 2) { printf("FAIL: fast pan seam test did not tile\n"); ++fails; } if (md > 1e-5) { printf("FAIL: tile seam (fast pan)\n"); ++fails; } }
  // 정지 장면에서 모션 탐색이 시간 필터 이득을 깎으면 안 된다 (노이즈가 0 이 아닌 가짜 벡터를 만들어 평균이 덜 되는 문제: 영벡터 우선 비용 meZC/meZF 로 막는다)
  { std::vector<std::vector<float>> st(9); for (int t = 0; t < 9; ++t) makeFrame(st[t], W0, H0, 0, sg, 11 + 100 * t, true);   // 장면은 같고 노이즈만 프레임마다 다름
    std::vector<float> clr; makeFrame(clr, W0, H0, 0, 0, 0, false);
    float g[kBands]; white_band_gain(g); std::string sgs; { std::vector<float> v(15); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) v[c * kBands + b] = sg * g[b]; sgs = floats_to_str(v.data(), 15); }
    auto temporal_only = [&](int motion, bool oldMotion) { KV kv; kv["temporal"] = "4"; kv["lumaNR"] = "0"; kv["chromaNR"] = "0"; kv["sharpen"] = "0"; kv["hasProfile"] = "1"; kv["sigma"] = sgs; kv["motion"] = std::to_string(motion);
      if (oldMotion) { kv["meZC"] = "0"; kv["meZF"] = "0"; kv["mvSkip"] = "0"; kv["tScale"] = "0"; }
      Params P; params_from_settings(kv, P); return psnr(run(st, 4, P, W0, H0), clr, W0, H0); };
    double off = temporal_only(0, false), on = temporal_only(2, false), old = temporal_only(2, true);
    printf("static scene, temporal R=4 only: motion off %.2f dB, motion 16px %.2f dB (without the zero-vector cost: %.2f dB)\n", off, on, old);
    if (on < off - 0.3) { printf("FAIL: motion search costs static-scene gain\n"); ++fails; } }
  // 프로파일 추정
  { float sgm[3][kBands]; std::string e; float g[kBands]; white_band_gain(g);
    // 평탄 장면(텍스처 없는) 프레임으로 분석
    std::vector<float> flat((size_t)1024*1024*4); std::mt19937 gn(5); std::normal_distribution<float> n(0.f, sg);
    for (size_t i = 0; i < flat.size(); ++i) flat[i] = (i % 4 == 3) ? 1.f : 0.4f + 0.1f * ((i/4)%1024)/1024.f + n(gn);
    ImgRef sf{ flat.data(), 1024*16, 0,0,1024,1024 };
    float cv[8]; bool ok = analyze_cpu(sf, 0, sgm, cv, e);
    printf("analyze ok=%d  Y sigma est:", ok); for (int b = 0; b < kBands; ++b) printf(" %.4f(true %.4f)", sgm[0][b], sg * g[b]); printf("\n"); }
  // 대형 프레임 시간 (정적 장면 + 노이즈)
  int BW = argc > 1 ? atoi(argv[1]) : 3840, BH = argc > 2 ? atoi(argv[2]) : 2160;
  std::vector<std::vector<float>> big(5); for (int t = 0; t < 5; ++t) makeFrame(big[t], BW, BH, 0, sg, 3, true);
  Params P = defaults(sg); double ms; auto o = run(big, 2, P, BW, BH, &ms);
  printf("%dx%d R=2 spatial       : %.0f ms/frame (CPU %u threads), center px %.3f\n", BW, BH, ms, std::thread::hardware_concurrency(), o[((size_t)(BH/2)*BW+BW/2)*4]);
  return fails ? 1 : 0;
}
