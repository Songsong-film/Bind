// nr_texture_test - 방향성 저대비 질감(커튼 주름, 천의 결) 보존 테스트
//  0/30/45/90도 방향의 사인파 주름(파장 5px = 가는 결, 12px = 주름)을 노이즈 σ 의 0.5/1/2 배 진폭으로 만들고, 흰 노이즈(Poisson-Gaussian, nr_bench 와 같은 식)를 더해
//  단일 프레임 경로(시간 필터 없음 = 공간 필터만)로 처리한다. 프로파일은 같은 노이즈의 평탄 프레임에서 잰다(플러그인에서 평탄 영역을 지정한 것과 같음). 설정은 auto_tune.
//  지표: keep = <출력 - 바탕, 주름> / <주름, 주름> (주름 성분이 얼마나 남았나, 1.0 = 그대로), gain = PSNR 이득(dB).
//  방향 간 keep 의 최소값과 차이(최대 - 최소)를 본다. 한 방향만 뭉개지는 문제(방향을 모르는 필터)를 잡는 용도.
//  사용: nr_texture_test [key=value ...]   NR_TEX_CHECK=1 이면 회귀 기준을 검사한다.
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
using namespace nr;

static const int W = 256, H = 256, M = 24;   // M: 가장자리 제외
static float noise_sd(float L) { return std::sqrt(0.00025f + 0.0028f * std::max(0.f, L)); }

static void add_noise(std::vector<float>& f, unsigned seed) {
  std::mt19937 g(seed); std::normal_distribution<float> nd(0.f, 1.f);
  for (size_t i = 0; i < (size_t)W * H; ++i) { float L = (f[i * 4] + f[i * 4 + 1] + f[i * 4 + 2]) / 3.f, s = noise_sd(L); for (int c = 0; c < 3; ++c) f[i * 4 + c] += s * nd(g); }
}
static bool render(std::vector<float>& noisy, const KV& kv, std::vector<float>& out) {
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = 1; J.centerIdx = 0; J.frames[0] = ImgRef{ noisy.data(), W * 16, 0, 0, W, H };
  out.assign((size_t)W * H * 4, 0.f); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx2 = W; J.ry2 = H;
  auto be = make_cpu_backend(); std::string err; if (!run_pipeline(*be, J, err)) { std::printf("render failed: %s\n", err.c_str()); return false; } return true;
}

int main(int argc, char** argv) {
  KV user; for (int i = 1; i < argc; ++i) { std::string a = argv[i]; size_t e = a.find('='); if (e != std::string::npos) user[a.substr(0, e)] = a.substr(e + 1); }
  const float base = 0.3f, sd = noise_sd(base);
  // 프로파일: 같은 밝기의 평탄 프레임 (노이즈만)
  std::vector<float> flat((size_t)W * H * 4, 1.f); for (size_t i = 0; i < (size_t)W * H; ++i) for (int c = 0; c < 3; ++c) flat[i * 4 + c] = base;
  add_noise(flat, 7); float sg[3][kBands], cv[8]; std::string err;
  if (!analyze_cpu(ImgRef{ flat.data(), W * 16, 0, 0, W, H }, 0, sg, cv, err)) { std::printf("analyze failed: %s\n", err.c_str()); return 1; }
  AutoTune at = auto_tune(sg, false);
  KV kv; kv["temporal"] = "0"; kv["lumaNR"] = std::to_string(at.lumaNR); kv["chromaNR"] = std::to_string(at.chromaNR); kv["detail"] = std::to_string(at.detail);
  kv["hasProfile"] = "1"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8);
  for (auto& p : user) kv[p.first] = p.second;
  std::printf("noise sd %.4f, auto lumaNR %.0f chromaNR %.0f detail %.0f\n", sd, at.lumaNR, at.chromaNR, at.detail);
  std::printf("%-7s %4s | %6s %6s %6s %6s | %6s %6s | %s\n", "lambda", "amp", "0deg", "30deg", "45deg", "90deg", "min", "spread", "gain dB (0/30/45/90)");
  const float lams[2] = { 5.f, 12.f }, amps[3] = { 0.5f, 1.f, 2.f }, degs[4] = { 0.f, 30.f, 45.f, 90.f };
  double worstMin = 1e9, worstSpread = 0, sumKeep = 0; int nK = 0;
  for (float lam : lams) for (float amp : amps) {
    double keep[4], gain[4];
    for (int d = 0; d < 4; ++d) {
      const float th = degs[d] * 3.14159265f / 180.f, cx = std::cos(th), sy = std::sin(th), A = amp * sd;
      std::vector<float> clean((size_t)W * H * 4, 1.f), wave((size_t)W * H);
      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float s = A * std::sin(2.f * 3.14159265f * (x * cx + y * sy) / lam); wave[(size_t)y * W + x] = s; for (int c = 0; c < 3; ++c) clean[((size_t)y * W + x) * 4 + c] = base + s; }
      std::vector<float> noisy = clean, out; add_noise(noisy, 1000 + d * 17 + (int)(amp * 10) + (int)lam * 101);
      if (!render(noisy, kv, out)) return 1;
      double num = 0, den = 0, eo = 0, ei = 0;
      for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) { size_t i = (size_t)y * W + x; double s = wave[i];
        for (int c = 0; c < 3; ++c) { double o = out[i * 4 + c] - base; num += o * s; den += s * s; double a = out[i * 4 + c] - clean[i * 4 + c], b = noisy[i * 4 + c] - clean[i * 4 + c]; eo += a * a; ei += b * b; } }
      keep[d] = num / den; gain[d] = 10 * std::log10(ei / eo);
    }
    double mn = 1e9, mx = -1e9; for (int d = 0; d < 4; ++d) { mn = std::min(mn, keep[d]); mx = std::max(mx, keep[d]); sumKeep += keep[d]; ++nK; }
    worstMin = std::min(worstMin, mn); worstSpread = std::max(worstSpread, mx - mn);
    std::printf("%5.0fpx %4.1f | %6.3f %6.3f %6.3f %6.3f | %6.3f %6.3f | %+5.2f %+5.2f %+5.2f %+5.2f\n", lam, amp, keep[0], keep[1], keep[2], keep[3], mn, mx - mn, gain[0], gain[1], gain[2], gain[3]);
  }
  std::printf("MEAN keep %.3f | worst min %.3f | worst spread %.3f\n", sumKeep / nK, worstMin, worstSpread);
  if (std::getenv("NR_TEX_CHECK")) {   // CI 회귀 기준 (기본 파라미터)
    int f = 0;
    // 기준: DCT 위너 도입 전 0.887 / 0.462 / 0.103, 도입 후 0.892 / 0.530 / 0.081, 방향성 구조 텐서 게이트 후 0.907 / 0.602 / 0.074. 여유를 두고 그 아래로 돌아가면 실패한다.
    if (sumKeep / nK < 0.90) { std::printf("FAIL: mean keep %.3f < 0.90\n", sumKeep / nK); ++f; }
    if (worstMin < 0.59) { std::printf("FAIL: worst direction keep %.3f < 0.59\n", worstMin); ++f; }
    if (worstSpread > 0.08) { std::printf("FAIL: direction spread %.3f > 0.08\n", worstSpread); ++f; }
    std::printf(f ? "TEXTURE FAILED\n" : "TEXTURE OK\n"); return f ? 1 : 0;
  }
  return 0;
}
