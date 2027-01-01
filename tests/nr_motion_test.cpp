// nr_motion_test - 부드러운 소수점 모션(k_flow), 조명 변화 보정(k_light), 밝기별 노이즈 곡선 맞춤(analyze_cpu) 회귀 테스트
//  1) 약한 질감 + 소수점 이동: 노이즈보다 약한 질감이 프레임마다 (1.3, 0.6) 화소씩 움직일 때 질감 유지율 keep 과 오차. 블록 정합은 여기서 0 벡터를 낸다.
//  2) 정지 장면: 소수점 모션과 조명 보정을 켜도 끈 것과 결과가 거의 같아야 한다.
//  3) 조명 변화: 프레임마다 완만한 밝기 변화가 있는 정지 장면의 오차가 보정을 끈 것보다 작아야 한다.
//  4) 곡선: 밝을수록 노이즈가 줄고 화면 대부분이 좁은 밝기에 몰린 영상(로그 촬영)에서 잰 곡선이 실제 비율과 맞아야 한다.
//  5) 맞출 수 없는 움직임: 프레임마다 내용이 달라지는(빠르게 움직이며 모양이 변하는 손) 노이즈보다 약한 무늬가 이웃 프레임과 섞여 지워지지 않아야 한다(nr_distWide).
//  6) 밝기가 같고 색만 다른 경계가 움직일 때 색이 번지지 않아야 한다(tcW, ncW: 색차 일치 검사).
//  7) 6번을 화면 전체가 움직이는 장면에서: 노이즈 배율(k_stats)이 움직임을 노이즈로 세면 검사가 느슨해져 다시 번진다.
//  8) 세밀한 모션(fine): 12 화소 띠마다 다르게 움직이는 장면은 16x16 블록 벡터로 맞출 수 없다. 켜면 오차가 줄어야 하고, 정지 장면은 그대로여야 한다.
//  기준값(괄호 안은 기능을 껐을 때): 1) keep 0.894 (0.573), 17.7 dB (15.0)  3) 17.3 dB (12.2)  4) 비율 0.590, 실제 0.596 (이전 방식은 평평하게 나온다)
//  사용: nr_motion_test   (실패하면 종료 코드 1)
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace nr;

static int W = 512, H = 384; static const int M = 40, K = 3;   // M: 가장자리 제외, K: 양쪽 프레임 수
static const float SD = 0.03f, BASE = 0.3f; static const float AMP = 0.25f;   // 질감 표준편차 = 노이즈의 1/4

// 매끄러운 무작위 질감: 여러 방향·파장(5~14 화소) 사인파의 합, 표준편차 1. 소수점 위치에서도 정확한 값을 얻는다
struct Texture {
  float kx[48], ky[48], ph[48];
  explicit Texture(unsigned seed, float lo = 5.f, float span = 9.f) { std::mt19937 g(seed); std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int i = 0; i < 48; ++i) { const float th = 3.14159265f * u(g), k = 2.f * 3.14159265f / (lo + span * u(g)); kx[i] = k * std::cos(th); ky[i] = k * std::sin(th); ph[i] = 6.2831853f * u(g); } }
  float at(float x, float y) const { float s = 0; for (int i = 0; i < 48; ++i) s += std::sin(kx[i] * x + ky[i] * y + ph[i]); return s / std::sqrt(24.f); }
};
typedef std::vector<float> Img;
static ImgRef ref(Img& f) { return ImgRef{ f.data(), W * 16, 0, 0, W, H }; }
static Img make(const std::function<float(int, int)>& v) { Img f((size_t)W * H * 4, 1.f); for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const float q = v(x, y); for (int c = 0; c < 3; ++c) f[((size_t)y * W + x) * 4 + c] = q; } return f; }
static void noise(Img& f, unsigned seed, const std::function<float(float)>& sd) { std::mt19937 g(seed); std::normal_distribution<float> nd(0.f, 1.f); for (size_t i = 0; i < (size_t)W * H; ++i) { const float s = sd(f[i * 4]); for (int c = 0; c < 3; ++c) f[i * 4 + c] += s * nd(g); } }
static bool render(std::vector<Img>& fr, const KV& kv, Img& out) {
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = (int)fr.size(); J.centerIdx = K; for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ref(fr[i]);
  out.assign((size_t)W * H * 4, 0.f); J.dst = ref(out); J.rx2 = W; J.ry2 = H;
  auto be = make_cpu_backend(); std::string err; if (!run_pipeline(*be, J, err)) { std::printf("render failed: %s\n", err.c_str()); return false; } return true;
}
static double mse(const Img& a, const Img& b) { double e = 0; size_t n = 0; for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) for (int c = 0; c < 3; ++c, ++n) { const double d = a[((size_t)y * W + x) * 4 + c] - b[((size_t)y * W + x) * 4 + c]; e += d * d; } return e / n; }
static double keep(const Img& o, const Img& clean) { double p = 0, q = 0; for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) { const size_t i = ((size_t)y * W + x) * 4; const double s = clean[i] - BASE; p += (o[i] - BASE) * s; q += s * s; } return p / q; }

static int fails = 0;
static void check(bool ok, const char* what) { std::printf("  %s: %s\n", ok ? "ok" : "FAIL", what); if (!ok) ++fails; }

int main() {
  const Texture tex(3); const auto flatSd = [](float) { return SD; };
  Img flat = make([](int, int) { return BASE; }), flat2 = flat; noise(flat, 7, flatSd); noise(flat2, 8, flatSd);
  float sg[3][kBands], cv[8]; std::string err; ProfileInfo info; ImgRef nb = ref(flat2);
  if (!analyze_cpu(ref(flat), 0, sg, cv, err, nullptr, nullptr, &nb, 1, &info)) { std::printf("analyze failed: %s\n", err.c_str()); return 1; }
  KV kv; kv["temporal"] = std::to_string(K); kv["lumaNR"] = "46"; kv["chromaNR"] = "80"; kv["hasProfile"] = "1"; kv["profTemporal"] = "1";
  kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8); kv["curveC"] = floats_to_str(info.curveC, 8);
  KV off = kv; off["subpel"] = "0"; off["light"] = "0"; off["lightC"] = "0"; off["mmW"] = "0";
  // vx, vy: 프레임당 이동(화소), dl: 센터 뒤 프레임마다 밝아지는 양의 최대값(가로로 완만하게 변함). 앞뒤 대칭이면 평균에서 저절로 상쇄되므로 한쪽만 바꾼다
  auto run = [&](float vx, float vy, float dl, float amp, unsigned seed, double r[4]) {
    std::vector<Img> fr; for (int t = -K; t <= K; ++t) { fr.push_back(make([&](int x, int y) { return BASE + amp * tex.at(x - vx * t, y - vy * t) + dl * std::max(0, t) * std::sin(3.14159265f * x / W); })); noise(fr.back(), seed + t + K, flatSd); }
    const Img clean = make([&](int x, int y) { return BASE + amp * tex.at((float)x, (float)y); }); Img a, b;
    if (!render(fr, kv, a) || !render(fr, off, b)) return false;
    r[0] = 10 * std::log10(SD * SD / mse(a, clean)); r[1] = 10 * std::log10(SD * SD / mse(b, clean)); r[2] = keep(a, clean); r[3] = keep(b, clean); return true;
  };
  double r[4];
  if (!run(1.3f, 0.6f, 0.f, AMP * SD, 100, r)) return 1;
  std::printf("faint texture, (1.3, 0.6) px/frame: gain %.2f dB (off %.2f), keep %.3f (off %.3f)\n", r[0], r[1], r[2], r[3]);
  check(r[2] > 0.85 && r[2] > r[3] + 0.2, "faint texture survives a sub-pixel camera move"); check(r[0] > r[1] + 1.5, "error drops too");
  if (!run(0.f, 0.f, 0.f, AMP * SD, 200, r)) return 1;
  std::printf("static: gain %.2f dB (off %.2f), keep %.3f (off %.3f)\n", r[0], r[1], r[2], r[3]);
  check(std::fabs(r[0] - r[1]) < 0.15 && r[2] > r[3] - 0.01, "a still scene is unchanged");
  if (!run(0.f, 0.f, 0.01f, AMP * SD, 300, r)) return 1;
  std::printf("light change: gain %.2f dB (off %.2f), keep %.3f (off %.3f)\n", r[0], r[1], r[2], r[3]);
  check(r[0] > r[1] + 3.0, "a smooth light change is compensated");
  {
    std::vector<Img> fr; Img clean; for (int t = -K; t <= K; ++t) { const Texture tx(50 + t, 16.f, 24.f); Img f = make([&](int x, int y) { return BASE + 0.7f * SD * tx.at((float)x, (float)y); }); if (t == 0) clean = f; noise(f, 400 + t + K, flatSd); fr.push_back(f); }
    KV nw = kv; nw["twW"] = nw["mmW"] = "0"; Img o1, o2; if (!render(fr, kv, o1) || !render(fr, nw, o2)) return 1;
    std::printf("untrackable motion: keep %.3f (off %.3f), gain %.2f dB (off %.2f)\n", keep(o1, clean), keep(o2, clean), 10 * std::log10(SD * SD / mse(o1, clean)), 10 * std::log10(SD * SD / mse(o2, clean)));
    check(keep(o1, clean) > keep(o2, clean) + 0.15 && mse(o1, clean) < mse(o2, clean), "faint patterns that do not line up are not averaged away");
  }
  {   // 노이즈보다 약한 무늬(옷의 로고)가 움직임 탐색 범위보다 빠르게(프레임당 60 화소) 움직인다
    const Texture tx(60, 14.f, 21.f); std::vector<Img> fr; Img clean; for (int t = -K; t <= K; ++t) { Img f = make([&](int x, int y) { return BASE + 0.15f * SD * tx.at(x - 60.f * t, y - 20.f * t); }); if (t == 0) clean = f; noise(f, 600 + t + K, flatSd); fr.push_back(f); }
    KV nm = kv; nm["mmW"] = "0"; Img o1, o2; if (!render(fr, kv, o1) || !render(fr, nm, o2)) return 1;
    std::printf("faint pattern faster than the search: keep %.3f (off %.3f), gain %.2f dB (off %.2f)\n", keep(o1, clean), keep(o2, clean), 10 * std::log10(SD * SD / mse(o1, clean)), 10 * std::log10(SD * SD / mse(o2, clean)));
    check(keep(o1, clean) > keep(o2, clean) + 0.15 && mse(o1, clean) < mse(o2, clean), "a faint pattern that moves too fast to be followed is not averaged away");
  }
  for (int whole = 0; whole < 2; ++whole) {   // 화면 가운데(약 1/8)에서만 뚜렷한 질감이 (3, 1) 화소씩 움직이고, 밝기(R+G+B)가 같은 두 색의 굵은 무늬가 프레임마다 다른 모양으로 바뀐다
    auto col = [&](std::vector<float>& f, const Texture& tx) { for (int y = H / 2 - 80; y < H / 2 + 80; ++y) for (int x = W / 2 - 80; x < W / 2 + 80; ++x) { const float d = tx.at((float)x, (float)y) > 0.f ? 0.06f : -0.06f; float* q = &f[((size_t)y * W + x) * 4]; q[0] += d; q[2] -= d; } };
    std::vector<Img> fr; Img clean; for (int t = -K; t <= K; ++t) { Img f = make([&](int x, int y) { const int m = whole || (std::abs(x - W / 2) < 80 && std::abs(y - H / 2) < 80) ? t : 0; return BASE + 2.f * SD * tex.at(x - 3.f * m, y - 1.f * m); }); col(f, Texture(70 + t, 24.f, 30.f)); if (t == 0) clean = f; noise(f, 500 + t + K, flatSd); fr.push_back(f); }
    KV nc = kv; nc["tcW"] = "0"; nc["ncW"] = "0"; KV on = kv; on["fine"] = nc["fine"] = "0"; Img o1, o2; if (!render(fr, on, o1) || !render(fr, nc, o2)) return 1;
    const double g1 = 10 * std::log10(SD * SD / mse(o1, clean)), g2 = 10 * std::log10(SD * SD / mse(o2, clean));
    std::printf("moving colour edges of equal brightness (%s moves): gain %.2f dB (off %.2f)\n", whole ? "the whole picture" : "the middle", g1, g2);
    check(g1 > g2 + 1.5, "colours that do not line up do not bleed");
  }
  for (int moving = 1; moving >= 0; --moving) {   // 12 화소 높이의 띠가 번갈아 좌우로 프레임당 2 화소씩 움직인다 / 정지
    std::vector<Img> fr; Img clean; for (int t = -K; t <= K; ++t) { Img f = make([&](int x, int y) { const int s = (y / 12) & 1 ? 1 : -1; return BASE + 2.f * SD * tex.at(x + 2.f * s * t * moving, (float)y); }); if (t == 0) clean = f; noise(f, 700 + t + K, flatSd); fr.push_back(f); }
    KV nf = kv; nf["fine"] = "0"; Img o1, o2; if (!render(fr, kv, o1) || !render(fr, nf, o2)) return 1;
    const double g1 = 10 * std::log10(SD * SD / mse(o1, clean)), g2 = 10 * std::log10(SD * SD / mse(o2, clean));
    std::printf("fine motion, %s: gain %.2f dB (off %.2f), keep %.3f (off %.3f)\n", moving ? "thin strips" : "still", g1, g2, keep(o1, clean), keep(o2, clean));
    if (moving) check(g1 > g2 + 1.0, "motion finer than a block is followed"); else check(std::fabs(g1 - g2) < 0.15, "a still scene is unchanged by fine motion");
  }
  W = 2048; H = 1152;   // 곡선은 128x128 블록 단위로 재므로 넓은 화면이 필요하다
  // 곡선: 화면의 3/4 는 밝기 0.16~0.24, 나머지는 0.24~0.42. 실제 노이즈는 밝기 0.1 에서 0.03, 0.45 에서 0.01 로 선형 감소
  const auto sdOf = [](float L) { return 0.03f - 0.02f * std::min(1.f, std::max(0.f, (L - 0.1f) / 0.35f)); };
  Img a = make([](int x, int) { const float t = (float)x / W; return t < 0.75f ? 0.16f + 0.08f * t / 0.75f : 0.24f + 0.18f * (t - 0.75f) / 0.25f; }), b = a; noise(a, 11, sdOf); noise(b, 12, sdOf); nb = ref(b);
  if (!analyze_cpu(ref(a), 0, sg, cv, err, nullptr, nullptr, &nb, 1, &info)) { std::printf("analyze failed: %s\n", err.c_str()); return 1; }
  auto cat = [&](float L) { const float t = L * 7.f; const int i = std::min(6, (int)t); return cv[i] + (cv[i + 1] - cv[i]) * (t - i); };
  const float got = cat(0.36f) / cat(0.18f), want = sdOf(0.36f) / sdOf(0.18f);
  std::printf("brightness curve: noise ratio at 0.36 vs 0.18 = %.3f (true %.3f)\n", got, want);
  check(std::fabs(got / want - 1.f) < 0.08f, "the measured brightness curve follows the noise");
  std::printf(fails ? "MOTION TEST FAILED\n" : "MOTION TEST OK\n"); return fails ? 1 : 0;
}
