// nr_spot_test - 노이즈가 가장 많은 프레임·지점 찾기(find_noisiest_cpu, scan_noisiest)와 그 지점의 프로파일(analyze_spot_cpu) 회귀 테스트
// 합성 클립: 노이즈는 프레임 kPeak 에서 가장 크고 화면에서는 오른쪽 아래가 가장 크다. 노이즈보다 훨씬 강한 고정 질감과 움직이는 질감을 함정으로 넣는다.
#include "../src/nr_scan.h"
#include "../src/nr_settings.h"
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
using namespace nr;
static const int W = 1024, H = 768, N = 61, kPeak = 41;
static float level(int t) { return 0.010f + 0.010f * std::max(0.f, 1.f - std::abs(t - kPeak) / 20.f); }   // 노이즈 sigma: 0.010 -> 0.020 -> 0.010
static float gain(int x, int y) { return y < 512 ? (x < 512 ? 0.3f : 1.f) : (x >= 768 ? 1.6f : 1.f); }      // 왼쪽 위(밝은 곳)는 작고, 오른쪽 아래 256x256 이 가장 크다
static float scene(int x, int y, int t) {
  if (y < 512) return x < 512 ? 0.75f : 0.3f;
  if (x < 256) return 0.3f + 0.08f * std::sin(x * 1.1f) * std::sin(y * 0.9f) + 0.08f * std::sin(x * 0.11f + y * 0.07f);   // 고정된 강한 질감 (가는 무늬 + 굵은 무늬)
  if (x < 512) return 0.3f + 0.12f * std::sin((x + 3.37f * t) * 0.23f) * std::sin((y - 1.61f * t) * 0.19f);   // 움직이는(소수점) 질감
  return 0.12f + 0.00005f * x;
}
typedef std::vector<float> F;
static F frame(int t, int seed) {
  F f((size_t)W * H * 4); std::mt19937 g(seed); std::normal_distribution<float> n(0.f, 1.f);
  for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float* p = &f[((size_t)y * W + x) * 4]; const float s = level(t) * gain(x, y); for (int c = 0; c < 3; ++c) p[c] = scene(x, y, t) + s * n(g); p[3] = 1.f; }
  return f;
}
static ImgRef image(const F& f) { return ImgRef{ (void*)f.data(), W * 16, 0, 0, W, H }; }
static bool atSpot(const NoiseSpot& s) { return s.x1 >= 768 && s.y1 >= 512; }
int main() {
  int fails = 0; auto check = [&](bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); if (!ok) ++fails; };
  const F a = frame(kPeak, 1), b = frame(kPeak + 1, 2); const ImgRef imgA = image(a), imgB = image(b);
  { NoiseSpot s; bool ok = find_noisiest_cpu(image(a), 0, &imgB, s); std::printf("pair: (%d,%d) sigma %.4f clean=%d temporal=%d\n", s.x1, s.y1, s.sigma, s.clean, s.temporal); check(ok && atSpot(s) && s.clean && s.temporal, "noisiest spot, not the texture"); }
  { NoiseSpot s; bool ok = find_noisiest_cpu(image(a), 0, &imgA, s); check(ok && atSpot(s) && !s.temporal, "duplicate neighbour falls back to the flat areas"); }
  { NoiseSpot s, u, d; find_noisiest_cpu(imgA, 0, &imgB, s); const bool above = find_noisiest_cpu(imgA, 0, &imgB, u, s.sigma * 1.01f), below = find_noisiest_cpu(imgA, 0, &imgB, d, s.sigma * 0.99f);
    check(!above && u.temporal && below && d.x1 == s.x1 && d.y1 == s.y1 && d.sigma == s.sigma, "floor only skips smaller spots"); }
  { NoiseSpot s; bool ok = find_noisiest_cpu(image(a), 0, nullptr, s); check(ok && atSpot(s) && !s.temporal, "single frame"); }
  { NoiseSpot s; F small((size_t)100 * 100 * 4, 0.5f); check(!find_noisiest_cpu(ImgRef{ small.data(), 1600, 0, 0, 100, 100 }, 0, nullptr, s), "too small frame is refused"); }
  { NoiseSpot s; F black((size_t)W * H * 4, 0.f); check(!find_noisiest_cpu(image(black), 0, nullptr, s), "noise-free frame is refused"); }
  // 클립 훑기: 프레임은 모두 돌려받아야 하고, 읽을 수 없는 프레임은 건너뛴다
  { int live = 0; bool sameThread = true; const std::thread::id me = std::this_thread::get_id(); ScanHost h; h.release = [&](void* p) { sameThread = sameThread && std::this_thread::get_id() == me; delete (F*)p; --live; }; h.progress = [](int d, int t) { return d <= t; };
    h.get = [&](double t, ImgRef& r, void*& p) { sameThread = sameThread && std::this_thread::get_id() == me; if (t == 20) return false; F* f = new F(frame((int)t, 100 + (int)t)); r = image(*f); p = f; ++live; return true; };
    ScanResult r; bool ok = scan_noisiest(0, N - 1, 5, 0, h, r); std::printf("scan: frame %.0f (peak %d) spot (%d,%d) sigma %.4f, %d frames, live %d\n", r.time, kPeak, r.spot.x1, r.spot.y1, r.spot.sigma, r.scanned, live);
    check(ok && std::abs(r.time - kPeak) <= 4 && atSpot(r.spot) && live == 0, "scan finds the noisiest frame and spot"); check(sameThread, "host functions are called on the caller's thread only");
    int calls = 0; h.progress = [&](int, int) { return ++calls < 3; }; ok = scan_noisiest(0, N - 1, 5, 0, h, r); check(!ok && r.cancelled && live == 0, "scan can be cancelled");
    { ScanHost g = h; int reads = 0; g.progress = [](int, int) { return true; }; g.get = [&](double t, ImgRef& q, void*& p) { if (++reads == 4) throw std::runtime_error("read"); return h.get(t, q, p); };
      bool thrown = false; try { scan_noisiest(0, N - 1, 5, 0, g, r); } catch (const std::exception&) { thrown = true; } check(thrown && live == 0, "frames are released when a read throws"); }
    h.progress = [](int, int) { return true; }; h.get = [](double, ImgRef&, void*&) { return false; }; check(!scan_noisiest(0, N - 1, 5, 0, h, r) && !r.cancelled, "no readable frame"); }
  // 프로파일: 지점의 노이즈 양을 재고, 노이즈가 적은 밝은 곳의 양은 부풀리지 않는다
  { const F c = frame(kPeak - 1, 3); const ImgRef nb[2] = { image(c), image(b) }; NoiseSpot s; find_noisiest_cpu(image(a), 0, nb, s); float w[3][kBands], cw[8], sg[3][kBands], cv[8]; std::string e; ProfileInfo info;
    bool ok = analyze_cpu(image(a), 0, w, cw, e, nullptr, nullptr, nb, 2) && analyze_spot_cpu(image(a), 0, s, sg, cv, e, nullptr, nb, 2, &info);
    auto at = [](const float sm[3][kBands], const float* q, float L) { double t = 0; for (int k = 0; k < kBands; ++k) t += sm[0][k] * sm[0][k]; const float x = L * 7; const int i = std::min(6, (int)x); return std::sqrt(t) * (q[i] * (1 - (x - i)) + q[i + 1] * (x - i)); };
    float g[kBands]; white_band_gain(g); double gt = 0; for (float v : g) gt += v * v; const double truth = level(kPeak) * 1.6 * std::sqrt(gt), spotS = at(sg, cv, 0.165f), wholeS = at(w, cw, 0.165f), br = at(sg, cv, 0.75f), brW = at(w, cw, 0.75f);
    std::printf("profile: spot %.4f (true %.4f x1.15, whole-frame profile %.4f)  bright area %.4f (whole-frame profile %.4f)\n", spotS, truth, wholeS, br, brW);
    check(ok && info.temporal && spotS > truth * 1.0 && spotS < truth * 1.35, "noise level at the spot"); check(ok && br < brW * 1.05, "bright area is not over-estimated"); }
  // 탐색 범위보다 빠른 피사체(왼쪽 아래 512x256)의 굵고 흐릿한 무늬: 맞춰 뺀 차이에도 그대로 남지만 노이즈가 아니다. 지점으로 고르지 않고, 그 자리를 분석해도 거친 대역이 부풀지 않아야 한다
  { auto fast = [](int t, int seed) { F f = frame(t, seed); for (int y = 512; y < H; ++y) for (int x = 0; x < 512; ++x) { const float u = x - 90.f * t, v = y + 40.f * t; float q = 0; for (int i = 0; i < 12; ++i) { const float th = 0.5f + 1.7f * i, k = 6.2831853f / (26.f + 3.1f * i); q += 0.012f * std::sin(k * (std::cos(th) * u + std::sin(th) * v) + 2.3f * i); }
        float* p = &f[((size_t)y * W + x) * 4]; for (int c = 0; c < 3; ++c) p[c] += 0.3f + q - scene(x, y, t); } return f; };
    const F c = fast(kPeak, 1), p = fast(kPeak - 1, 3), q = fast(kPeak + 1, 2); const ImgRef nb[2] = { image(p), image(q) }; NoiseSpot s; const bool ok = find_noisiest_cpu(image(c), 0, nb, s);
    NoiseSpot on = s; on.x1 = 128; on.y1 = 512; on.x2 = 384; on.y2 = 768; float sg[3][kBands], cv[8]; std::string e; ProfileInfo info; const bool an = analyze_spot_cpu(image(c), 0, on, sg, cv, e, nullptr, nb, 2, &info);
    float g[kBands]; white_band_gain(g); double m = 0, tr = 0; for (int b = 2; b < kBands; ++b) { m += sg[0][b] * sg[0][b]; tr += (double)g[b] * g[b]; } m = std::sqrt(m); tr = level(kPeak) * std::sqrt(tr);
    std::printf("fast subject: spot (%d,%d), coarse noise on the subject %.5f (true %.5f)\n", s.x1, s.y1, m, tr); check(ok && atSpot(s), "a fast moving subject is not taken for noise"); check(an && m < 1.6 * tr, "its pattern is not measured as coarse noise"); }
  // 고정 촬영: 노이즈와 움직이는 피사체(화면 왼쪽 일부)가 있어도 배경이 멈춰 있으면 true. 화면 전체가 프레임마다 1.5 px 이상 움직이거나, 움직이는 피사체가 화면 대부분이거나, 무늬가 없거나, 같은 프레임이면 false
  { auto shot = [](float dx, float amp, int seed, int mover = 0, float mx = 0) { F f((size_t)W * H * 4, 1.f); std::mt19937 g(seed); std::normal_distribution<float> n(0.f, 0.012f);
      for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const float q = x + (x < mover ? mx : dx), s = 0.35f + amp * std::sin(q * 0.05f + y * 0.02f) * std::sin(y * 0.06f - q * 0.013f); for (int c = 0; c < 3; ++c) f[((size_t)y * W + x) * 4 + c] = s + n(g); } return f; };
    auto tri = [&](float dx, float amp, int mover = 0, float mx = 0) { const F c = shot(0, amp, 1), p = shot(-dx, amp, 2, mover, -mx), q = shot(dx, amp, 3, mover, mx); const ImgRef nb[2] = { image(p), image(q) }; return tripod_cpu(image(c), 0, nb, 2); };
    check(tri(0.f, 0.08f) && tri(0.1f, 0.08f), "tripod shot"); check(!tri(1.5f, 0.08f) && !tri(9.f, 0.08f), "moving camera is not a tripod shot"); check(tri(0.f, 0.08f, W / 4, 4.f), "tripod shot with a moving subject");
    check(!tri(0.f, 0.08f, W * 3 / 4, 4.f), "subject motion over most of the picture"); check(!tri(0.f, 0.f), "flat picture: undecided"); check(!tripod_cpu(imgA, 0, &imgA, 1), "duplicate frame: undecided");
    // 분석 창의 이웃 프레임은 일부 영역만 있다: 그 영역만 비교해야 한다
    { const F c = shot(0, 0.08f, 1), p = shot(0, 0.08f, 2); const ImgRef part{ (void*)&p[((size_t)256 * W + 128) * 4], W * 16, 128, 256, 128 + 640, 256 + 384 }; float mv, st; check(tripod_cpu(image(c), 0, &part, 1, &mv, &st) && mv < 0.4f && st > 0.8f, "neighbour that covers only a part of the frame"); }
    // 클립 훑기: 앞의 1/5 만 카메라가 움직이면 고정 촬영, 절반이 움직이면 아니다
    auto clip = [&](int moving, float slow = 0) { ScanHost h; h.release = [](void* p) { delete (F*)p; }; h.progress = [](int, int) { return true; }; h.get = [&, moving](double t, ImgRef& r, void*& p) { F* f = new F(shot(t < moving ? 3.f * (float)(t - moving) : slow * (float)t, 0.08f, 200 + (int)t)); r = image(*f); p = f; return true; };
      ScanResult r; const bool ok = scan_noisiest(0, 60, 30, 0, h, r); std::printf("clip: camera moves for %d of 61 frames, then drifts %.2f px per frame -> still %d moving %d\n", moving, slow, r.camStill, r.camMoved); return ok && r.tripod(false); };
    check(clip(12), "clip that is locked after a short move"); check(!clip(32), "clip that moves half of the time"); check(!clip(61), "moving clip"); check(!clip(0, 0.2f), "slow drift adds up over the clip"); check(clip(0, 0.03f), "clip that is almost perfectly still");
    // 자동 프레임 수: 움직이는 영상은 2장까지(사용자 결정), 고정 촬영은 노이즈가 적으면 4장, 보통 이상이면 7장, 단일 프레임은 0
    const float sg[3][kBands] = { { 0.02f, 0.01f, 0.005f, 0.002f, 0.001f } }, lo[3][kBands] = { { 0.002f, 0.001f, 0.0005f, 0.0002f, 0.0001f } }; const AutoTuneCoef k;
    check(auto_tune(sg, true).temporal == 2 && auto_tune(sg, true, k, true).temporal == 7 && auto_tune(sg, false, k, true).temporal == 0, "auto frames: moving 2, locked 7, single frame 0");
    std::printf("auto frames, very little noise: moving %d, locked %d\n", auto_tune(lo, true).temporal, auto_tune(lo, true, k, true).temporal); check(auto_tune(lo, true, k, true).temporal == 4, "auto frames: locked shot with little noise 4");
    AutoTune m = auto_tune(sg, true), t = auto_tune(sg, true, k, true); check(m.lumaNR == t.lumaNR && m.chromaNR == t.chromaNR && m.detail == t.detail && m.ai == t.ai, "a locked shot changes nothing but the frame count"); }
  std::puts(fails ? "FAILED" : "all ok"); return fails ? 1 : 0;
}
