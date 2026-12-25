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
  std::puts(fails ? "FAILED" : "all ok"); return fails ? 1 : 0;
}
