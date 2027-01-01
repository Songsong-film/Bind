// nr_region_test - 속도를 위해 줄인 계산이 결과를 바꾸지 않는지 검사
//  1) 단계마다 출력에 필요한 범위만 계산한 결과(기본)와 타일 전체를 계산한 결과(RenderJob::fullTile)가 비트까지 같아야 한다.
//     작업 버퍼는 매번 NaN 으로 채워 두므로, 계산하지 않은 곳을 읽으면 결과가 NaN 이 되거나 달라진다. 커널이 읽는 범위를 넓히면 run_pipeline 의 여유(mTmp 등)도 함께 넓혀야 한다.
//     그림은 두 가지: 가장자리에 가까운 창(여유가 그림 끝에서 잘리는 경우)과 큰 그림 한가운데의 작은 창(여유가 사방으로 잘리지 않는 경우)
//  2) HASH 줄: 결과의 해시. AVX2 구현(nr_cpu_rows.h, nr_cpu_dense.h)은 공용 커널과 비트까지 같으므로 BIND_NO_AVX2=1 로 실행한 것과 같아야 한다 (CI 가 두 출력을 비교한다)
//  3) 큰 그림의 아주 작은 창: 타일 평면이 프레임 통계의 임시 값보다 작아도, 더 큰 창을 렌더한 결과의 같은 화소와 비트까지 같아야 한다
//  사용: nr_region_test   (실패하면 종료 코드 1)
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
using namespace nr;
static const int NF = 9, CI = 4;
struct Scene { int W, H, x1, y1, x2, y2; const char* name; };

struct NanBackend : Backend {   // 작업 버퍼를 NaN 으로 채워 준다
  std::unique_ptr<Backend> b = make_cpu_backend();
  const char* name() const override { return b->name(); }
  void* alloc(size_t n) override { float* p = (float*)b->alloc(n); if (p) for (size_t i = 0; i < n; ++i) p[i] = std::numeric_limits<float>::quiet_NaN(); return p; }
  void release(void* p) override { b->release(p); }
  void upload(void* d, size_t o, const float* s, size_t n) override { b->upload(d, o, s, n); }
  void launch(int k, int w, int h, KArgs& a, void* ar, void* c, void* f, void* d) override { b->launch(k, w, h, a, ar, c, f, d); }
  bool finish(std::string& e) override { return b->finish(e); }
};
static std::vector<float> render(const Scene& S, std::vector<std::vector<float>>& fr, const KV& kv, bool full, bool& ok) {
  const int W = S.W, H = S.H;
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = NF; J.centerIdx = CI; J.fullTile = full; J.tileBytes = (size_t)kv_d(kv, "tileMB", 1536) << 20;
  for (int i = 0; i < NF; ++i) J.frames[i] = ImgRef{ fr[i].data(), W * 16, 0, 0, W, H };
  std::vector<float> out((size_t)W * H * 4, 0.f); J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H }; J.rx1 = S.x1; J.ry1 = S.y1; J.rx2 = S.x2; J.ry2 = S.y2;
  NanBackend be; std::string err; if (!run_pipeline(be, J, err)) { std::printf("render failed: %s\n", err.c_str()); ok = false; } return out;
}
static std::vector<std::vector<float>> make_frames(int W, int H) {
  // 위쪽은 정지, 아래쪽은 움직이는 무늬 + 노이즈
  std::vector<std::vector<float>> fr(NF, std::vector<float>((size_t)W * H * 4, 1.f));
  for (int t = 0; t < NF; ++t) { std::mt19937 g(5 + t); std::normal_distribution<float> n(0.f, 0.03f);
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { const float mx = y > H / 2 ? 2.3f * (t - CI) : 0.f, u = x - mx, v = 0.3f + 0.1f * std::sin(u * 0.31f) * std::cos(y * 0.23f) + (std::fmod(u + 400.f, 60.f) < 20.f ? 0.15f : 0.f);
      float* p = &fr[t][((size_t)y * W + x) * 4]; p[0] = v + n(g); p[1] = 0.9f * v + n(g); p[2] = 0.8f * v + 0.05f + n(g); } }
  return fr;
}
static int run_scene(const Scene& S) {
  std::vector<std::vector<float>> fr = make_frames(S.W, S.H);
  const char* cfg[][2] = { { "quality=1 temporal=4", "Balanced, 9 frames" }, { "quality=2 temporal=2 sharpen=40", "High, 5 frames, sharpen" }, { "quality=0 temporal=1", "Fast, 3 frames" }, { "quality=1 temporal=0", "single frame" },
    { "quality=1 temporal=2 wien2=0 tileMB=64", "no second pass, small tiles" }, { "quality=1 temporal=2 view=7 nvSrc=1", "noise view of the result" }, { "quality=1 temporal=1 dctw=0 dust=1 view=3", "no DCT, mask view" }, { "quality=1 temporal=1 ai=1", "AI" } };
  int fails = 0;
  for (auto& c : cfg) {
    KV kv; kv["lumaNR"] = "60"; kv["chromaNR"] = "80"; kv["genericNoise"] = "3"; { std::string s = c[0]; size_t p = 0; while (p < s.size()) { size_t e = s.find(' ', p); if (e == std::string::npos) e = s.size(); const std::string t = s.substr(p, e - p); const size_t q = t.find('='); kv[t.substr(0, q)] = t.substr(q + 1); p = e + 1; } }
    bool ok = true; const std::vector<float> a = render(S, fr, kv, false, ok), b = render(S, fr, kv, true, ok); size_t diff = 0, bad = 0; unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < a.size(); ++i) { unsigned u; std::memcpy(&u, &a[i], 4); h = (h ^ u) * 1099511628211ull; if (!std::isfinite(a[i])) ++bad; if (std::memcmp(&a[i], &b[i], 4)) ++diff; }
    ok = ok && !diff && !bad; if (!ok) ++fails;
    std::printf("%s %s, %s: %zu values differ from the full tile, %zu not finite\n", ok ? "ok  " : "FAIL", S.name, c[1], diff, bad);
    if (kv_d(kv, "ai", 0) < 0.5) std::printf("HASH %016llx %s, %s\n", h, S.name, c[1]);   // AI 합성곱의 AVX2 구현은 FMA 를 써서 마지막 자리가 다르다
  }
  return fails;
}
static int run_tiny() {
  const int W = 1600, H = 1080; std::vector<std::vector<float>> fr = make_frames(W, H); int fails = 0; std::vector<float> ref;
  KV kv; kv["quality"] = "1"; kv["genericNoise"] = "3"; kv["temporal"] = "1"; kv["motion"] = "0"; kv["deblock"] = "0"; kv["view"] = "8";   // 여유(halo)가 가장 작은 설정
  for (int n : { 128, 16, 1 }) {
    const Scene S = { W, H, 700, 500, 700 + n, 500 + n, "tiny window" }; bool ok = true; const std::vector<float> a = render(S, fr, kv, false, ok); size_t diff = 0;
    if (ref.empty()) ref = a;
    for (int y = S.y1; y < S.y2; ++y) if (std::memcmp(&a[((size_t)y * W + S.x1) * 4], &ref[((size_t)y * W + S.x1) * 4], (size_t)n * 16)) ++diff;
    unsigned long long h = 1469598103934665603ull; for (float f : a) { unsigned u; std::memcpy(&u, &f, 4); h = (h ^ u) * 1099511628211ull; }
    std::printf("HASH %016llx tiny window %dx%d\n", h, n, n);
    if (!ok || diff) ++fails; std::printf("%s tiny window %dx%d: %zu rows differ from the larger window\n", ok && !diff ? "ok  " : "FAIL", n, n, diff);
  }
  return fails;
}
int main() {
  const Scene scenes[] = { { 330, 210, 21, 13, 320, 203, "near the edges" }, { 760, 700, 350, 330, 391, 359, "small window inside" } };
  int fails = 0; for (const Scene& S : scenes) fails += run_scene(S);
  fails += run_tiny();
  std::printf(fails ? "REGION TEST FAILED\n" : "REGION TEST OK\n"); return fails ? 1 : 0;
}
