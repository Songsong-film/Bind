// nr_cpu.cpp - CPU 백엔드(폴백: GPU를 쓸 수 없을 때) + Auto Profile 분석
#include <random>
#include "nr_api.h"
#include "nr_bufcache.h"
#include "nr_cpu_dense.h"     // AVX2: 세밀한 모션의 비용 계산 (nr_kernels.h 보다 먼저)
#include "nr_kernels.h"       // CPU 버전으로 컴파일된 동일 커널
#include "nr_cpu_rows.h"      // AVX2: nr_cpu_ai.h (AI 합성곱), 웨이블릿 단계, 공간 필터
#include <thread>
#include <mutex>
#include <atomic>
#include <map>
#include <algorithm>
#include <cstdlib>
#include <cstring>
namespace nr {
namespace {
typedef void (*KFn)(int, int, float*, const char*, const char*, char*, const KArgs&);
const KFn kTable[K_COUNT] = { k_load, k_stats, k_statfin, k_dust, k_ds, k_mec, k_mef, k_temporal, k_blur, k_sub, k_shrink, k_struct, k_nlm, k_finish, k_wien2, k_mvpred, k_dctw, k_dbstat, k_dbfin, k_deblock, k_ai, k_light, k_flow, k_dense };

struct HostPool {   // 큰 버퍼 재사용 (정책: nr_bufcache.h)
  std::mutex m; FreeList<float*> cache; std::map<float*, size_t> sizes;
  float* get(size_t n) {
    std::lock_guard<std::mutex> g(m); float* p = nullptr;
    if (cache.take(n * sizeof(float), p)) return p;
    cache.clear([this](float* q) { sizes.erase(q); std::free(q); });   // 맞는 것이 없으면 남은 캐시를 먼저 돌려줘 피크 메모리를 줄인다
    p = (float*)std::malloc(n * sizeof(float)); if (p) sizes[p] = n; return p;
  }
  void put(float* p) {
    if (!p) return; std::lock_guard<std::mutex> g(m);
    cache.put(p, sizes[p] * sizeof(float), [this](float* q) { sizes.erase(q); std::free(q); });
  }
  void trim() { std::lock_guard<std::mutex> g(m); cache.clear([this](float* q) { sizes.erase(q); std::free(q); }); }
  ~HostPool() { for (auto& kv : sizes) std::free(kv.first); }
};
HostPool& pool() { static HostPool p; return p; }

class CpuBackend : public Backend {
public:
  const char* name() const override { return "CPU"; }
  void* alloc(size_t n) override { return pool().get(n); }
  void release(void* p) override { pool().put((float*)p); }
  bool finish(std::string&) override { return true; }
  void trim() override { pool().trim(); }
  void upload(void* buf, size_t off, const float* src, size_t n) override { std::memcpy((float*)buf + off, src, n * sizeof(float)); }
  void launch(int kid, int w, int h, KArgs& a, void* arena, void* sC, void* sF, void* dst) override {
    a.i[I_W] = w; a.i[I_H] = h; KFn fn = kTable[kid]; const KArgs& ka = a;
    unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    if ((long long)w * h < 4096 && kid != K_STATS) nt = 1;   // k_stats: 한 줄이 표본 한 행 전체라 줄 수가 적어도 나눌 만하다
    static const bool avx2 = cpu_has_avx2() && !std::getenv("BIND_NO_AVX2");
    const bool conv = avx2 && kid == K_AI && (a.i[I_FIRST] == 2 || a.i[I_FIRST] == 4 || a.i[I_FIRST] == 5);
    const bool rows = avx2 && (kid == K_BLUR || kid == K_SHRINK || kid == K_NLM);
    std::atomic<int> next(0); const int chunk = 4;
    auto work = [&]() { for (;;) { int y = next.fetch_add(chunk); if (y >= h) break; int ye = std::min(h, y + chunk);
      if (conv) for (int yy = y; yy < ye; ++yy) ai_conv_row(yy, w, (float*)arena, ka);
      else if (rows) for (int yy = y; yy < ye; ++yy) (kid == K_BLUR ? blur_row : kid == K_NLM ? nlm_row : shrink_row)(yy, (float*)arena, ka, fn);
      else for (int yy = y; yy < ye; ++yy) for (int x = 0; x < w; ++x) fn(x, yy, (float*)arena, (const char*)sC, (const char*)sF, (char*)dst, ka); } };
    if (nt == 1) { work(); return; }
    std::vector<std::thread> th; for (unsigned i = 1; i < nt; ++i) th.emplace_back(work); work(); for (auto& t : th) t.join();
  }
};
}  // namespace
std::unique_ptr<Backend> make_cpu_backend() { return std::unique_ptr<Backend>(new CpuBackend()); }

// ---------------------------------------------------------------- Auto Profile (호스트 메모리 이미지)
namespace {
const int kB = 128;   // 분석 블록 크기
#if defined(_MSC_VER)
  #define NR_RESTRICT __restrict
#else
  #define NR_RESTRICT __restrict__
#endif
// à-trous 한 단계(5탭 [1 4 6 4 1] / 16, 간격 st): B x B 블록 in -> 저역 out. 분석에서 가장 많이 도는 연산이라 컴파일러가 벡터화할 수 있게
// 블록 밖 화소를 붙인 행(가로)과 행 포인터 다섯 개(세로)로 계산한다. wrap: 블록 밖을 반대편으로 잇는다 (합성 노이즈), 아니면 가장자리 화소를 반복한다
void atrous(const float* in, float* tmp, float* out, int st, bool wrap = false) {
  const int B = kB, P = 2 * (1 << (kBands - 1)); float row[kB + 4 * (1 << (kBands - 1))];
  auto at = [&](int i) { return wrap ? (i + B) % B : std::min(B - 1, std::max(0, i)); };
  for (int y = 0; y < B; ++y) {
    const float* src = in + y * B; for (int x = 0; x < P; ++x) { row[x] = src[at(x - P)]; row[P + B + x] = src[at(B + x)]; } std::memcpy(row + P, src, sizeof(float) * B);
    const float* a = row + P - 2 * st, * b = row + P - st, * c = row + P, * d = row + P + st, * e = row + P + 2 * st; float* NR_RESTRICT o = tmp + y * B;
    for (int x = 0; x < B; ++x) o[x] = (a[x] + 4.f * b[x] + 6.f * c[x] + 4.f * d[x] + e[x]) * (1.f / 16.f);
  }
  for (int y = 0; y < B; ++y) {
    const float* a = tmp + at(y - 2 * st) * B, * b = tmp + at(y - st) * B, * c = tmp + y * B, * d = tmp + at(y + st) * B, * e = tmp + at(y + 2 * st) * B; float* NR_RESTRICT o = out + y * B;
    for (int x = 0; x < B; ++x) o[x] = (a[x] + 4.f * b[x] + 6.f * c[x] + 4.f * d[x] + e[x]) * (1.f / 16.f);
  }
}
// B x B 블록(3 채널)의 대역별 노이즈 sigma: à-trous 상세 계수의 MAD (가장자리 2^j 픽셀 제외). nc: 잴 채널 수 (1 = 루마만)
void block_band_sigmas(std::vector<float> cur[3], float sg[3][kBands], int nc = 3) {
  const int B = kB; std::vector<float> tmp(B * B), nxt(B * B), v; v.reserve(B * B);
  for (int c = 0; c < nc; ++c) for (int j = 1; j <= kBands; ++j) {
    int st = 1 << (j - 1), m = 1 << j; const float* in = cur[c].data();
    atrous(in, tmp.data(), nxt.data(), st);
    v.clear(); for (int y = m; y < B - m; ++y) for (int x = m; x < B - m; ++x) v.push_back(std::fabs(in[y * B + x] - nxt[y * B + x]));
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); sg[c][j - 1] = 1.4826f * v[v.size() / 2];
    cur[c].swap(nxt);
  }
}
// 견고한 추정: 블록을 작은 셀로 나눠 셀마다 대역 RMS 를 구한다. 질감·주름·정렬 잔차는 일부 셀에만 몰리므로
// 모든 셀을 모아 하위 백분위를 쓰면 평탄한 셀(순수 노이즈)이 대표가 된다. 백분위의 치우침은 같은 스펙트럼의 합성 노이즈로 보정한다.
const int kCell[kBands] = { 8, 8, 16, 16, 32 };
const float kPct = 0.2f;
constexpr float kStillCam = 0.35f, kStillPx = 0.6f, kStillShare = 0.6f;   // tripod_cpu: 카메라 이동량의 상한(px), 멈춘 블록으로 보는 이동량(px), 멈춘 블록의 비율 하한. 실측(영상 8개): 삼각대 0.10~0.17 px / 0.86~0.90, 그 밖의 촬영 0.72 px 이상 / 0.10 이하, 멈추기 직전의 틸트 0.47 px / 0.75
constexpr float kCoarseMax = 1.25f;   // 지점 찾기·지점 분석: 거친 대역 / 가는 대역 노이즈 비율의 상한 (프레임 전체의 보통 값 대비 배수)
constexpr float kTemporalSigmaBiasY = 1.15f, kTemporalSigmaBiasC = 1.5f;   // 시간 추정 프로파일 보정 배율: 루마 / 색차 (analyze_cpu 끝부분 설명 참고)
void block_cells(std::vector<float> cur[3], std::vector<float> cells[3][kBands]) {
  const int B = kB; std::vector<float> tmp(B * B), nxt(B * B);
  for (int c = 0; c < 3; ++c) for (int j = 1; j <= kBands; ++j) {
    int st = 1 << (j - 1), m = 1 << j, cs = kCell[j - 1]; const float* in = cur[c].data();
    atrous(in, tmp.data(), nxt.data(), st);
    for (int cy = m; cy + cs <= B - m; cy += cs) for (int cx = m; cx + cs <= B - m; cx += cs) { double e = 0;
      for (int y = cy; y < cy + cs; ++y) for (int x = cx; x < cx + cs; ++x) { float d = in[y * B + x] - nxt[y * B + x]; e += (double)d * d; }
      cells[c][j - 1].push_back((float)std::sqrt(e / (cs * cs))); }
    cur[c].swap(nxt);
  }
}
float pct_of(std::vector<float> v, float p) { if (v.empty()) return 0.f; size_t k = std::min(v.size() - 1, (size_t)(p * v.size())); std::nth_element(v.begin(), v.begin() + k, v.end()); return v[k]; }
template <class F> void parallel_for(int n, F f) {
  std::atomic<int> next(0); auto work = [&]() { for (;;) { int i = next.fetch_add(1); if (i >= n) break; f(i); } };
  unsigned nt = std::max(1u, std::thread::hardware_concurrency()); std::vector<std::thread> th; for (unsigned i = 1; i < nt; ++i) th.emplace_back(work); work(); for (auto& t : th) t.join();
}
// 합성 노이즈(대역 sigma 스펙트럼)에서 (셀 하위 백분위 / 전체 RMS) 비율 -> 실제 추정치를 나눠 치우침 제거.
// perBlock: 블록마다 셀 중앙값을 구해 블록들의 중앙값을 쓰는 추정(robust_sigmas_blk)의 비율.
void pct_bias(const float sg[3][kBands], float fac[3][kBands], bool perBlock = false) {
  const int B = kB, NB = perBlock ? 16 : 10; float g[kBands]; white_band_gain(g);
  std::mt19937 rng(0xB1A5); std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<std::vector<float>> white(NB * 3, std::vector<float>(B * B)); for (auto& w : white) for (float& v : w) v = nd(rng);   // 난수는 순서대로 뽑고 나머지는 블록마다 나눠 계산한다
  struct Blk { std::vector<float> cl[3][kBands]; }; std::vector<Blk> blks(NB);
  parallel_for(NB, [&](int blk) { std::vector<float> cur[3], nx(B * B), tmp(B * B);
    for (int c = 0; c < 3; ++c) { std::vector<float>& w = white[blk * 3 + c]; std::vector<float> out(B * B, 0.f);
      for (int j = 0; j < kBands; ++j) { const float s = sg[c][j] / std::max(1e-12f, g[j]); atrous(w.data(), tmp.data(), nx.data(), 1 << j, true); for (int i = 0; i < B * B; ++i) out[i] += (w[i] - nx[i]) * s; w.swap(nx); }
      cur[c] = std::move(out); }
    block_cells(cur, blks[blk].cl); });
  std::vector<float> cells[3][kBands], bp[3][kBands];
  for (Blk& bk : blks) for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { bp[c][b].push_back(pct_of(bk.cl[c][b], 0.5f)); cells[c][b].insert(cells[c][b].end(), bk.cl[c][b].begin(), bk.cl[c][b].end()); }
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { double e = 0; for (float v : cells[c][b]) e += (double)v * v;
    float rms = (float)std::sqrt(e / std::max<size_t>(1, cells[c][b].size())), p = perBlock ? pct_of(bp[c][b], 0.5f) : pct_of(cells[c][b], kPct);
    fac[c][b] = rms > 1e-12f ? std::min(1.f, std::max(0.3f, p / rms)) : 1.f; }
}
void load_block(const ImgRef& s, int mode, int gx0, int gy0, std::vector<float> out[3]) {
  for (int c = 0; c < 3; ++c) out[c].resize(kB * kB);
  for (int y = 0; y < kB; ++y) for (int x = 0; x < kB; ++x) {
    const float* p = nr_px((const char*)s.data, s.rowBytes, s.x1, s.y1, s.x2, s.y2, gx0 + x, gy0 + y); float a, b, c;
    nr_rgb2ycc(nr_vf(p[0], mode), nr_vf(p[1], mode), nr_vf(p[2], mode), &a, &b, &c); out[0][y * kB + x] = a; out[1][y * kB + x] = b; out[2][y * kB + x] = c;
  }
}
float lumaY(const ImgRef& s, int mode, int gx, int gy) { const float* p = nr_px((const char*)s.data, s.rowBytes, s.x1, s.y1, s.x2, s.y2, gx, gy); return (nr_vf(p[0], mode) + nr_vf(p[1], mode) + nr_vf(p[2], mode)) * 0.57735027f; }
// (x0,y0) 부터 w x h 화소의 루마 (프레임 밖은 가장자리 화소). step: 화소 간격
void luma_patch(const ImgRef& s, int mode, int x0, int y0, int w, int h, float* o, int step = 1) {
  const bool inside = x0 >= s.x1 && x0 + (w - 1) * step < s.x2;
  for (int y = 0; y < h; ++y, o += w) {
    if (!inside) { for (int x = 0; x < w; ++x) o[x] = lumaY(s, mode, x0 + x * step, y0 + y * step); continue; }
    const float* p = nr_px((const char*)s.data, s.rowBytes, s.x1, s.y1, s.x2, s.y2, x0, y0 + y * step);
    for (int x = 0; x < w; ++x, p += 4 * step) o[x] = (nr_vf(p[0], mode) + nr_vf(p[1], mode) + nr_vf(p[2], mode)) * 0.57735027f;
  }
}
// 4x4 평균 루마 (w x h 칸)
void luma_quarter(const ImgRef& s, int mode, int x0, int y0, int w, int h, std::vector<float>& o) {
  std::vector<float> f((size_t)w * h * 16); luma_patch(s, mode, x0, y0, 4 * w, 4 * h, f.data()); o.resize((size_t)w * h);
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) { float a = 0; for (int j = 0; j < 4; ++j) { const float* r = &f[(size_t)(4 * y + j) * 4 * w + 4 * x]; a += r[0] + r[1] + r[2] + r[3]; } o[(size_t)y * w + x] = a / 16.f; }
}
// 두 패치의 차이 합 (sq: 제곱, 아니면 절댓값). 네 갈래로 나눠 더하고, limit 를 넘으면 그 행에서 멈춘다
template <bool sq> float patch_cost(const float* a, int sa, const float* b, int sb, int stepB, int n, float limit) {
  float acc[4] = { 0, 0, 0, 0 };
  for (int y = 0; y < n; ++y, a += sa, b += sb) {
    for (int x = 0; x < n; x += 4) for (int q = 0; q < 4; ++q) { const float d = a[x + q] - b[(x + q) * stepB]; acc[q] += sq ? d * d : std::fabs(d); }
    if (acc[0] + acc[1] + acc[2] + acc[3] > limit) break;
  }
  return acc[0] + acc[1] + acc[2] + acc[3];
}
// 평탄도: 16x16 서브블록 평균의 평면 보정 잔차 분산 vs 화이트 노이즈 기대값 (1 근처 = 노이즈뿐인 평탄한 블록). tot = 블록의 루마 sigma
float flat_score(const std::vector<float>& pl, float tot) {
  const int B = kB; double m[64], sz = 0; int n = 0;
  for (int by2 = 0; by2 < 8; ++by2) for (int bx2 = 0; bx2 < 8; ++bx2, ++n) { double a = 0; for (int y = 0; y < 16; ++y) for (int x = 0; x < 16; ++x) a += pl[(by2 * 16 + y) * B + bx2 * 16 + x]; m[n] = a / 256.0; sz += m[n]; }
  double mx = 3.5, mz = sz / 64; double cxx = 0, cxz = 0, cyz = 0;
  for (int i = 0; i < 64; ++i) { double dx = (i % 8) - mx, dy = (i / 8) - mx; cxx += dx * dx; cxz += dx * (m[i] - mz); cyz += dy * (m[i] - mz); }
  double ax = cxz / cxx, ay = cyz / cxx, vr = 0;
  for (int i = 0; i < 64; ++i) { double dx = (i % 8) - mx, dy = (i / 8) - mx; double r = m[i] - mz - ax * dx - ay * dy; vr += r * r; }
  return (float)(vr / 61.0 / std::max(1e-12, (double)tot * tot / 256.0));
}
// 블록 (gx0,gy0) 을 이웃 프레임 nb 에서 정수 오프셋으로 정렬한 뒤의 차이 / sqrt(2) (3 채널, 평균 제거): 장면 내용은 상쇄되고 노이즈만 남는다
void aligned_diff(const ImgRef& s, const ImgRef& nb, int mode, int gx0, int gy0, std::vector<float> b3[3]) {
  const int D = kB / 4, Rc = 8, Rf = 2;   // 거친 탐색 ±32 px
  // 거친 정렬: 4x4 평균 루마
  std::vector<float> cs, ns; const int NW = D + 2 * Rc; luma_quarter(s, mode, gx0, gy0, D, D, cs); luma_quarter(nb, mode, gx0 - 4 * Rc, gy0 - 4 * Rc, NW, NW, ns);
  float best = 1e30f; int bx = 0, by = 0;
  for (int oy = -Rc; oy <= Rc; ++oy) for (int ox = -Rc; ox <= Rc; ++ox) { float sad = patch_cost<false>(cs.data(), D, &ns[(oy + Rc) * NW + ox + Rc], NW, 1, D, best);
    sad += 1e-3f * sad * (std::abs(ox) + std::abs(oy)); if (sad < best) { best = sad; bx = ox; by = oy; } }
  // 정밀 정렬: 풀해상도 SSD (블록 중앙 64x64 의 2 화소 간격 표본)
  const int N = 32, Rr = 4 + Rf, FW = 2 * N + 2 * Rr; std::vector<float> cf(N * N), nf(FW * FW);
  luma_patch(s, mode, gx0 + 32, gy0 + 32, N, N, cf.data(), 2); luma_patch(nb, mode, gx0 + 32 + 4 * bx - Rr, gy0 + 32 + 4 * by - Rr, FW, FW, nf.data());
  float bestF = 1e30f; int fx = 4 * bx, fy = 4 * by;
  for (int dy = -Rr; dy <= Rr; ++dy) for (int dx = -Rr; dx <= Rr; ++dx) { const float ssd = patch_cost<true>(cf.data(), N, &nf[(dy + Rr) * FW + dx + Rr], 2 * FW, 2, N, bestF);
    if (ssd < bestF) { bestF = ssd; fx = 4 * bx + dx; fy = 4 * by + dy; } }
  std::vector<float> a3[3]; load_block(s, mode, gx0, gy0, a3); load_block(nb, mode, gx0 + fx, gy0 + fy, b3);
  double sumD[3] = { 0, 0, 0 }; for (int c = 0; c < 3; ++c) { for (int i = 0; i < kB * kB; ++i) { b3[c][i] -= a3[c][i]; sumD[c] += b3[c][i]; } }
  for (int c = 0; c < 3; ++c) { float m = (float)(sumD[c] / (kB * kB)); for (int i = 0; i < kB * kB; ++i) b3[c][i] = (b3[c][i] - m) * 0.70710678f; }   // 밝기 차(플리커) 제거, 두 노이즈의 차 -> /sqrt(2)
}
float curve_at(const float* cv, float L) { float t = std::min(1.f, std::max(0.f, L)) * 7.f; int i = std::min(6, (int)t); float f = t - i; return cv[i] * (1 - f) + cv[i + 1] * f; }
// 밝기별 노이즈 곡선 (8점, 밝기 0..1): 블록 노이즈를 렌더가 쓰는 꺾은선 모델에 직접 맞춘다(상대 오차 L1 = 중앙값처럼 이상 블록에 견고, 반복 가중 최소제곱).
// 예전에는 점마다 가까운 블록들의 중앙값을 썼다. 로그 촬영은 화면 대부분이 한두 칸(예: 밝기 0.15~0.25)에 몰리고 그 안에서 노이즈가 크게 변하는데,
// 양쪽 점이 모두 그 몰린 밝기의 값에 끌려가 곡선이 평평해졌다(ALEXA 35 LogC4: 밝기 0.14 -> 0.28 에서 실제 5.0 -> 3.0, 곡선은 10% 감소뿐).
// 그러면 어두운 곳은 덜, 중간 밝기는 더 지운다. 로그 곡선은 밝을수록 코드값 노이즈가 작아지므로 sigma^2 = a + b*L (b >= 0) 같은 모델도 맞지 않는다.
// 데이터가 거의 없는 점은 가장 가까운 점 값을 쓴다. 기준(1.0)은 블록 밝기 중앙값 위치.
void fit_curve(const std::vector<float>& L, const std::vector<float>& tot, float curveOut[8]) {
  for (int i = 0; i < 8; ++i) curveOut[i] = 1.f;
  const int n = (int)L.size(); if (n < 4) return;
  std::vector<float> pos; for (float t : tot) if (t > 0.f) pos.push_back(t);
  if (pos.size() < 4) return;
  std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end()); const double med = pos[pos.size() / 2];
  double v[8], sup[8] = {}; for (double& q : v) q = med;
  auto seg = [&](int k, int& i, double& f) { double t = std::min(1.f, std::max(0.f, L[k])) * 7.0; i = std::min(6, (int)t); f = t - i; };
  for (int k = 0; k < n; ++k) if (tot[k] > 0.f) { int i; double f; seg(k, i, f); sup[i] += 1 - f; sup[i + 1] += f; }
  for (int it = 0; it < 30; ++it) {
    double A[8][9] = {};
    for (int k = 0; k < n; ++k) { if (!(tot[k] > 0.f)) continue; int i; double f; seg(k, i, f);
      const double m = std::max(1e-3 * med, v[i] * (1 - f) + v[i + 1] * f), r = std::fabs(tot[k] - m) / m, w = 1.0 / (m * m * std::max(0.02, r));
      A[i][i] += w * (1 - f) * (1 - f); A[i][i + 1] += w * f * (1 - f); A[i + 1][i] += w * f * (1 - f); A[i + 1][i + 1] += w * f * f; A[i][8] += w * (1 - f) * tot[k]; A[i + 1][8] += w * f * tot[k]; }
    const double lam = 0.02 * n / (med * med); for (int i = 0; i < 7; ++i) { A[i][i] += lam; A[i + 1][i + 1] += lam; A[i][i + 1] -= lam; A[i + 1][i] -= lam; }   // 이웃 점과의 차이를 약하게 억제 (데이터가 적은 점의 튀는 값 방지)
    for (int c = 0; c < 8; ++c) for (int r = c + 1; r < 8; ++r) { const double q = A[r][c] / A[c][c]; for (int k = c; k < 9; ++k) A[r][k] -= q * A[c][k]; }   // 대칭 양정부호: 피벗 없이 소거
    for (int c = 7; c >= 0; --c) { double b = A[c][8]; for (int k = c + 1; k < 8; ++k) b -= A[c][k] * v[k]; v[c] = std::max(0.02 * med, b / A[c][c]); }
  }
  const double minN = std::max(1.5, n / 100.0); bool ok[8]; int any = -1; for (int i = 0; i < 8; ++i) { ok[i] = sup[i] >= minN; if (ok[i] && any < 0) any = i; } if (any < 0) return;
  float vf[8]; for (int i = 0; i < 8; ++i) { int b = i; for (int d = 1; d < 8 && !ok[b]; ++d) { if (i - d >= 0 && ok[i - d]) b = i - d; else if (i + d < 8 && ok[i + d]) b = i + d; } vf[i] = (float)v[b]; }
  std::vector<float> ls = L; std::nth_element(ls.begin(), ls.begin() + ls.size() / 2, ls.end());
  float ref = curve_at(vf, ls[ls.size() / 2]); if (!(ref > 1e-12f)) return;
  for (int i = 0; i < 8; ++i) curveOut[i] = std::min(3.f, std::max(0.15f, vf[i] / ref));
}
// 블록 목록에서 견고한 대역 sigma: 셀을 밝기 곡선으로 정규화해 모은 뒤 하위 백분위 / 합성 보정(2회: 보정된 스펙트럼으로 다시 보정)
void robust_sigmas(const std::vector<std::vector<float>> (&cells)[3][kBands], const std::vector<float>& meanL, const float cv[8], const float cvC[8], float out[3][kBands]) {
  float raw[3][kBands], fac[3][kBands];
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { std::vector<float> all;
    for (size_t i = 0; i < meanL.size(); ++i) { float sc = 1.f / std::max(0.1f, curve_at(c == 0 ? cv : cvC, meanL[i])); for (float v : cells[c][b][i]) all.push_back(v * sc); }
    raw[c][b] = out[c][b] = pct_of(all, kPct); }
  for (int it = 0; it < 2; ++it) { pct_bias(out, fac); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) out[c][b] = raw[c][b] / fac[c][b]; }
}
// 블록마다 셀 중앙값(밝기 곡선으로 정규화) -> 블록들의 중앙값 / 합성 보정. 이웃 프레임 차이(시간 추정) 전용: 장면 질감은 상쇄되므로 하위 백분위가 필요 없다.
// 셀을 모두 모아 하위 백분위를 쓰면 노이즈가 유난히 작은 영역(밝은 화면, 눌린 검정, 클리핑)과 블록 안 밝기 차이가 추정을 끌어내린다(F-log2 ISO 6400 에서 약 25% 낮음).
// 블록 안 중앙값은 블록 일부의 가장자리 정렬 잔차를, 블록 간 중앙값은 소수의 이상 블록(움직임, 저노이즈 영역)을 견딘다.
void robust_sigmas_blk(const std::vector<std::vector<float>> (&cells)[3][kBands], const std::vector<float>& meanL, const float cv[8], const float cvC[8], float out[3][kBands]) {
  float raw[3][kBands], fac[3][kBands];
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { std::vector<float> v;
    for (size_t i = 0; i < meanL.size(); ++i) if (!cells[c][b][i].empty()) v.push_back(pct_of(cells[c][b][i], 0.5f) / std::max(0.1f, curve_at(c == 0 ? cv : cvC, meanL[i])));
    raw[c][b] = out[c][b] = pct_of(v, 0.5f); }
  for (int it = 0; it < 2; ++it) { pct_bias(out, fac, true); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) out[c][b] = raw[c][b] / fac[c][b]; }
}
// 블록의 셀 하위 백분위로 만든 루마 총 sigma (곡선 맞춤용, 질감 영향 적음)
float robust_total(const std::vector<float> (&cl)[3][kBands]) { float t = 0; for (int b = 0; b < kBands; ++b) { float v = pct_of(cl[0][b], kPct); t += v * v; } return std::sqrt(t); }
// 같은 방식의 색차(Cb + Cr) 총 sigma: 색차 노이즈는 루마와 다른 밝기 곡선을 따른다. 로그 촬영은 밝을수록 루마 코드값 노이즈가 크게 줄지만
// 색차는 덜 준다(F-log2 ISO 6400: 색차/루마 비가 어두운 곳 0.13, 밝은 곳 0.69). 루마 곡선을 색차에 쓰면 밝은 곳 색 노이즈를 몇 배 과소 추정한다
float robust_total_c(const std::vector<float> (&cl)[3][kBands]) { float t = 0; for (int c = 1; c < 3; ++c) for (int b = 0; b < kBands; ++b) { float v = pct_of(cl[c][b], kPct); t += v * v; } return std::sqrt(t); }
}  // namespace

// 블록(128 px)마다 1/4 해상도 루마에서 최소제곱으로 이동량을 소수점까지 구한다. 이동량의 표준 오차가 0.2 px 보다 큰 블록(무늬가 없는 곳)은 뺀다. 이웃 프레임마다 이동량의
// 중앙값(카메라의 움직임)과 멈춘 블록의 비율(피사체의 움직임)을 구한다.
bool tripod_cpu(const ImgRef& s, int mode, const ImgRef* nbs, int nNb, float* moved, float* still, float* drift) {
  if (moved) *moved = -1.f;
  if (drift) drift[0] = drift[1] = 0.f;
  if (still) *still = 0.f;
  const int D = kB / 4, G = D + 4, nU = std::min(nNb, 4); if (!nbs || nU < 1) return false;
  int x1 = s.x1, y1 = s.y1, x2 = s.x2, y2 = s.y2; for (int k = 0; k < nU; ++k) { x1 = std::max(x1, nbs[k].x1); y1 = std::max(y1, nbs[k].y1); x2 = std::min(x2, nbs[k].x2); y2 = std::min(y2, nbs[k].y2); }
  const int nx = std::min((x2 - x1) / kB, 16), ny = std::min((y2 - y1) / kB, 16); if (nx < 1 || ny < 1) return false;
  auto pos = [](int lo, int hi, int k, int n) { return lo + (n > 1 ? (int)((long long)k * (hi - lo - kB) / (n - 1)) : 0); };
  struct Mv { float x = 0, y = 0, tex = 0, diff = 0; bool ok = false, far = false; }; std::vector<Mv> mv((size_t)nx * ny * nU);
  parallel_for(nx * ny * nU, [&](int id) {
    const int b = id % (nx * ny), X = pos(x1, x2, b % nx, nx) - 8, Y = pos(y1, y2, b / nx, ny) - 8;
    std::vector<float> a, c, t; luma_quarter(s, mode, X, Y, G, G, a); luma_quarter(nbs[id / (nx * ny)], mode, X, Y, G, G, c);
    for (auto* q : { &a, &c }) for (int st : { 1, G }) { t = *q; for (int k = st; k < G * G - st; ++k) (*q)[k] = 0.25f * t[k - st] + 0.5f * t[k] + 0.25f * t[k + st]; }
    const int n = D * D; double me = 0, xx = 0, xy = 0, yy = 0, xe = 0, ye = 0, ee = 0;
    for (int j = 2; j < G - 2; ++j) for (int i = 2; i < G - 2; ++i) me += c[j * G + i] - a[j * G + i];
    me /= n;   // 밝기 차(플리커)
    for (int j = 2; j < G - 2; ++j) for (int i = 2; i < G - 2; ++i) {
      const int k = j * G + i; const double gx = 0.25 * (a[k + 1] - a[k - 1] + c[k + 1] - c[k - 1]), gy = 0.25 * (a[k + G] - a[k - G] + c[k + G] - c[k - G]), e = c[k] - a[k] - me;
      xx += gx * gx; xy += gx * gy; yy += gy * gy; xe += gx * e; ye += gy * e; ee += e * e; }
    const double det = xx * yy - xy * xy, lam = 0.5 * (xx + yy) - std::sqrt(0.25 * (xx - yy) * (xx - yy) + xy * xy); if (!(det > 0) || !(lam > 0)) return;
    const double u = -(yy * xe - xy * ye) / det, v = -(xx * ye - xy * xe) / det, res = std::max(0.0, ee + u * xe + v * ye) / n;
    mv[id] = Mv{ (float)(4 * u), (float)(4 * v), (float)(lam / n), (float)(ee / n), std::sqrt(res / lam) < 0.05, std::hypot(u, v) > 0.5 };
  });
  // 카메라의 움직임 = 가로, 세로 이동량 각각의 중앙값 (부호가 있어 블록마다의 측정 노이즈가 상쇄된다). 멈춘 블록 = 이동량의 크기가 kStillPx 미만
  // 크게 움직인 블록은 잔차가 커서 오차로는 걸러진다. 무늬가 노이즈보다 확실히 강하면(기울기 에너지 > 조용한 블록의 프레임 차이 에너지. 노이즈만 있으면 약 0.1 배) 움직인 블록으로 센다
  std::vector<float> med, st, df; bool copy = true; for (const Mv& m : mv) df.push_back(m.diff);
  const float quiet = pct_of(df, 0.2f); for (Mv& m : mv) m.ok = m.ok || (m.far && m.tex > quiet);
  for (int k = 0; k < nU; ++k) {
    std::vector<float> vx, vy; int n = 0; for (int b = 0; b < nx * ny; ++b) { const Mv& m = mv[(size_t)k * nx * ny + b]; if (!m.ok) continue; vx.push_back(m.x); vy.push_back(m.y); n += std::hypot(m.x, m.y) < kStillPx; copy = copy && m.x == 0.f && m.y == 0.f; }
    if ((int)vx.size() < std::max(4, nx * ny / 20)) return false;
    st.push_back((float)n / vx.size()); const float cx = pct_of(vx, 0.5f), cy = pct_of(vy, 0.5f); med.push_back(std::hypot(cx, cy)); if (k == 0 && drift) { drift[0] = cx; drift[1] = cy; } }
  if (copy) return false;                                      // 같은 프레임의 복사본
  const float m = pct_of(med, 0.5f), q = pct_of(st, 0.49f);
  if (moved) *moved = m;
  if (still) *still = q;
  return m < kStillCam && q >= kStillShare;
}
bool analyze_cpu(const ImgRef& s, int mode, float out[3][kBands], float curveOut[8], std::string& err, const int* roi, std::vector<int>* usedBlocks,
                 const ImgRef* nbs, int nNb, ProfileInfo* info) {
  const int B = kB;
  if (info) *info = ProfileInfo();
  const int rx1 = roi ? roi[0] : s.x1, ry1 = roi ? roi[1] : s.y1, rx2 = roi ? roi[2] : s.x2, ry2 = roi ? roi[3] : s.y2;
  const int W = rx2 - rx1, H = ry2 - ry1;
  if (W < B || H < B) { err = "analysis area must be at least 128x128"; return false; }
  const int nx = std::min(W / B, 24), ny = std::min(H / B, 24);
  auto blockX = [&](int bx) { return rx1 + (nx > 1 ? (int)((long long)bx * (W - B) / (nx - 1)) : 0); };
  auto blockY = [&](int by) { return ry1 + (ny > 1 ? (int)((long long)by * (H - B) / (ny - 1)) : 0); };

  // ---- 1) 공간 추정: 평탄 블록에서 대역별 노이즈 (단일 프레임. 질감/구조가 섞이면 과대 추정될 수 있다)
  struct Cand { float score, tot, meanL, rtot, rtotC; int gx, gy; float sg[3][kBands]; std::vector<float> cl[3][kBands]; };
  std::vector<Cand> cands(nx * ny);
  parallel_for(nx * ny, [&](int id) {
    std::vector<float> cur[3]; Cand& cd = cands[id]; cd.gx = blockX(id % nx); cd.gy = blockY(id / nx);
    load_block(s, mode, cd.gx, cd.gy, cur); std::vector<float> pl = cur[0];
    { double sm = 0; for (float v : pl) sm += v; cd.meanL = std::min(1.f, std::max(0.f, (float)(sm / (B * B) * 0.57735027))); }   // Y/sqrt(3) = 평균 RGB
    { std::vector<float> cp[3] = { cur[0], cur[1], cur[2] }; block_cells(cp, cd.cl); cd.rtot = robust_total(cd.cl); cd.rtotC = robust_total_c(cd.cl); }
    block_band_sigmas(cur, cd.sg);
    float tot = 0; for (int b = 0; b < kBands; ++b) tot += cd.sg[0][b] * cd.sg[0][b]; cd.tot = std::sqrt(tot);
    cd.score = flat_score(pl, cd.tot);
  });
  std::vector<int> flat; for (int i = 0; i < nx * ny; ++i) if (cands[i].score < 4.f && cands[i].tot > 1e-6f) flat.push_back(i);
  const bool haveFlat = !flat.empty();
  if (!haveFlat) { for (int i = 0; i < nx * ny; ++i) flat.push_back(i); std::sort(flat.begin(), flat.end(), [&](int a, int b) { return cands[a].score < cands[b].score; }); if (flat.size() > 8) flat.resize(8); }
  if (usedBlocks) { usedBlocks->clear(); for (int i : flat) { usedBlocks->push_back(cands[i].gx); usedBlocks->push_back(cands[i].gy); } }
  auto med = [](std::vector<float> v) { std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
  auto q25 = [](std::vector<float> v) { size_t k = v.size() / 4; std::nth_element(v.begin(), v.begin() + k, v.end()); return v[k]; };
  float cvC[8];
  { std::vector<float> L, T, TC; if (haveFlat) for (int i : flat) { L.push_back(cands[i].meanL); T.push_back(cands[i].rtot); TC.push_back(cands[i].rtotC); } fit_curve(L, T, curveOut); fit_curve(L, TC, cvC); }
  if (info) for (int i = 0; i < 8; ++i) info->curveC[i] = cvC[i];
  // 모든 블록의 셀을 모아 하위 백분위(평탄한 셀) -> 질감·주름이 섞인 블록에서도 노이즈만 잰다
  { std::vector<std::vector<float>> cl[3][kBands]; std::vector<float> mL;
    for (int i = 0; i < nx * ny; ++i) { if (cands[i].tot <= 1e-6f) continue; mL.push_back(cands[i].meanL); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) cl[c][b].push_back(cands[i].cl[c][b]); }
    if (mL.empty()) { for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { std::vector<float> v; for (int i : flat) v.push_back(cands[i].sg[c][b]); out[c][b] = med(v); } }
    else robust_sigmas(cl, mL, curveOut, cvC, out); }
  (void)q25;
  float spatialTot = 0; for (int b = 0; b < kBands; ++b) spatialTot += out[0][b] * out[0][b]; spatialTot = std::sqrt(spatialTot);
  if (info) { info->blocks = (int)flat.size(); info->spatialTotal = spatialTot; }
  if (!nbs || nNb <= 0) return true;
  if (info) info->tripod = tripod_cpu(s, mode, nbs, nNb, &info->moved, &info->still);

  // ---- 2) 시간 추정: 이웃 프레임과의 차이. 정지한(또는 정렬된) 장면 내용은 상쇄되고 노이즈만 남으므로 질감·주름에 오염되지 않는다.
  //  블록마다 이웃 프레임에서 정수 오프셋 정렬(1/4 해상도 SAD -> 풀해상도 SSD), 차이/sqrt(2) 의 대역별 sigma.
  //  정렬이 잘 안 된(움직임/서브픽셀) 블록은 같은 밝기대 안에서 잔차가 큰 쪽이므로 버린다.
  const int useNb = std::min(nNb, 4);
  struct TEnt { float tot, meanL, rtot, rtotC; int blk; float sg[3][kBands]; std::vector<float> cl[3][kBands]; };
  std::vector<TEnt> ents(nx * ny * useNb); std::vector<char> valid(ents.size(), 0);
  parallel_for(nx * ny * useNb, [&](int id) {
    const int blk = id % (nx * ny), ni = id / (nx * ny); const ImgRef& nb = nbs[ni]; const Cand& cd = cands[blk];
    std::vector<float> b3[3]; aligned_diff(s, nb, mode, cd.gx, cd.gy, b3);
    TEnt& e = ents[id]; e.blk = blk; e.meanL = cd.meanL;
    { std::vector<float> cp[3] = { b3[0], b3[1], b3[2] }; block_cells(cp, e.cl); e.rtot = robust_total(e.cl); e.rtotC = robust_total_c(e.cl); }
    block_band_sigmas(b3, e.sg, 1);
    float t = 0; for (int b = 0; b < kBands; ++b) t += e.sg[0][b] * e.sg[0][b]; e.tot = std::sqrt(t);
    valid[id] = e.tot > 1e-6f;
  });
  // 같은 프레임의 복사본(반복 프레임)이나 카메라 내부 시간 NR 로 차이가 거의 없는 이웃은 쓰지 않는다
  std::vector<TEnt> good; for (size_t i = 0; i < ents.size(); ++i) if (valid[i] && ents[i].tot > 0.15f * spatialTot) good.push_back(ents[i]);
  if (good.size() < 4) return true;
  // 정렬 잔차(서브픽셀 이동, 따로 움직이는 물체)는 가장자리·질감 셀에만 남는다 -> 셀 하위 백분위가 노이즈만 잰다
  std::vector<TEnt>& sel = good;
  float tcv[8], tcvC[8]; { std::vector<float> L, T, TC; for (auto& e : sel) { L.push_back(e.meanL); T.push_back(e.rtot); TC.push_back(e.rtotC); } fit_curve(L, T, tcv); fit_curve(L, TC, tcvC); }
  float tsg[3][kBands]; { std::vector<std::vector<float>> cl[3][kBands]; std::vector<float> mL;
    for (auto& e : sel) { mL.push_back(e.meanL); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) cl[c][b].push_back(e.cl[c][b]); }
    robust_sigmas_blk(cl, mL, tcv, tcvC, tsg); }
  // 결과: 시간 추정을 그대로 쓴다. 예전에는 공간 추정 x1.25 를 상한으로 뒀는데, 공간 추정(모든 셀의 하위 백분위)은 노이즈가 밝기·색에 따라
  // 크게 달라지는 영상(로그 촬영)에서 화면 대부분의 노이즈를 절반 가까이로 과소 추정해 상한이 오히려 시간 추정을 깎았다(F-log2 ISO 6400: 0.32% vs 실제 0.73%).
  // 실촬영 영상의 시간 추정은 일정하게 작게 나온다: 셀/블록 중앙값 추정은 백색 가우시안 노이즈 기준으로 보정했는데 실제 노이즈는 셀마다 세기가 달라
  // (밝기·색·공간 상관) 중앙값이 평균 제곱근보다 낮다. 루마 x1.15, 색차 x1.5. 루마는 올릴수록 정답 대비 오차가 줄지만 디테일 유지율(nr_bench keep1: 1.0 -> 0.959,
  // 1.2 -> 0.949, 1.3 -> 0.944)이 CI 기준(0.95)에 걸려 1.15 에서 멈췄다. 색차는 이 지표에 영향이 없고 정답 대비 오차가 계속 줄어 더 크게 올렸다.
  // RED 4K 전/후 영상 쌍(정지 프레임 평균 정답 대비), F-log2 ISO 6400 정지 GT(+9.56 -> +10.11 dB), 합성 벤치(+9.68 -> +10.04 dB)에서 모두 개선.
  // 사용자의 노이즈 레벨 슬라이더는 이 값 위에서 그대로 동작한다.
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) out[c][b] = tsg[c][b] * (c == 0 ? kTemporalSigmaBiasY : kTemporalSigmaBiasC);
  for (int i = 0; i < 8; ++i) curveOut[i] = tcv[i];
  if (info) for (int i = 0; i < 8; ++i) info->curveC[i] = tcvC[i];
  if (usedBlocks) { usedBlocks->clear(); std::vector<int> seen(nx * ny, 0); for (auto& e : sel) if (!seen[e.blk]++) { usedBlocks->push_back(cands[e.blk].gx); usedBlocks->push_back(cands[e.blk].gy); } }
  if (info) { float t = 0; for (int b = 0; b < kBands; ++b) t += out[0][b] * out[0][b]; info->temporal = true; info->blocks = (int)sel.size(); info->temporalTotal = std::sqrt(t); }
  return true;
}

// ---------------------------------------------------------------- 노이즈가 가장 많은 지점 찾기
// 프레임을 겹치지 않는 영역(256x256 = 128 블록 4개, 작은 프레임은 블록 1개)으로 나눠 루마 + 색차 노이즈 총량이 가장 큰 영역을 고른다.
// 질감·가장자리·움직임을 노이즈로 오인하지 않도록 단일 프레임 값 S 와 이웃 프레임과의 정렬 차이 D 를 비교한다:
//  노이즈는 프레임마다 독립이라 D = S 이고, 질감은 차이에서 사라져 D < S 이다. 정렬이 어긋난 가장자리는 셀마다 값이 크게 다르다(het).
//  실촬영(F-log2 ISO 6400, RED 2클립): 노이즈뿐인 영역 D/S 0.9~1.2, het 1.3~1.5 / 질감 D/S 0.1~0.7, het 1.6~2.4.
// 평탄도(flat_score)는 배경의 완만한 명암만으로도 크게 나와 이웃 프레임이 없을 때만 쓴다. 단일 프레임에서는 굵은 성분이 없는 가는 무늬를 노이즈와 구분하지 못한다.
bool find_noisiest_cpu(const ImgRef& s, int mode, const ImgRef* nb, NoiseSpot& out, float floor) {
  out = NoiseSpot(); const int B = kB, W = s.x2 - s.x1, H = s.y2 - s.y1; if (W < B || H < B) return false;
  const int n1 = std::min(W, H) >= 4 * B ? 2 : 1, R = n1 * B, nBlk = n1 * n1, nx = std::min(W / R, 16), ny = std::min(H / R, 9), nReg = nx * ny;
  auto regX = [&](int i) { return s.x1 + (nx > 1 ? (int)((long long)(i % nx) * (W - R) / (nx - 1)) : (W - R) / 2); };
  auto regY = [&](int i) { return s.y1 + (ny > 1 ? (int)((long long)(i / nx) * (H - R) / (ny - 1)) : (H - R) / 2); };
  struct Meas { float v[3][kBands] = {}, het = 0; };
  auto measure = [](std::vector<float> cur[3]) { std::vector<float> cl[3][kBands]; block_cells(cur, cl); Meas m; for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) m.v[c][b] = pct_of(cl[c][b], kPct);
    for (int b = 0; b < 2; ++b) m.het = std::max(m.het, pct_of(cl[0][b], 0.8f) / std::max(1e-9f, pct_of(cl[0][b], 0.2f))); return m; };
  // 영역의 값 = 블록 값의 아래쪽 중앙값(블록 하나만 튀는 영역은 고르지 않는다), 이상 징후(het, 평탄도)는 가장 나쁜 블록
  auto lowMedian = [&](const std::vector<float>& v, int reg) { std::vector<float> t(v.begin() + reg * nBlk, v.begin() + (reg + 1) * nBlk); std::sort(t.begin(), t.end()); return t[(nBlk - 1) / 2]; };
  auto worstOf = [&](const std::vector<float>& v, int reg) { return *std::max_element(v.begin() + reg * nBlk, v.begin() + (reg + 1) * nBlk); };
  auto take = [&](int i, float v, bool clean, bool temporal) { out.x1 = regX(i); out.y1 = regY(i); out.x2 = out.x1 + R; out.y2 = out.y1 + R; out.sigma = v; out.clean = clean; out.temporal = temporal; };
  const int nAll = nReg * nBlk; std::vector<float> S(nAll), D(nAll), hetD(nAll), F(nAll);
  auto bx = [&](int id) { return regX(id / nBlk) + (id % nBlk % n1) * B; }; auto by = [&](int id) { return regY(id / nBlk) + (id % nBlk / n1) * B; };
  // 블록의 노이즈 총량. 탐색 범위(±32 px)보다 빠르게 움직이는 피사체의 흐릿한 무늬는 S 와 D 에 똑같이 남아 노이즈로 보인다(D = S, 가는 대역의 셀은 고르다).
  // 그런 무늬는 거친 대역에만 몰리므로, 거친 대역은 프레임의 보통 블록에서 본 가는 대역 대비 비율의 kCoarseMax 배까지만 센다
  std::vector<Meas> SM(nAll); parallel_for(nAll, [&](int id) { std::vector<float> cur[3]; load_block(s, mode, bx(id), by(id), cur); SM[id] = measure(cur); });
  float typ[3][kBands]; for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { std::vector<float> r; for (const Meas& m : SM) if (m.v[c][0] > 1e-6f) r.push_back(m.v[c][b] / m.v[c][0]); typ[c][b] = r.empty() ? 1e9f : pct_of(r, 0.5f); }
  auto total = [&](const Meas& m, bool cap) { float t = 0; for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) { const float v = b < 2 || !cap ? m.v[c][b] : std::min(m.v[c][b], kCoarseMax * typ[c][b] * m.v[c][0]); t += v * v; } return std::sqrt(t); };
  std::vector<float> S0(nAll), D0(nAll); for (int i = 0; i < nAll; ++i) { S[i] = total(SM[i], true); S0[i] = total(SM[i], false); }   // S0, D0: 상한 없는 값 (질감인지 가르는 D/S 비교에만 쓴다)
  std::vector<int> ord; for (int i = 0; i < nReg; ++i) { const float v = lowMedian(S, i); if (v > 1e-5f && std::isfinite(v)) ord.push_back(i); }   // 검은 띠·클리핑·깨진 화소 제외
  if (ord.empty()) return false;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return lowMedian(S, a) > lowMedian(S, b); });
  if (nb) {
    // 값은 min(S, D) 이므로 S 가 큰 순서로 확인하다가 S 가 지금까지의 최댓값보다 작아지면 끝낸다
    // floor: 다른 프레임에서 이미 확인한 값. 이보다 작은 영역은 고를 이유가 없으니 재지 않는다
    float best = std::max(0.f, floor), loose = 0; int looseI = -1; bool found = false, moved = lowMedian(S, ord[0]) <= floor; const size_t step = 16;
    for (size_t i0 = 0; i0 < ord.size() && lowMedian(S, ord[i0]) > best; i0 += step) {
      const size_t n = std::min(step, ord.size() - i0);
      parallel_for((int)n * nBlk, [&](int q) { const int id = ord[i0 + q / nBlk] * nBlk + q % nBlk; std::vector<float> d[3]; aligned_diff(s, *nb, mode, bx(id), by(id), d); const Meas m = measure(d); D[id] = total(m, true); D0[id] = total(m, false); hetD[id] = m.het; });
      bool moving = false;
      for (size_t k = 0; k < n; ++k) { const int i = ord[i0 + k]; const float vs = lowMedian(S, i), vd = lowMedian(D, i), v = std::min(vs, vd); if (!(vd > 1e-3f * vs)) continue;
        moving = true; if (worstOf(hetD, i) > 1.6f) continue;
        if (lowMedian(D0, i) >= 0.85f * lowMedian(S0, i)) { if (v > best) { best = v; found = true; take(i, v, true, true); } } else if (v > loose) { loose = v; looseI = i; } }
      moved = moved || moving; if (!moving) break;   // 차이가 전혀 없으면 복제 프레임이다: 이 이웃으로는 확인할 수 없다
    }
    if (found) return true;
    if (floor > 0) { out.temporal = moved; return false; }
    if (looseI >= 0) { take(looseI, loose, false, true); return true; }   // 화면 전체가 질감: 차이 값은 여전히 노이즈를 잰 것이다
  }
  parallel_for(nAll, [&](int id) { std::vector<float> cur[3]; load_block(s, mode, bx(id), by(id), cur); const std::vector<float> pl = cur[0]; float sg[3][kBands]; block_band_sigmas(cur, sg);
    float t = 0; for (int b = 0; b < kBands; ++b) t += sg[0][b] * sg[0][b]; F[id] = flat_score(pl, std::sqrt(t)); });
  for (int i : ord) if (worstOf(F, i) < 4.f) { take(i, lowMedian(S, i), true, false); return true; }
  int flattest = ord[0]; for (int i : ord) if (worstOf(F, i) < worstOf(F, flattest)) flattest = i;   // 평탄한 영역이 없으면 가장 평탄한 곳
  take(flattest, lowMedian(S, flattest), false, false); return true;
}
// 지점의 노이즈 스펙트럼 + 프레임 전체에서 잰 밝기 곡선. 지점 하나로는 밝기별 곡선을 알 수 없다: 평평한 곡선을 쓰면 가장 큰 노이즈를 모든 밝기에 적용해
// 노이즈가 적은 밝기(로그 촬영의 밝은 부분)의 디테일까지 지운다. 렌더는 sigma * curve(밝기) 를 쓰므로 다른 밝기는 프레임 전체에서 잰 노이즈 양을 유지하고,
// 지점의 밝기에서는 곡선이 1 (= 지점에서 잰 양) 에 가까워지도록 올린다.
bool analyze_spot_cpu(const ImgRef& s, int mode, const NoiseSpot& spot, float out[3][kBands], float curveOut[8], std::string& err, std::vector<int>* usedBlocks,
                      const ImgRef* nbs, int nNb, ProfileInfo* info) {
  float whole[3][kBands], own[8]; ProfileInfo wi, si; const int roi[4] = { spot.x1, spot.y1, spot.x2, spot.y2 };
  if (!analyze_cpu(s, mode, whole, curveOut, err, nullptr, nullptr, nbs, nNb, &wi)) return false;
  if (!analyze_cpu(s, mode, out, own, err, roi, usedBlocks, nbs, nNb, &si)) return false;
  // 지점의 거친 대역 상한: 지점 안에서 피사체가 탐색 범위보다 빠르게 움직이면 어긋난 무늬가 거친 대역 노이즈로 측정된다(SONY: 실제의 6~20 배, 옷의 로고까지 지웠다).
  // 프레임 전체의 값은 블록들의 중앙값이라 움직이는 피사체에 흔들리지 않는다. 지점이 더 시끄러운 만큼(가는 두 대역의 비)은 그대로 인정한다
  for (int c = 0; c < 3; ++c) { const float f = std::hypot(out[c][0], out[c][1]) / std::max(1e-9f, std::hypot(whole[c][0], whole[c][1])); for (int b = 2; b < kBands; ++b) out[c][b] = std::min(out[c][b], kCoarseMax * f * whole[c][b]); }
  double sum = 0; for (int y = spot.y1; y < spot.y2; ++y) for (int x = spot.x1; x < spot.x2; ++x) sum += lumaY(s, mode, x, y);
  const float L = std::min(1.f, std::max(0.f, (float)(sum * 0.57735027 / ((double)(spot.x2 - spot.x1) * (spot.y2 - spot.y1)))));
  auto tot = [](const float sg[3][kBands], int c0, int c1) { double e = 0; for (int c = c0; c < c1; ++c) for (int b = 0; b < kBands; ++b) e += (double)sg[c][b] * sg[c][b]; return (float)std::sqrt(e); };
  auto anchor = [&](float* cv, float wholeTot, float spotTot) {
    if (!(spotTot > 1e-9f)) return;
    const float t = L * 7.f, f = t - std::min(6, (int)t); const int i = std::min(6, (int)t); const float w[2] = { 1 - f, f }, wm = std::max(w[0], w[1]);
    for (int k = 0; k < 8; ++k) cv[k] *= wholeTot / spotTot;
    for (int k = 0; k < 2; ++k) cv[i + k] += w[k] / wm * std::max(0.f, 1.f - cv[i + k]);
    for (int k = 0; k < 8; ++k) cv[k] = std::min(3.f, std::max(0.05f, cv[k]));
  };
  anchor(curveOut, tot(whole, 0, 1), tot(out, 0, 1)); anchor(wi.curveC, tot(whole, 1, 3), tot(out, 1, 3)); std::copy(wi.curveC, wi.curveC + 8, si.curveC);
  if (info) { *info = si; info->tripod = wi.tripod; info->moved = wi.moved; info->still = wi.still; }
  return true;
}
}  // namespace nr
