// nr_cpu_ai.h - CPU 백엔드의 AI 보정 합성곱(k_ai 모드 2, 4, 5) AVX2 + FMA 구현
// 결과는 k_ai 와 같은 식, 같은 더하기 순서다 (곱셈-덧셈을 한 번에 반올림하는 차이만 있다). AVX2 가 없는 CPU 와 ARM 은 공용 커널을 그대로 쓴다.
#pragma once
#include "nr_kargs.h"
#if defined(__x86_64__) || defined(_M_X64)
#define NR_CPU_AI_AVX2 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#define NR_AVX2_FN
#else
#define NR_AVX2_FN __attribute__((target("avx2,fma")))
#endif
#endif
namespace nr {
#ifdef NR_CPU_AI_AVX2
static_assert(NR_AI_G == 24, "nr_cpu_ai.h computes 24 output channels (3 AVX registers) per pixel");
inline bool cpu_has_avx2() {
#ifdef _MSC_VER
  int r[4]; __cpuid(r, 0); if (r[0] < 7) return false;
  __cpuid(r, 1); if ((r[2] & ((1 << 12) | (1 << 27))) != ((1 << 12) | (1 << 27)) || (_xgetbv(0) & 6) != 6) return false;   // FMA, OSXSAVE, YMM 상태 저장
  __cpuidex(r, 7, 0); return (r[1] & (1 << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
struct AiTap { ptrdiff_t off; int k; };   // 입력 평면 안의 위치(화소 0 기준), 가중치 탭 번호

// N 화소를 함께 계산한다 (N = 4 면 누산기 12개로 FMA 두 개를 쉬지 않고 쓴다). step = 이웃 출력 화소의 입력 간격
template <int N> NR_AVX2_FN inline void ai_px(const float* in, ptrdiff_t ipx, int cin, const float* W, int taps, const AiTap* tp, int nt, int step, const float* skip, float* out, ptrdiff_t spx, int cout, bool relu) {
  __m256 a[N][3]; const float* bias = W + (ptrdiff_t)cin * taps * NR_AI_G;
  for (int p = 0; p < N; ++p) for (int r = 0; r < 3; ++r) a[p][r] = _mm256_loadu_ps(bias + 8 * r);
  for (int ci = 0; ci < cin; ++ci) {
    const float* ip = in + ci * ipx;
    for (int t = 0; t < nt; ++t) {
      const float* w = W + (ptrdiff_t)(ci * taps + tp[t].k) * NR_AI_G; const float* q = ip + tp[t].off;
      const __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8), w2 = _mm256_loadu_ps(w + 16);
      for (int p = 0; p < N; ++p) { const __m256 v = _mm256_broadcast_ss(q + p * step); a[p][0] = _mm256_fmadd_ps(w0, v, a[p][0]); a[p][1] = _mm256_fmadd_ps(w1, v, a[p][1]); a[p][2] = _mm256_fmadd_ps(w2, v, a[p][2]); }
    }
  }
  const __m256 z = _mm256_setzero_ps(); float o[NR_AI_G];
  for (int p = 0; p < N; ++p) {
    if (skip) { float s[NR_AI_G]; for (int co = 0; co < NR_AI_G; ++co) s[co] = skip[co * spx + p]; for (int r = 0; r < 3; ++r) a[p][r] = _mm256_add_ps(a[p][r], _mm256_loadu_ps(s + 8 * r)); }
    for (int r = 0; r < 3; ++r) _mm256_storeu_ps(o + 8 * r, relu ? _mm256_max_ps(a[p][r], z) : a[p][r]);
    for (int co = 0; co < cout; ++co) out[co * spx + p] = o[co];
  }
}
// 출력 한 행 (k_ai 의 y 와 같은 뜻: 채널 묶음 g 의 sy 행)
NR_AVX2_FN inline void ai_conv_row(int y, int w, float* arena, const KArgs& a) {
  const int mode = a.i[I_FIRST], sw = a.i[I_AISW], sr = a.i[I_AISH], g = y / sr, sy = y - g * sr, cin = a.i[I_AICIN], taps = mode == 2 ? 9 : 4;
  const ptrdiff_t spx = (ptrdiff_t)sw * sr; const float* W = arena + a.i[I_AIW] + (ptrdiff_t)g * (cin * taps + 1) * NR_AI_G; const float* in = arena + a.i[I_AIIN];
  float* out = arena + a.i[I_AIOUT] + g * NR_AI_G * spx + (ptrdiff_t)sy * sw; const float* skip = nullptr;
  const int left = a.i[I_AICOUT] - g * NR_AI_G, cout = left < NR_AI_G ? left : NR_AI_G; const bool relu = a.i[I_AIRELU] != 0; AiTap t[9]; int nt = 0;
  if (mode == 5) {
    const int isw = sw / 2; skip = arena + a.i[I_AISKIP] + g * NR_AI_G * spx + (ptrdiff_t)sy * sw;
    for (int x = 0; x < w; ++x) { t[0].off = (ptrdiff_t)(sy / 2) * isw + x / 2; t[0].k = (sy & 1) * 2 + (x & 1); ai_px<1>(in, (ptrdiff_t)isw * (sr / 2), cin, W, 4, t, 1, 0, skip + x, out + x, spx, cout, relu); }
    return;
  }
  if (mode == 4) {
    const int isw = sw * 2; int x = 0; for (int k = 0; k < 4; ++k) { t[k].off = (ptrdiff_t)(sy * 2 + k / 2) * isw + k % 2; t[k].k = k; }
    for (; x + 4 <= w; x += 4) ai_px<4>(in + 2 * x, 4 * spx, cin, W, 4, t, 4, 2, nullptr, out + x, spx, cout, relu);
    for (; x < w; ++x) ai_px<1>(in + 2 * x, 4 * spx, cin, W, 4, t, 4, 2, nullptr, out + x, spx, cout, relu);
    return;
  }
  auto set = [&](int x) { nt = 0; for (int k = 0; k < 9; ++k) { const int yy = sy + k / 3 - 1, xx = x + k % 3 - 1; if (yy < 0 || yy >= sr || xx < 0 || xx >= sw) continue; t[nt].off = (ptrdiff_t)yy * sw + k % 3 - 1; t[nt++].k = k; } };
  auto one = [&](int x) { set(x); ai_px<1>(in + x, spx, cin, W, 9, t, nt, 1, nullptr, out + x, spx, cout, relu); };
  if (w < 3) { for (int x = 0; x < w; ++x) one(x); return; }
  one(0); set(1); int x = 1; const int e = w < sw ? w : sw - 1;
  for (; x + 4 <= e; x += 4) ai_px<4>(in + x, spx, cin, W, 9, t, nt, 1, nullptr, out + x, spx, cout, relu);
  for (; x < w; ++x) one(x);
}
#else
inline bool cpu_has_avx2() { return false; }
inline void ai_conv_row(int, int, float*, const KArgs&) {}
#endif
}  // namespace nr
