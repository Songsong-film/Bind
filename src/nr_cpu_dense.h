// nr_cpu_dense.h - CPU 백엔드의 세밀한 모션(k_dense)이 되풀이하는 비용 계산(nr_dcost)의 벡터 구현. nr_kernels.h 가 NR_HOST_DCOST 가 정의된 곳(nr_cpu.cpp)에서만 부른다
// 공용 함수와 같은 식, 같은 더하기 순서이고 FMA 를 쓰지 않아 결과가 비트까지 같다. 표본이 타일 밖으로 나가면 false 를 돌려주고 공용 함수가 계산한다
#pragma once
#include <cmath>
#include <cstdlib>
#include "nr_cpu_ai.h"   // cpu_has_avx2
namespace nr {
#ifdef NR_CPU_AI_AVX2
#ifdef _MSC_VER
#define NR_AVX2_DN
#else
#define NR_AVX2_DN __attribute__((target("avx2")))
#endif
inline bool cpu_dense_on() { static const bool v = cpu_has_avx2() && !std::getenv("BIND_NO_AVX2"); return v; }
#define NR_HOST_DCOST(...) (nr::cpu_dense_on() && nr::dcost_avx2(__VA_ARGS__))
// 한 행에서 2 화소 간격의 표본 넷
NR_AVX2_DN inline __m128 every2(const float* p) { return _mm_shuffle_ps(_mm_loadu_ps(p), _mm_loadu_ps(p + 4), _MM_SHUFFLE(2, 0, 2, 0)); }
NR_AVX2_DN inline bool dcost_avx2(const float* cp, const float* n, int w, int h, int X, int Y, float vx, float vy, float fo, float lim, float* res) {
  const float fxl = std::floor(vx), fyl = std::floor(vy); const int bx = X - 2 + (int)fxl, by = Y - 2 + (int)fyl;
  if (bx < 1 || by < 1 || bx + 12 >= w || by + 11 >= h) return false;                    // 읽는 범위 [bx - 1, bx + 10] x [by - 1, by + 9] 가 모두 타일 안
  const int ix = (int)std::floor(vx + 0.5f), iy = (int)std::floor(vy + 0.5f); const bool whole = std::fabs(vx - (float)ix) + std::fabs(vy - (float)iy) < 1e-3f;
  const __m128 one = _mm_set1_ps(1.0f), F = _mm_set1_ps(fo); float s = 0.0f;
  for (int j = 0; j < 8 && s <= lim; ++j) {
    const int u = X + (j & 1) - 2, t = Y + j - 2; __m128 v;
    if (whole) v = every2(n + (ptrdiff_t)(t + iy) * w + u + ix);
    else {
      const __m128 fX = _mm_add_ps(_mm_cvtepi32_ps(_mm_add_epi32(_mm_set1_epi32(u), _mm_setr_epi32(0, 2, 4, 6))), _mm_set1_ps(vx)), fl = _mm_floor_ps(fX); const float fY = (float)t + vy, y0 = std::floor(fY);
      const __m128i xi = _mm_cvttps_epi32(fl); const int x0 = _mm_cvtsi128_si32(xi);
      if (_mm_movemask_epi8(_mm_cmpeq_epi32(xi, _mm_add_epi32(_mm_set1_epi32(x0), _mm_setr_epi32(0, 2, 4, 6)))) != 0xffff) return false;   // 반올림으로 칸이 갈린 드문 경우
      const float fy = fY - y0; const float* p = n + (ptrdiff_t)(int)y0 * w + x0; const __m128 fx = _mm_sub_ps(fX, _mm_cvtepi32_ps(xi)), ex = _mm_sub_ps(one, fx);
      const __m128 a = _mm_add_ps(_mm_mul_ps(ex, every2(p)), _mm_mul_ps(fx, every2(p + 1))), b = _mm_add_ps(_mm_mul_ps(ex, every2(p + w)), _mm_mul_ps(fx, every2(p + w + 1)));
      v = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(1.0f - fy), a), _mm_mul_ps(_mm_set1_ps(fy), b));
    }
    v = _mm_sub_ps(_mm_add_ps(v, F), _mm_loadu_ps(cp + 4 * j)); alignas(16) float d[4]; _mm_store_ps(d, _mm_mul_ps(v, v));
    s += d[0]; s += d[1]; s += d[2]; s += d[3];
  }
  *res = s * (1.0f / 32.0f); return true;
}
#endif
}  // namespace nr
