// nr_cpu_rows.h - CPU 백엔드의 웨이블릿 단계(k_blur, k_shrink)와 공간 필터(k_nlm)를 한 행에 8 화소씩 계산하는 AVX2 구현
// 세밀한 모션이 프레임마다 이 둘을 되풀이해 렌더 시간에서 큰 몫을 차지한다. 공용 커널과 같은 식, 같은 순서이고 FMA 를 쓰지 않아 결과가 비트까지 같다 (tests/nr_region_test.cpp 가 검사).
// 타일 가장자리(이웃이 타일 밖인 화소)와 샤프닝은 공용 커널로 계산한다. AVX2 가 없는 CPU 와 ARM 은 공용 커널만 쓴다.
#pragma once
#include <algorithm>
#include "nr_cpu_ai.h"   // cpu_has_avx2
namespace nr {
typedef void (*KRowPx)(int, int, float*, const char*, const char*, char*, const KArgs&);
#ifdef NR_CPU_AI_AVX2
#ifdef _MSC_VER
#define NR_AVX2_ONLY
#else
#define NR_AVX2_ONLY __attribute__((target("avx2")))
#endif
struct RowGeom { int w, h, px, x0, x1, y; };   // 타일 크기, 이 행에서 계산할 화소 [x0, x1), 행 번호
inline RowGeom row_geom(const KArgs& a, int y) { const int lo = (int)a.f[F_LOFS]; RowGeom g; g.w = a.i[I_EW]; g.h = a.i[I_EH]; g.px = g.w * g.h; g.x0 = lo & 4095; g.x1 = std::min(g.w, g.x0 + a.i[I_W]); g.y = y + (lo >> 12); return g; }

NR_AVX2_ONLY inline void blur_row(int y, float* ar, const KArgs& a, KRowPx px) {
  const RowGeom g = row_geom(a, y); const int st = a.i[I_STEP], nch = a.i[I_NCH] > 0 ? a.i[I_NCH] : 3; const bool hor = a.i[I_RAD] != 0, det = a.i[I_HASB] != 0;
  int b = hor ? std::max(g.x0, 2 * st) : g.x0, e = hor ? std::min(g.x1, g.w - 2 * st) : g.x1; e = b + std::max(0, e - b) / 8 * 8;
  auto cy = [&](int v) { return (ptrdiff_t)std::max(0, std::min(g.h - 1, v)) * g.w; };
  const __m256 k6 = _mm256_set1_ps(6.f), k4 = _mm256_set1_ps(4.f), k16 = _mm256_set1_ps(1.f / 16.f);
  for (int c = 0; c < nch; ++c) {
    const ptrdiff_t off = (ptrdiff_t)c * g.px; const float* p = ar + a.i[I_A] + off, * r = p + (ptrdiff_t)g.y * g.w;
    const float* m2 = hor ? r - 2 * st : p + cy(g.y - 2 * st), * m1 = hor ? r - st : p + cy(g.y - st), * p1 = hor ? r + st : p + cy(g.y + st), * p2 = hor ? r + 2 * st : p + cy(g.y + 2 * st);
    float* o = ar + a.i[I_B] + off + (ptrdiff_t)g.y * g.w, * d = det ? ar + a.i[I_C] + off + (ptrdiff_t)g.y * g.w : nullptr; const float* l = det ? ar + a.i[I_L] + off + (ptrdiff_t)g.y * g.w : nullptr;
    for (int x = b; x < e; x += 8) {
      __m256 v = _mm256_add_ps(_mm256_mul_ps(k6, _mm256_loadu_ps(r + x)), _mm256_mul_ps(k4, _mm256_add_ps(_mm256_loadu_ps(m1 + x), _mm256_loadu_ps(p1 + x))));
      v = _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(v, _mm256_loadu_ps(m2 + x)), _mm256_loadu_ps(p2 + x)), k16);
      _mm256_storeu_ps(o + x, v); if (det) _mm256_storeu_ps(d + x, _mm256_sub_ps(_mm256_loadu_ps(l + x), v));
    }
  }
  for (int x = g.x0; x < g.x1; ++x) { if (x == b && e > b) x = e; if (x < g.x1) px(x - g.x0, y, ar, nullptr, nullptr, nullptr, a); }
}

// nr_curve2: 8점 꺾은선
NR_AVX2_ONLY inline __m256 curve8(const float* cv, __m256 ln) {
  __m256 t = _mm256_mul_ps(_mm256_min_ps(_mm256_max_ps(ln, _mm256_setzero_ps()), _mm256_set1_ps(1.f)), _mm256_set1_ps(7.f));
  const __m256i i = _mm256_min_epi32(_mm256_cvttps_epi32(t), _mm256_set1_epi32(6)); const __m256 fr = _mm256_sub_ps(t, _mm256_cvtepi32_ps(i)), c = _mm256_loadu_ps(cv);
  return _mm256_add_ps(_mm256_mul_ps(_mm256_permutevar8x32_ps(c, i), _mm256_sub_ps(_mm256_set1_ps(1.f), fr)), _mm256_mul_ps(_mm256_permutevar8x32_ps(c, _mm256_add_epi32(i, _mm256_set1_epi32(1))), fr));
}
NR_AVX2_ONLY inline void shrink_row(int y, float* ar, const KArgs& a, KRowPx px) {
  const RowGeom g = row_geom(a, y); const int rad = a.i[I_RAD], st = a.i[I_STEP] > 0 ? a.i[I_STEP] : 1, reach = rad * st, side = 2 * rad + 1;
  int b = std::max(g.x0, reach), e = std::min(g.x1, g.w - reach); e = b + std::max(0, e - b) / 8 * 8;
  if (a.f[F_SH] > 0.f || a.f[F_SH + 1] > 0.f || a.f[F_SH + 2] > 0.f || rad > 2) e = b;
  const ptrdiff_t row = (ptrdiff_t)g.y * g.w; const float* L = ar + a.i[I_L] + row, * G = a.i[I_G] > 0 ? ar + a.i[I_G] + row : nullptr, * S = a.i[I_S] > 0 ? ar + a.i[I_S] + row : nullptr;
  const __m256 one = _mm256_set1_ps(1.f), zero = _mm256_setzero_ps(), num = _mm256_set1_ps((float)(side * side)), tiny = _mm256_set1_ps(1e-20f);
  for (int c = 0; c < 3 && e > b; ++c) {
    const ptrdiff_t off = (ptrdiff_t)c * g.px; const float* D = ar + a.i[I_A] + off, * rp[5]; for (int j = 0; j < side; ++j) rp[j] = D + (ptrdiff_t)std::max(0, std::min(g.h - 1, g.y + (j - rad) * st)) * g.w;
    float* o = ar + a.i[I_B] + off + row; const float* low = a.i[I_HASB] ? ar + a.i[I_L] + off + row : nullptr; const bool first = a.i[I_FIRST] != 0;
    const __m256 t0 = _mm256_set1_ps(a.f[F_T0 + c]), ia = _mm256_set1_ps(1.f - a.f[F_AMT + c]), kd = _mm256_set1_ps(a.f[F_DETAIL]); const float* cv = a.f + (c == 0 ? F_CURVE : F_CURVEC);
    for (int x = b; x < e; x += 8) {
      __m256 E = zero; for (int j = 0; j < side; ++j) for (int k = -rad; k <= rad; ++k) { const __m256 v = _mm256_loadu_ps(rp[j] + x + k * st); E = _mm256_add_ps(E, _mm256_mul_ps(v, v)); }
      E = _mm256_div_ps(E, num);
      const __m256 sc = curve8(cv, _mm256_mul_ps(_mm256_loadu_ps(L + x), _mm256_set1_ps(0.57735027f)));
      const __m256 T = _mm256_mul_ps(_mm256_mul_ps(t0, G ? _mm256_loadu_ps(G + x) : one), sc);
      __m256 gw = _mm256_and_ps(_mm256_cmp_ps(E, tiny, _CMP_GT_OQ), _mm256_div_ps(_mm256_max_ps(_mm256_sub_ps(E, _mm256_mul_ps(T, T)), zero), E));
      gw = _mm256_add_ps(gw, _mm256_mul_ps(_mm256_sub_ps(one, gw), S ? _mm256_mul_ps(kd, _mm256_loadu_ps(S + x)) : zero));
      __m256 v = _mm256_mul_ps(_mm256_loadu_ps(D + row + x), _mm256_add_ps(gw, _mm256_mul_ps(ia, _mm256_sub_ps(one, gw))));
      v = _mm256_add_ps(first ? zero : _mm256_loadu_ps(o + x), v); if (low) v = _mm256_add_ps(v, _mm256_loadu_ps(low + x));
      _mm256_storeu_ps(o + x, v);
    }
  }
  for (int x = g.x0; x < g.x1; ++x) { if (x == b && e > b) x = e; if (x < g.x1) px(x - g.x0, y, ar, nullptr, nullptr, nullptr, a); }
}
// k_nlm 의 본 패스(I_FIRST = 0): 화소 넷 묶음의 5x5 패치 거리를 8 화소 폭 읽기 다섯 번으로 구한다. 지수 함수는 공용 커널과 같은 expf 를 그대로 쓴다. 이웃이 타일 밖으로 나가는 묶음은 공용 커널로
NR_AVX2_ONLY inline void nlm_row(int y, float* ar, const KArgs& a, KRowPx pxf) {
  static_assert(NR_NLW == 4, "nlm_row filters 4 pixels at a time");
  const int lo = (int)a.f[F_LOFS], gx0 = lo & 4095, gw = a.i[I_W], Y = y + (lo >> 12), w = a.i[I_EW], h = a.i[I_EH], R = a.i[I_RAD]; const ptrdiff_t px = (ptrdiff_t)w * h;
  if (a.i[I_FIRST]) { for (int x = 0; x < gw; ++x) pxf(x, y, ar, nullptr, nullptr, nullptr, a); return; }
  const float* T = ar + a.i[I_A], * Q = ar + a.i[I_C], * Gd = a.i[I_GUIDE] > 0 ? ar + a.i[I_GUIDE] : nullptr, * G = ar + a.i[I_G], * S = ar + a.i[I_S]; float* O = ar + a.i[I_B]; const float cW = a.f[F_NCW];
  auto rowp = [&](int v) { return (ptrdiff_t)std::max(0, std::min(h - 1, v)) * w; };
  const __m128 z = _mm_setzero_ps(), gh = _mm_set1_ps(a.f[F_GH]), nct = _mm_set1_ps(a.f[F_NCT]), k25 = _mm_set1_ps(1.0f / 25.0f);
  for (int x = 0; x < gw; ++x) {
    const int x0 = (gx0 + x) * 4; if (x0 - 2 - R < 0 || x0 + 5 + R >= w) { pxf(x, y, ar, nullptr, nullptr, nullptr, a); continue; }
    const ptrdiff_t i = (ptrdiff_t)Y * w + x0; __m256 cp[5]; for (int j = 0; j < 5; ++j) cp[j] = _mm256_loadu_ps(T + rowp(Y + j - 2) + x0 - 2);
    alignas(16) float inv[4], hh[4], gt[4], ic1[4], ic2[4];
    for (int k = 0; k < 4; ++k) {
      const float g = G[i + k], ln = T[i + k] * 0.57735027f, sc = NR_CURVE_AT(ln), scC = NR_CURVEC_AT(ln), sig = a.f[F_SIGY] * g * sc, g2 = 1.0f / fmaxf(g * g * scC * scC, 1e-12f);
      inv[k] = 1.0f / fmaxf(sig * sig, 1e-12f); ic1[k] = a.f[F_INV + 1] * g2; ic2[k] = a.f[F_INV + 2] * g2; gt[k] = a.f[F_DETAIL] * S[i + k]; hh[k] = a.f[F_NLMH] * (1.0f + 2.0f * gt[k]);
    }
    const __m128 vi = _mm_load_ps(inv), vh = _mm_load_ps(hh), v1 = _mm_load_ps(ic1), v2 = _mm_load_ps(ic2), q1 = cW > 0.0f ? _mm_loadu_ps(Q + i) : z, q2 = cW > 0.0f ? _mm_loadu_ps(Q + px + i) : z, gd = Gd ? _mm_loadu_ps(Gd + i) : z;
    __m128 a0 = z, a1 = z, a2 = z, ws = z, wm = z, wsc = z, wmc = z;
    for (int dy = -R; dy <= R; ++dy) {
      const float* r[5]; for (int j = 0; j < 5; ++j) r[j] = T + rowp(Y + dy + j - 2) + x0 - 2;
      const ptrdiff_t yy = rowp(Y + dy);
      for (int dx = -R; dx <= R; ++dx) {
        if (dx == 0 && dy == 0) continue;
        __m256 s = _mm256_setzero_ps(); for (int j = 0; j < 5; ++j) { const __m256 d = _mm256_sub_ps(cp[j], _mm256_loadu_ps(r[j] + dx)); s = _mm256_add_ps(s, _mm256_mul_ps(d, d)); }
        alignas(32) float col[8]; _mm256_store_ps(col, s); const int ring = std::min(8, std::max(std::abs(dx), std::abs(dy))); const ptrdiff_t j2 = yy + x0 + dx;
        __m128 D = _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_load_ps(col), _mm_loadu_ps(col + 1)), _mm_loadu_ps(col + 2)), _mm_loadu_ps(col + 3)), _mm_load_ps(col + 4));
        D = _mm_mul_ps(_mm_mul_ps(D, k25), vi);
        __m128 ex = _mm_mul_ps(_mm_max_ps(_mm_sub_ps(D, _mm_set1_ps(a.f[F_ND0 + ring - 1])), z), vh);
        if (Gd) { const __m128 dg = _mm_sub_ps(gd, _mm_loadu_ps(Gd + j2)); ex = _mm_add_ps(ex, _mm_mul_ps(_mm_max_ps(_mm_sub_ps(_mm_mul_ps(_mm_mul_ps(dg, dg), vi), _mm_set1_ps(2.0f * a.f[F_GD0 + ring - 1])), z), gh)); }
        alignas(16) float e[4], ec[4]; _mm_store_ps(e, ex); for (float& v : e) v = expf(-v);
        const __m128 wt = _mm_load_ps(e); __m128 wc = wt;
        if (cW > 0.0f) {
          const __m128 d1 = _mm_sub_ps(_mm_loadu_ps(Q + j2), q1), d2 = _mm_sub_ps(_mm_loadu_ps(Q + px + j2), q2);
          _mm_store_ps(ec, _mm_max_ps(_mm_sub_ps(_mm_add_ps(_mm_mul_ps(_mm_mul_ps(d1, d1), v1), _mm_mul_ps(_mm_mul_ps(d2, d2), v2)), nct), z)); for (float& v : ec) v = expf(-v * cW);
          wc = _mm_mul_ps(wt, _mm_load_ps(ec));
        }
        a0 = _mm_add_ps(a0, _mm_mul_ps(wt, _mm_loadu_ps(T + j2))); a1 = _mm_add_ps(a1, _mm_mul_ps(wc, _mm_loadu_ps(T + px + j2))); a2 = _mm_add_ps(a2, _mm_mul_ps(wc, _mm_loadu_ps(T + 2 * px + j2)));
        wsc = _mm_add_ps(wsc, wc); wmc = _mm_max_ps(wmc, wc); ws = _mm_add_ps(ws, wt); wm = _mm_max_ps(wm, wt);
      }
    }
    alignas(16) float A0[4], A1[4], A2[4], W0[4], M0[4], W1[4], M1[4]; _mm_store_ps(A0, a0); _mm_store_ps(A1, a1); _mm_store_ps(A2, a2); _mm_store_ps(W0, ws); _mm_store_ps(M0, wm); _mm_store_ps(W1, wsc); _mm_store_ps(M1, wmc);
    for (int k = 0; k < 4; ++k) {
      const float c0 = T[i + k], c1 = T[px + i + k], c2 = T[2 * px + i + k]; float b0 = A0[k] + M0[k] * c0, b1 = A1[k] + M1[k] * c1, b2 = A2[k] + M1[k] * c2, s0 = W0[k] + M0[k], s1 = W1[k] + M1[k];
      if (s0 < 1e-12f) { b0 = c0; s0 = 1.0f; }
      if (s1 < 1e-12f) { b1 = c1; b2 = c2; s1 = 1.0f; }
      const float ka = 1.0f - gt[k]; O[i + k] = c0 + ka * a.f[F_AMT] * (b0 / s0 - c0); O[px + i + k] = c1 + ka * a.f[F_AMT + 1] * (b1 / s1 - c1); O[2 * px + i + k] = c2 + ka * a.f[F_AMT + 2] * (b2 / s1 - c2);
    }
  }
}
#else
inline void nlm_row(int, float*, const KArgs&, KRowPx) {}
inline void blur_row(int, float*, const KArgs&, KRowPx) {}
inline void shrink_row(int, float*, const KArgs&, KRowPx) {}
#endif
}  // namespace nr
