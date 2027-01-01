/* nr_kernels.h - single-source kernels. Compiled as: C++ (CPU reference/fallback), CUDA, OpenCL C, Metal (MSL).
   Keep this file ASCII-only and within the C subset shared by all four. */
#ifndef NR_KERNELS_H
#define NR_KERNELS_H

#if defined(__OPENCL_VERSION__)
  #define GP __global
  #define PV
  #define NR_FN static inline
  #define NR_KERNEL(name) __kernel void name(__global float* arena, __global const char* sC, __global const char* sF, __global char* dst, KArgs a)
  #define NR_BEGIN { int x = (int)get_global_id(0); int y = (int)get_global_id(1);
  #define fabsf(v) fabs(v)
  #define sqrtf(v) sqrt(v)
  #define expf(v) exp(v)
  #define logf(v) log(v)
  #define floorf(v) floor(v)
  #define sinf(v) sin(v)
  #define cosf(v) cos(v)
  #define fminf(p, q) fmin(p, q)
  #define fmaxf(p, q) fmax(p, q)
  #define NR_F2U(v) as_uint(v)
  typedef long nr_i64;
#elif defined(__METAL_VERSION__)
  #define GP device
  #define PV thread
  #define NR_FN inline
  #define NR_KERNEL(name) kernel void name(device float* arena [[buffer(0)]], device const char* sC [[buffer(1)]], device const char* sF [[buffer(2)]], device char* dst [[buffer(3)]], constant KArgs& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]])
  #define NR_BEGIN { int x = (int)gid.x; int y = (int)gid.y;
  #define fabsf(v) fabs(v)
  #define sqrtf(v) sqrt(v)
  #define expf(v) exp(v)
  #define logf(v) log(v)
  #define floorf(v) floor(v)
  #define sinf(v) sin(v)
  #define cosf(v) cos(v)
  #define fminf(p, q) fmin(p, q)
  #define fmaxf(p, q) fmax(p, q)
  #define NR_F2U(v) as_type<uint>(v)
  typedef long nr_i64;
#else
  #include <math.h>
  #include <stdlib.h>
  #include <string.h>
  #include "nr_kargs.h"
  #define GP
  #define PV
  typedef long long nr_i64;
  #if defined(__CUDACC__)
    #define NR_FN __device__ __forceinline__
    #define NR_F2U(v) __float_as_uint(v)
    #define NR_KERNEL(name) extern "C" __global__ void name(float* arena, const char* sC, const char* sF, char* dst, KArgs a)
    #define NR_BEGIN { int x = blockIdx.x * blockDim.x + threadIdx.x; int y = blockIdx.y * blockDim.y + threadIdx.y;
  #else
    #define NR_FN static inline
    static inline unsigned nr_f2u_host(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
    #define NR_F2U(v) nr_f2u_host(v)
    #define NR_KERNEL(name) static void name(int x, int y, float* arena, const char* sC, const char* sF, char* dst, const KArgs& a)
    #define NR_BEGIN {
  #endif
#endif
#define NR_END }
#define NR_IABS(v) ((v) < 0 ? -(v) : (v))
#define NR_GUARD if (x >= a.i[I_W] || y >= a.i[I_H]) return;
#define NR_OFS { int lo_ = (int)a.f[F_LOFS]; x += lo_ & 4095; y += lo_ >> 12; }   /* after NR_GUARD: the launch covers a part of the grid */

NR_FN int nr_clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
/* NaN / Inf in a source pixel (a host node can produce them) would poison every statistic and spread over the whole frame: read them as 0.
   Tests the exponent bits, so it also holds where the compiler assumes finite math (Metal fast-math). Finite values pass through unchanged. */
NR_FN float nr_fin(float x) { return (NR_F2U(x) & 0x7f800000u) == 0x7f800000u ? 0.0f : x; }
NR_FN float nr_vf(float x, int mode) { x = nr_fin(x); if (mode == 0) return x; return x >= 0.0f ? sqrtf(x + 0.00390625f) - 0.0625f : x * 8.0f; }
NR_FN float nr_vi(float y, int mode) { if (mode == 0) return y; return y >= 0.0f ? (y + 0.0625f) * (y + 0.0625f) - 0.00390625f : y * 0.125f; }
/* orthonormal opponent transform: white noise variance is preserved */
NR_FN void nr_rgb2ycc(float r, float g, float b, PV float* y, PV float* c1, PV float* c2) {
  *y = (r + g + b) * 0.57735027f; *c1 = (r - b) * 0.70710678f; *c2 = (r - 2.0f * g + b) * 0.40824829f;
}
NR_FN void nr_ycc2rgb(float y, float c1, float c2, PV float* r, PV float* g, PV float* b) {
  *r = y * 0.57735027f + c1 * 0.70710678f + c2 * 0.40824829f;
  *g = y * 0.57735027f - c2 * 0.81649658f;
  *b = y * 0.57735027f - c1 * 0.70710678f + c2 * 0.40824829f;
}
NR_FN GP const float* nr_px(GP const char* base, int rb, int x1, int y1, int x2, int y2, int gx, int gy) {
  gx = nr_clampi(gx, x1, x2 - 1); gy = nr_clampi(gy, y1, y2 - 1);
  return (GP const float*)(base + (nr_i64)(gy - y1) * (nr_i64)rb) + 4 * (gx - x1);
}
NR_FN float nr_at(GP const float* p, int w, int h, int x, int y) { return p[nr_clampi(y, 0, h - 1) * w + nr_clampi(x, 0, w - 1)]; }
#define SRCC_PX(gx, gy) nr_px(sC, a.i[I_SRC_C + 4], a.i[I_SRC_C], a.i[I_SRC_C + 1], a.i[I_SRC_C + 2], a.i[I_SRC_C + 3], gx, gy)
#define SRCF_PX(gx, gy) nr_px(sF, a.i[I_SRC_F + 4], a.i[I_SRC_F], a.i[I_SRC_F + 1], a.i[I_SRC_F + 2], a.i[I_SRC_F + 3], gx, gy)

/* brightness dependent noise scale: piecewise linear over luma 0..1 (8 points) */
#define NR_CURVE_AT(ln) nr_curve2(a.f[F_CURVE], a.f[F_CURVE+1], a.f[F_CURVE+2], a.f[F_CURVE+3], a.f[F_CURVE+4], a.f[F_CURVE+5], a.f[F_CURVE+6], a.f[F_CURVE+7], ln)
#define NR_CURVEC_AT(ln) nr_curve2(a.f[F_CURVEC], a.f[F_CURVEC+1], a.f[F_CURVEC+2], a.f[F_CURVEC+3], a.f[F_CURVEC+4], a.f[F_CURVEC+5], a.f[F_CURVEC+6], a.f[F_CURVEC+7], ln)   /* chroma: its own curve */
NR_FN float nr_curve2(float c0, float c1, float c2, float c3, float c4, float c5, float c6, float c7, float ln) {
  float t = ln < 0.0f ? 0.0f : (ln > 1.0f ? 1.0f : ln); t *= 7.0f;
  int i = (int)t; if (i > 6) i = 6; float fr = t - (float)i;
  float lo = i == 0 ? c0 : i == 1 ? c1 : i == 2 ? c2 : i == 3 ? c3 : i == 4 ? c4 : i == 5 ? c5 : c6;
  float hi = i == 0 ? c1 : i == 1 ? c2 : i == 2 ? c3 : i == 3 ? c4 : i == 4 ? c5 : i == 5 ? c6 : c7;
  return lo * (1.0f - fr) + hi * fr;
}

/* ---- 1) load one source frame into YCC planes (group I_A) */
NR_KERNEL(k_load) NR_BEGIN NR_GUARD
  int ew = a.i[I_EW], px = ew * a.i[I_EH], mode = a.i[I_MODE], i = y * ew + x;
  GP const float* p = SRCF_PX(a.i[I_GX0] + x, a.i[I_GY0] + y);
  float yy, c1, c2; nr_rgb2ycc(nr_vf(p[0], mode), nr_vf(p[1], mode), nr_vf(p[2], mode), &yy, &c1, &c2);
  GP float* A = arena + a.i[I_A]; A[i] = yy; A[px + i] = c1; A[2 * px + i] = c2;
NR_END

/* ---- 2) frame statistics: one thread per sample row. Partial sums of d and d^2 (frame - center) for the flicker/use decision, and two
        histograms of the temporal patch distance at the samples (zero offset): the raw 3x3 distance and the guide (once blurred luma) distance,
        computed exactly like k_temporal does. They measure how far the real frame-to-frame distance runs from the noise model.
        Where the picture moves, the distance at the same position is motion, not noise (it used to drive the noise scale into its limit, which let
        frames that do not line up through every match test). So a run of samples that differs beyond noise first looks for the shift of its
        surroundings (NR_STB x NR_STB cells) and measures there. The shift is kept only when it is clearly better than none. */
NR_FN int nr_hbin(float D) {
  int b = 0; float t = 0.0625f * 1.41421356f;     /* bin b: [0.0625 * 2^(b/2), 0.0625 * 2^((b+1)/2)), bin 0 also below, last bin also above */
  while (b < NR_HBINS - 1 && D >= t) { t *= 1.41421356f; ++b; }
  return b;
}
#define NR_STB 8        /* block compared, in cells of 4 px (8 px above 2560 px picture width) */
#define NR_STR 8        /* largest shift, in cells */
#define NR_STS (NR_STB + 2 * NR_STR)
#define NR_STN 128      /* pixels compared in the fine step (16 x 8) */
#define NR_STKEEP 0.7f  /* a shift must bring the difference below this x that of no shift */
/* Two passes. I_FIRST = 1: a thread per run of NR_STRUN px in every 2nd sample row: patch distances -> histogram bins of each sample, packed into two floats at I_C.
   I_FIRST = 0: a thread per sample row: sums, and the histograms counted from those bins. A single pass per row left a GPU waiting for a few hundred very long threads. */
NR_KERNEL(k_stats) NR_BEGIN NR_GUARD
  int stride = a.i[I_STRIDE], cols = a.i[I_COLS], mode = a.i[I_MODE], ncode = ((cols + 1) >> 1) * 2;
  if (a.i[I_FIRST] == 0) {
    float s[6]; for (int k = 0; k < 6; ++k) s[k] = 0.0f;
    float hr[NR_HBINS], hg[NR_HBINS], hc[NR_HBINS], hf[NR_HBINS], ha[NR_HBINS]; for (int k = 0; k < NR_HBINS; ++k) { hr[k] = 0.0f; hg[k] = 0.0f; hc[k] = 0.0f; hf[k] = 0.0f; ha[k] = 0.0f; }
    int gy = a.i[I_SRC_C + 1] + y * stride;
    for (int ci = 0; ci < cols; ++ci) {
      int gx = a.i[I_SRC_C] + ci * stride;
      GP const float* p = SRCC_PX(gx, gy); GP const float* q = SRCF_PX(gx, gy);
      float c[3], v[3];
      nr_rgb2ycc(nr_vf(p[0], mode), nr_vf(p[1], mode), nr_vf(p[2], mode), &c[0], &c[1], &c[2]);
      nr_rgb2ycc(nr_vf(q[0], mode), nr_vf(q[1], mode), nr_vf(q[2], mode), &v[0], &v[1], &v[2]);
      for (int k = 0; k < 3; ++k) { float d = v[k] - c[k]; s[k] += d; s[3 + k] += d * d; }
    }
    if (a.f[F_SCMAX] > 0.0f && (y & 1) == 0) {            /* a quarter of the sample grid is plenty for a quantile (every 2nd row, every 2nd column) */
      GP const float* z = arena + a.i[I_C] + (y >> 1) * ncode;
      for (int q = 0; q < ncode; q += 2) {
        int u = (int)z[q], v = (int)z[q + 1];
        hr[u & 31] += 1.0f; ha[(u >> 5) & 31] += 1.0f; hg[u >> 10] += 1.0f; if (v > 0) { hc[(v - 1) & 31] += 1.0f; hf[(v - 1) >> 5] += 1.0f; }
      }
    }
    GP float* o = arena + a.i[I_STAT] + y * NR_STATROW; for (int k = 0; k < 6; ++k) o[k] = s[k];
    for (int k = 0; k < NR_HBINS; ++k) { o[6 + k] = hr[k]; o[6 + NR_HBINS + k] = hg[k]; o[6 + 2 * NR_HBINS + k] = hc[k]; o[6 + 3 * NR_HBINS + k] = hf[k]; o[6 + 4 * NR_HBINS + k] = ha[k]; }
    return;
  }
  /* patch distances of one run of samples (at most 16), which share one shift */
  int run = NR_STATRUN(stride), c0 = x * run, gy = a.i[I_SRC_C + 1] + y * 2 * stride; GP float* z = arena + a.i[I_C] + y * ncode + c0;
  int cell = a.i[I_SRC_C + 2] - a.i[I_SRC_C] > 2560 ? 8 : 4;   /* px */
  int ox = 0, oy = 0, first[16];
  for (int pass = 0; pass < 2; ++pass) {
    int bin[16][4], n = 0, moved = 0;                   /* histogram bins of D, DG, ownC, ownF (-1 = not counted) */
    for (int ci = c0; ci < cols && ci < c0 + run; ci += 2) {
      int gx = a.i[I_SRC_C] + ci * stride;
      float dd[7][7][3];                                  /* frame - center over a 7x7 window (3x3 patch of the 5x5 blurred guide) */
      float yc9[9], yf9[9];                               /* luma of each frame on the centre 3x3: its own high-pass energy measures the frame's noise level */
      for (int j = 0; j < 7; ++j) for (int i = 0; i < 7; ++i) {
        GP const float* pc = SRCC_PX(gx + i - 3, gy + j - 3); GP const float* pf = SRCF_PX(gx + i - 3 + ox, gy + j - 3 + oy); float u[3], w[3];
        nr_rgb2ycc(nr_vf(pc[0], mode), nr_vf(pc[1], mode), nr_vf(pc[2], mode), &u[0], &u[1], &u[2]);
        nr_rgb2ycc(nr_vf(pf[0], mode), nr_vf(pf[1], mode), nr_vf(pf[2], mode), &w[0], &w[1], &w[2]);
        for (int k = 0; k < 3; ++k) dd[j][i][k] = w[k] - u[k];
        if (j >= 2 && j <= 4 && i >= 2 && i <= 4) { yc9[(j - 2) * 3 + i - 2] = u[0]; yf9[(j - 2) * 3 + i - 2] = w[0]; }
      }
      float dc = yc9[4]; float sc = NR_CURVE_AT(dc * 0.57735027f); float is2 = 1.0f / (sc * sc), lf = a.f[F_LF];
      float scC = NR_CURVEC_AT(dc * 0.57735027f), isC2 = 1.0f / (scC * scC);
      float own, ownC, ownF;
      {                                                   /* own noise: 3x3 luma variance of each frame (quiet pixels set the low quantile) */
        float mc = 0.0f, mf = 0.0f; for (int k = 0; k < 9; ++k) { mc += yc9[k]; mf += yf9[k]; } mc *= (1.0f / 9.0f); mf *= (1.0f / 9.0f);
        float ec = 0.0f, ef = 0.0f; for (int k = 0; k < 9; ++k) { float e = yc9[k] - mc, q = yf9[k] - mf; ec += e * e; ef += q * q; }
        own = (1.0f / 9.0f) * a.f[F_INV] * is2; ownC = ec * own; ownF = ef * own;
      }
      float D = 0.0f;
      for (int ch = 0; ch < 3; ++ch) {                    /* raw patch: centre 3x3 of the window */
        float m = 0.0f; for (int j = 2; j <= 4; ++j) for (int i = 2; i <= 4; ++i) m += dd[j][i][ch]; m *= (1.0f / 9.0f);
        float e2 = 0.0f; for (int j = 2; j <= 4; ++j) for (int i = 2; i <= 4; ++i) { float e = dd[j][i][ch] - lf * m; e2 += e * e; }
        D += (ch == 0 ? 0.5f : 0.25f) * e2 * (1.0f / 9.0f) * a.f[F_INV + ch] * (ch == 0 ? is2 : isC2);
      }
      const float k5[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
      float gd[9]; float gm = 0.0f;
      for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) {
        float acc = 0.0f; for (int jj = 0; jj < 5; ++jj) for (int ii = 0; ii < 5; ++ii) acc += k5[jj] * k5[ii] * dd[j + jj][i + ii][0];
        gd[j * 3 + i] = acc; gm += acc;
      }
      gm *= (1.0f / 9.0f); float g2 = 0.0f; for (int k = 0; k < 9; ++k) { float e = gd[k] - lf * gm; g2 += e * e; }
      float DG = g2 * (1.0f / 9.0f) * a.f[F_INV] * is2;
      int same = DG < a.f[F_FWDG];                        /* own noise only where both frames show the same content (no motion, no blur change) */
      if (!same) moved = 1;
      bin[n][0] = nr_hbin(D); bin[n][1] = nr_hbin(DG); bin[n][2] = same ? nr_hbin(ownC) : -1; bin[n][3] = same ? nr_hbin(ownF) : -1; ++n;
    }
    if (pass == 0) {
      for (int k = 0; k < n; ++k) first[k] = bin[k][1];
      if (moved) {                                      /* shift of the surroundings: cell means first, then single pixels; a brightness offset does not count */
        int cx = a.i[I_SRC_C] + (c0 + n - 1) * stride, bx = 0, by = 0; float z = 0.0f, best = 1e30f;
        float C[NR_STB * NR_STB], F[NR_STS * NR_STS];
        for (int j = 0; j < NR_STS; ++j) for (int i = 0; i < NR_STS; ++i) {
          int X = cx + (i - NR_STS / 2) * cell, Y = gy + (j - NR_STS / 2) * cell, u = i - NR_STR, w = j - NR_STR, in = u >= 0 && u < NR_STB && w >= 0 && w < NR_STB;
          float t = 0.0f, tc = 0.0f;
          for (int q = 0; q < 8; ++q) {                 /* 8 pixels of the cell */
            int px = X + (q & 3) * cell / 4, py = Y + ((q >> 2) * 2 + (q & 1)) * cell / 4;
            GP const float* pf = SRCF_PX(px, py); t += nr_vf(pf[0], mode) + nr_vf(pf[1], mode) + nr_vf(pf[2], mode);
            if (in) { GP const float* pc = SRCC_PX(px, py); tc += nr_vf(pc[0], mode) + nr_vf(pc[1], mode) + nr_vf(pc[2], mode); }
          }
          F[j * NR_STS + i] = t; if (in) C[w * NR_STB + u] = tc;
        }
        for (int sy = 0; sy <= 2 * NR_STR; ++sy) for (int sx = 0; sx <= 2 * NR_STR; ++sx) {
          float e = 0.0f, m = 0.0f; for (int j = 0; j < NR_STB; ++j) for (int i = 0; i < NR_STB; ++i) { float d = F[(j + sy) * NR_STS + i + sx] - C[j * NR_STB + i]; e += d * d; m += d; }
          e -= m * m * (1.0f / (float)(NR_STB * NR_STB));
          if (sx == NR_STR && sy == NR_STR) z = e;
          if (e < best) { best = e; bx = (sx - NR_STR) * cell; by = (sy - NR_STR) * cell; }
        }
        if (best > NR_STKEEP * z) { bx = 0; by = 0; }
        int r = cell / 2 + 1, side = 2 * r + 1, sx0 = bx, sy0 = by; best = 1e30f; z = 0.0f;
        float cp[NR_STN]; for (int k = 0; k < NR_STN; ++k) { GP const float* pc = SRCC_PX(cx - NR_STB * cell / 2 + ((k & 15) * 2 + ((k >> 4) & 1)) * cell / 4, gy - NR_STB * cell / 2 + (k >> 4) * cell + 1); cp[k] = nr_vf(pc[0], mode) + nr_vf(pc[1], mode) + nr_vf(pc[2], mode); }
        for (int q = -1; q < side * side; ++q) {        /* -1: no shift */
          int sx = q < 0 ? 0 : sx0 + q % side - r, sy = q < 0 ? 0 : sy0 + q / side - r; float e = 0.0f, m = 0.0f;
          for (int k = 0; k < NR_STN; ++k) { GP const float* pf = SRCF_PX(cx - NR_STB * cell / 2 + ((k & 15) * 2 + ((k >> 4) & 1)) * cell / 4 + sx, gy - NR_STB * cell / 2 + (k >> 4) * cell + 1 + sy); float d = nr_vf(pf[0], mode) + nr_vf(pf[1], mode) + nr_vf(pf[2], mode) - cp[k]; e += d * d; m += d; }
          e -= m * m * (1.0f / (float)NR_STN);
          if (q < 0) z = e;
          if (e < best) { best = e; bx = sx; by = sy; }
        }
        if (best < NR_STKEEP * z) { ox = bx; oy = by; }
      }
      if (ox != 0 || oy != 0) continue;
    }
    for (int k = 0; k < n; ++k) { z[2 * k] = (float)(bin[k][0] + 32 * bin[k][1] + 1024 * first[k]); z[2 * k + 1] = bin[k][2] >= 0 ? (float)(1 + bin[k][2] + 32 * bin[k][3]) : 0.0f; }
    break;
  }
NR_END

/* quantile (25%) of a log-binned histogram, interpolated in the log domain */
NR_FN float nr_hq25(PV float* h, float n) {
  float target = 0.25f * n, cum = 0.0f; int b = 0;   /* n = number of histogram samples */
  while (b < NR_HBINS - 1 && cum + h[b] < target) { cum += h[b]; ++b; }
  float fr = h[b] > 0.0f ? (target - cum) / h[b] : 0.5f; fr = fr < 0.0f ? 0.0f : (fr > 1.0f ? 1.0f : fr);
  return 0.0625f * expf(0.34657359f * ((float)b + fr));   /* 0.0625 * 2^((b + fr) / 2) */
}
/* ---- 3) per-frame decision: x = frame index - 1. info[f*STRIDE] = 0 (frame unused) or the measured noise scale of the raw patch distance (>= 1),
        +1..3 = flicker offsets, +4 = noise scale of the guide patch distance */
NR_KERNEL(k_statfin) NR_BEGIN NR_GUARD
  int f = x + 1, rows = a.i[I_ROWS];
  GP const float* st = arena + a.i[I_STAT] + f * rows * NR_STATROW;
  float s1[3], s2[3]; for (int k = 0; k < 3; ++k) { s1[k] = 0.0f; s2[k] = 0.0f; }
  float hr[NR_HBINS], hg[NR_HBINS], hc[NR_HBINS], hf[NR_HBINS], ha[NR_HBINS]; for (int k = 0; k < NR_HBINS; ++k) { hr[k] = 0.0f; hg[k] = 0.0f; hc[k] = 0.0f; hf[k] = 0.0f; ha[k] = 0.0f; }
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < 3; ++k) { s1[k] += st[r * NR_STATROW + k]; s2[k] += st[r * NR_STATROW + 3 + k]; }
    for (int k = 0; k < NR_HBINS; ++k) {
      hr[k] += st[r * NR_STATROW + 6 + k]; hg[k] += st[r * NR_STATROW + 6 + NR_HBINS + k];
      hc[k] += st[r * NR_STATROW + 6 + 2 * NR_HBINS + k]; hf[k] += st[r * NR_STATROW + 6 + 3 * NR_HBINS + k]; ha[k] += st[r * NR_STATROW + 6 + 4 * NR_HBINS + k];
    }
  }
  float n = (float)rows * (float)a.i[I_COLS], dg = 0.0f;
  GP float* info = arena + a.i[I_INFO] + f * NR_INFO_STRIDE;
  for (int k = 0; k < 3; ++k) { float m = s1[k] / n; float v = s2[k] / n - m * m; dg += v * a.f[F_INV + k]; info[1 + k] = -a.f[F_FFLICK] * m; }
  dg /= 3.0f;
  int use = 1; if (dg < 0.02f) use = 0; if (a.i[I_REPEAT] != 0 && dg < 1.0f) use = 0;
  float sr = 1.0f, sg = 1.0f;
  if (a.f[F_SCMAX] > 0.0f) {                              /* real footage: the frame-to-frame patch distance runs above the noise model (non-white, signal dependent noise, sub-pixel drift). The 25% quantile is set by the quiet (flat, static) pixels */
    float hn = 0.0f; for (int k = 0; k < NR_HBINS; ++k) hn += hr[k];
    if (hn > 0.0f) {
      sr = nr_hq25(hr, hn) / a.f[F_TQ]; sg = nr_hq25(ha, hn) / a.f[F_TGQ];
    }
    sr = sr < 1.0f ? 1.0f : (sr > a.f[F_SCMAX] ? a.f[F_SCMAX] : sr); sg = sg < 1.0f ? 1.0f : (sg > a.f[F_SCMAX] ? a.f[F_SCMAX] : sg);
  }
  info[0] = use ? sr : 0.0f; info[4] = sg;
  /* per-frame noise level: some sources carry a different amount of noise in some frames (a camera that every 15th frame keeps twice the
     fine noise, I/P/B frames of a long-GOP codec). The noise power of the frame relative to the centre (ratio of the low quantiles of the
     own 3x3 luma variance) gives the averaging weight power^-F_FWG (inverse variance at 1) and, in k_temporal, the residual noise. */
  float rel = 1.0f, fw = 1.0f;
  if (a.f[F_FWG] > 0.0f && a.f[F_SCMAX] > 0.0f) {
    float hn = 0.0f; for (int k = 0; k < NR_HBINS; ++k) hn += hc[k];
    if (hn > 0.0f) {
      rel = nr_hq25(hf, hn) / nr_hq25(hc, hn); rel = rel < 0.25f ? 0.25f : (rel > 4.0f ? 4.0f : rel);
      fw = expf(-a.f[F_FWG] * logf(rel));
    }
  }
  info[5] = fw; info[6] = rel;
  if (x == 0) {                                           /* the centre row (+5) holds the median relative power over centre + neighbours: the profile describes a typical frame */
    float rv[NR_MAXNB + 1]; int nr = 0; rv[nr++] = 1.0f;
    for (int f2 = 1; f2 <= a.i[I_W] && nr <= NR_MAXNB; ++f2) {
      float r2 = 1.0f;
      if (a.f[F_FWG] > 0.0f && a.f[F_SCMAX] > 0.0f) {
        GP const float* st2 = arena + a.i[I_STAT] + f2 * rows * NR_STATROW; float c2[NR_HBINS], q2[NR_HBINS], hn2 = 0.0f;
        for (int k = 0; k < NR_HBINS; ++k) { c2[k] = 0.0f; q2[k] = 0.0f; }
        for (int r = 0; r < rows; ++r) for (int k = 0; k < NR_HBINS; ++k) { c2[k] += st2[r * NR_STATROW + 6 + 2 * NR_HBINS + k]; q2[k] += st2[r * NR_STATROW + 6 + 3 * NR_HBINS + k]; }
        for (int k = 0; k < NR_HBINS; ++k) hn2 += c2[k];
        if (hn2 > 0.0f) { r2 = nr_hq25(q2, hn2) / nr_hq25(c2, hn2); r2 = r2 < 0.25f ? 0.25f : (r2 > 4.0f ? 4.0f : r2); }
      }
      rv[nr++] = r2;
    }
    for (int k = 1; k < nr; ++k) { float t = rv[k]; int j = k - 1; while (j >= 0 && rv[j] > t) { rv[j + 1] = rv[j]; --j; } rv[j + 1] = t; }
    arena[a.i[I_INFO] + 5] = (nr & 1) ? rv[nr / 2] : 0.5f * (rv[nr / 2 - 1] + rv[nr / 2]);
  }
  /* moving fraction: share of samples whose guide distance at the zero vector is far beyond noise (10x the pure-noise 25% quantile).
     A pan or a moving camera shows it over most of the textured picture; flat areas cannot show motion, so the frame-level number decides for them */
  float hgn = 0.0f, hgm = 0.0f, thr = 10.0f * a.f[F_TGQ];
  for (int k = 0; k < NR_HBINS; ++k) { hgn += hg[k]; if (0.0625f * expf(0.34657359f * (float)k) >= thr) hgm += hg[k]; }
  info[7] = hgn > 0.0f ? hgm / hgn : 0.0f;
NR_END

NR_FN float nr_median(PV float* v, int n) {
  for (int i = 1; i < n; ++i) { float t = v[i]; int j = i - 1; while (j >= 0 && v[j] > t) { v[j + 1] = v[j]; --j; } v[j + 1] = t; }
  return (n & 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}
/* ---- 4) dust and scratches: temporal outlier removal using neighbours at offset 0 */
NR_KERNEL(k_dust) NR_BEGIN NR_GUARD
  int w = a.i[I_EW], px = w * a.i[I_EH], i = y * w + x, nN = a.i[I_NN];
  GP const float* cen = arena + a.i[I_A]; GP const float* nb = arena + a.i[I_NB]; GP const float* info = arena + a.i[I_INFO];
  GP float* out = arena + a.i[I_C];
  float c[3]; c[0] = cen[i]; c[1] = cen[px + i]; c[2] = cen[2 * px + i];
  float med[3]; med[0] = c[0]; med[1] = c[1]; med[2] = c[2];
  float v[NR_MAXNB]; int n = 0, hit = 0;
  for (int k = 0; k < nN; ++k) if (info[(k + 1) * NR_INFO_STRIDE] > 0.5f) ++n;
  if (n >= 3) {
    float sigY = a.f[F_SIGY];
    int m = 0; for (int k = 0; k < nN; ++k) if (info[(k + 1) * NR_INFO_STRIDE] > 0.5f) { v[m++] = nb[k * 3 * px + i] + info[(k + 1) * NR_INFO_STRIDE + 1]; }
    float md = nr_median(v, n);
    m = 0; for (int k = 0; k < nN; ++k) if (info[(k + 1) * NR_INFO_STRIDE] > 0.5f) { v[m++] = fabsf(nb[k * 3 * px + i] + info[(k + 1) * NR_INFO_STRIDE + 1] - md); }
    float mad = nr_median(v, n);
    if (fabsf(c[0] - md) > a.f[F_DTHR] * sigY && mad < a.f[F_DCONS] * sigY) {
      hit = 1;
      for (int ch = 0; ch < 3; ++ch) {
        m = 0; for (int k = 0; k < nN; ++k) if (info[(k + 1) * NR_INFO_STRIDE] > 0.5f) { v[m++] = nb[(k * 3 + ch) * px + i] + info[(k + 1) * NR_INFO_STRIDE + 1 + ch]; }
        med[ch] = nr_median(v, n);
      }
    }
  }
  for (int ch = 0; ch < 3; ++ch) out[ch * px + i] = hit ? c[ch] + a.f[F_DAMT] * (med[ch] - c[ch]) : c[ch];
NR_END

/* ---- 4b) 1/4-resolution luma (4x4 box). A = frame group (Y plane used), B = output plane */
NR_KERNEL(k_ds) NR_BEGIN NR_GUARD
  int w = a.i[I_EW], h = a.i[I_EH]; GP const float* Y = arena + a.i[I_A];
  if (a.i[I_FIRST]) {   /* full size: mean of the 2x2 samples 2 px apart from (x, y) on, a cell of nr_distWide */
    arena[a.i[I_B] + y * w + x] = 0.25f * (nr_at(Y, w, h, x, y) + nr_at(Y, w, h, x + 2, y) + nr_at(Y, w, h, x, y + 2) + nr_at(Y, w, h, x + 2, y + 2)); return;
  }
  float s = 0.0f;
  for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) s += nr_at(Y, w, h, x * 4 + i, y * 4 + j);
  arena[a.i[I_B] + y * a.i[I_DSW] + x] = s * (1.0f / 16.0f);
NR_END

/* ---- 4c) coarse motion search: thread per 8x8 block of the 1/4-res plane. A = centre ds, B = neighbour ds, C = out (dx,dy) */
NR_KERNEL(k_mec) NR_BEGIN NR_GUARD
  int dw = a.i[I_DSW], dh = a.i[I_DSH], R = a.i[I_MRC];
  GP const float* cp = arena + a.i[I_A]; GP const float* np = arena + a.i[I_B];
  int x0 = x * 8, y0 = y * 8; float best = 1e30f; int bx = 0, by = 0;
  /* a prediction (consistent motion of a nearer frame on the same side, scaled by the frame distance ratio) moves the +-R window, so R is a per-frame
     speed and far frames of a fast pan are still found. The total vector stays within I_MCAP (the tile halo is sized for it). The old zero-centred window always competes. */
  int px0 = 0, py0 = 0, cap = a.i[I_MCAP];
  if (a.i[I_MPRED] > 0) {
    float qx = 0.0f, qy = 0.0f; GP const float* pp = arena + a.i[I_MPRED];
    if (a.i[I_FIRST]) {                              /* fine vectors of a nearer frame (full-res px, 0 = no consistent motion): first moving one of the 2x2 blocks this block covers */
      int bw = a.i[I_BW], bh = a.i[I_BH];
      for (int q = 0; q < 4; ++q) {
        int bxq = nr_clampi(2 * x + (q & 1), 0, bw - 1), byq = nr_clampi(2 * y + (q >> 1), 0, bh - 1);
        float ux = pp[(byq * bw + bxq) * 2], uy = pp[(byq * bw + bxq) * 2 + 1];
        if (ux != 0.0f || uy != 0.0f) { qx = 0.25f * ux; qy = 0.25f * uy; break; }
      }
    } else { qx = pp[(y * a.i[I_CBW] + x) * 2]; qy = pp[(y * a.i[I_CBW] + x) * 2 + 1]; }
    int lim = cap > R ? cap - R : 0;
    float sx = qx * a.f[F_MPS], sy = qy * a.f[F_MPS];   /* round half away from zero (plain casts only: the same code runs on every GPU backend) */
    px0 = nr_clampi((int)(sx + (sx >= 0.0f ? 0.5f : -0.5f)), -lim, lim); py0 = nr_clampi((int)(sy + (sy >= 0.0f ? 0.5f : -0.5f)), -lim, lim);
  }
  /* the sum only grows, so a candidate stops as soon as it is worse than the best one so far or than the window centre (its cost is taken first, as the bound only) */
  float bound = 0.0f, mb = a.f[F_MEBIAS], mz = a.f[F_MEZERO];
  for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) bound += fabsf(nr_at(cp, dw, dh, x0 + i, y0 + j) - nr_at(np, dw, dh, x0 + i + px0, y0 + j + py0));
  bound = bound * (1.0f / 64.0f) + mb * (float)(NR_IABS(px0) + NR_IABS(py0)) + ((px0 | py0) != 0 ? mz : 0.0f);
  for (int c = 0; c < ((px0 | py0) != 0 ? 2 : 1); ++c) {   /* c == 1: the old window around zero, only when the prediction moves */
    int cx0 = c == 0 ? px0 : 0, cy0 = c == 0 ? py0 : 0;
    for (int dy = -R; dy <= R; ++dy) for (int dx = -R; dx <= R; ++dx) {
      int vx = cx0 + dx, vy = cy0 + dy; float sad = 0.0f, pn = mb * (float)(NR_IABS(vx) + NR_IABS(vy)) + ((vx | vy) != 0 ? mz : 0.0f), lim = (fminf(best, bound) - pn) * 64.0f + 1e-3f * bound;
      for (int j = 0; j < 8 && sad <= lim; ++j) for (int i = 0; i < 8; ++i)
        sad += fabsf(nr_at(cp, dw, dh, x0 + i, y0 + j) - nr_at(np, dw, dh, x0 + i + vx, y0 + j + vy));
      if (sad > lim) continue;
      sad = sad * (1.0f / 64.0f) + mb * (float)(NR_IABS(vx) + NR_IABS(vy)) + ((vx | vy) != 0 ? mz : 0.0f);
      if (sad < best) { best = sad; bx = vx; by = vy; }
    }
  }
  GP float* o = arena + a.i[I_C] + (y * a.i[I_CBW] + x) * 2; o[0] = (float)bx; o[1] = (float)by;
NR_END

/* ---- 4d) fine motion search: thread per 16x16 block, +-I_MFR around the coarse vector (x4). A = centre group, B = neighbour group, C = coarse mv, MVF = out */
NR_KERNEL(k_mef) NR_BEGIN NR_GUARD
  int w = a.i[I_EW], h = a.i[I_EH], R = a.i[I_MFR];
  GP const float* cp = arena + a.i[I_A]; GP const float* np = arena + a.i[I_B];
  int cx = nr_clampi((x * 16 + 8) >> 5, 0, a.i[I_CBW] - 1), cy = nr_clampi((y * 16 + 8) >> 5, 0, a.i[I_CBH] - 1);
  GP const float* cm = arena + a.i[I_C] + (cy * a.i[I_CBW] + cx) * 2;
  int mx = (int)(cm[0] * 4.0f), my = (int)(cm[1] * 4.0f);
  int x0 = x * 16, y0 = y * 16; float best = 1e30f; int bx = 0, by = 0;
  float bound = 0.0f, mb = a.f[F_MEBIAS] * 0.25f, mz = a.f[F_MEZERO];   /* early stop like k_mec */
  for (int j = 0; j < 16; ++j) for (int i = 0; i < 16; ++i) bound += fabsf(nr_at(cp, w, h, x0 + i, y0 + j) - nr_at(np, w, h, x0 + i + mx, y0 + j + my));
  bound = bound * (1.0f / 256.0f) + mb * (float)(NR_IABS(mx) + NR_IABS(my)) + ((mx | my) != 0 ? mz : 0.0f);
  for (int c = 0; c < 2; ++c) {                      /* c==0: around coarse vector, c==1: zero vector only */
    int ox0 = c == 0 ? mx : 0, oy0 = c == 0 ? my : 0, rr = c == 0 ? R : 0;
    for (int dy = -rr; dy <= rr; ++dy) for (int dx = -rr; dx <= rr; ++dx) {
      int ox = ox0 + dx, oy = oy0 + dy; float sad = 0.0f, pn = mb * (float)(NR_IABS(ox) + NR_IABS(oy)) + ((ox | oy) != 0 ? mz : 0.0f), lim = (fminf(best, bound) - pn) * 256.0f + 1e-2f * bound;
      for (int j = 0; j < 16 && sad <= lim; ++j) for (int i = 0; i < 16; ++i)
        sad += fabsf(nr_at(cp, w, h, x0 + i, y0 + j) - nr_at(np, w, h, x0 + i + ox, y0 + j + oy));
      if (sad > lim) continue;
      sad = sad * (1.0f / 256.0f) + mb * (float)(NR_IABS(ox) + NR_IABS(oy)) + ((ox | oy) != 0 ? mz : 0.0f);
      if (sad < best) { best = sad; bx = ox; by = oy; }
    }
  }
  GP float* o = arena + a.i[I_MVF] + (y * a.i[I_BW] + x) * 2; o[0] = (float)bx; o[1] = (float)by;
NR_END

/* ---- 4f) light change between a frame pair: a smooth offset field per neighbour frame, so a lamp that ramps up or down does not make the temporal
   average lag behind (or reject its samples pixel by pixel, which leaves mottled noise). Per 16x16 block, thread per block, then a separable blur.
   I_FIRST = 0: A = centre group, B = neighbour group, MVP = default vectors of this neighbour (0 = zero vector). C = out: (w d0, w d1, w d2, w), d = mean
     difference neighbour - centre along the vector, w falls where the difference is more than noise around its mean (misaligned or occluded content).
   I_FIRST = 1: A -> C, horizontal blur over blocks.  I_FIRST = 2: A -> C, vertical blur, normalised.
   I_FIRST = 3: C = the I_NN fields, in place. Each block's offsets over the frame distance dt (F_LTDT) are split into a common part, a line b dt and the rest,
     and each part within the low-frequency noise of a pair (F_LTT) is dropped: a steady scene is averaged exactly as before, and under a steady ramp
     the centre's own low-frequency noise (which every pair shares) is still averaged away instead of being taken for light. */
NR_FN float nr_shr(float m, float t) { return m * m > t * t ? m * (1.0f - t * t / (m * m)) : 0.0f; }
NR_KERNEL(k_light) NR_BEGIN NR_GUARD
  int bw = a.i[I_BW], bh = a.i[I_BH], mode = a.i[I_FIRST]; GP float* o = arena + a.i[I_C] + (y * bw + x) * 4;
  if (mode == 3) {
    int nN = a.i[I_NN], st = bw * bh * 4; float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, dm = 0.0f;
    for (int n = 0; n < nN; ++n) { float w = o[n * st + 3], t = a.f[F_LTDT + n]; s0 += w; s1 += w * t; s2 += w * t * t; dm = fmaxf(dm, fabsf(t)); }
    float det = s0 * s2 - s1 * s1, side = det > 0.05f * s0 * s2 ? 1.0f / det : 0.0f;   /* 0: neighbours on one side only (clip start / end), no line */
    for (int k = 0; k < 3; ++k) {
      float y0 = 0.0f, y1 = 0.0f, T = a.f[F_LTT + k];
      for (int n = 0; n < nN; ++n) { float w = o[n * st + 3], v = o[n * st + k]; y0 += w * v; y1 += w * v * a.f[F_LTDT + n]; }
      float b = (s0 * y1 - s1 * y0) * side, c = side > 0.0f ? (s2 * y0 - s1 * y1) * side : 0.0f;
      float bs = nr_shr(b * dm, T) / fmaxf(dm, 1.0f), cs = nr_shr(c, T);
      for (int n = 0; n < nN; ++n) { float t = a.f[F_LTDT + n]; o[n * st + k] = cs + bs * t + nr_shr(o[n * st + k] - c - b * t, T); }
    }
    return;
  }
  if (mode == 0) {
    int w = a.i[I_EW], h = a.i[I_EH], px = w * h, vx = 0, vy = 0;
    if (a.i[I_MVP] > 0) { vx = (int)arena[a.i[I_MVP] + (y * bw + x) * 2]; vy = (int)arena[a.i[I_MVP] + (y * bw + x) * 2 + 1]; }
    GP const float* c = arena + a.i[I_A]; GP const float* n = arena + a.i[I_B];
    float s[3], s2 = 0.0f, l = 0.0f, cnt = 0.0f; s[0] = 0.0f; s[1] = 0.0f; s[2] = 0.0f;
    for (int j = 0; j < 16; ++j) for (int i = 0; i < 16; ++i) {
      int X = x * 16 + i, Y = y * 16 + j; if (X < a.i[I_FX1] || Y < a.i[I_FY1] || X >= a.i[I_FX2] || Y >= a.i[I_FY2] || X >= w || Y >= h) continue;   /* outside the picture */
      int p = Y * w + X, q = nr_clampi(Y + vy, 0, h - 1) * w + nr_clampi(X + vx, 0, w - 1);
      float d = n[q] - c[p]; cnt += 1.0f; s[0] += d; s2 += d * d; l += c[p];
      s[1] += n[px + q] - c[px + p]; s[2] += n[2 * px + q] - c[2 * px + p];
    }
    if (cnt < 64.0f) { for (int k = 0; k < 4; ++k) o[k] = 0.0f; return; }
    for (int k = 0; k < 3; ++k) s[k] /= cnt;
    float sc = NR_CURVE_AT(l * (0.57735027f / cnt)), r = (s2 / cnt - s[0] * s[0]) * a.f[F_INV] * 0.5f / (sc * sc);   /* 1 = pure noise */
    float e = fmaxf(0.0f, r - 1.0f), wt = 1.0f / (1.0f + e * e);
    o[0] = wt * s[0]; o[1] = wt * s[1]; o[2] = wt * s[2]; o[3] = wt;
    return;
  }
  const float k5[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
  GP const float* p = arena + a.i[I_A]; float v[4]; for (int k = 0; k < 4; ++k) v[k] = 0.0f;
  for (int t = -2; t <= 2; ++t) {
    int u = mode == 1 ? y * bw + nr_clampi(x + t, 0, bw - 1) : nr_clampi(y + t, 0, bh - 1) * bw + x;
    for (int k = 0; k < 4; ++k) v[k] += k5[t + 2] * p[u * 4 + k];
  }
  if (mode == 2) {
    float iw = 1.0f / fmaxf(v[3], 1e-6f);
    for (int k = 0; k < 3; ++k) v[k] *= iw;
  }
  for (int k = 0; k < 4; ++k) o[k] = v[k];
NR_END

/* ---- 4g) smooth sub-pixel motion: a flow (dx, dy) per 16x16 block and neighbour frame. A camera move shifts every surface by its own fraction of a pixel, and
   block matching returns zero where texture is fainter than the noise; averaging frames that are off by even half a pixel washes that texture out.
   Least squares (Lucas-Kanade) pooled over neighbouring blocks: first on the 1/4-res planes, then on the guide planes, starting from the block's default
   vector or the flow of a nearer frame scaled by the frame distance.
   Fields hold 4 floats per block. I_FIRST:
   0 = normal equations (I_C, 6 per block) of the displacement at field I_M between planes I_A (centre) and I_B; I_OX = plane scale (1, 4).
       Mean brightness difference removed, low weight where the block does not match; the 6th value is the match error in noise variances, -1 = block outside the picture.
   1 = solve the equations I_A pooled over blocks spaced I_RAD apart, starting from field I_M; new field in I_C. Pulled towards the neighbours' flow.
   2 = first field (I_C): the default vector I_MVP, or where it is zero the raw flow I_NB of the nearer frame (0 = none) x F_MPS.
   3 = keep the flow I_M where it clearly fits better than the default vector: equations I_A at the default vector, I_B at the flow.
       I_C = (flow to use, raw flow), and I_MVP becomes the nearest whole-pixel vector. */
NR_FN float nr_bil(GP const float* p, int w, int h, float X, float Y) {
  int x0 = (int)floorf(X), y0 = (int)floorf(Y); float fx = X - (float)x0, fy = Y - (float)y0;
  return (1.0f - fy) * ((1.0f - fx) * nr_at(p, w, h, x0, y0) + fx * nr_at(p, w, h, x0 + 1, y0)) + fy * ((1.0f - fx) * nr_at(p, w, h, x0, y0 + 1) + fx * nr_at(p, w, h, x0 + 1, y0 + 1));
}
/* nr_bil at (X, Y), (X + 1, Y), (X - 1, Y), (X, Y + 1) and (X, Y - 1), from 12 samples instead of 20.
   The fractions of X + 1 and X - 1 are rounded on their own, exactly as nr_bil would: flat areas decide between near-equal vectors in the last bits */
NR_FN void nr_bilg(GP const float* p, int w, int h, float X, float Y, PV float* v, PV float* gr, PV float* gl, PV float* gd, PV float* gu) {
  int x0 = (int)floorf(X), y0 = (int)floorf(Y); float fx = X - (float)x0, fy = Y - (float)y0, ex = 1.0f - fx, ey = 1.0f - fy;
  float xp = X + 1.0f, xm = X - 1.0f, yp = Y + 1.0f, ym = Y - 1.0f; xp -= floorf(xp); xm -= floorf(xm); yp -= floorf(yp); ym -= floorf(ym);
  float a1 = nr_at(p, w, h, x0, y0 - 1), a2 = nr_at(p, w, h, x0 + 1, y0 - 1);
  float b0 = nr_at(p, w, h, x0 - 1, y0), b1 = nr_at(p, w, h, x0, y0), b2 = nr_at(p, w, h, x0 + 1, y0), b3 = nr_at(p, w, h, x0 + 2, y0);
  float c0 = nr_at(p, w, h, x0 - 1, y0 + 1), c1 = nr_at(p, w, h, x0, y0 + 1), c2 = nr_at(p, w, h, x0 + 1, y0 + 1), c3 = nr_at(p, w, h, x0 + 2, y0 + 1);
  float d1 = nr_at(p, w, h, x0, y0 + 2), d2 = nr_at(p, w, h, x0 + 1, y0 + 2);
  float rb = ex * b1 + fx * b2, rc = ex * c1 + fx * c2;
  *v = ey * rb + fy * rc;
  *gr = ey * ((1.0f - xp) * b2 + xp * b3) + fy * ((1.0f - xp) * c2 + xp * c3); *gl = ey * ((1.0f - xm) * b0 + xm * b1) + fy * ((1.0f - xm) * c0 + xm * c1);
  *gd = (1.0f - yp) * rc + yp * (ex * d1 + fx * d2); *gu = (1.0f - ym) * (ex * a1 + fx * a2) + ym * rb;
}
NR_KERNEL(k_flow) NR_BEGIN NR_GUARD
  int bw = a.i[I_BW], bh = a.i[I_BH], b = y * bw + x, first = a.i[I_FIRST];
  GP float* v0 = arena + a.i[I_MVP] + b * 2;
  if (first == 2) {
    GP float* o = arena + a.i[I_C] + b * 4; o[0] = v0[0]; o[1] = v0[1]; o[2] = 0.0f; o[3] = 0.0f;
    if (a.i[I_NB] > 0 && v0[0] == 0.0f && v0[1] == 0.0f) { GP const float* p = arena + a.i[I_NB] + b * 4; o[0] = p[2] * a.f[F_MPS]; o[1] = p[3] * a.f[F_MPS]; }
    return;
  }
  GP const float* mv = arena + a.i[I_M] + b * 4; float vx = mv[0], vy = mv[1];
  if (first == 0) {
    int sc = a.i[I_OX], w = sc > 1 ? a.i[I_DSW] : a.i[I_EW], h = sc > 1 ? a.i[I_DSH] : a.i[I_EH], X0 = x * 16 / sc - (sc > 1 ? 6 : 0), Y0 = y * 16 / sc - (sc > 1 ? 6 : 0);
    GP const float* c = arena + a.i[I_A]; GP const float* n = arena + a.i[I_B]; GP float* o = arena + a.i[I_C] + b * 6;
    float is = 1.0f / (float)sc, sx = 0.0f, sy = 0.0f, sd = 0.0f, xx = 0.0f, xy = 0.0f, yy = 0.0f, xd = 0.0f, yd = 0.0f, dd = 0.0f, l = 0.0f;
    int cnt = 0;
    for (int j = 0; j < 16; ++j) for (int i = j & 1; i < 16; i += 2) {
      int X = X0 + i, Y = Y0 + j; if (X * sc < a.i[I_FX1] || Y * sc < a.i[I_FY1] || X * sc >= a.i[I_FX2] || Y * sc >= a.i[I_FY2]) continue;   /* outside the picture: repeated edge pixels, whose noise matches by chance */
      ++cnt; float fX = (float)X + vx * is, fY = (float)Y + vy * is, cc = nr_at(c, w, h, X, Y);
      float nv, nr, nl, nd, nu; nr_bilg(n, w, h, fX, fY, &nv, &nr, &nl, &nd, &nu);
      float gx = 0.25f * is * (nr_at(c, w, h, X + 1, Y) - nr_at(c, w, h, X - 1, Y) + nr - nl);
      float gy = 0.25f * is * (nr_at(c, w, h, X, Y + 1) - nr_at(c, w, h, X, Y - 1) + nd - nu);
      float d = nv - cc; l += cc;
      sx += gx; sy += gy; sd += d; xx += gx * gx; xy += gx * gy; yy += gy * gy; xd += gx * d; yd += gy * d; dd += d * d;
    }
    if (cnt < 32) { for (int k = 0; k < 5; ++k) o[k] = 0.0f; o[5] = -1.0f; return; }   /* no data */
    float r = 1.0f / (float)cnt;
    xx = xx * r - sx * sx * r * r; xy = xy * r - sx * sy * r * r; yy = yy * r - sy * sy * r * r; xd = xd * r - sx * sd * r * r; yd = yd * r - sy * sd * r * r; dd = dd * r - sd * sd * r * r;
    float cv = NR_CURVE_AT(l * r * 0.57735027f), iv = a.f[F_FLIV] / (cv * cv);   /* 1 / plane noise variance of a frame difference */
    float e = fmaxf(0.0f, dd * iv - 1.5f), wt = iv / (1.0f + e * e);              /* equations in noise units */
    o[0] = wt * xx; o[1] = wt * xy; o[2] = wt * yy; o[3] = wt * (xx * vx + xy * vy - xd); o[4] = wt * (xy * vx + yy * vy - yd); o[5] = fminf(dd * iv, 16.0f);
    return;
  }
  const float k5[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
  GP const float* q = arena + a.i[I_A]; GP float* o = arena + a.i[I_C] + b * 4;
  if (first == 1) {
    float s[8]; for (int k = 0; k < 8; ++k) s[k] = 0.0f;
    for (int j = -2; j <= 2; ++j) for (int i = -2; i <= 2; ++i) {
      int bx = x + i * a.i[I_RAD], by = y + j * a.i[I_RAD]; if (bx < 0 || by < 0 || bx >= bw || by >= bh) continue;
      GP const float* mb = arena + a.i[I_M] + (by * bw + bx) * 4; if (fabsf(mb[0] - vx) > 2.0f || fabsf(mb[1] - vy) > 2.0f) continue;   /* another motion */
      float g = k5[j + 2] * k5[i + 2]; for (int k = 0; k < 5; ++k) s[k] += g * q[(by * bw + bx) * 6 + k];
      s[5] += g; s[6] += g * mb[0]; s[7] += g * mb[1];
    }
    float lam = a.f[F_FLLAM], A = s[0] + lam, C = s[2] + lam, bx = s[3] + lam * s[6] / s[5], by = s[4] + lam * s[7] / s[5], det = A * C - s[1] * s[1];
    float px = (C * bx - s[1] * by) / det, py = (A * by - s[1] * bx) / det, m = fmaxf(fabsf(px - vx), fabsf(py - vy)) / a.f[F_FLSTEP];
    if (m > 1.0f) { px = vx + (px - vx) / m; py = vy + (py - vy) / m; }
    o[0] = px; o[1] = py; o[2] = 0.0f; o[3] = 0.0f;
    return;
  }
  GP const float* q1 = arena + a.i[I_B]; float ux = v0[0], uy = v0[1], ex = vx - ux, ey = vy - uy;
  /* interpolating between pixels averages noise (neighbours of the guide plane correlate by 0.8), which lowers the match error without any better match */
  float fx = vx - floorf(vx), fy = vy - floorf(vy), nz = 2.0f / (1.0f + (1.0f - 0.4f * fx * (1.0f - fx)) * (1.0f - 0.4f * fy * (1.0f - fy)));
  for (int t = 1; t <= a.i[I_RAD]; t += 2) {               /* near blocks first, then wider where they have too little texture to tell */
    float g0 = 0.0f, g1 = 0.0f, e1 = 0.0f, ws = 0.0f;
    for (int j = -2; j <= 2; ++j) for (int i = -2; i <= 2; ++i) {
      int bx = x + i * t, by = y + j * t; if (bx < 0 || by < 0 || bx >= bw || by >= bh) continue;
      GP const float* mb = arena + a.i[I_M] + (by * bw + bx) * 4; if (fabsf(mb[0] - vx) > 2.0f || fabsf(mb[1] - vy) > 2.0f) continue;
      int bi = (by * bw + bx) * 6; float g = k5[j + 2] * k5[i + 2]; if (q[bi + 5] < 0.0f) continue;
      g0 += g * q[bi + 5]; e1 += g * q1[bi + 5] * nz; g1 += g * (q1[bi] * ex * ex + 2.0f * q1[bi + 1] * ex * ey + q1[bi + 2] * ey * ey); ws += g;
    }
    /* error reduction, measured and predicted by the equations, relative to the noise. Fewer blocks at the picture border (a corner has ws = 0.47) make a noisier estimate: ask for more there */
    if (ws >= 0.45f && fminf(g0 - e1, g1) * ws >= a.f[F_FLSIG] * fmaxf(ws, e1)) { ux = vx; uy = vy; break; }
  }
  o[0] = ux; o[1] = uy; o[2] = vx; o[3] = vy;
  v0[0] = floorf(ux + 0.5f); v0[1] = floorf(uy + 0.5f);
NR_END

/* ---- 5) temporal filter: motion tolerant patch-matching weighted average */
/* 6-tap Lanczos weights for a fraction f, normalised */
NR_FN void nr_lanc6(float f, PV float* k) {
  /* sin(pi/3 (f + 2 - i)) from one sine and cosine: the taps are a sixth of a turn apart */
  const float ct[6] = { -0.5f, 0.5f, 1.0f, 0.5f, -0.5f, -1.0f }, st[6] = { 0.8660254f, 0.8660254f, 0.0f, -0.8660254f, -0.8660254f, 0.0f };
  float s = 0.0f, sp = sinf(3.14159265f * f), sa = sinf(1.04719755f * f), ca = cosf(1.04719755f * f);
  for (int i = 0; i < 6; ++i) {
    float t = f + 2.0f - (float)i; k[i] = 1.0f;            /* distance to tap i - 2 */
    if (fabsf(t) > 1e-4f) k[i] = ((i & 1) ? -sp : sp) * (sa * ct[i] + ca * st[i]) * 0.30396355f / (t * t); else k[i] = 1.0f;
    s += k[i];
  }
  for (int i = 0; i < 6; ++i) k[i] /= s;
}
/* patch distance like nr_distFull, along a fractional offset (Catmull-Rom). The averaged sample itself uses a sharper 6-tap kernel: the blur of the short
   kernel would add up over the frames and eat fine texture. *vr = noise variance of that sample relative to a pixel */
NR_FN float nr_distSub(PV const float* cp, GP const float* nb, int px, int w, int h, int x, int y, float ox, float oy,
                       float fo0, float fo1, float fo2, float inv0, float inv1, float inv2, float lf, PV float* e4, PV float* vr) {
  int ix = (int)floorf(ox), iy = (int)floorf(oy); float f = ox - (float)ix, g = oy - (float)iy, wx[4], wy[4], kx[6], ky[6], D = 0.0f, sx = 0.0f, sy = 0.0f;
  wx[0] = ((-0.5f * f + 1.0f) * f - 0.5f) * f; wx[1] = (1.5f * f - 2.5f) * f * f + 1.0f; wx[2] = ((-1.5f * f + 2.0f) * f + 0.5f) * f; wx[3] = (0.5f * f - 0.5f) * f * f;
  wy[0] = ((-0.5f * g + 1.0f) * g - 0.5f) * g; wy[1] = (1.5f * g - 2.5f) * g * g + 1.0f; wy[2] = ((-1.5f * g + 2.0f) * g + 0.5f) * g; wy[3] = (0.5f * g - 0.5f) * g * g;
  nr_lanc6(f, kx); nr_lanc6(g, ky);
  for (int k = 0; k < 6; ++k) { sx += kx[k] * kx[k]; sy += ky[k] * ky[k]; }
  *vr = sx * sy;
  for (int c = 0; c < 3; ++c) {
    GP const float* n = nb + c * px; float r[6][3], d[9], m = 0.0f, s = 0.0f, ctr = 0.0f, fo = c == 0 ? fo0 : (c == 1 ? fo1 : fo2);
    for (int j = 0; j < 6; ++j) {
      float v[6]; for (int i = 0; i < 6; ++i) v[i] = nr_at(n, w, h, x + ix + i - 2, y + iy + j - 2);
      ctr += ky[j] * (kx[0] * v[0] + kx[1] * v[1] + kx[2] * v[2] + kx[3] * v[3] + kx[4] * v[4] + kx[5] * v[5]);
      for (int i = 0; i < 3; ++i) r[j][i] = wx[0] * v[i] + wx[1] * v[i + 1] + wx[2] * v[i + 2] + wx[3] * v[i + 3];
    }
    for (int j = 0; j < 3; ++j) for (int i = 0; i < 3; ++i) {
      float v = wy[0] * r[j][i] + wy[1] * r[j + 1][i] + wy[2] * r[j + 2][i] + wy[3] * r[j + 3][i];
      d[j * 3 + i] = v + fo - cp[c * 9 + j * 3 + i]; m += d[j * 3 + i];
    }
    m *= (1.0f / 9.0f); for (int q = 0; q < 9; ++q) { float e = d[q] - lf * m; s += e * e; }
    D += (c == 0 ? 0.5f : 0.25f) * s * (1.0f / 9.0f) * (c == 0 ? inv0 : (c == 1 ? inv1 : inv2));
    e4[c] = ctr + fo - cp[c * 9 + 4] - lf * m; e4[3 + c] = s * (1.0f / 9.0f) * (c == 0 ? inv0 : (c == 1 ? inv1 : inv2));
  }
  return D;
}
NR_FN float nr_distYSub(PV const float* cg, GP const float* nb, int w, int h, int x, int y, float ox, float oy, float fo0, float inv0, float lf) {
  float d[9], m = 0.0f; int i = 0;
  for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k, ++i) { d[i] = nr_bil(nb, w, h, (float)(x + k) + ox, (float)(y + j) + oy) + fo0 - cg[i]; m += d[i]; }
  m *= (1.0f / 9.0f); float s = 0.0f; for (int q = 0; q < 9; ++q) { float e = d[q] - lf * m; s += e * e; }
  return s * (1.0f / 9.0f) * inv0;
}
/* Wide check of an offset: mean squared difference of 3x3 cells (2x2 samples, 2 px apart; 12x12 px in all) of the guide planes. Averaging over a cell lowers the noise, so
   a pattern no stronger than the noise (palm lines, folds) that does not line up shows here although the 3x3 patch takes it for noise.
   nr_distWideM does the same on planes that hold the cell means (k_ds, I_FIRST = 1), with 1 read per cell instead of 4; cm = the 9 cells of the centre */
NR_FN float nr_distWideM(PV const float* cm, GP const float* nm, int w, int h, int x, int y, float ox, float oy, float fo0, float inv0, float lf) {
  float d[9], m = 0.0f, s = 0.0f; int ix = (int)floorf(ox + 0.5f), iy = (int)floorf(oy + 0.5f), whole = fabsf(ox - (float)ix) + fabsf(oy - (float)iy) < 1e-3f;
  for (int c = 0; c < 9; ++c) {
    int u = x + 4 * (c % 3) - 5, t = y + 4 * (c / 3) - 5;
    d[c] = (whole ? nr_at(nm, w, h, u + ix, t + iy) : nr_bil(nm, w, h, (float)u + ox, (float)t + oy)) - cm[c] + fo0; m += d[c];
  }
  m *= (1.0f / 9.0f);
  for (int c = 0; c < 9; ++c) { float e = d[c] - lf * m; s += e * e; }
  return s * (1.0f / 9.0f) * inv0;
}
NR_FN float nr_distWide(GP const float* cen, GP const float* nb, int w, int h, int x, int y, float ox, float oy, float fo0, float inv0, float lf) {
  float d[9], m = 0.0f, s = 0.0f; int ix = (int)floorf(ox + 0.5f), iy = (int)floorf(oy + 0.5f), whole = fabsf(ox - (float)ix) + fabsf(oy - (float)iy) < 1e-3f;
  for (int c = 0; c < 9; ++c) {
    int cx = x + 4 * (c % 3) - 5, cy = y + 4 * (c / 3) - 5; float v = 0.0f;
    for (int q = 0; q < 4; ++q) {
      int u = cx + 2 * (q & 1), t = cy + 2 * (q >> 1);
      v += (whole ? nr_at(nb, w, h, u + ix, t + iy) : nr_bil(nb, w, h, (float)u + ox, (float)t + oy)) - nr_at(cen, w, h, u, t);
    }
    d[c] = 0.25f * v + fo0; m += d[c];
  }
  m *= (1.0f / 9.0f);
  for (int c = 0; c < 9; ++c) { float e = d[c] - lf * m; s += e * e; }
  return s * (1.0f / 9.0f) * inv0;
}
NR_FN float nr_distFull(PV const float* cp, GP const float* nb, int px, int w, int h, int x, int y, int ox, int oy,
                        float fo0, float fo1, float fo2, float inv0, float inv1, float inv2, float lf, PV float* e4) {
  float d[9][3]; float m[3]; m[0] = 0.0f; m[1] = 0.0f; m[2] = 0.0f; int i = 0;
  for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k, ++i) {
    d[i][0] = nr_at(nb, w, h, x + k + ox, y + j + oy) + fo0 - cp[i];
    d[i][1] = nr_at(nb + px, w, h, x + k + ox, y + j + oy) + fo1 - cp[9 + i];
    d[i][2] = nr_at(nb + 2 * px, w, h, x + k + ox, y + j + oy) + fo2 - cp[18 + i];
    m[0] += d[i][0]; m[1] += d[i][1]; m[2] += d[i][2];
  }
  float D = 0.0f;
  for (int c = 0; c < 3; ++c) {
    m[c] *= (1.0f / 9.0f); float s = 0.0f;
    for (int q = 0; q < 9; ++q) { float e = d[q][c] - lf * m[c]; s += e * e; }
    float wc = c == 0 ? 0.5f : 0.25f; float iv = c == 0 ? inv0 : (c == 1 ? inv1 : inv2);
    D += wc * s * (1.0f / 9.0f) * iv;
    e4[c] = d[4][c] - lf * m[c]; e4[3 + c] = s * (1.0f / 9.0f) * iv;
  }
  return D;
}
NR_FN float nr_distY(PV const float* cg, GP const float* nb, int w, int h, int x, int y, int ox, int oy, float fo0, float inv0, float lf) {
  float d[9]; float m = 0.0f; int i = 0;
  for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k, ++i) {
    d[i] = nr_at(nb, w, h, x + k + ox, y + j + oy) + fo0 - cg[i]; m += d[i];
  }
  m *= (1.0f / 9.0f); float s = 0.0f;
  for (int q = 0; q < 9; ++q) { float e = d[q] - lf * m; s += e * e; }
  return s * (1.0f / 9.0f) * inv0;
}
/* forward-backward consistency: backward vectors (neighbour -> centre) of the 16x16 block that the target position (tx, ty) falls in and of its
   nearest neighbour blocks (the same 4 the forward candidates come from, so a target near a block edge may belong to either side).
   Returns the smallest |v + v_bwd| (max norm): ~0 when both searches agree, large where the vector was invented by noise or the target is
   covered by other motion. */
NR_FN int nr_fbErr(GP const float* mvb, int bw, int bh, int tx, int ty, int vx, int vy) {
  int b0x = tx >> 4, b0y = ty >> 4, best = 1 << 20;
  int bax = nr_clampi(b0x + (((tx & 15) < 8) ? -1 : 1), 0, bw - 1), bay = nr_clampi(b0y + (((ty & 15) < 8) ? -1 : 1), 0, bh - 1);
  b0x = nr_clampi(b0x, 0, bw - 1); b0y = nr_clampi(b0y, 0, bh - 1);
  for (int q = 0; q < 4; ++q) {
    int i = ((q & 2) ? bay : b0y) * bw + ((q & 1) ? bax : b0x);
    int ex = NR_IABS(vx + (int)mvb[i * 2]), ey = NR_IABS(vy + (int)mvb[i * 2 + 1]), e = ex > ey ? ex : ey; best = e < best ? e : best;
  }
  return best;
}
/* ---- 4e) predicted (default) vector per 16x16 block, two passes, thread per block. A vector counts as motion only where the backward
   search lands back on it (|v_fwd + v_bwd| <= tol).
   I_FIRST = 1: MVF = forward vectors, MVB = backward vectors, C = out: the vector if it is such motion, else a "none" mark.
   I_FIRST = 0: A = pass-1 output, C = out (dx,dy): the block's own vector if it is motion, else the most common motion vector among the blocks
   within I_RAD (agreeing within 1 px, at least I_STEP of them). A pan or a moving object is carried into the flat blocks of its region, where
   noise alone cannot pin a vector. Where nothing agrees: the tile's dominant motion if I_G points at a valid one (I_FIRST = 2..8), else zero.
   I_FIRST = 2..8: dominant motion of the tile (a pan), for flat blocks whose neighbourhood agrees on nothing. Scratch B. Image area I_OX..I_STEP x
   I_OY..I_RAD (blocks in mode 2, px otherwise). Order: 5, 2, 3, 4, 8, 3, 4, 6, 7.
     5 (2 NR_MVG_DSR + 1 squared): A = centre 1/4-res luma, NB = neighbour's: difference statistics of every 1/4-res shift (finds a pan the
        block search range misses; run for the nearest frame of each side, farther ones extend its result).
     2 (1x1): A = pass-1 output, M = nearer frame's result (0 = none) x F_MPS, NB = mode 5 output (0 = none): candidate list.
     3 (NR_MVG_NC x NR_MVG_CH): A = centre luma, NB = neighbour luma: difference sums along each candidate.
     4 (1x1): C = out (gx, gy, valid): the candidate with the least difference variance; valid when it moves and its variance is below
        F_MVGSH x that of zero. Whole-image evidence: the textured part of a pan decides, flat parts only add the same noise to every candidate.
     8 (1x1): zero and +-2 px around the result of mode 4 as the new candidate list; modes 3 and 4 run again (the candidates of mode 2 can miss
        the exact vector by a pixel or two where block vectors are scarce).
     6 (bw x bh): A, NB = luma, M = out: +1 / -1 where a 16x16 block clearly prefers the dominant motion / zero (difference energy, noise-calibrated).
     7 (1x1): M = mode 6 output: valid only where clearly-preferring blocks outnumber zero-preferring ones F_MVGZ times (a still shot with one
        moving textured object in front of a plain wall: the wall's faint texture still prefers zero). */
#define NR_NOVEC 9999.0f
NR_KERNEL(k_mvpred) NR_BEGIN NR_GUARD
  int bw = a.i[I_BW], bh = a.i[I_BH]; GP float* o = arena + a.i[I_C] + (y * bw + x) * 2;
  if (a.i[I_FIRST] >= 2) {                               /* dominant motion of the tile, scratch S = I_B: [count, (vx, vy) x NR_MVG_NC], then NR_MVG_NC x NR_MVG_CH x (sum d, sum d^2, n) */
    GP float* S = arena + a.i[I_B]; int mode = a.i[I_FIRST];
    if (mode == 3) {                                      /* thread (candidate x, row chunk y): luma difference statistics of the whole image area along the candidate */
      if (x >= (int)S[0]) return;
      int w = a.i[I_EW], vx = (int)S[1 + x * 2], vy = (int)S[2 + x * 2];
      int x0 = a.i[I_OX], y0 = a.i[I_OY], x1 = a.i[I_STEP], y1 = a.i[I_RAD];   /* image area inside the tile (px): the halo past the image edge is padding that never moves */
      GP const float* cY = arena + a.i[I_A]; GP const float* nY = arena + a.i[I_NB];
      float s1 = 0.0f, s2 = 0.0f, cn = 0.0f;
      for (int yy = y0 + y * NR_MVG_ST; yy < y1; yy += NR_MVG_ST * NR_MVG_CH) {
        int ny = yy + vy; if (ny < y0 || ny >= y1) continue;
        for (int xx = x0 + (y & 3); xx < x1; xx += NR_MVG_ST) {
          int nx = xx + vx; if (nx < x0 || nx >= x1) continue;
          float d = nY[ny * w + nx] - cY[yy * w + xx]; s1 += d; s2 += d * d; cn += 1.0f;
        }
      }
      GP float* o2 = S + 1 + NR_MVG_NC * 2 + (x * NR_MVG_CH + y) * 3; o2[0] = s1; o2[1] = s2; o2[2] = cn;
      return;
    }
    if (mode == 5) {                                      /* thread per 1/4-res shift (x, y) - NR_MVG_DSR: the same statistics on the 1/4-res planes (A centre, NB neighbour), out to B */
      int dw = a.i[I_DSW], R = NR_MVG_DSR, vx = x - R, vy = y - R;
      int x0 = (a.i[I_OX] + 3) >> 2, y0 = (a.i[I_OY] + 3) >> 2, x1 = a.i[I_STEP] >> 2, y1 = a.i[I_RAD] >> 2;
      GP const float* cY = arena + a.i[I_A]; GP const float* nY = arena + a.i[I_NB];
      float s1 = 0.0f, s2 = 0.0f, cn = 0.0f;
      for (int yy = y0; yy < y1; yy += 2) {
        int ny = yy + vy; if (ny < y0 || ny >= y1) continue;
        for (int xx = x0 + ((yy >> 1) & 1); xx < x1; xx += 2) {
          int nx = xx + vx; if (nx < x0 || nx >= x1) continue;
          float d = nY[ny * dw + nx] - cY[yy * dw + xx]; s1 += d; s2 += d * d; cn += 1.0f;
        }
      }
      GP float* o5 = S + (y * (2 * R + 1) + x) * 3; o5[0] = s1; o5[1] = s2; o5[2] = cn;
      return;
    }
    if (mode == 6) {                                      /* thread per block: does the block itself prefer zero or the dominant motion? A = centre luma, NB = neighbour's, M = out codes */
      int w = a.i[I_EW], x0 = a.i[I_OX], y0 = a.i[I_OY], x1 = a.i[I_STEP], y1 = a.i[I_RAD];
      GP float* cd = arena + a.i[I_M] + y * bw + x; cd[0] = 0.0f;
      GP const float* oc = arena + a.i[I_C]; if (oc[2] < 0.5f) return;
      int gx = (int)oc[0], gy = (int)oc[1], X = x * 16, Y = y * 16;
      if (X < x0 || Y < y0 || X + 16 > x1 || Y + 16 > y1 || X + gx < x0 || Y + gy < y0 || X + gx + 16 > x1 || Y + gy + 16 > y1) return;
      GP const float* cY = arena + a.i[I_A]; GP const float* nY = arena + a.i[I_NB]; GP const float* gp6 = S + NR_MVG_SCR;
      float m0 = gp6[0], mg = gp6[1], e0 = 0.0f, eg = 0.0f;
      for (int j = 0; j < 16; ++j) for (int i = 0; i < 16; ++i) {
        int k = (Y + j) * w + X + i; float c = cY[k], d0 = nY[k] - c - m0, dg = nY[k + gy * w + gx] - c - mg; e0 += d0 * d0; eg += dg * dg;
      }
      float thr = NR_MVG_T * 32.0f * gp6[2];                /* T x the spread of a 256-sample difference of two noise sums (~ 2 sqrt(256) x noise variance) */
      cd[0] = eg < e0 - thr ? 1.0f : (e0 < eg - thr ? -1.0f : 0.0f);
      return;
    }
    if (x != 0 || y != 0) return;
    if (mode == 7) {                                      /* the dominant motion stays valid when blocks that clearly prefer it outnumber those that clearly prefer zero F_MVGZ times */
      GP float* oc = arena + a.i[I_C]; if (oc[2] < 0.5f) return;
      GP const float* cd = arena + a.i[I_M]; int gp = 0, zp = 0;
      for (int b = 0; b < bw * bh; ++b) { if (cd[b] > 0.5f) ++gp; else if (cd[b] < -0.5f) ++zp; }
      if ((float)gp < a.f[F_MVGZ] * (float)zp || gp < 8) oc[2] = 0.0f;
      return;
    }
    if (mode == 8) {                                      /* refinement: zero and +-2 px around the best candidate so far (C), for another round of modes 3, 4 */
      GP const float* oc = arena + a.i[I_C]; int cx = (int)oc[0], cy = (int)oc[1], n = 1; S[1] = 0.0f; S[2] = 0.0f;
      for (int j = -2; j <= 2; ++j) for (int i = -2; i <= 2; ++i) { if (cx + i == 0 && cy + j == 0) continue; S[1 + n * 2] = (float)(cx + i); S[2 + n * 2] = (float)(cy + j); ++n; }
      S[0] = (float)n;
      return;
    }
    if (mode == 2) {                                      /* candidates: zero, the most frequent agreed block vectors (Misra-Gries) and their neighbours, the nearer frame's dominant motion scaled */
      GP const float* cv = arena + a.i[I_A]; int bx0 = a.i[I_OX], by0 = a.i[I_OY], bx1 = a.i[I_STEP], by1 = a.i[I_RAD];
      int kx[NR_MVG_TOP], ky[NR_MVG_TOP], kc[NR_MVG_TOP];
      for (int k = 0; k < NR_MVG_TOP; ++k) kc[k] = 0;
      for (int bj = by0; bj < by1; ++bj) for (int bi = bx0; bi < bx1; ++bi) {
        int b = bj * bw + bi; if (cv[b * 2] == NR_NOVEC) continue;
        int vx = (int)cv[b * 2], vy = (int)cv[b * 2 + 1], hit = -1, fr = -1;
        for (int k = 0; k < NR_MVG_TOP; ++k) { if (kc[k] > 0 && kx[k] == vx && ky[k] == vy) hit = k; if (kc[k] == 0 && fr < 0) fr = k; }
        if (hit >= 0) ++kc[hit];
        else if (fr >= 0) { kx[fr] = vx; ky[fr] = vy; kc[fr] = 1; }
        else for (int k = 0; k < NR_MVG_TOP; ++k) --kc[k];
      }
      int n = 0, px_[NR_MVG_NC], py_[NR_MVG_NC];
      px_[n] = 0; py_[n] = 0; ++n;
      int t0 = -1, t1 = -1;                               /* two strongest counters: their 8 neighbours too (a pan's agreed vectors spread by a pixel) */
      for (int k = 0; k < NR_MVG_TOP; ++k) if (kc[k] > 0) { if (t0 < 0 || kc[k] > kc[t0]) { t1 = t0; t0 = k; } else if (t1 < 0 || kc[k] > kc[t1]) t1 = k; }
      for (int k = 0; k < NR_MVG_TOP + 2; ++k) {
        int cx, cy, rad;
        if (k < NR_MVG_TOP) { if (kc[k] <= 0) continue; cx = kx[k]; cy = ky[k]; rad = (k == t0 || k == t1) ? 1 : 0; }
        else if (k == NR_MVG_TOP + 1) {                   /* the best 1/4-res whole-image shift (mode 5), +-2 px around it */
          if (a.i[I_NB] <= 0) continue;
          GP const float* S5 = arena + a.i[I_NB]; int R = NR_MVG_DSR, nn = (2 * R + 1) * (2 * R + 1), bq = -1; float cm = 0.0f, bv = 1e30f;
          for (int q = 0; q < nn; ++q) cm = S5[q * 3 + 2] > cm ? S5[q * 3 + 2] : cm;
          for (int q = 0; q < nn; ++q) {
            float cn = S5[q * 3 + 2]; if (cn < 0.5f * cm || cn <= 0.0f) continue;
            float m1 = S5[q * 3] / cn, v = S5[q * 3 + 1] / cn - m1 * m1; if (v < bv) { bv = v; bq = q; }
          }
          if (bq < 0) continue;
          cx = (bq % (2 * R + 1) - R) * 4; cy = (bq / (2 * R + 1) - R) * 4; rad = 2;
        }
        else if (k == NR_MVG_TOP) {                       /* the nearer frame's dominant motion x dt / dt' (fast pans: far frames' block search misses) */
          if (a.i[I_M] <= 0 || arena[a.i[I_M] + 2] < 0.5f) continue;
          cx = (int)floorf(arena[a.i[I_M]] * a.f[F_MPS] + 0.5f); cy = (int)floorf(arena[a.i[I_M] + 1] * a.f[F_MPS] + 0.5f); rad = 1;
        } else continue;
        for (int j = -rad; j <= rad; ++j) for (int i = -rad; i <= rad; ++i) {
          int vx = cx + i, vy = cy + j, dup = 0;
          for (int q = 0; q < n; ++q) if (px_[q] == vx && py_[q] == vy) dup = 1;
          if (!dup && n < NR_MVG_NC) { px_[n] = vx; py_[n] = vy; ++n; }
        }
      }
      S[0] = (float)n; for (int q = 0; q < n; ++q) { S[1 + q * 2] = (float)px_[q]; S[2 + q * 2] = (float)py_[q]; }
      return;
    }
    {                                                     /* mode 4: the candidate with the least luma difference variance (flicker-proof); C = out (gx, gy, valid) */
      int n = (int)S[0], best = 0; float bv = 1e30f, v0 = 1e30f, cmax = 0.0f, vr[NR_MVG_NC], cc[NR_MVG_NC];
      for (int q = 0; q < n; ++q) {
        float s1 = 0.0f, s2 = 0.0f, cn = 0.0f; GP const float* p2 = S + 1 + NR_MVG_NC * 2 + q * NR_MVG_CH * 3;
        for (int k = 0; k < NR_MVG_CH; ++k) { s1 += p2[k * 3]; s2 += p2[k * 3 + 1]; cn += p2[k * 3 + 2]; }
        cc[q] = cn; vr[q] = cn > 0.0f ? s2 / cn - (s1 / cn) * (s1 / cn) : 1e30f; cmax = cn > cmax ? cn : cmax;
      }
      for (int q = 0; q < n; ++q) {
        if (cc[q] < 0.5f * cmax) continue;               /* most of the image must overlap */
        if (q == 0) v0 = vr[q];
        if (vr[q] < bv) { bv = vr[q]; best = q; }
      }
      int gx = (int)S[1 + best * 2], gy = (int)S[2 + best * 2];
      int ok = (gx != 0 || gy != 0) && bv < a.f[F_MVGSH] * v0;   /* it must explain clearly more than standing still */
      o = arena + a.i[I_C]; o[0] = (float)gx; o[1] = (float)gy; o[2] = ok ? 1.0f : 0.0f;
      GP float* gp6 = S + NR_MVG_SCR;                      /* for modes 6, 7: mean difference along zero and the candidate, noise of a difference */
      { float s1 = 0.0f, cn = 0.0f, t1 = 0.0f, tn = 0.0f; GP const float* p0 = S + 1 + NR_MVG_NC * 2; GP const float* pb = p0 + best * NR_MVG_CH * 3;
        for (int k = 0; k < NR_MVG_CH; ++k) { s1 += p0[k * 3]; cn += p0[k * 3 + 2]; t1 += pb[k * 3]; tn += pb[k * 3 + 2]; }
        gp6[0] = cn > 0.0f ? s1 / cn : 0.0f; gp6[1] = tn > 0.0f ? t1 / tn : 0.0f; gp6[2] = bv < v0 ? bv : v0; }
      return;
    }
  }
  if (a.i[I_FIRST]) {
    GP const float* mvf = arena + a.i[I_MVF]; int vx = (int)mvf[(y * bw + x) * 2], vy = (int)mvf[(y * bw + x) * 2 + 1];
    int ok = (vx != 0 || vy != 0) && nr_fbErr(arena + a.i[I_MVB], bw, bh, x * 16 + 8 + vx, y * 16 + 8 + vy, vx, vy) <= (int)a.f[F_FBTOL];
    o[0] = ok ? (float)vx : NR_NOVEC; o[1] = ok ? (float)vy : NR_NOVEC;
    return;
  }
  GP const float* cv = arena + a.i[I_A]; int R = a.i[I_RAD], minN = a.i[I_STEP], ox = 0, oy = 0;
  if (cv[(y * bw + x) * 2] != NR_NOVEC) { ox = (int)cv[(y * bw + x) * 2]; oy = (int)cv[(y * bw + x) * 2 + 1]; }
  else {
    int bestN = minN - 1;
    for (int j = -R; j <= R; ++j) for (int i = -R; i <= R; ++i) {
      int u = x + i, v = y + j; if (u < 0 || v < 0 || u >= bw || v >= bh) continue;
      float fx = cv[(v * bw + u) * 2], fy = cv[(v * bw + u) * 2 + 1]; if (fx == NR_NOVEC) continue;
      int cnt = 0;
      for (int jj = -R; jj <= R; ++jj) for (int ii = -R; ii <= R; ++ii) {
        int s2 = x + ii, t2 = y + jj; if (s2 < 0 || t2 < 0 || s2 >= bw || t2 >= bh) continue;
        float gx = cv[(t2 * bw + s2) * 2], gy = cv[(t2 * bw + s2) * 2 + 1];
        if (fabsf(gx - fx) <= 1.0f && fabsf(gy - fy) <= 1.0f) ++cnt;   /* "none" marks never match a real vector */
      }
      if (cnt > bestN) { bestN = cnt; ox = (int)fx; oy = (int)fy; }
    }
    if (bestN < minN && a.i[I_G] > 0 && arena[a.i[I_G] + 2] > 0.5f) { ox = (int)arena[a.i[I_G]]; oy = (int)arena[a.i[I_G] + 1]; }   /* nothing agrees nearby: the tile's dominant motion (a pan seen only in textured areas) */
  }
  o[0] = (float)ox; o[1] = (float)oy;
NR_END

/* ---- 4h) fine motion: a vector per 4x4 cell. 16x16 blocks cannot follow fingers, folds or hair, and the frames they misalign are either dropped (noise stays) or
   averaged in (texture and colour smear). The search runs on frames that were denoised one by one, so neither the vectors nor the match test see much noise.
   A = centre, B = neighbour (denoised luma), C = out (2 floats per cell), M = field of the previous round. I_FIRST:
   0 = start: the best of the block vectors around the cell (I_MVF), its default vector (I_MVP), its smooth flow (I_FL, 0 = none) and zero.
   1 = one round: vectors of the cells I_STEP away compete, then a least squares step to the sub-pixel optimum, both held to the neighbours' vectors (F_FLLAM).
   2..5 = region match: how well the two frames agree along the finished vectors over a region of (2 NR_MMR + 1) x (2 NR_MMR + 1) cells. A subject that moves farther than
   the search reaches gets vectors that fit its noise. Its pattern (a logo, folds) can be fainter than the noise of a 3x3 patch or a 12x12 px check, so the wrong frames
   were averaged in and wiped it out. Over a region of cell means the same pattern stands clear of the noise.
   2 = A, B = 1/4-res luma of centre and neighbour, M = vectors, I_LT = light change: C = difference along the vector (1 float per cell).
   3 = A = centre's 1/4-res luma, M = mode 2 output: C = energy of the smoothed difference in units of its noise (F_INV), less what F_MMTOL px of misalignment make of the
       local gradient (an edge that lines up to a fraction of a pixel is a match), at most F_MMCAP (a sliver of uncovered background must not outvote the region).
   4 = M -> C, sum over a row of the region. 5 = M -> C, over a column, then the weight of the frame: 1 up to F_MMOFS, falling with F_MMINV. */
/* cp = the 32 centre samples. Stops once the sum exceeds lim (it only grows): that vector has lost */
NR_FN float nr_dcost(PV const float* cp, GP const float* n, int w, int h, int X, int Y, float vx, float vy, float fo, float lim) {
#ifdef NR_HOST_DCOST
  float r; if (NR_HOST_DCOST(cp, n, w, h, X, Y, vx, vy, fo, lim, &r)) return r;   /* the CPU backend's AVX2 version (nr_cpu_dense.h), bit-identical */
#endif
  float s = 0.0f; int ix = (int)floorf(vx + 0.5f), iy = (int)floorf(vy + 0.5f), whole = fabsf(vx - (float)ix) + fabsf(vy - (float)iy) < 1e-3f;
  for (int j = 0; j < 8 && s <= lim; ++j) for (int q = 0; q < 4; ++q) {
    int u = X + 2 * q + (j & 1) - 2, t = Y + j - 2;
    float d = (whole ? nr_at(n, w, h, u + ix, t + iy) : nr_bil(n, w, h, (float)u + vx, (float)t + vy)) + fo - cp[j * 4 + q]; s += d * d;
  }
  return s * (1.0f / 32.0f);
}
NR_KERNEL(k_dense) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], cw = (w + NR_DVC - 1) / NR_DVC, ch = (h + NR_DVC - 1) / NR_DVC, X = x * NR_DVC, Y = y * NR_DVC;
  if (a.i[I_FIRST] >= 2) {
    int mode = a.i[I_FIRST], k = y * cw + x; GP const float* m = arena + a.i[I_M]; GP float* o = arena + a.i[I_C] + k;
    if (mode == 2) {
      GP const float* dc = arena + a.i[I_A]; float fo = arena[a.i[I_INFO] + a.i[I_NBIDX] * NR_INFO_STRIDE + 1];
      if (a.i[I_LT] > 0) fo -= arena[a.i[I_LT] + (nr_clampi(y >> 2, 0, a.i[I_BH] - 1) * a.i[I_BW] + nr_clampi(x >> 2, 0, a.i[I_BW] - 1)) * 4];
      /* vectors in 1/64 px: the coordinates stay exact wherever the tile starts */
      float qx = floorf(m[k * 2] * 64.0f + 0.5f) * (1.0f / (64.0f * (float)NR_DVC)), qy = floorf(m[k * 2 + 1] * 64.0f + 0.5f) * (1.0f / (64.0f * (float)NR_DVC));
      o[0] = nr_bil(arena + a.i[I_B], cw, ch, (float)x + qx, (float)y + qy) + fo - dc[k]; return;
    }
    if (mode == 3) {
      GP const float* dc = arena + a.i[I_A]; float d = 0.0f, gx = 0.0f, gy = 0.0f;
      for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        float t = (i == 0 ? 0.5f : 0.25f) * (j == 0 ? 0.5f : 0.25f), v = nr_at(dc, cw, ch, x + i, y + j);
        d += t * nr_at(m, cw, ch, x + i, y + j); gx += (float)i * (j == 0 ? 0.25f : 0.125f) * v; gy += (float)j * (i == 0 ? 0.25f : 0.125f) * v;
      }
      float sc = NR_CURVE_AT(dc[k] * 0.57735027f), tol = a.f[F_MMTOL] * (1.0f / (float)NR_DVC);
      o[0] = fminf(fmaxf(0.0f, d * d - tol * tol * (gx * gx + gy * gy)) * a.f[F_INV] / (sc * sc), a.f[F_MMCAP]); return;
    }
    float s = 0.0f; for (int q = -NR_MMR; q <= NR_MMR; ++q) s += mode == 4 ? nr_at(m, cw, ch, x + q, y) : nr_at(m, cw, ch, x, y + q);
    s *= 1.0f / (float)(2 * NR_MMR + 1);
    o[0] = mode == 4 ? s : expf(-fmaxf(0.0f, s - a.f[F_MMOFS]) * a.f[F_MMINV]);
    return;
  }
  GP const float* c = arena + a.i[I_A]; GP const float* n = arena + a.i[I_B]; GP float* o = arena + a.i[I_C] + (y * cw + x) * 2;
  float fo = arena[a.i[I_INFO] + a.i[I_NBIDX] * NR_INFO_STRIDE + 1], sc = NR_CURVE_AT(nr_at(c, w, h, X + 2, Y + 2) * 0.57735027f), iv = a.f[F_INV] / (sc * sc), toS = 32.0f / iv * 1.0001f, cp[32];   /* toS: a cost in noise units as the sum of nr_dcost */
  for (int j = 0; j < 8; ++j) for (int q = 0; q < 4; ++q) cp[j * 4 + q] = nr_at(c, w, h, X + 2 * q + (j & 1) - 2, Y + j - 2);
  if (a.i[I_FIRST] == 0) {
    int bw = a.i[I_BW], bh = a.i[I_BH], bx = X >> 4, by = Y >> 4, bxa = nr_clampi(bx + ((X & 15) < 8 ? -1 : 1), 0, bw - 1), bya = nr_clampi(by + ((Y & 15) < 8 ? -1 : 1), 0, bh - 1);
    float best = 1e20f, bvx = 0.0f, bvy = 0.0f, sx[10], sy[10]; int ns = 0; bx = nr_clampi(bx, 0, bw - 1); by = nr_clampi(by, 0, bh - 1);
    for (int q = 0; q < 10; ++q) {
      float vx = 0.0f, vy = 0.0f;
      if (q > 0) {
        int k = ((q & 2) ? bya : by) * bw + ((q & 1) ? bxa : bx); GP const float* v;
        if (q < 5) v = arena + a.i[I_MVF] + k * 2; else if (q < 9) { if (a.i[I_FL] <= 0) continue; v = arena + a.i[I_FL] + k * 4; } else { if (a.i[I_MVP] <= 0) continue; v = arena + a.i[I_MVP] + (by * bw + bx) * 2; }
        vx = v[0]; vy = v[1];
      }
      int dup = 0; for (int k = 0; k < ns; ++k) if (sx[k] == vx && sy[k] == vy) dup = 1;   /* the same vector again cannot win */
      if (dup) continue;
      sx[ns] = vx; sy[ns] = vy; ++ns;
      float pz = q > 0 ? a.f[F_MEZERO] : 0.0f, e = nr_dcost(cp, n, w, h, X, Y, vx, vy, fo, (best - pz) * toS) * iv + pz;
      if (e < best) { best = e; bvx = vx; bvy = vy; }
    }
    o[0] = bvx; o[1] = bvy; return;
  }
  GP const float* m = arena + a.i[I_M]; int st = a.i[I_STEP]; float cx[9], cy[9], ax = 0.0f, ay = 0.0f, lam = a.f[F_FLLAM], best = 1e30f, vx = 0.0f, vy = 0.0f;
  for (int q = 0; q < 9; ++q) { int k = (nr_clampi(y + (q / 3 - 1) * st, 0, ch - 1) * cw + nr_clampi(x + (q % 3 - 1) * st, 0, cw - 1)) * 2; cx[q] = m[k]; cy[q] = m[k + 1]; }
  for (int q = 0; q < 9; ++q) {                           /* the centre of the 9 vectors that disturbs the least: a vector median */
    float d = 0.0f; for (int k = 0; k < 9; ++k) d += fabsf(cx[q] - cx[k]) + fabsf(cy[q] - cy[k]);
    if (d < best) { best = d; ax = cx[q]; ay = cy[q]; }
  }
  best = 1e20f;
  for (int q = 0; q < 9; ++q) {
    int dup = 0; for (int k = 0; k < q; ++k) if (fabsf(cx[k] - cx[q]) + fabsf(cy[k] - cy[q]) < 0.02f) dup = 1;
    if (dup) continue;
    float pz = lam * fminf(fabsf(cx[q] - ax) + fabsf(cy[q] - ay), 4.0f), e = nr_dcost(cp, n, w, h, X, Y, cx[q], cy[q], fo, (best - pz) * toS) * iv + pz;
    if (e < best) { best = e; vx = cx[q]; vy = cy[q]; }
  }
  float xx = 0.0f, xy = 0.0f, yy = 0.0f, xd = 0.0f, yd = 0.0f;
  for (int j = 0; j < 8; ++j) for (int i = j & 1; i < 8; i += 2) {
    int u = X + i - 2, t = Y + j - 2; float U = (float)u + vx, T = (float)t + vy;
    float nv, nr, nl, nd, nu; nr_bilg(n, w, h, U, T, &nv, &nr, &nl, &nd, &nu);
    float gx = 0.25f * (nr_at(c, w, h, u + 1, t) - nr_at(c, w, h, u - 1, t) + nr - nl), gy = 0.25f * (nr_at(c, w, h, u, t + 1) - nr_at(c, w, h, u, t - 1) + nd - nu);
    float d = nv + fo - cp[j * 4 + (i >> 1)]; xx += gx * gx; xy += gx * gy; yy += gy * gy; xd += gx * d; yd += gy * d;
  }
  float s = iv * (1.0f / 32.0f), ls = a.f[F_FLSTEP]; xx = xx * s + ls; yy = yy * s + ls; xy *= s; xd = xd * s + ls * (vx - ax); yd = yd * s + ls * (vy - ay);
  float det = xx * yy - xy * xy, px = -(yy * xd - xy * yd) / det, py = -(xx * yd - xy * xd) / det, g = fmaxf(fabsf(px), fabsf(py));
  if (g > 1.0f) { px /= g; py /= g; }
  px += vx; py += vy;
  float pz = lam * fminf(fabsf(px - ax) + fabsf(py - ay), 4.0f), e = nr_dcost(cp, n, w, h, X, Y, px, py, fo, (best - pz) * toS) * iv + pz;
  if (e < best) { vx = px; vy = py; }
  o[0] = vx; o[1] = vy;
NR_END

NR_KERNEL(k_temporal) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], px = w * h, i = y * w + x, nN = a.i[I_NN], S = a.i[I_SEARCH];
  GP const float* cen = arena + a.i[I_A]; GP const float* nb = arena + a.i[I_NB]; GP const float* info = arena + a.i[I_INFO];
  float c0 = cen[i], c1 = cen[px + i], c2 = cen[2 * px + i];
  /* brightness dependent noise: scale sigma by curve(luma) */
  float sc = NR_CURVE_AT(c0 * 0.57735027f); float is2 = 1.0f / (sc * sc);
  float scC = NR_CURVEC_AT(c0 * 0.57735027f), isC2 = 1.0f / (scC * scC);   /* chroma noise follows its own brightness curve */
  float inv0 = a.f[F_INV] * is2, inv1 = a.f[F_INV + 1] * isC2, inv2 = a.f[F_INV + 2] * isC2;
  float lf = a.f[F_LF], pen = a.f[F_PEN], invTau = a.f[F_INVTAU], amount = a.f[F_AMOUNT];
  float acc0 = c0, acc1 = c1, acc2 = c2, ws = 1.0f, ws1 = 1.0f, ws2 = 1.0f, w2 = 1.0f; int used = 0;
  int bw = a.i[I_BW], bh = a.i[I_BH]; int useME = a.i[I_ME]; int useFB = a.i[I_MVP] > 0;
  int guideOff = a.i[I_TGD]; int useG = guideOff > 0;     /* guide matching: offsets are chosen on lightly blurred luma, so the choice barely depends on the noise of the averaged samples */
  GP const float* gcen = arena + guideOff;
  int bx0 = x >> 4, by0 = y >> 4;
  int bxa = nr_clampi(bx0 + (((x & 15) < 8) ? -1 : 1), 0, bw - 1), bya = nr_clampi(by0 + (((y & 15) < 8) ? -1 : 1), 0, bh - 1);
  bx0 = nr_clampi(bx0, 0, bw - 1); by0 = nr_clampi(by0, 0, bh - 1);
  int farMask = a.i[I_TFAR], okm = 0;                   /* okm: bit r = reference frame r (0: before, 1: after the centre) was averaged with a clear weight */
  int refA = a.i[I_TFARREF], refB = a.i[I_TFARREF + 1];   /* reference near frames (slots), -1 = none */
  int selx[2], sely[2], chk = 0, mov = 0;                 /* offset each reference frame used at this pixel; chk/mov: block motion around this pixel checked / found */
  selx[0] = 0; sely[0] = 0; selx[1] = 0; sely[1] = 0;
  /* the centre's side of every patch distance, read once for all frames: 3x3 of each channel, 3x3 of the plane the offsets are chosen on, cells of the wide check */
  float cp[27], cg[9], cm[9]; int wmN = a.i[I_WMN];
  for (int q = 0; q < 9; ++q) {
    int xx = x + q % 3 - 1, yy = y + q / 3 - 1; for (int k = 0; k < 3; ++k) cp[k * 9 + q] = nr_at(cen + k * px, w, h, xx, yy);
    cg[q] = useG ? nr_at(gcen, w, h, xx, yy) : cp[q]; cm[q] = wmN > 0 ? nr_at(arena + a.i[I_WM], w, h, x + 4 * (q % 3) - 5, y + 4 * (q / 3) - 5) : 0.0f;
  }
  /* samples for the AI refinement: which slots, and what is written when a frame gives none */
  GP float* ainb = arena + a.i[I_AINB]; int ainb0 = a.i[I_AINB] > 0 ? (a.i[I_AINBS] & 255) - 1 : -1, ainb1 = a.i[I_AINB] > 0 ? (a.i[I_AINBS] >> 8) - 1 : -1;
  if (a.i[I_AINB] > 0) for (int k = 0; k < 6; ++k) ainb[k * px + i] = k % 3 == 0 ? NR_AINB_NONE : 0.0f;
  for (int it = 0; it < (farMask ? 2 * nN : nN); ++it) {  /* near frames first, then the far frames along the extrapolated near-frame offset */
    int n = it < nN ? it : it - nN, isFar = (farMask >> n) & 1;
    if (isFar != (it >= nN)) continue;
    if (info[(n + 1) * NR_INFO_STRIDE] < 0.5f) continue;
    int fvx = 0, fvy = 0;
    if (isFar) {                                          /* far frame: offset = the reference near frame's offset x dt / dt' (no search) */
      int code = (a.i[I_TFARP + (n >> 1)] >> ((n & 1) * 15)) & 0x7fff, m = code & 31, dtn = (code >> 5) & 31, dtm = (code >> 10) & 31;
      int r = m == refA ? 0 : 1;
      if (dtm == 0 || (m != refA && m != refB) || !((okm >> r) & 1)) continue;
      if (a.f[F_TFARS] > 0.0f) {                          /* static only: a mostly still frame pair, the reference frame used the zero offset here and no block within 2 shows agreed motion */
        if (info[(m + 1) * NR_INFO_STRIDE + 7] > a.f[F_TFARS]) continue;
        if (selx[r] != 0 || sely[r] != 0) continue;
        if (useFB) {
          if (!((chk >> r) & 1)) {
            chk |= 1 << r; int mv = 0; GP const float* pr = arena + a.i[I_MVP] + m * bw * bh * 2;
            for (int j = -2; j <= 2; ++j) for (int q = -2; q <= 2; ++q) { int k2 = (nr_clampi(by0 + j, 0, bh - 1) * bw + nr_clampi(bx0 + q, 0, bw - 1)) * 2; if (pr[k2] != 0.0f || pr[k2 + 1] != 0.0f) mv = 1; }
            if (mv) mov |= 1 << r;
          }
          if ((mov >> r) & 1) continue;
        }
      }
      fvx = (int)floorf((float)(selx[r] * dtn) / (float)dtm + 0.5f); fvy = (int)floorf((float)(sely[r] * dtn) / (float)dtm + 0.5f);
      if (a.i[I_DS] > 0) {                                /* low-frequency check on the 1/4-res planes: a wrong extrapolation shifts smooth content, which the raw 3x3 patch cannot see under the noise */
        int dw = a.i[I_DSW], dh = a.i[I_DSH], qx = x >> 2, qy = y >> 2;
        GP const float* dc = arena + a.i[I_DS]; GP const float* df = dc + (n + 1) * dw * dh; GP const float* dn = dc + (m + 1) * dw * dh;
        int fx = (int)floorf(fvx * 0.25f + 0.5f), fy = (int)floorf(fvy * 0.25f + 0.5f), mx = (int)floorf(selx[r] * 0.25f + 0.5f), my = (int)floorf(sely[r] * 0.25f + 0.5f);
        float fof = info[(n + 1) * NR_INFO_STRIDE + 1], fon = info[(m + 1) * NR_INFO_STRIDE + 1], sf = 0.0f, sn = 0.0f;
        for (int j = -1; j <= 1; ++j) for (int q = -1; q <= 1; ++q) {
          float v = nr_at(dc, dw, dh, qx + q, qy + j);
          float e1 = nr_at(df, dw, dh, qx + q + fx, qy + j + fy) + fof - v, e2 = nr_at(dn, dw, dh, qx + q + mx, qy + j + my) + fon - v;
          sf += e1 * e1; sn += e2 * e2;
        }
        if (sf > a.f[F_TFARR] * sn + 0.5625f / inv0) continue;   /* floor: 9 samples x half the noise variance of a 4x4 mean */
      }
    }
    ++used;
    GP const float* nbn = nb + n * 3 * px;
    GP const float* gnb = arena + guideOff + (n + 1) * px;
    GP const float* wnb = arena + (n + 1 < wmN ? a.i[I_WM] + (n + 1) * px : a.i[I_WM2] + (n + 1 - wmN) * px);   /* cell means of the wide check */
    float fo0 = info[(n + 1) * NR_INFO_STRIDE + 1], fo1 = info[(n + 1) * NR_INFO_STRIDE + 2], fo2 = info[(n + 1) * NR_INFO_STRIDE + 3];
    if (a.i[I_LT] > 0) {                                  /* light change of this frame pair (k_light): bilinear between block centres */
      GP const float* lt = arena + a.i[I_LT] + n * bw * bh * 4;
      float qx = ((float)x + 0.5f) * 0.0625f - 0.5f, qy = ((float)y + 0.5f) * 0.0625f - 0.5f; int lx = (int)floorf(qx), ly = (int)floorf(qy); float tx = qx - (float)lx, ty = qy - (float)ly;
      int lx1 = nr_clampi(lx + 1, 0, bw - 1), ly1 = nr_clampi(ly + 1, 0, bh - 1); lx = nr_clampi(lx, 0, bw - 1); ly = nr_clampi(ly, 0, bh - 1);
      GP const float* q00 = lt + (ly * bw + lx) * 4; GP const float* q10 = lt + (ly * bw + lx1) * 4; GP const float* q01 = lt + (ly1 * bw + lx) * 4; GP const float* q11 = lt + (ly1 * bw + lx1) * 4;
      float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty), w01 = (1.0f - tx) * ty, w11 = tx * ty;
      fo0 -= w00 * q00[0] + w10 * q10[0] + w01 * q01[0] + w11 * q11[0]; fo1 -= w00 * q00[1] + w10 * q10[1] + w01 * q01[1] + w11 * q11[1]; fo2 -= w00 * q00[2] + w10 * q10[2] + w01 * q01[2] + w11 * q11[2];
    }
    /* measured noise scale of this frame pair: distances are divided by it, so thresholds and weights follow the real frame-to-frame noise */
    float iR = 1.0f / info[(n + 1) * NR_INFO_STRIDE], iGd = 1.0f / info[(n + 1) * NR_INFO_STRIDE + 4];
    float rinv0 = inv0 * iR, rinv1 = inv1 * iR, rinv2 = inv2 * iR, ginv0 = inv0 * iGd, yinv0 = useG ? ginv0 : rinv0;
    float rm = 1.0f;                                      /* region match of this frame (k_dense), bilinear between cells */
    if (a.i[I_MM] > 0 && !isFar) {
      int cw = (w + NR_DVC - 1) / NR_DVC, chh = (h + NR_DVC - 1) / NR_DVC;
      rm = nr_bil(arena + a.i[I_MM] + n * cw * chh, cw, chh, ((float)x + 0.5f) / (float)NR_DVC - 0.5f, ((float)y + 0.5f) / (float)NR_DVC - 0.5f);
    }
    if (a.i[I_PR] > 0 && !isFar) {                        /* fine motion (k_dense): where the picture moves, this frame is matched and weighted on the denoised frames instead */
      int cw = (w + NR_DVC - 1) / NR_DVC, chh = (h + NR_DVC - 1) / NR_DVC; GP const float* dv = arena + a.i[I_DV] + n * cw * chh * 2;
      GP const float* pc = arena + a.i[I_PR]; GP const float* pn = pc + (n + 1) * 3 * px;
      GP const float* own = dv + (nr_clampi(y / NR_DVC, 0, chh - 1) * cw + nr_clampi(x / NR_DVC, 0, cw - 1)) * 2;
      float qx = ((float)x + 0.5f) / (float)NR_DVC - 0.5f, qy = ((float)y + 0.5f) / (float)NR_DVC - 0.5f; int lx = (int)floorf(qx), ly = (int)floorf(qy); float tx = qx - (float)lx, ty = qy - (float)ly, gx = 0.0f, gy = 0.0f;
      for (int q = 0; q < 4; ++q) {
        GP const float* z = dv + (nr_clampi(ly + (q >> 1), 0, chh - 1) * cw + nr_clampi(lx + (q & 1), 0, cw - 1)) * 2; float t = ((q & 1) ? tx : 1.0f - tx) * ((q >> 1) ? ty : 1.0f - ty);
        if (fabsf(z[0] - own[0]) > 1.0f || fabsf(z[1] - own[1]) > 1.0f) z = own;
        gx += t * z[0]; gy += t * z[1];
      }
      int mvg = fabsf(gx) > a.f[F_TCMV] || fabsf(gy) > a.f[F_TCMV];
      if (!mvg && useME) { GP const float* mb = useFB ? arena + a.i[I_MVP] + n * bw * bh * 2 : arena + a.i[I_MVF] + n * bw * bh * 2;
        for (int q = 0; q < 4; ++q) { int k2 = (((q & 2) ? bya : by0) * bw + ((q & 1) ? bxa : bx0)) * 2; if (mb[k2] != 0.0f || mb[k2 + 1] != 0.0f) mvg = 1; } }
      if (mvg) {
        const float g5[3] = { 1.0f, 0.8007f, 0.4111f };   /* Gaussian, sigma 1.5 */
        float E[3], sw = 0.0f; E[0] = 0.0f; E[1] = 0.0f; E[2] = 0.0f;
        int ix = (int)floorf(gx), iy = (int)floorf(gy); float fx = gx - (float)ix, fy = gy - (float)iy;
        for (int k = 0; k < 3; ++k) {                       /* 6 x 6 samples, each read once: a row interpolated in x is the lower row of one line and the upper row of the next */
          GP const float* p = pn + k * px; float up[5], fo = k == 0 ? fo0 : (k == 1 ? fo1 : fo2);
          for (int j = -3; j <= 2; ++j) {
            int kr = nr_clampi(y + j + iy + 1, 0, h - 1) * w, kc = nr_clampi(y + j, 0, h - 1) * w; float v0 = p[kr + nr_clampi(x + ix - 2, 0, w - 1)];
            for (int q = -2; q <= 2; ++q) {
              float v1 = p[kr + nr_clampi(x + q + ix + 1, 0, w - 1)], lo = (1.0f - fx) * v0 + fx * v1; v0 = v1;
              if (j > -3) {
                float g = g5[NR_IABS(j)] * g5[NR_IABS(q)], d = (1.0f - fy) * up[q + 2] + fy * lo + fo - pc[k * px + kc + nr_clampi(x + q, 0, w - 1)];
                E[k] += g * d * d; if (k == 0) sw += g;
              }
              up[q + 2] = lo;
            }
          }
        }
        float s3[3], vr = 1.0f;
        if (fmaxf(fabsf(gx - floorf(gx + 0.5f)), fabsf(gy - floorf(gy + 0.5f))) > a.f[F_FLMIN]) {
          float kx[6], ky[6], sx2 = 0.0f, sy2 = 0.0f; nr_lanc6(fx, kx); nr_lanc6(fy, ky);
          for (int k = 0; k < 6; ++k) { sx2 += kx[k] * kx[k]; sy2 += ky[k] * ky[k]; }
          vr = sx2 * sy2;
          for (int k = 0; k < 3; ++k) { float v = 0.0f; for (int j = 0; j < 6; ++j) { float r = 0.0f; for (int q = 0; q < 6; ++q) r += kx[q] * nr_at(nbn + k * px, w, h, x + ix + q - 2, y + iy + j - 2); v += ky[j] * r; } s3[k] = v; }
        } else { int rx = (int)floorf(gx + 0.5f), ry = (int)floorf(gy + 0.5f); for (int k = 0; k < 3; ++k) s3[k] = nr_at(nbn + k * px, w, h, x + rx, y + ry); }
        float fwn = info[(n + 1) * NR_INFO_STRIDE + 5], rl = info[(n + 1) * NR_INFO_STRIDE + 6], wk[3];
        for (int k = 0; k < 3; ++k) { float t = 1.0f + fmaxf(0.0f, E[k] / sw * (k == 0 ? inv0 : (k == 1 ? inv1 : inv2)) - a.f[F_DVF]) / a.f[F_DVT]; wk[k] = rm * fwn / (t * t); }
        if (useG && a.f[F_TWINVT] > 0.0f && wk[0] > 0.02f) wk[0] *= expf(-fmaxf(0.0f, (wmN > 0 ? nr_distWideM(cm, wnb, w, h, x, y, gx, gy, fo0, ginv0, lf) : nr_distWide(gcen, gnb, w, h, x, y, gx, gy, fo0, ginv0, lf)) - a.f[F_TWD0]) * a.f[F_TWINVT]);   /* patterns fainter than the noise that do not line up */
        acc0 += wk[0] * (s3[0] + fo0); acc1 += wk[1] * (s3[1] + fo1); acc2 += wk[2] * (s3[2] + fo2); ws += wk[0]; ws1 += wk[1]; ws2 += wk[2]; w2 += wk[0] * wk[0] * rl * vr;
        if (n == ainb0 || n == ainb1) { GP float* q = ainb + (n == ainb0 ? 0 : 3) * px + i; q[0] = s3[0] + fo0; q[px] = s3[1] + fo1; q[2 * px] = s3[2] + fo2; }
        if (n == refA || n == refB) { int r = n == refA ? 0 : 1; selx[r] = (int)floorf(gx + 0.5f); sely[r] = (int)floorf(gy + 0.5f); if (selx[r] == 0 && sely[r] == 0) selx[r] = 1; }   /* moving: no far frames here */
        continue;
      }
    }
    /* default vector: zero, or (fb) the motion that forward and backward search agree on around this block. Samples along it are
       averaged without a search unless the patch disagrees, like zero in a static shot; any other vector must beat it by the bias */
    int pvx = fvx, pvy = fvy;
    if (useFB && !isFar) { GP const float* pr = arena + a.i[I_MVP] + (n * bw * bh + by0 * bw + bx0) * 2; pvx = (int)pr[0]; pvy = (int)pr[1]; }
    GP const float* mvn = arena + a.i[I_MVF] + n * bw * bh * 2;
    float e[6]; int cx = pvx, cy = pvy, ux = pvx, uy = pvy;   /* ux, uy: offset of the averaged samples. e: centre differences (3), patch distances per channel (3) */
    float D = nr_distFull(cp, nbn, px, w, h, x, y, pvx, pvy, fo0, fo1, fo2, rinv0, rinv1, rinv2, lf, e);
    float DG = 0.0f;                                     /* guide distance of the chosen offset */
    if (useG) DG = nr_distY(cg, gnb, w, h, x, y, pvx, pvy, fo0, ginv0, lf);
    int needS = isFar ? 0 : (useG ? (DG > a.f[F_TGSKIP]) : (D > a.f[F_TSKIP]));   /* static areas skip the search (threshold calibrated to the noise) */
    if (!needS && !isFar && useME && a.f[F_MVSKIP] > 0.0f) {      /* ... unless a block vector says this area moves: a smooth gradient that shifted is far below the noise of the raw patch, but not below the guide's */
      for (int q = 0; q < 4; ++q) { int bxx = (q & 1) ? bxa : bx0, byy = (q & 2) ? bya : by0; int mx = (int)mvn[(byy * bw + bxx) * 2], my = (int)mvn[(byy * bw + bxx) * 2 + 1]; if ((mx != 0 || my != 0) && (mx != pvx || my != pvy)) needS = 1; }
    }
    if (needS) {
      GP const float* sn_ = useG ? gnb : nbn;   /* plane pair the offsets are chosen on (a Y plane comes first in a frame group) */
      float zeroBias = useG ? a.f[F_TGBIAS] : 0.86f * a.f[F_TSD];
      float bestY = nr_distY(cg, sn_, w, h, x, y, pvx, pvy, fo0, yinv0, lf) + zeroBias;   /* the default vector competes with a small bias */
      if (useME) {                                       /* motion vector candidates: own block + nearest neighbours (+ zero when the default moves) */
        for (int q = 0; q < ((pvx | pvy) != 0 ? 5 : 4); ++q) {   /* q == 4: zero, a candidate when the default moves */
          int mx = 0, my = 0;
          if (q < 4) { int bxx = (q & 1) ? bxa : bx0, byy = (q & 2) ? bya : by0; mx = (int)mvn[(byy * bw + bxx) * 2]; my = (int)mvn[(byy * bw + bxx) * 2 + 1]; }
          float dy2 = nr_distY(cg, sn_, w, h, x, y, mx, my, fo0, yinv0, lf);
          if (dy2 < bestY) { bestY = dy2; cx = mx; cy = my; }
        }
      }
      float bestS = 1e30f; int bx = cx, by = cy;
      if (S > 0) for (int oy = -S; oy <= S; ++oy) for (int ox = -S; ox <= S; ++ox) {
        float dy = nr_distY(cg, sn_, w, h, x, y, cx + ox, cy + oy, fo0, yinv0, lf) + pen * (float)(ox * ox + oy * oy);
        if (dy < bestS) { bestS = dy; bx = cx + ox; by = cy + oy; }
      }
      if (bx != pvx || by != pvy) {
        float e2[6]; float D2 = nr_distFull(cp, nbn, px, w, h, x, y, bx, by, fo0, fo1, fo2, rinv0, rinv1, rinv2, lf, e2) + pen * (float)((bx - cx) * (bx - cx) + (by - cy) * (by - cy));
        if (useG) {                                      /* the guide decided: take the searched offset only if it beats the default offset there */
          float dgs = nr_distY(cg, gnb, w, h, x, y, bx, by, fo0, ginv0, lf);
          if (dgs + a.f[F_TGBIAS] < DG) { DG = dgs; D = D2; for (int k = 0; k < 6; ++k) e[k] = e2[k]; ux = bx; uy = by; }
        } else if (D2 < D) { D = D2; for (int k = 0; k < 6; ++k) e[k] = e2[k]; ux = bx; uy = by; }
      }
    }
    float vr = 1.0f, sx = (float)ux, sy = (float)uy;      /* sx, sy: offset of the averaged samples, sub-pixel */
    if (a.i[I_FL] > 0 && !isFar) {                        /* sub-pixel flow of the block (k_flow), where it agrees with the whole-pixel offset */
      GP const float* fl = arena + a.i[I_FL] + n * bw * bh * 4;
      float qx = ((float)x + 0.5f) * 0.0625f - 0.5f, qy = ((float)y + 0.5f) * 0.0625f - 0.5f; int lx = (int)floorf(qx), ly = (int)floorf(qy); float tx = qx - (float)lx, ty = qy - (float)ly;
      GP const float* own = fl + (by0 * bw + bx0) * 4; float gx = 0.0f, gy = 0.0f;
      for (int q = 0; q < 4; ++q) {                       /* bilinear between block centres; a corner that moves differently is replaced by the own block */
        GP const float* z = fl + (nr_clampi(ly + (q >> 1), 0, bh - 1) * bw + nr_clampi(lx + (q & 1), 0, bw - 1)) * 4; float t = ((q & 1) ? tx : 1.0f - tx) * ((q >> 1) ? ty : 1.0f - ty);
        if (fabsf(z[0] - own[0]) > 1.0f || fabsf(z[1] - own[1]) > 1.0f) z = own;
        gx += t * z[0]; gy += t * z[1];
      }
      float rx = gx - floorf(gx + 0.5f), ry = gy - floorf(gy + 0.5f);
      if (fabsf(gx - (float)ux) <= 1.0f && fabsf(gy - (float)uy) <= 1.0f && fmaxf(fabsf(rx), fabsf(ry)) > a.f[F_FLMIN]) {
        float e3[6], v3; float D3 = nr_distSub(cp, nbn, px, w, h, x, y, gx, gy, fo0, fo1, fo2, rinv0, rinv1, rinv2, lf, e3, &v3);
        if (useG) DG = nr_distYSub(cg, gnb, w, h, x, y, gx, gy, fo0, ginv0, lf);
        D = D3; for (int k = 0; k < 6; ++k) e[k] = e3[k]; vr = v3; sx = gx; sy = gy;
      }
    }
    if (n == ainb0 || n == ainb1) { GP float* q = ainb + (n == ainb0 ? 0 : 3) * px + i; q[0] = c0 + e[0]; q[px] = c1 + e[1]; q[2 * px] = c2 + e[2]; }
    float wt = expf(-fmaxf(0.0f, D - a.f[F_TD0]) * invTau * (useG ? a.f[F_TGNW] : 1.0f));
    if (useG) wt *= expf(-fmaxf(0.0f, DG - a.f[F_TGD0]) * a.f[F_TGINVT]);
    if (useG && a.f[F_TWINVT] > 0.0f && wt > 0.02f) wt *= expf(-fmaxf(0.0f, (wmN > 0 ? nr_distWideM(cm, wnb, w, h, x, y, sx, sy, fo0, ginv0, lf) : nr_distWide(gcen, gnb, w, h, x, y, sx, sy, fo0, ginv0, lf)) - a.f[F_TWD0]) * a.f[F_TWINVT]);
    if (!isFar && (n == refA || n == refB)) { int r = n == refA ? 0 : 1; selx[r] = ux; sely[r] = uy; if (wt * rm > 0.3f) okm |= 1 << r; }
    float rel = info[(n + 1) * NR_INFO_STRIDE + 6];      /* noise power of this frame relative to the centre */
    wt *= rm * info[(n + 1) * NR_INFO_STRIDE + 5];
    /* chroma: the distance D is mostly luma, so frames whose colours do not line up still got a full weight and moving colour edges bled. Each chroma channel
       gets its own check. Only where the picture moves: on a still picture the frame-to-frame changes at colour edges are noise and codec errors that average out */
    float wc1 = wt, wc2 = wt;
    if (a.f[F_TCINV] > 0.0f) {
      int mvg = fabsf(sx) > a.f[F_TCMV] || fabsf(sy) > a.f[F_TCMV] || (useG && DG > a.f[F_TGSKIP]);   /* this pixel moves, or its luma does not match */
      if (!mvg && useME) {                               /* or a block around it does */
        GP const float* mb = useFB ? arena + a.i[I_MVP] + n * bw * bh * 2 : mvn;
        for (int q = 0; q < 4; ++q) { int k2 = (((q & 2) ? bya : by0) * bw + ((q & 1) ? bxa : bx0)) * 2; if (mb[k2] != 0.0f || mb[k2 + 1] != 0.0f) mvg = 1; }
      }
      if (mvg) { wc1 *= expf(-fmaxf(0.0f, e[4] - a.f[F_TCD0]) * a.f[F_TCINV]); wc2 *= expf(-fmaxf(0.0f, e[5] - a.f[F_TCD0]) * a.f[F_TCINV]); }
    }
    acc0 += wt * (c0 + e[0]); acc1 += wc1 * (c1 + e[1]); acc2 += wc2 * (c2 + e[2]); ws1 += wc1; ws2 += wc2;
    ws += wt; w2 += wt * wt * rel * vr;
  }
  acc1 /= ws1; acc2 /= ws2;
  /* residual noise in units of the profile: the profile describes a typical frame, so the centre's own noise power is 1 / median(relative powers) (k_statfin) */
  float med = used > 0 ? info[5] : 1.0f;
  float g = sqrtf(w2 / med) / ws;
  GP float* out = arena + a.i[I_C];
  out[i] = c0 + amount * (acc0 / ws - c0); out[px + i] = c1 + amount * (acc1 - c1); out[2 * px + i] = c2 + amount * (acc2 - c2);
  arena[a.i[I_G] + i] = 1.0f - amount * (1.0f - g);
  arena[a.i[I_M] + i] = used > 0 ? (ws - 1.0f) / (float)used : 0.0f;
NR_END

/* ---- 6) a-trous B3 spline blur, separable, step = 2^(level-1). in: I_A, out: I_B. I_RAD = 1 horizontal, 0 vertical.
        I_HASB: also write the detail I_L - result into I_C (same as a k_sub launch after it) */
NR_KERNEL(k_blur) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], px = w * h, st = a.i[I_STEP], dx = a.i[I_RAD] ? st : 0, dy = a.i[I_RAD] ? 0 : st;
  int nch = a.i[I_NCH] > 0 ? a.i[I_NCH] : 3;
  for (int c = 0; c < nch; ++c) {
    GP const float* p = arena + a.i[I_A] + c * px;
    float v = 6.0f * nr_at(p, w, h, x, y) + 4.0f * (nr_at(p, w, h, x - dx, y - dy) + nr_at(p, w, h, x + dx, y + dy))
            + nr_at(p, w, h, x - 2 * dx, y - 2 * dy) + nr_at(p, w, h, x + 2 * dx, y + 2 * dy);
    v *= 1.0f / 16.0f; arena[a.i[I_B] + c * px + y * w + x] = v;
    if (a.i[I_HASB]) arena[a.i[I_C] + c * px + y * w + x] = arena[a.i[I_L] + c * px + y * w + x] - v;
  }
NR_END
NR_KERNEL(k_sub) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], px = w * a.i[I_EH], i = y * w + x;
  float sg = a.i[I_HASB] ? 1.0f : -1.0f;                     /* I_HASB: add instead of subtract */
  for (int c = 0; c < 3; ++c) arena[a.i[I_C] + c * px + i] = arena[a.i[I_A] + c * px + i] + sg * arena[a.i[I_B] + c * px + i];
NR_END

/* ---- 6b) local SNR detail gate (0..1): 7x7 variance of the temporally filtered luma (A) against the expected noise variance.
        ~0 in noise-only areas, ~1 where real texture/edges clearly exceed the noise. A 3x3 structure-tensor term
        (max with the variance gate) adds weak protection to oriented low-contrast texture. Output: plane I_S */
NR_KERNEL(k_struct) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], i = y * w + x;
  GP const float* L = arena + a.i[I_A];
  float s = 0.0f, s2 = 0.0f;
  for (int j = -3; j <= 3; ++j) for (int k = -3; k <= 3; ++k) { float v = nr_at(L, w, h, x + k, y + j); s += v; s2 += v * v; }
  float m = s * (1.0f / 49.0f), var = s2 * (1.0f / 49.0f) - m * m;
  float sg = a.f[F_SIGY] * NR_CURVE_AT(m * 0.57735027f) * arena[a.i[I_G] + i];
  float nv = sg * sg * (48.0f / 49.0f);
  float snr2 = nv > 1e-14f ? var / nv - 1.0f : 0.0f;
  float r = (snr2 - 1.0f) * (1.0f / 3.0f);
  float baseGate = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);

  /* Directional weak-texture protection. A local variance gate cannot distinguish
     low-contrast folds/strands from noise when their energy is below the scalar
     variance threshold. The structure tensor pools gradients over 3x3 samples:
     coherent oriented energy is more likely to be real texture than isotropic noise.
     For central differences, white-noise E[gx^2 + gy^2] ~= sigma^2. */
  float jxx = 0.0f, jyy = 0.0f, jxy = 0.0f;
  for (int yy = -1; yy <= 1; ++yy) for (int xx = -1; xx <= 1; ++xx) {
    float gx = 0.5f * (nr_at(L, w, h, x + xx + 1, y + yy) - nr_at(L, w, h, x + xx - 1, y + yy));
    float gy = 0.5f * (nr_at(L, w, h, x + xx, y + yy + 1) - nr_at(L, w, h, x + xx, y + yy - 1));
    jxx += gx * gx; jyy += gy * gy; jxy += gx * gy;
  }
  jxx *= (1.0f / 9.0f); jyy *= (1.0f / 9.0f); jxy *= (1.0f / 9.0f);
  float trace = jxx + jyy;
  float anis = sqrtf((jxx - jyy) * (jxx - jyy) + 4.0f * jxy * jxy) / (trace + 1e-12f);
  /* A conservative noise-floor subtraction prevents random gradient anisotropy
     from protecting noise. Smooth ramp starts just above the expected noise energy. */
  float dirSnr = nv > 1e-14f ? trace / nv - 1.0f : 0.0f;
  float dirConf = dirSnr > 0.0f ? dirSnr / (dirSnr + 1.25f) : 0.0f;
  /* Fixed gain (= Preserve Detail at its default 50%, times 0.6): the consumers of I_S already scale the gate
     by F_DETAIL, so multiplying by it here too would make the slider act quadratically on this term. */
  float dirGate = 0.30f * anis * dirConf;
  float gate = baseGate > dirGate ? baseGate : dirGate;
  arena[a.i[I_S] + i] = gate < 0.0f ? 0.0f : (gate > 1.0f ? 1.0f : gate);
NR_END

/* ---- 7) local-variance Wiener shrink + noise-aware sharpening. detail: I_A, accumulate into I_B, temporal gain: I_G,
        brightness plane: I_L (blurred luma), structure: I_S. I_HASB: also add the low-pass group I_L (last level: I_B becomes the finished picture) */
NR_KERNEL(k_shrink) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], px = w * h, i = y * w + x, rad = a.i[I_RAD];
  float g = a.i[I_G] > 0 ? arena[a.i[I_G] + i] : 1.0f;   /* 0: a single frame */
  float sc = NR_CURVE_AT(arena[a.i[I_L] + i] * 0.57735027f), scC = NR_CURVEC_AT(arena[a.i[I_L] + i] * 0.57735027f);
  float gate = a.i[I_S] > 0 ? a.f[F_DETAIL] * arena[a.i[I_S] + i] : 0.0f;
  for (int c = 0; c < 3; ++c) {
    GP const float* D = arena + a.i[I_A] + c * px;
    float E = 0.0f; int n = 0;
    int stp = a.i[I_STEP] > 0 ? a.i[I_STEP] : 1;     /* dilated window: neighbours are spaced like the a-trous level */
    for (int j = -rad; j <= rad; ++j) for (int k = -rad; k <= rad; ++k) { float v = nr_at(D, w, h, x + k * stp, y + j * stp); E += v * v; ++n; }
    E /= (float)n;
    float T = a.f[F_T0 + c] * g * (c == 0 ? sc : scC), T2 = T * T;
    float gw = E > 1e-20f ? fmaxf(0.0f, E - T2) / E : 0.0f;
    gw = gw + (1.0f - gw) * gate;                    /* protect structured areas */
    float v0 = D[i], amt = a.f[F_AMT + c], sh = a.f[F_SH + c];
    float v1 = v0 * (gw + (1.0f - amt) * (1.0f - gw));
    if (sh > 0.0f) {
      float boost = v1 * sh * 0.6f * gw;
      if (a.i[I_NOOVER]) boost = fminf(fmaxf(boost, -2.5f * T), 2.5f * T);
      v1 += boost;
    }
    v1 = (a.i[I_FIRST] ? 0.0f : arena[a.i[I_B] + c * px + i]) + v1;
    arena[a.i[I_B] + c * px + i] = a.i[I_HASB] ? v1 + arena[a.i[I_L] + c * px + i] : v1;
  }
NR_END

/* ---- 6c) spatial non-local means guided by luma. 5x5 patches, search radius I_RAD. A = input group, B = output group, G = temporal gain.
        weights come from luma patch distance normalised by the expected residual noise. The chroma weights also drop where the colour differs:
        surfaces of equal brightness but different colour would bleed into each other. */
/* mean of a pixel and its 4 neighbours */
NR_FN float nr_cross(GP const float* p, int w, int h, int x, int y) {
  return 0.2f * (nr_at(p, w, h, x, y) + nr_at(p, w, h, x - 1, y) + nr_at(p, w, h, x + 1, y) + nr_at(p, w, h, x, y - 1) + nr_at(p, w, h, x, y + 1));
}
/* I_FIRST = 1: chroma of the input averaged over a pixel and its 4 neighbours -> I_C (2 planes), read once per offset by the main pass.
   Main pass: one thread filters NR_NLW pixels of a row, whose 5x5 patches share most of their samples (per offset 40 reads for 4 pixels instead of 100). x = column / NR_NLW */
#define NR_NLC (NR_NLW + 4)
NR_KERNEL(k_nlm) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], px = w * h, R = a.i[I_RAD];
  GP const float* T = arena + a.i[I_A]; GP float* Q = arena + a.i[I_C];
  if (a.i[I_FIRST]) { int iq = y * w + x; Q[iq] = nr_cross(T + px, w, h, x, y); Q[px + iq] = nr_cross(T + 2 * px, w, h, x, y); return; }
  int x0 = x * NR_NLW; float cW = a.f[F_NCW];
  float cp[5 * NR_NLC], col[NR_NLC], inv[NR_NLW], hh[NR_NLW], gt[NR_NLW], ic1[NR_NLW], ic2[NR_NLW], q1[NR_NLW], q2[NR_NLW], gd[NR_NLW];
  float acc0[NR_NLW], acc1[NR_NLW], acc2[NR_NLW], ws[NR_NLW], wmax[NR_NLW], wsc[NR_NLW], wmc[NR_NLW];
  for (int j = 0; j < 5; ++j) for (int q = 0; q < NR_NLC; ++q) cp[j * NR_NLC + q] = nr_at(T, w, h, x0 + q - 2, y + j - 2);
  for (int k = 0; k < NR_NLW; ++k) {
    int i = y * w + nr_clampi(x0 + k, 0, w - 1); float g = arena[a.i[I_G] + i], ln = T[i] * 0.57735027f, sc = NR_CURVE_AT(ln), scC = NR_CURVEC_AT(ln);
    float sig = a.f[F_SIGY] * g * sc, g2 = 1.0f / fmaxf(g * g * scC * scC, 1e-12f);
    inv[k] = 1.0f / fmaxf(sig * sig, 1e-12f); ic1[k] = a.f[F_INV + 1] * g2; ic2[k] = a.f[F_INV + 2] * g2;
    gt[k] = a.f[F_DETAIL] * arena[a.i[I_S] + i];                /* 0 in noise-only areas, up to 1 on clear detail */
    hh[k] = a.f[F_NLMH] * (1.0f + 2.0f * gt[k]);               /* textured: stricter patch matching */
    q1[k] = cW > 0.0f ? Q[i] : 0.0f; q2[k] = cW > 0.0f ? Q[px + i] : 0.0f; gd[k] = a.i[I_GUIDE] > 0 ? arena[a.i[I_GUIDE] + i] : 0.0f;
    acc0[k] = 0.0f; acc1[k] = 0.0f; acc2[k] = 0.0f; ws[k] = 0.0f; wmax[k] = 0.0f; wsc[k] = 0.0f; wmc[k] = 0.0f;
  }
  for (int dy = -R; dy <= R; ++dy) for (int dx = -R; dx <= R; ++dx) {
    if (dx == 0 && dy == 0) continue;
    for (int q = 0; q < NR_NLC; ++q) { float s = 0.0f; for (int j = 0; j < 5; ++j) { float d = cp[j * NR_NLC + q] - nr_at(T, w, h, x0 + dx + q - 2, y + dy + j - 2); s += d * d; } col[q] = s; }
    int ring = NR_IABS(dx) > NR_IABS(dy) ? NR_IABS(dx) : NR_IABS(dy); if (ring > 8) ring = 8;
    float nd = a.f[F_ND0 + ring - 1], gdr = 2.0f * a.f[F_GD0 + ring - 1]; int yy = nr_clampi(y + dy, 0, h - 1) * w;
    for (int k = 0; k < NR_NLW; ++k) {
      float D = (col[k] + col[k + 1] + col[k + 2] + col[k + 3] + col[k + 4]) * (1.0f / 25.0f) * inv[k];   /* pure-noise expectation per search ring is calibrated (2 for white noise) */
      int j2 = yy + nr_clampi(x0 + k + dx, 0, w - 1);
      float ex = fmaxf(0.0f, D - nd) * hh[k];
      if (a.i[I_GUIDE] > 0) { float dg = gd[k] - arena[a.i[I_GUIDE] + j2]; ex += fmaxf(0.0f, dg * dg * inv[k] - gdr) * a.f[F_GH]; }   /* guide: blurred luma difference, beyond what pure noise explains */
      float wt = expf(-ex), wc = wt;
      if (cW > 0.0f) { float d1 = Q[j2] - q1[k], d2 = Q[px + j2] - q2[k]; wc *= expf(-fmaxf(0.0f, d1 * d1 * ic1[k] + d2 * d2 * ic2[k] - a.f[F_NCT]) * cW); }
      acc0[k] += wt * T[j2]; acc1[k] += wc * T[px + j2]; acc2[k] += wc * T[2 * px + j2]; wsc[k] += wc; wmc[k] = fmaxf(wmc[k], wc);
      ws[k] += wt; wmax[k] = fmaxf(wmax[k], wt);
    }
  }
  GP float* O = arena + a.i[I_B];
  for (int k = 0; k < NR_NLW; ++k) {
    if (x0 + k >= w) break;
    int i = y * w + x0 + k; float c0 = T[i], c1 = T[px + i], c2 = T[2 * px + i];
    float a0 = acc0[k] + wmax[k] * c0, a1 = acc1[k] + wmc[k] * c1, a2 = acc2[k] + wmc[k] * c2, s0 = ws[k] + wmax[k], s1 = wsc[k] + wmc[k];
    if (s0 < 1e-12f) { a0 = c0; s0 = 1.0f; }
    if (s1 < 1e-12f) { a1 = c1; a2 = c2; s1 = 1.0f; }
    float ka = 1.0f - gt[k];                                   /* textured: apply less of the NLM result */
    O[i] = c0 + ka * a.f[F_AMT] * (a0 / s0 - c0); O[px + i] = c1 + ka * a.f[F_AMT + 1] * (a1 / s1 - c1); O[2 * px + i] = c2 + ka * a.f[F_AMT + 2] * (a2 / s1 - c2);
  }
NR_END

/* ---- 7b) second pass (BM3D-style empirical Wiener): the first-pass result is the oracle. For each a-trous coefficient of the
        noisy (temporally filtered) image DX, gain = Eo / (Eo + k*T^2) with Eo = local energy of the oracle coefficient DO (I_C).
        Signal the first pass kept is passed through almost untouched; where the oracle shows no signal, noise is removed. */
NR_KERNEL(k_wien2) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], px = w * h, i = y * w + x, rad = a.i[I_RAD];
  float g = arena[a.i[I_G] + i];
  float sc = NR_CURVE_AT(arena[a.i[I_L] + i] * 0.57735027f), scC = NR_CURVEC_AT(arena[a.i[I_L] + i] * 0.57735027f);
  float gate = a.f[F_W2GATE] * a.f[F_DETAIL] * arena[a.i[I_S] + i];
  int stp = a.i[I_STEP] > 0 ? a.i[I_STEP] : 1;
  for (int c = 0; c < 3; ++c) {
    GP const float* DO = arena + a.i[I_C] + c * px;
    float E = 0.0f; int n = 0;
    for (int j = -rad; j <= rad; ++j) for (int k = -rad; k <= rad; ++k) { float v = nr_at(DO, w, h, x + k * stp, y + j * stp); E += v * v; ++n; }
    E /= (float)n;
    float o0 = DO[i]; E = 0.5f * (E + o0 * o0);              /* weight the centre coefficient more */
    float T = a.f[F_T0 + c] * g * (c == 0 ? sc : scC), T2 = a.f[F_W2K] * T * T;
    float gw = E / (E + T2 + 1e-20f);
    gw = gw + (1.0f - gw) * gate;
    float v0 = arena[a.i[I_A] + c * px + i], amt = a.f[F_AMT + c], sh = a.f[F_SH + c];
    float v1 = a.i[I_HASB] ? o0 : v0 * (gw + (1.0f - amt) * (1.0f - gw));   /* I_HASB: NLM-handled fine band -> keep the first-pass coefficient */   /* I_HASB: keep the oracle coefficient (NLM-handled bands) */
    if (sh > 0.0f) { float boost = v1 * sh * 0.6f * gw; if (a.i[I_NOOVER]) boost = fminf(fmaxf(boost, -2.5f * T), 2.5f * T); v1 += boost; }
    arena[a.i[I_B] + c * px + i] = (a.i[I_FIRST] ? 0.0f : arena[a.i[I_B] + c * px + i]) + v1;
  }
NR_END

/* ---- 7c) 8x8 DCT Wiener (second spatial pass, direction aware). The pilot P (= NLM + wavelet result) is the oracle; the temporally filtered
        image T is the input. Each overlapping 8x8 block (spacing I_STEP) is transformed; coefficient k gets the gain P_k^2 / (P_k^2 + k_n * beta^2 * s_k^2),
        s_k = noise std of that coefficient (from the profile spectrum, F_DCTS) x residual temporal noise g x brightness curve. A fold or a weave runs in
        one direction, so its energy lands in a few coefficients that rise above the noise, where an isotropic band sees it at noise level.
        Partial noise return (beta): the input is P + beta * (T - P), whose noise is beta times that of T (multi-stage denoisers return ~0.3 of the
        removed noise before the second pass). Coefficients with u + v < F_DCTLOW come from the pilot: the coarse bands stay with the wavelets.
        Blocks are accumulated with weight Kaiser window / residual noise power (BM3D aggregation). Thread per block; one launch per position
        class (I_OX, I_OY) so blocks of a launch never overlap and no atomics are needed (same result on every backend).
        I_FIRST = mode: 0 copy group I_A -> I_L, 1 clear accumulators (group I_L, weight plane I_S), 2 block pass, 3 normalise into group I_B
        (minus the residual group I_C, which k_finish adds back). Mode 2: I_A = T, pilot = I_B + I_C, I_G = temporal gain, I_M = structure gate. */
NR_FN void nr_dct8(PV float* b, PV float* t, int inv) {   /* orthonormal 2D DCT-II (inv = 0) or its inverse, in place on b[v*8+u]; t = 64 scratch */
  const float cs[64] = {
    0.353553391f, 0.353553391f, 0.353553391f, 0.353553391f, 0.353553391f, 0.353553391f, 0.353553391f, 0.353553391f,
    0.490392640f, 0.415734806f, 0.277785117f, 0.097545161f, -0.097545161f, -0.277785117f, -0.415734806f, -0.490392640f,
    0.461939766f, 0.191341716f, -0.191341716f, -0.461939766f, -0.461939766f, -0.191341716f, 0.191341716f, 0.461939766f,
    0.415734806f, -0.097545161f, -0.490392640f, -0.277785117f, 0.277785117f, 0.490392640f, 0.097545161f, -0.415734806f,
    0.353553391f, -0.353553391f, -0.353553391f, 0.353553391f, 0.353553391f, -0.353553391f, -0.353553391f, 0.353553391f,
    0.277785117f, -0.490392640f, 0.097545161f, 0.415734806f, -0.415734806f, -0.097545161f, 0.490392640f, -0.277785117f,
    0.191341716f, -0.461939766f, 0.461939766f, -0.191341716f, -0.191341716f, 0.461939766f, -0.461939766f, 0.191341716f,
    0.097545161f, -0.277785117f, 0.415734806f, -0.490392640f, 0.490392640f, -0.415734806f, 0.277785117f, -0.097545161f
  };
  /* the even basis rows are symmetric and the odd ones antisymmetric, so sums and differences of mirrored samples need half the products. Rows, then columns */
  for (int ps = 0; ps < 2; ++ps) {
    PV const float* in = ps == 0 ? b : t; PV float* out = ps == 0 ? t : b; int st = ps == 0 ? 1 : 8, ln = 9 - st;
    for (int r = 0; r < 8; ++r) for (int q = 0; q < 4; ++q) {
      PV const float* v = in + r * ln; PV float* o = out + r * ln;
      if (inv) {
        float e = cs[q] * v[0] + cs[16 + q] * v[2 * st] + cs[32 + q] * v[4 * st] + cs[48 + q] * v[6 * st], d = cs[8 + q] * v[st] + cs[24 + q] * v[3 * st] + cs[40 + q] * v[5 * st] + cs[56 + q] * v[7 * st];
        o[q * st] = e + d; o[(7 - q) * st] = e - d;
      } else {
        int k = 16 * q; float a0 = v[0], a1 = v[st], a2 = v[2 * st], a3 = v[3 * st], a4 = v[4 * st], a5 = v[5 * st], a6 = v[6 * st], a7 = v[7 * st];
        o[2 * q * st] = cs[k] * (a0 + a7) + cs[k + 1] * (a1 + a6) + cs[k + 2] * (a2 + a5) + cs[k + 3] * (a3 + a4);
        o[(2 * q + 1) * st] = cs[k + 8] * (a0 - a7) + cs[k + 9] * (a1 - a6) + cs[k + 10] * (a2 - a5) + cs[k + 11] * (a3 - a4);
      }
    }
  }
}
NR_KERNEL(k_dctw) NR_BEGIN NR_GUARD NR_OFS
  int w = a.i[I_EW], h = a.i[I_EH], px = w * h, mode = a.i[I_FIRST];
  if (mode == 0 || mode == 1 || mode == 3) {
    int i = y * w + x;
    for (int c = 0; c < 3; ++c) {
      if (mode == 0) arena[a.i[I_L] + c * px + i] = arena[a.i[I_A] + c * px + i];
      else if (mode == 1) arena[a.i[I_L] + c * px + i] = 0.0f;
      else { float wt = arena[a.i[I_S] + i]; if (wt > 0.0f) arena[a.i[I_B] + c * px + i] = arena[a.i[I_L] + c * px + i] / wt - arena[a.i[I_C] + c * px + i]; }
    }
    if (mode == 1) arena[a.i[I_S] + i] = 0.0f;
    return;
  }
  int st = a.i[I_STEP], x0 = a.i[I_OX] + 8 * x - 8 + st, y0 = a.i[I_OY] + 8 * y - 8 + st;
  if (x0 >= w || y0 >= h) return;
  const float kw[8] = { 0.438676f, 0.681324f, 0.876840f, 0.985823f, 0.985823f, 0.876840f, 0.681324f, 0.438676f };   /* Kaiser, beta = 2 */
  GP const float* G = arena + a.i[I_G];
  float gm = 0.0f;
  GP const float* SG = arena + a.i[I_M]; float gs = 0.0f;   /* structure gate (k_struct): 0 noise only .. 1 clear detail */
  for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) { gm += nr_at(G, w, h, x0 + i, y0 + j); gs += nr_at(SG, w, h, x0 + i, y0 + j); }
  gm *= (1.0f / 64.0f); float gr = gs * (1.0f / 64.0f) * a.f[F_DCTRG];
  float tb[64], pb[64], sb[64];
  float kn = a.f[F_DCTK], beta = a.f[F_DCTB], low = a.f[F_DCTLOW], wblk = 1.0f, sc = 1.0f, scC = 1.0f;
  for (int c = 0; c < 3; ++c) {
    GP const float* T = arena + a.i[I_A] + c * px; GP const float* P1 = arena + a.i[I_B] + c * px; GP const float* P2 = arena + a.i[I_C] + c * px;
    for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) { tb[j * 8 + i] = nr_at(T, w, h, x0 + i, y0 + j); pb[j * 8 + i] = nr_at(P1, w, h, x0 + i, y0 + j) + nr_at(P2, w, h, x0 + i, y0 + j); }
    nr_dct8(tb, sb, 0); nr_dct8(pb, sb, 0);
    if (c == 0) { sc = NR_CURVE_AT(pb[0] * 0.125f * 0.57735027f); scC = NR_CURVEC_AT(pb[0] * 0.125f * 0.57735027f); }   /* block mean luma (DC / 8) */
    else sc = scC;
    float amt = a.f[F_AMT + c], nf = gm * sc, rn = 0.0f, sn = 0.0f, pr = a.f[F_DCTR];
    if (a.f[F_DCTRA] > 0.0f) {   /* pilot residual noise: with P = S + Np (Np a smoothed copy of the noise N), E (T - P)^2 = s^2 - E Np^2 where no signal was lost */
      float dd = 0.0f, ss = 0.0f;
      for (int v = 0; v < 8; ++v) for (int u = 0; u < 8; ++u) { if ((float)(u + v) < low) continue; float sk = a.f[F_DCTS + c * 36 + NR_DCT_TRI(u, v)] * nf, e = tb[v * 8 + u] - pb[v * 8 + u]; dd += e * e; ss += sk * sk; }
      float rb = ss > 0.0f ? 1.0f - dd / ss : 0.0f; pr += a.f[F_DCTRA] * (rb > 0.0f ? rb : 0.0f);
    }
    pr *= fmaxf(0.0f, 1.0f - gr);   /* clear structure: trust the pilot coefficients as they are */
    for (int v = 0; v < 8; ++v) for (int u = 0; u < 8; ++u) {
      int k = v * 8 + u;
      if ((float)(u + v) < low) { tb[k] = pb[k]; continue; }
      float sk = a.f[F_DCTS + c * 36 + NR_DCT_TRI(u, v)] * nf, s2 = sk * sk;
      float p2 = fmaxf(0.0f, pb[k] * pb[k] - pr * s2), gk = p2 / (p2 + kn * beta * beta * s2 + 1e-20f);
      gk = gk + (1.0f - amt) * (1.0f - gk);
      tb[k] = gk * (pb[k] + beta * (tb[k] - pb[k]));
      rn += gk * gk * s2; sn += s2;
    }
    if (c == 0) wblk = 1.0f / (rn + 0.001f * sn + 1e-20f);   /* luma residual noise power decides the block weight (all channels) */
    nr_dct8(tb, sb, 1);
    GP float* acc = arena + a.i[I_L] + c * px;
    for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) {
      int xx = x0 + i, yy = y0 + j; if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      acc[yy * w + xx] += wblk * kw[i] * kw[j] * tb[j * 8 + i];
    }
  }
  for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) {
    int xx = x0 + i, yy = y0 + j; if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
    arena[a.i[I_S] + yy * w + xx] += wblk * kw[i] * kw[j];
  }
NR_END

/* ---- 7d) compression block deblocking (chroma). Intra codecs (ProRes, DNxHR, MJPEG, ...) code the chroma in 8x8 DCT blocks: at high ISO the
   chroma noise of each block is quantized on its own, so every frame carries a fixed-grid mosaic (with 4:2:2 the block is 16 x 8 image px).
   The temporal and spatial filters treat the block edges as structure and keep them. Each loaded frame gets the grid steps removed here:
   the step across each block boundary is measured per boundary segment (one block long, so it averages over the block) and spread over the
   two half blocks as a linear ramp. The grid (period 8 or 16 px per axis and phase) and the strength (share of the boundary step energy that is
   above the off-grid level, per chroma channel and axis) are measured on the centre frame (k_dbstat / k_dbfin); no grid = no change.
   Step of a segment: S = (R1 - L1) - ((L1 - L2) + (R2 - R1)) / 2 with L2 L1 | R1 R2 = means of pixel pairs (p-4,p-3) (p-2,p-1) | (p,p+1) (p+2,p+3):
   zero for any linear ramp, and robust to the 2 px chroma upsampling blur at the boundary. */
NR_FN float nr_dbstep(PV const float* w) { float L2 = 0.5f * (w[0] + w[1]), L1 = 0.5f * (w[2] + w[3]), R1 = 0.5f * (w[4] + w[5]), R2 = 0.5f * (w[6] + w[7]);
  return (R1 - L1) - 0.5f * ((L1 - L2) + (R2 - R1)); }
NR_FN float nr_dbgate(float s, float t) { float g = 2.0f - fabsf(s) / fmaxf(t, 1e-9f); return g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g); }
/* grid statistics on the centre frame: thread (axis, band). Axis 0 = boundaries between columns, scanned along a band of 8 rows (every second
   band); axis 1 = boundaries between rows, band of 16 columns. Gated step^2 summed per boundary phase (absolute coordinate mod 16) */
NR_KERNEL(k_dbstat) NR_BEGIN NR_GUARD
  int ax = x, b = y, mode = a.i[I_MODE], nb = a.i[I_DBNB];
  int X1 = a.i[I_SRC_C], Y1 = a.i[I_SRC_C + 1], X2 = a.i[I_SRC_C + 2], Y2 = a.i[I_SRC_C + 3];
  GP float* o = arena + a.i[I_STAT] + (ax * nb + b) * NR_DBROW;
  for (int k = 0; k < NR_DBROW; ++k) o[k] = 0.0f;
  int S = ax == 0 ? 8 : 16, c0 = (ax == 0 ? Y1 : X1) + b * 2 * S, lim = ax == 0 ? Y2 : X2, s0 = ax == 0 ? X1 : Y1, L = ax == 0 ? X2 - X1 : Y2 - Y1;
  if (c0 + S > lim) return;
  float w[3][8]; for (int c = 0; c < 3; ++c) for (int k = 0; k < 8; ++k) w[c][k] = 0.0f;
  float ky = a.f[F_DBKY] * a.f[F_DBSIG], kc1 = a.f[F_DBKC] * a.f[F_DBSIG + 1], kc2 = a.f[F_DBKC] * a.f[F_DBSIG + 2];
  for (int t = 0; t < L; ++t) {
    float m[3] = { 0.0f, 0.0f, 0.0f };
    for (int j = 0; j < S; ++j) {
      GP const float* p = ax == 0 ? SRCC_PX(s0 + t, c0 + j) : SRCC_PX(c0 + j, s0 + t);
      float v[3]; nr_rgb2ycc(nr_vf(p[0], mode), nr_vf(p[1], mode), nr_vf(p[2], mode), &v[0], &v[1], &v[2]);
      for (int c = 0; c < 3; ++c) m[c] += v[c];
    }
    for (int c = 0; c < 3; ++c) { for (int k = 0; k < 7; ++k) w[c][k] = w[c][k + 1]; w[c][7] = m[c] / (float)S; }
    if (t < 7) continue;
    int pos = s0 + t - 3, ph = ((pos % 16) + 16) % 16;   /* boundary between pos-1 and pos */
    float cv = NR_CURVE_AT(0.5f * (w[0][3] + w[0][4]) * 0.57735027f);
    float sy = nr_dbstep(w[0]), s1 = nr_dbstep(w[1]), s2 = nr_dbstep(w[2]), gy = nr_dbgate(sy, ky * cv);
    s1 *= gy * nr_dbgate(s1, kc1); s2 *= gy * nr_dbgate(s2, kc2);
    o[ph] += s1 * s1; o[16 + ph] += s2 * s2; o[32 + ph] += 1.0f;
  }
NR_END
/* grid decision (one thread): per axis the phase with the most step energy, period 16 or 8 (8 when the phase 8 apart is as strong), valid when the
   on-grid energy is clearly above the off-grid energy of the same pixel parity (chroma upsampling makes odd/even boundaries differ).
   Gain per chroma channel = (on - off) / on: the share of the boundary steps that the grid adds on top of what any position shows */
NR_KERNEL(k_dbfin) NR_BEGIN NR_GUARD
  int nb = a.i[I_DBNB]; GP float* out = arena + a.i[I_DBINFO];
  for (int ax = 0; ax < 2; ++ax) {
    float e[2][16], n[16]; for (int k = 0; k < 16; ++k) { e[0][k] = 0.0f; e[1][k] = 0.0f; n[k] = 0.0f; }
    for (int b = 0; b < nb; ++b) { GP const float* r = arena + a.i[I_STAT] + (ax * nb + b) * NR_DBROW;
      for (int k = 0; k < 16; ++k) { e[0][k] += r[k]; e[1][k] += r[16 + k]; n[k] += r[32 + k]; } }
    float T[16]; int ph = 0;
    for (int k = 0; k < 16; ++k) { float d = fmaxf(n[k], 1.0f); e[0][k] /= d; e[1][k] /= d; T[k] = e[0][k] + e[1][k]; if (T[k] > T[ph]) ph = k; }
    /* off-grid level: phases +-4 and +-6 from the strongest (same pixel parity, clear of the +-2 px reach of the step measure around both candidate
       grid lines ph and ph + 8) */
    int h = (ph + 8) & 15; float off = 0.0f, offc[2] = { 0.0f, 0.0f };
    for (int k = 4; k <= 12; k += 2) { if (k == 8) continue; int kk = (ph + k) & 15; off += T[kk]; offc[0] += e[0][kk]; offc[1] += e[1][kk]; }
    off *= 0.25f; offc[0] *= 0.25f; offc[1] *= 0.25f;
    /* valid: the strongest phase is above the off-grid level by more than 4 standard errors of a phase mean (white noise only peaks by chance) */
    float sig = 1.0f + 4.0f * sqrtf(2.0f / fmaxf(n[ph], 1.0f));
    int valid = n[ph] > 64.0f && T[ph] > fmaxf(1.1f, sig) * off && T[ph] > 1e-20f;
    int P = (T[h] - off) > 0.3f * (T[ph] - off) ? 8 : 16;
    out[ax * 5] = valid ? 1.0f : 0.0f; out[ax * 5 + 1] = (float)P; out[ax * 5 + 2] = (float)(ph % P);
    for (int c = 0; c < 2; ++c) {
      float on = P == 8 ? 0.5f * (e[c][ph] + e[c][h]) : e[c][ph], of = offc[c];
      float g = on > 1e-20f ? a.f[F_DBGS] * (on - of) / on : 0.0f; out[ax * 5 + 3 + c] = valid ? (g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g)) : 0.0f;
    }
  }
NR_END
/* per tile and frame, on the loaded planes (group I_A, in place). I_FIRST: 0 / 2 = segment steps of axis 0 / 1 into I_C (thread per boundary x
   segment), 1 / 3 = apply them (thread per pixel). Segments run along the other axis' block grid (one block long) */
NR_FN void nr_dbgeom(GP const float* g, int ax, int ew, int eh, int ex0, int ey0, PV int* P, PV int* b0, PV int* nB, PV int* S, PV int* s0, PV int* nS) {
  int o = 1 - ax; *P = (int)g[ax * 5 + 1]; int ph = (int)g[ax * 5 + 2];
  *S = g[o * 5] > 0.5f ? (int)g[o * 5 + 1] : 8; int phs = g[o * 5] > 0.5f ? (int)g[o * 5 + 2] : 0;
  int len = ax == 0 ? ew : eh, wid = ax == 0 ? eh : ew, org = ax == 0 ? ex0 : ey0, orgS = ax == 0 ? ey0 : ex0;
  *b0 = (((ph - org) % *P) + *P) % *P; *nB = *b0 < len ? (len - 1 - *b0) / *P + 1 : 0;
  *s0 = -((((orgS - phs) % *S) + *S) % *S); *nS = (wid - *s0 + *S - 1) / *S;
}
NR_KERNEL(k_deblock) NR_BEGIN
  int ew = a.i[I_EW], eh = a.i[I_EH], px = ew * eh, stage = a.i[I_FIRST], ax = stage >> 1;
  GP const float* g = arena + a.i[I_DBINFO];
  if (g[ax * 5] < 0.5f) return;
  int P, b0, nB, S, s0, nS; nr_dbgeom(g, ax, ew, eh, a.i[I_GX0], a.i[I_GY0], &P, &b0, &nB, &S, &s0, &nS);
  GP float* A = arena + a.i[I_A]; GP float* buf = arena + a.i[I_C];
  if ((stage & 1) == 0) {
    if (x >= nB || y >= nS) return;
    int bp = b0 + x * P; float w[3][8]; for (int c = 0; c < 3; ++c) for (int k = 0; k < 8; ++k) w[c][k] = 0.0f;
    for (int j = 0; j < S; ++j) {
      int r = s0 + y * S + j; r = nr_clampi(r, 0, (ax == 0 ? eh : ew) - 1);
      for (int k = 0; k < 8; ++k) { int q = nr_clampi(bp - 4 + k, 0, (ax == 0 ? ew : eh) - 1); int i = ax == 0 ? r * ew + q : q * ew + r;
        for (int c = 0; c < 3; ++c) w[c][k] += A[c * px + i]; }
    }
    for (int c = 0; c < 3; ++c) for (int k = 0; k < 8; ++k) w[c][k] *= 1.0f / (float)S;
    float cv = NR_CURVE_AT(0.5f * (w[0][3] + w[0][4]) * 0.57735027f);
    float sy = nr_dbstep(w[0]), gy = nr_dbgate(sy, a.f[F_DBKY] * a.f[F_DBSIG] * cv);
    for (int c = 1; c < 3; ++c) { float s = nr_dbstep(w[c]); buf[(y * nB + x) * 2 + c - 1] = s * gy * nr_dbgate(s, a.f[F_DBKC] * a.f[F_DBSIG + c]) * g[ax * 5 + 2 + c]; }
    return;
  }
  if (x >= ew || y >= eh) return;
  int u = ax == 0 ? x : y, v = ax == 0 ? y : x, d = ((u - b0) % P + P) % P, iL = (u - d - b0) / P, hb = P / 2;
  if (u - d - b0 < 0) iL = -1;
  float t = ((float)(v - s0) - 0.5f * (float)(S - 1)) / (float)S; int j0 = (int)floor(t); float fr = t - (float)j0;
  int ja = nr_clampi(j0, 0, nS - 1), jb = nr_clampi(j0 + 1, 0, nS - 1); if (j0 < 0) fr = 0.0f;
  int i = y * ew + x;
  for (int c = 0; c < 2; ++c) {
    float corr = 0.0f;
    if (d < hb && iL >= 0 && iL < nB) { float s = buf[(ja * nB + iL) * 2 + c] * (1.0f - fr) + buf[(jb * nB + iL) * 2 + c] * fr; corr -= 0.5f * s * (1.0f - ((float)d + 0.5f) / (float)hb); }
    int jr = P - 1 - d, iR = iL + 1;
    if (jr < hb && iR >= 0 && iR < nB) { float s = buf[(ja * nB + iR) * 2 + c] * (1.0f - fr) + buf[(jb * nB + iR) * 2 + c] * fr; corr += 0.5f * s * (1.0f - ((float)jr + 0.5f) / (float)hb); }
    A[(c + 1) * px + i] += corr;
  }
NR_END

/* ---- noise view helpers (k_finish, I_VIEW 4..7): each YCbCr (BT.709) channel with its noise contrast-enhanced, like the
   channel panels of a noise-profile window. Y in grey, Cr tinted red, Cb tinted blue. Values are in the working space (after the
   linear-light variance stabilizing transform when Input Data Gamma = Linear), so noise looks about equally strong in darks and brights. */
NR_FN float nr_nvval(GP const float* ar, int oA, int oB, int oC, int hasB, int src, float mix, int px, int c, int i) {
  float raw = ar[oA + c * px + i];
  if (src == 0) return raw;
  float filt = ar[oB + c * px + i] + (hasB ? ar[oC + c * px + i] : 0.0f);
  return raw + (filt - raw) * mix;
}
/* opponent (nr_rgb2ycc) -> BT.709 Y, Cr, Cb (in this order: the panel order) */
NR_FN void nr_opp2ycrcb(float y, float c1, float c2, PV float* o) {
  float r, g, b; nr_ycc2rgb(y, c1, c2, &r, &g, &b);
  float Y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
  o[0] = Y; o[1] = (r - Y) * (1.0f / 1.5748f); o[2] = (b - Y) * (1.0f / 1.8556f);
}
/* k = 0 Y, 1 Cr, 2 Cb. v = value, m = local mean, g = gain. The local mean keeps the picture readable; the deviation (mostly noise) is amplified */
NR_FN void nr_nvcolor(int k, float v, float m, float g, PV float* o) {
  float t = g * (v - m); t = t / (1.0f + 2.0f * fabsf(t));   /* soft limit: noise-sized deviations stay ~linear, edges do not blow out */
  if (k == 0) { float d = m + t; o[0] = d; o[1] = d; o[2] = d; return; }
  float d = 0.5f + 2.0f * m + t;
  if (k == 1) { o[0] = 1.30f * d; o[1] = 0.80f * d; o[2] = 0.88f * d; }
  else        { o[0] = 0.92f * d; o[1] = 0.90f * d; o[2] = 1.30f * d; }
}
/* 5 x 7 glyphs for the panel labels: 0 'Y', 1 'C', 2 'r', 3 'b'. Row 0 = top, bit 4 = left column */
NR_FN int nr_glyph(int g, int row) {
  if (g == 0) return row == 0 || row == 1 ? 17 : (row == 2 ? 10 : 4);
  if (g == 1) return row == 0 || row == 6 ? 14 : (row == 1 || row == 5 ? 17 : 16);
  if (g == 2) return row < 2 ? 0 : (row == 2 ? 22 : (row == 3 ? 25 : 16));
  return row < 2 ? 16 : (row == 2 ? 22 : (row == 3 ? 25 : (row == 6 ? 30 : 17)));
}
/* label "Y" / "Cr" / "Cb" of panel k: 1 where (px, py) (output px from the left / top of the text, font pixel s) is on a glyph */
NR_FN int nr_nvlabel(int k, int px, int py, int s) {
  if (px < 0 || py < 0) return 0;
  int cx = px / s, cy = py / s, ci = cx / 6, col = cx - ci * 6, n = k == 0 ? 1 : 2;
  if (cy > 6 || ci >= n || col > 4) return 0;
  int g = k == 0 ? 0 : (ci == 0 ? 1 : (k == 1 ? 2 : 3));
  return (nr_glyph(g, cy) >> (4 - col)) & 1;
}

/* ---- 8) output: raw I_A, filtered I_B (+ residual I_C when I_HASB), mask I_M. grid = core region */
NR_KERNEL(k_finish) NR_BEGIN NR_GUARD
  int ew = a.i[I_EW], px = ew * a.i[I_EH], i = (y + a.i[I_OY]) * ew + (x + a.i[I_OX]);
  int gx = a.i[I_GX0] + x, gy = a.i[I_GY0] + y, mode = a.i[I_MODE], view = a.i[I_VIEW];
  GP const float* sp = SRCC_PX(gx, gy);
  if (view == 8) {   /* training data (bind_cli only): temporal filter result, noise gain in alpha */
    float t[3]; nr_ycc2rgb(arena[a.i[I_B] + i], arena[a.i[I_B] + px + i], arena[a.i[I_B] + 2 * px + i], &t[0], &t[1], &t[2]);
    GP float* qp = (GP float*)(dst + (nr_i64)(gy - a.i[I_DST + 1]) * (nr_i64)a.i[I_DST + 4]) + 4 * (gx - a.i[I_DST]);
    qp[0] = t[0]; qp[1] = t[1]; qp[2] = t[2]; qp[3] = arena[a.i[I_G] + i];
    return;
  }
  if (view >= 9) {   /* training data: aligned sample of the frame before (9) / after (10), alpha 0 = none */
    GP const float* q = arena + a.i[I_B] + i; int no = q[0] >= 0.5f * NR_AINB_NONE; float t[3]; t[0] = 0.0f; t[1] = 0.0f; t[2] = 0.0f;
    if (!no) nr_ycc2rgb(q[0], q[px], q[2 * px], &t[0], &t[1], &t[2]);
    GP float* qp = (GP float*)(dst + (nr_i64)(gy - a.i[I_DST + 1]) * (nr_i64)a.i[I_DST + 4]) + 4 * (gx - a.i[I_DST]);
    qp[0] = t[0]; qp[1] = t[1]; qp[2] = t[2]; qp[3] = no ? 0.0f : 1.0f;
    return;
  }
  if (view >= 4) {   /* channel noise view: Y / Cr / Cb, or the three side by side (each panel shows the same source strip) */
    int eh = a.i[I_EH], ex = x + a.i[I_OX], ey = y + a.i[I_OY], src = a.i[I_NVSRC], hasB = a.i[I_HASB];
    float v[3], m[3] = { 0.0f, 0.0f, 0.0f }, mv[3], mm[3];
    for (int c = 0; c < 3; ++c) v[c] = nr_nvval(arena, a.i[I_A], a.i[I_B], a.i[I_C], hasB, src, a.f[F_MIX + c], px, c, i);
    for (int dy = -NR_NVR; dy <= NR_NVR; dy += 2) for (int dx = -NR_NVR; dx <= NR_NVR; dx += 2) {
      int q = nr_clampi(ey + dy, 0, eh - 1) * ew + nr_clampi(ex + dx, 0, ew - 1);
      for (int c = 0; c < 3; ++c) m[c] += nr_nvval(arena, a.i[I_A], a.i[I_B], a.i[I_C], hasB, src, a.f[F_MIX + c], px, c, q);
    }
    for (int c = 0; c < 3; ++c) m[c] *= 1.0f / (float)((NR_NVR + 1) * (NR_NVR + 1));
    nr_opp2ycrcb(v[0], v[1], v[2], mv); nr_opp2ycrcb(m[0], m[1], m[2], mm);
    int pw = a.i[I_NVPW], dx1 = a.i[I_DST], dx2 = a.i[I_DST + 2], dy1 = a.i[I_DST + 1], s = a.i[I_NVLBL];
    int np = view == 7 ? 3 : 1;
    for (int p = 0; p < np; ++p) {
      int k = view == 7 ? p : view - 4, lx, x0p, wp;   /* lx = column inside the panel, x0p / wp = panel left edge / width (output px) */
      if (view == 7) { lx = gx - a.i[I_NVX0]; x0p = dx1 + p * pw; wp = p < 2 ? pw : dx2 - dx1 - 2 * pw; if (lx >= wp) continue; }
      else { lx = gx - dx1; x0p = dx1; wp = dx2 - dx1; }
      int ox = x0p + lx; if (ox < dx1 || ox >= dx2) continue;
      float o[3]; nr_nvcolor(k, mv[k], mm[k], a.f[F_NVG + k], o);
      for (int c = 0; c < 3; ++c) o[c] = nr_vi(fminf(fmaxf(o[c], 0.0f), 1.0f), mode);   /* back to the clip's encoding so the viewer shows it as computed */
      if (view == 7 && p > 0 && lx < (s > 2 ? s / 2 : 1)) { o[0] = 0.0f; o[1] = 0.0f; o[2] = 0.0f; }   /* panel separator */
      if (s > 0) {   /* label at the bottom right (OFX images are bottom-up: dy1 is the bottom row) */
        int n = k == 0 ? 1 : 2, tw = n * 6 * s - s, bx1 = wp - 3 * s - tw - s, bx2 = wp - 2 * s, by1 = dy1 + 2 * s, by2 = by1 + 9 * s;
        if (lx >= bx1 && lx < bx2 && gy >= by1 && gy < by2) {
          if (nr_nvlabel(k, lx - bx1 - s, by2 - 1 - gy - s, s)) { o[0] = nr_vi(1.0f, mode); o[1] = o[0]; o[2] = o[0]; }
          else { o[0] *= 0.3f; o[1] *= 0.3f; o[2] *= 0.3f; }
        }
      }
      GP float* qp = (GP float*)(dst + (nr_i64)(gy - a.i[I_DST + 1]) * (nr_i64)a.i[I_DST + 4]) + 4 * (ox - dx1);
      qp[0] = o[0]; qp[1] = o[1]; qp[2] = o[2]; qp[3] = sp[3];
    }
    return;
  }
  float f[3];
  for (int c = 0; c < 3; ++c) {
    float raw = arena[a.i[I_A] + c * px + i];
    float filt = arena[a.i[I_B] + c * px + i] + (a.i[I_HASB] ? arena[a.i[I_C] + c * px + i] : 0.0f);
    f[c] = raw + (filt - raw) * a.f[F_MIX + c];
  }
  float r, g, b; nr_ycc2rgb(f[0], f[1], f[2], &r, &g, &b);
  float o[3]; o[0] = nr_vi(r, mode); o[1] = nr_vi(g, mode); o[2] = nr_vi(b, mode);
  if (view == 1) { o[0] = sp[0]; o[1] = sp[1]; o[2] = sp[2]; }
  else if (view == 2) { for (int c = 0; c < 3; ++c) o[c] = 0.5f + 8.0f * (sp[c] - o[c]); }
  else if (view == 3) {
    float m = fminf(fmaxf(arena[a.i[I_M] + i], 0.0f), 1.0f) * 0.6f;
    o[0] = sp[0] + (0.1f - sp[0]) * m; o[1] = sp[1] + (0.3f - sp[1]) * m; o[2] = sp[2] + (1.0f - sp[2]) * m;
  }
  GP float* dp = (GP float*)(dst + (nr_i64)(gy - a.i[I_DST + 1]) * (nr_i64)a.i[I_DST + 4]) + 4 * (gx - a.i[I_DST]);
  dp[0] = o[0]; dp[1] = o[1]; dp[2] = o[2]; dp[3] = sp[3];
NR_END

/* ---- AI refinement: a small U-Net (3x3 convolutions + ReLU, three resolution levels) predicts a correction of the classic result
        in units of the local noise std. Run on horizontal strips of the tile (NR_AI_STRIP rows starting at tile row I_OY, I_AISW columns from tile column I_OX):
        I_FIRST 1: features of the strip -> I_AIOUT (NR_AI_NF planes): (o - box5(o)) / s0, (x - o) / sigma(L), sigma(L) / s0, 4L - 2,
                   (t - o) / (g sigma(L)), 4g - 2: t = temporal result before the spatial stages, g = its noise gain (detail the spatial stages removed is still in t)
                   o = classic result (I_A + I_B plane groups), x = noisy centre (I_C), L = mean RGB of o, sigma = profile std x brightness curve
        I_FIRST 2: 3x3 convolution I_AIIN (I_AICIN planes) -> I_AIOUT (I_AICOUT planes), zero outside the strip, optional ReLU
        I_FIRST 4: 2x2 convolution with stride 2 (input level = twice the output size) + ReLU
        I_FIRST 5: 2x2 transposed convolution with stride 2 (input level = half the output size) + skip planes I_AISKIP, then ReLU
                   2, 4, 5: launch rows = I_AISH x output groups; row block g computes output channels g*NR_AI_G .. +NR_AI_G-1
        I_FIRST 3: correction (I_AIIN planes 0..2) x sigma(L) x strength -> tile plane group I_AIOUT, without the NR_AI_PAD rows at each strip edge */
#if defined(__CUDACC__)
  #define NR_UNROLL _Pragma("unroll")   /* keep the NR_AI_G accumulators in registers */
#else
  #define NR_UNROLL
#endif
NR_KERNEL(k_ai) NR_BEGIN NR_GUARD
  int mode = a.i[I_FIRST], w = a.i[I_EW], h = a.i[I_EH], sw = a.i[I_AISW], sr = a.i[I_AISH], spx = sw * sr;
  if (mode == 2 || mode >= 4) {
    float acc[NR_AI_G];
    int g = y / a.i[I_AIYN], sy = y - g * a.i[I_AIYN] + a.i[I_AIY0], cin = a.i[I_AICIN], taps = mode == 2 ? 9 : 4;
    GP const float* W = arena + a.i[I_AIW] + g * (cin * taps + 1) * NR_AI_G;
    NR_UNROLL for (int co = 0; co < NR_AI_G; ++co) acc[co] = W[cin * taps * NR_AI_G + co];
    if (mode == 5) {
      int isw = sw / 2, ipx = isw * (sr / 2), k = (sy & 1) * 2 + (x & 1);
      GP const float* in = arena + a.i[I_AIIN] + (sy / 2) * isw + x / 2;
      for (int ci = 0; ci < cin; ++ci) {
        float v = in[ci * ipx]; GP const float* wr = W + (ci * 4 + k) * NR_AI_G;
        NR_UNROLL for (int co = 0; co < NR_AI_G; ++co) acc[co] += wr[co] * v;
      }
      GP const float* sk = arena + a.i[I_AISKIP] + g * NR_AI_G * spx + sy * sw + x;
      NR_UNROLL for (int co = 0; co < NR_AI_G; ++co) acc[co] += sk[co * spx];
    } else {
      int dn = mode == 4, isw = dn ? sw * 2 : sw, ish = dn ? sr * 2 : sr, ipx = isw * ish;
      for (int ci = 0; ci < cin; ++ci) {
        GP const float* in = arena + a.i[I_AIIN] + ci * ipx;
        for (int k = 0; k < taps; ++k) {
          int yy = dn ? sy * 2 + k / 2 : sy + k / 3 - 1, xx = dn ? x * 2 + k % 2 : x + k % 3 - 1;
          if (yy < 0 || yy >= ish || xx < 0 || xx >= isw) continue;
          float v = in[yy * isw + xx]; GP const float* wr = W + (ci * taps + k) * NR_AI_G;
          NR_UNROLL for (int co = 0; co < NR_AI_G; ++co) acc[co] += wr[co] * v;
        }
      }
    }
    int cout = a.i[I_AICOUT] - g * NR_AI_G, relu = a.i[I_AIRELU];
    GP float* out = arena + a.i[I_AIOUT] + g * NR_AI_G * spx + sy * sw + x;
    NR_UNROLL for (int co = 0; co < NR_AI_G; ++co) if (co < cout) out[co * spx] = relu ? fmaxf(acc[co], 0.0f) : acc[co];
    return;
  }
  int ty = a.i[I_OY] + y, tx = a.i[I_OX] + x, px = w * h;
  if (ty < 0 || ty >= h || tx >= w) { if (mode == 1) for (int c = 0; c < NR_AI_NF; ++c) arena[a.i[I_AIOUT] + c * spx + y * sw + x] = 0.0f; return; }
  int i = ty * w + tx;
  float o[3], sg[3];
  for (int c = 0; c < 3; ++c) o[c] = arena[a.i[I_A] + c * px + i] + arena[a.i[I_B] + c * px + i];
  float ln = o[0] * 0.57735027f, cy = NR_CURVE_AT(ln), cc = NR_CURVEC_AT(ln);
  sg[0] = fmaxf(a.f[F_AIS0] * cy, 1e-5f); sg[1] = fmaxf(a.f[F_AIS0 + 1] * cc, 1e-5f); sg[2] = fmaxf(a.f[F_AIS0 + 2] * cc, 1e-5f);
  if (mode == 3) {
    if (y >= sr) return;                                  /* strip end. The host never launches past it, but without this exit pocl compiles the whole kernel worse (AI about 25% slower) */
    for (int c = 0; c < 3; ++c) arena[a.i[I_AIOUT] + c * px + i] = arena[a.i[I_AIIN] + c * spx + y * sw + x] * sg[c] * a.f[F_AIAMT];
    return;
  }
  /* mode 1: features */
  float bx[3] = { 0.0f, 0.0f, 0.0f };
  for (int dy = -2; dy <= 2; ++dy) {
    int yy = nr_clampi(ty + dy, 0, h - 1);
    for (int dx = -2; dx <= 2; ++dx) {
      int j = yy * w + nr_clampi(tx + dx, 0, w - 1);
      for (int c = 0; c < 3; ++c) bx[c] += arena[a.i[I_A] + c * px + j] + arena[a.i[I_B] + c * px + j];
    }
  }
  GP float* F = arena + a.i[I_AIOUT] + y * sw + x;
  for (int c = 0; c < 3; ++c) {
    float s0 = fmaxf(a.f[F_AIS0 + c], 1e-6f);
    F[c * spx] = (o[c] - bx[c] * (1.0f / 25.0f)) / s0;
    F[(3 + c) * spx] = (arena[a.i[I_C] + c * px + i] - o[c]) / sg[c];
    F[(6 + c) * spx] = sg[c] / s0;
  }
  F[9 * spx] = ln * 4.0f - 2.0f;
  float g = fmaxf(arena[a.i[I_AIGN] + i], 0.1f);
  for (int c = 0; c < 3; ++c) F[(10 + c) * spx] = (arena[a.i[I_AIT] + c * px + i] - o[c]) / (sg[c] * g);
  F[13 * spx] = g * 4.0f - 2.0f;
  for (int s = 0; s < 2; ++s) {                           /* the aligned samples of the frames before / after, 0 where there is none */
    GP const float* q = arena + a.i[I_AINB] + s * 3 * px + i; int no = q[0] >= 0.5f * NR_AINB_NONE;
    for (int c = 0; c < 3; ++c) F[(14 + 3 * s + c) * spx] = no ? 0.0f : fminf(fmaxf((q[c * px] - o[c]) / sg[c], -8.0f), 8.0f);
  }
NR_END
#endif
