// nr_pipeline.cpp - 백엔드에 독립적인 타일 파이프라인 (호스트 로직)
#include "nr_ai_weights.h"
#include "nr_api.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <vector>
#include <cmath>
namespace nr {

// ---------------------------------------------------------------- 노이즈 분포 보정
// 프로파일의 대역별 sigma 로 노이즈 장을 합성해(주기 경계, 채널 독립), 커널과 같은 식으로 패치 거리를 계산하고 평균/표준편차를 잰다.
// 흰 노이즈면 이전 버전의 상수(평균 2, 3x3 표준편차 약 0.58, 5x5 약 0.57)와 같아지고, 상관된 노이즈면 분포가 넓어진 만큼 가중치가 완만해진다.
static NoiseCalib compute_calib(const Params& P) {
  const int S = 96, N = S * S; float g[kBands]; white_band_gain(g);
  std::mt19937 rng(0x5EED); std::normal_distribution<float> nd(0.f, 1.f);
  const float k1[5] = { 1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16 };
  auto wrap = [S](int v) { v %= S; return v < 0 ? v + S : v; };
  auto synth = [&](int c, std::vector<float>& out) {
    std::vector<float> cur(N), nxt(N), tmp(N); out.assign(N, 0.f); for (auto& v : cur) v = nd(rng);
    for (int j = 0; j < kBands; ++j) {
      int st = 1 << j; float s = P.sigma[c][j] / std::max(1e-12f, g[j]);
      for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) { float a = 0; for (int t = -2; t <= 2; ++t) a += k1[t + 2] * cur[y * S + wrap(x + t * st)]; tmp[y * S + x] = a; }
      for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) { float a = 0; for (int t = -2; t <= 2; ++t) a += k1[t + 2] * tmp[wrap(y + t * st) * S + x]; nxt[y * S + x] = a; }
      for (int i = 0; i < N; ++i) out[i] += (cur[i] - nxt[i]) * s;
      cur.swap(nxt);
    }
    float s5 = P.sigma[c][kBands - 1] / std::max(1e-12f, g[kBands - 1]); for (int i = 0; i < N; ++i) out[i] += cur[i] * s5;   // 남은 저주파는 마지막 대역 수준으로
  };
  std::vector<float> A[3], B[3]; for (int c = 0; c < 3; ++c) { synth(c, A[c]); synth(c, B[c]); }
  float inv[3]; for (int c = 0; c < 3; ++c) inv[c] = 1.f / std::max(1e-12f, P.sig0[c] * P.sig0[c]);
  NoiseCalib K;
  { // 시간 필터: 독립인 두 프레임 노이즈의 3x3 패치 거리 (k_temporal / nr_distFull 과 같은 식)
    double s = 0, s2 = 0; int n = 0; const float wc[3] = { 0.5f, 0.25f, 0.25f }, lf = P.localFlicker; std::vector<float> qs;
    for (int y = 0; y < S; y += 2) for (int x = 0; x < S; x += 2) {
      float D = 0;
      for (int c = 0; c < 3; ++c) { float d[9], m = 0; int i = 0;
        for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k, ++i) { int q = wrap(y + j) * S + wrap(x + k); d[i] = B[c][q] - A[c][q]; m += d[i]; }
        m /= 9.f; float e = 0; for (int q = 0; q < 9; ++q) { float t = d[q] - lf * m; e += t * t; } D += wc[c] * e / 9.f * inv[c]; }
      s += D; s2 += (double)D * D; ++n; qs.push_back(D);
    }
    double mu = s / n; K.tD0 = (float)mu; K.tSD = (float)std::sqrt(std::max(1e-6, s2 / n - mu * mu));
    std::sort(qs.begin(), qs.end()); K.tQ = qs.empty() ? 1.f : qs[qs.size() / 4];
  }
  { // 시간 필터 가이드: 각 프레임의 루마를 한 번(간격 1) 흐린 값의 3x3 패치 거리 (k_distY 와 같은 식, 가이드 평면 기준)
    std::vector<float> gA(N), gB(N), t1(N); const float lf = P.localFlicker;
    auto blur1 = [&](const std::vector<float>& in, std::vector<float>& o) {
      for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) { float a = 0; for (int t = -2; t <= 2; ++t) a += k1[t + 2] * in[y * S + wrap(x + t)]; t1[y * S + x] = a; }
      for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) { float a = 0; for (int t = -2; t <= 2; ++t) a += k1[t + 2] * t1[wrap(y + t) * S + x]; o[y * S + x] = a; } };
    blur1(A[0], gA); blur1(B[0], gB);
    double s = 0, s2 = 0; int n = 0; std::vector<float> qs;
    for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) {
      float d[9], m = 0; int i = 0;
      for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k, ++i) { int q = wrap(y + j) * S + wrap(x + k); d[i] = gB[q] - gA[q]; m += d[i]; }
      m /= 9.f; float e = 0; for (int q = 0; q < 9; ++q) { float t = d[q] - lf * m; e += t * t; }
      float D = e / 9.f * inv[0]; s += D; s2 += (double)D * D; ++n; qs.push_back(D);
    }
    double mu = s / n; K.tgD0 = (float)mu; K.tgSD = (float)std::sqrt(std::max(1e-12, s2 / n - mu * mu));
    std::sort(qs.begin(), qs.end()); K.tgQ = qs[qs.size() / 4];
    double ws = 0, ws2 = 0;                                  // 넓은 영역 검사 (nr_distWide 와 같은 식)
    for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) {
      float d[9], m = 0;
      for (int c = 0; c < 9; ++c) { float v = 0; for (int q = 0; q < 4; ++q) { int i = wrap(y + 4 * (c / 3) - 5 + 2 * (q >> 1)) * S + wrap(x + 4 * (c % 3) - 5 + 2 * (q & 1)); v += gB[i] - gA[i]; } d[c] = 0.25f * v; m += d[c]; }
      m /= 9.f; float e = 0; for (int c = 0; c < 9; ++c) { float t = d[c] - lf * m; e += t * t; }
      const float D = e / 9.f * inv[0]; ws += D; ws2 += (double)D * D;
    }
    { const int C = S / 4; std::vector<float> q(C * C, 0.f); double e = 0;   // 영역 일치 검사 (k_dense 2, 3 과 같은 식)
      for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) q[(y / 4) * C + x / 4] += (B[0][y * S + x] - A[0][y * S + x]) / 16.f;
      for (int y = 0; y < C; ++y) for (int x = 0; x < C; ++x) { float d = 0; for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k) d += (j ? 0.25f : 0.5f) * (k ? 0.25f : 0.5f) * q[(y + j + C) % C * C + (x + k + C) % C]; e += d * d; }
      K.mmD0 = (float)std::max(1e-9, e / (C * C) * inv[0]); }
    mu = ws / N; K.twD0 = (float)mu; K.twSD = (float)std::sqrt(std::max(1e-12, ws2 / N - mu * mu));
  }
  { // NLM: 같은 프레임 안 두 위치의 5x5 루마 패치 거리. 상관된 노이즈는 가까운 위치일수록 거리가 작다 -> 링별 평균
    double s[9] = {}, s2a = 0, sa = 0; int n[9] = {}; int na = 0;
    for (int y = 0; y < S; y += 3) for (int x = 0; x < S; x += 3)
      for (int dy = -8; dy <= 8; dy += 1) for (int dx = -8; dx <= 8; dx += 1) {
        int r = std::max(std::abs(dx), std::abs(dy)); if (r == 0) continue; if ((dx + dy) & 1) continue;   // 링마다 충분한 표본을 유지하며 계산량 절반
        float e = 0; for (int j = -2; j <= 2; ++j) for (int k = -2; k <= 2; ++k) { float d = A[0][wrap(y + j) * S + wrap(x + k)] - A[0][wrap(y + j + dy) * S + wrap(x + k + dx)]; e += d * d; }
        float D = e / 25.f * inv[0]; s[r] += D; ++n[r]; if (r >= 2) { sa += D; s2a += (double)D * D; ++na; }
      }
    for (int r = 1; r <= 8; ++r) K.nD0[r - 1] = n[r] ? (float)(s[r] / n[r]) : 2.f;
    double mu = sa / std::max(1, na); K.nSD = (float)std::sqrt(std::max(1e-6, s2a / std::max(1, na) - mu * mu));
  }
  { // NLM 가이드: 루마를 레벨 2 까지 흐린 값의 두 위치 차이 (k_blur 두 번과 같은 커널, 주기 경계)
    std::vector<float> t1(N), t2(N), Gb(N); const std::vector<float>& a0 = A[0];
    auto pass = [&](const std::vector<float>& in, std::vector<float>& o, int st, bool horiz) {
      for (int y = 0; y < S; ++y) for (int x = 0; x < S; ++x) { float a = 0; for (int t = -2; t <= 2; ++t) a += k1[t + 2] * (horiz ? in[y * S + wrap(x + t * st)] : in[wrap(y + t * st) * S + x]); o[y * S + x] = a; } };
    pass(a0, t1, 1, true); pass(t1, t2, 1, false); pass(t2, t1, 2, true); pass(t1, Gb, 2, false);
    double s[9] = {}, s2a = 0, sa = 0; int n[9] = {}, na = 0;
    for (int y = 0; y < S; y += 2) for (int x = 0; x < S; x += 2) for (int dy = -8; dy <= 8; ++dy) for (int dx = -8; dx <= 8; ++dx) {
      int r = std::max(std::abs(dx), std::abs(dy)); if (r == 0) continue;
      float d = Gb[y * S + x] - Gb[wrap(y + dy) * S + wrap(x + dx)]; float D = d * d * inv[0]; s[r] += D; ++n[r]; if (r >= 2) { sa += D; s2a += (double)D * D; ++na; } }
    for (int r = 1; r <= 8; ++r) K.gD0[r - 1] = n[r] ? (float)(s[r] / n[r]) : 0.1f;
    double mu = sa / std::max(1, na); K.gSD = (float)std::sqrt(std::max(1e-8, s2a / std::max(1, na) - mu * mu));
  }
  { // 8x8 DCT 계수별 노이즈 표준편차 (k_dctw): 합성 노이즈 장을 겹치는 8x8 블록(간격 2)으로 DCT 해 계수마다 평균 제곱. (u,v) 와 (v,u) 는 평균해 36 개로 줄인다
    float cs[64]; for (int u = 0; u < 8; ++u) for (int x = 0; x < 8; ++x) cs[u * 8 + x] = (u == 0 ? std::sqrt(1.f / 8) : std::sqrt(2.f / 8)) * std::cos((2 * x + 1) * u * 3.14159265358979f / 16.f);
    for (int c = 0; c < 3; ++c) {
      double acc[64] = {}; int nb = 0; float b[64], t[64];
      for (int y = 0; y < S; y += 2) for (int x = 0; x < S; x += 2) {
        for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) b[j * 8 + i] = A[c][wrap(y + j) * S + wrap(x + i)];
        for (int r = 0; r < 8; ++r) for (int k = 0; k < 8; ++k) { float s2 = 0; for (int q = 0; q < 8; ++q) s2 += cs[k * 8 + q] * b[r * 8 + q]; t[r * 8 + k] = s2; }
        for (int k = 0; k < 8; ++k) for (int cc = 0; cc < 8; ++cc) { float s2 = 0; for (int q = 0; q < 8; ++q) s2 += cs[k * 8 + q] * t[q * 8 + cc]; acc[k * 8 + cc] += (double)s2 * s2; }
        ++nb;
      }
      for (int v = 0; v < 8; ++v) for (int u = v; u < 8; ++u) K.dctS[c][NR_DCT_TRI(u, v)] = (float)std::sqrt(0.5 * (acc[v * 8 + u] + acc[u * 8 + v]) / nb);
    }
  }
  return K;
}
NoiseCalib calibrate_noise(const Params& P) {
  static std::mutex m; static std::map<std::vector<float>, NoiseCalib> cache;
  std::vector<float> key(&P.sigma[0][0], &P.sigma[0][0] + 3 * kBands); key.push_back(P.localFlicker);
  { std::lock_guard<std::mutex> g(m); auto it = cache.find(key); if (it != cache.end()) return it->second; }
  NoiseCalib K = compute_calib(P);
  std::lock_guard<std::mutex> g(m); if (cache.size() > 64) cache.clear(); cache[key] = K; return K;
}

namespace {
void setImg(KArgs& a, int base, const ImgRef& s) { a.i[base] = s.x1; a.i[base + 1] = s.y1; a.i[base + 2] = s.x2; a.i[base + 3] = s.y2; a.i[base + 4] = s.rowBytes; }
KArgs mk() { KArgs a; std::memset(&a, 0, sizeof(a)); return a; }

struct TilePlan { int coreW = 0, coreH = 0; size_t extPx = 0; };
// 메모리 예산 안에서 타일 크기를 정한다. 예산이 작으면 높이를 먼저, 그래도 부족하면 폭을 줄인다.
TilePlan plan_tiles(size_t budget, int planes, int rw, int rh, int Hh) {
  TilePlan t; const size_t maxPx = std::max<size_t>(1, budget / ((size_t)planes * 4));
  const int minH = 64; t.coreW = std::min(rw, 2048);
  while (t.coreW > 128 && (size_t)(t.coreW + 2 * Hh + 32) * (minH + 2 * Hh + 32) > maxPx) t.coreW /= 2;
  int rowsExt = (int)(maxPx / (size_t)(t.coreW + 2 * Hh + 32)) - 32;
  t.coreH = std::min(rh, std::max(minH, rowsExt - 2 * Hh));
  t.extPx = (size_t)(t.coreW + 2 * Hh + 32) * (t.coreH + 2 * Hh + 32);   // 타일 원점을 32px 격자에 맞추므로 여유 32
  return t;
}
}

bool run_pipeline(Backend& be, const RenderJob& J, std::string& err, bool* outOfMemory) {
  if (outOfMemory) *outOfMemory = false;
  const Params& P = J.P;
  const bool nvOnly = noise_view_only(P);                   // 입력 프레임의 채널 노이즈 보기: 불러오기 + 출력 커널만
  if (J.centerIdx < 0 || J.centerIdx >= J.nFrames) { err = "bad center frame index"; return false; }
  ImgRef fr[kMaxFrames]; int frIdx[kMaxFrames]; int nF = 0;   // frIdx: 프레임의 시간축 위치 (센터 = centerIdx)
  frIdx[nF] = J.centerIdx; fr[nF++] = J.frames[J.centerIdx];
  if (P.radius > 0 && !nvOnly) for (int i = 0; i < J.nFrames && nF < kMaxFrames; ++i) if (i != J.centerIdx && J.frames[i].data) { frIdx[nF] = i; fr[nF++] = J.frames[i]; }
  const ImgRef cen = fr[0];
  if (!cen.data) { err = "no source frame"; return false; }
  const int nU = nF, nNb = nU - 1;

  // 계산 영역. 세 패널 보기(view 7)는 출력 폭을 셋으로 나누고, 원본의 같은 세로 띠(패널 폭, 가로 위치 nvPos)를 계산해 k_finish 가 세 패널에 채널별로 쓴다
  int RX1 = J.rx1, RY1 = J.ry1, RX2 = J.rx2, RY2 = J.ry2, nvPW = 0, nvX0 = 0;
  if (P.view == 7) {
    const int Wd = J.dst.x2 - J.dst.x1, W = cen.x2 - cen.x1; nvPW = Wd / 3; const int cw = std::min(Wd - 2 * nvPW, W);
    if (nvPW <= 0 || cw <= 0) return true;
    nvX0 = cen.x1 + std::max(0, std::min(W - cw, (int)std::lround(P.nvPos * W - cw * 0.5))); RX1 = nvX0; RX2 = nvX0 + cw;
  }
  const int rw = RX2 - RX1, rh = RY2 - RY1;
  if (rw <= 0 || rh <= 0) return true;
  const bool w2 = P.spatial && P.wien2 > 0.f;                // 2단계 오라클 위너 (평면 3개 추가)
  const bool tg = P.tGuide > 0 && nNb > 0;                    // 시간 필터 가이드 평면 (프레임당 1장)
  const bool fine = P.fineMotion && P.motionRange > 0 && nNb > 0;   // 세밀한 모션: 한 장씩 노이즈를 줄인 프레임(3평면씩)과 4x4 화소 벡터
  const bool rmatch = fine && P.mmW > 0.f;                    // 영역 일치 검사: 이웃마다 칸당 1값
  const bool useAI = P.ai && P.aiAmt > 0.f && P.spatial && !nvOnly, aiNb = useAI || P.view >= 9;   // aiNb: AI 가 보는, 위치를 맞춘 앞뒤 프레임 (6 평면)
  const int planes = nvOnly ? 3 : 3 * nU + 19 + (aiNb ? 6 : 0) + (fine ? 3 * nU + nNb / 8 + 2 + (rmatch ? nNb / 16 + 1 : 0) : 0) + (nU > 13 ? (nU + 15) / 16 : 0) + (w2 ? 3 : 0) + (tg ? nU : 0), Hh = halo_for(P);   // 1/4 해상도 평면과 모션 벡터는 남는 1 평면에 들어간다 (13프레임까지). 그보다 많으면 늘린다
  const bool useME = P.motionRange > 0 && nNb > 0;
  const bool dct = P.spatial && P.dctw > 0.f && !P.sharpen;   // 8x8 DCT 위너 (샤프닝을 켜면 웨이블릿 대역의 샤프닝을 덮어쓰므로 쓰지 않는다)
  const bool fb = useME && P.fbTol > 0.f;                     // 순/역 모션 일관성 검사: 역방향(이웃 -> 센터) 벡터도 구한다

  // 프레임 통계 영역 (이미지 단위, 타일과 무관)
  const int W = cen.x2 - cen.x1, H = cen.y2 - cen.y1;
  const int stride = std::max(2, (int)std::sqrt((double)W * H / 200000.0));
  const int cols = (W + stride - 1) / stride, rows = (H + stride - 1) / stride;
  const bool dbk = P.deblock && !nvOnly;                     // 압축 블록 디블로킹: 센터 프레임 격자 통계(띠별) + 격자 표
  const int dbNB = std::max((H + 15) / 16, (W + 31) / 32) + 1;
  const size_t dbFloats = dbk ? (size_t)2 * dbNB * NR_DBROW + NR_DBINFO : 0;
  const size_t binFloats = nNb > 0 && P.tScMax > 0.f ? (size_t)((cols + 1) / 2 * 2) * ((rows + 1) / 2) : 0;   // k_stats 가 표본별 히스토그램 칸 번호를 잠시 두는 곳 (그림 크기로 정해진다, 최대 약 23만 값)
  const size_t statFloats = (size_t)nU * ((size_t)rows * NR_STATROW + NR_INFO_STRIDE) + dbFloats;

  // 작업 버퍼: 실패하면 캐시를 비우고 다시, 그래도 실패하면 타일을 작게 나눠 재시도 (8K 에서 VRAM 이 빠듯할 때 렌더 실패 대신 느려지게)
  size_t budget = std::min(J.tileBytes, std::min(be.maxAllocBytes(), (size_t)6 << 30));
  // AI 보정: 가중치(한 번 올림) + 띠(NR_AI_STRIP 행) 작업 평면(해상도 단계마다 채널 수 x 2벌). 타일 평면과 따로 두어 타일 크기 계획을 바꾸지 않는다
  size_t aiFloats = 0;
  TilePlan tp; void* arena = nullptr; size_t offStat = 0; int attempts = 0;
  for (int attempt = 0; attempt < 8 && !arena; ++attempt) {
    attempts = attempt + 1;
    tp = plan_tiles(budget, planes, rw, rh, Hh); offStat = std::max(tp.extPx * planes, binFloats);   // 렌더 창이 아주 작으면 타일 평면이 칸 번호보다 작다
    aiFloats = useAI ? (size_t)kAiWeightCount + (size_t)2 * (kAiCh[0] + kAiCh[1] / 4 + kAiCh[2] / 16) * (tp.coreW + 2 * Hh + 36) * NR_AI_STRIP : 0;
    if (offStat + statFloats + aiFloats >= (size_t)0x7fffffff) { budget /= 2; continue; }   // 커널 오프셋은 32비트
    arena = be.alloc(offStat + statFloats + aiFloats);
    if (!arena) { be.trim(); arena = be.alloc(offStat + statFloats + aiFloats); }
    if (!arena) { if (budget <= ((size_t)64 << 20)) break; budget /= 2; }
  }
  if (!arena) { err = "out of memory (work buffer)"; if (outOfMemory) *outOfMemory = true; return false; }
  const size_t offInfo = offStat + (size_t)nU * rows * NR_STATROW;
  const size_t offAiW = offStat + statFloats, offAiS = offAiW + kAiWeightCount;
  if (useAI) be.upload(arena, offAiW, kAiWeights, kAiWeightCount);
  const size_t offDb = offInfo + (size_t)nU * NR_INFO_STRIDE, offDbInfo = offDb + (size_t)2 * dbNB * NR_DBROW;
  const int coreW = tp.coreW, coreH = tp.coreH; const size_t extPx = tp.extPx;
  if (J.planOut) {
    TilePlanInfo& o = *J.planOut; o = TilePlanInfo(); o.nFrames = nU; o.planes = planes; o.halo = Hh; o.coreW = coreW; o.coreH = coreH;
    o.tilesX = (rw + coreW - 1) / coreW; o.tilesY = (rh + coreH - 1) / coreH; o.arenaBytes = (offStat + statFloats + aiFloats) * sizeof(float); o.budgetBytes = budget; o.allocAttempts = attempts;
    double px = 0; for (int y0 = 0; y0 < rh; y0 += coreH) for (int x0 = 0; x0 < rw; x0 += coreW) px += (double)(std::min(coreW, rw - x0) + 2 * Hh) * (std::min(coreH, rh - y0) + 2 * Hh);
    o.overlap = px / ((double)rw * rh);   // 가장자리 타일도 이미지 밖 헤일로까지 계산하므로(경계 복제) 같은 식으로 센다
  }

  const float inv[3] = { 1.f / std::max(1e-12f, P.sig0[0]*P.sig0[0]), 1.f / std::max(1e-12f, P.sig0[1]*P.sig0[1]), 1.f / std::max(1e-12f, P.sig0[2]*P.sig0[2]) };
  const NoiseCalib K = calibrate_noise(P);
  const float tsdW = 0.58f, nsdW = 0.566f;                  // 흰 노이즈에서의 표준편차: 기존 상수들의 기준
  if (nNb > 0) {
    for (int f = 1; f < nU; ++f) {
      KArgs a = mk(); a.i[I_STRIDE] = stride; a.i[I_COLS] = cols; a.i[I_MODE] = P.gammaMode;
      for (int k = 0; k < 3; ++k) a.f[F_INV + k] = inv[k];
      for (int q = 0; q < 8; ++q) { a.f[F_CURVE + q] = P.curve[q]; a.f[F_CURVEC + q] = P.curveC[q]; }
      a.f[F_LF] = P.localFlicker; a.f[F_SCMAX] = P.tScMax; a.f[F_FWDG] = 4.f * K.tgQ;
      a.i[I_STAT] = (int)(offStat + (size_t)f * rows * NR_STATROW); setImg(a, I_SRC_C, cen); setImg(a, I_SRC_F, fr[f]);
      a.i[I_C] = 0;                                            // 표본별 히스토그램 칸 번호: 아직 비어 있는 타일 평면의 앞부분 (binFloats)
      if (P.tScMax > 0.f) { const int run = NR_STATRUN(stride); a.i[I_FIRST] = 1; be.launch(K_STATS, (cols + run - 1) / run, (rows + 1) / 2, a, arena, cen.data, fr[f].data, arena); a.i[I_FIRST] = 0; }
      be.launch(K_STATS, 1, rows, a, arena, cen.data, fr[f].data, arena);
    }
    KArgs a = mk(); a.i[I_ROWS] = rows; a.i[I_COLS] = cols; a.i[I_STAT] = (int)offStat; a.i[I_INFO] = (int)offInfo;
    a.i[I_REPEAT] = P.repeatRate > 0.f ? 1 : 0; a.f[F_FFLICK] = P.frameFlicker; a.f[F_TQ] = K.tQ; a.f[F_TGQ] = K.tgQ; a.f[F_SCMAX] = P.tScMax; a.f[F_FWG] = P.tFrameW;
    for (int k = 0; k < 3; ++k) a.f[F_INV + k] = inv[k];
    be.launch(K_STATFIN, nNb, 1, a, arena, arena, arena, arena);
  }

  auto dbArgs = [&](KArgs& a) {
    a.i[I_MODE] = P.gammaMode; for (int q = 0; q < 8; ++q) a.f[F_CURVE + q] = P.curve[q];
    for (int k = 0; k < 3; ++k) a.f[F_DBSIG + k] = P.sig0[k]; a.f[F_DBKY] = P.dbKY; a.f[F_DBKC] = P.dbKC; a.f[F_DBGS] = P.dbGain; a.i[I_DBINFO] = (int)offDbInfo;
  };
  if (dbk) {   // 압축 블록 격자: 센터 프레임 전체에서 경계 위치(절대 좌표 mod 16)별 계단 에너지 -> 주기/위상/강도
    KArgs a = mk(); dbArgs(a); a.i[I_DBNB] = dbNB; a.i[I_STAT] = (int)offDb; setImg(a, I_SRC_C, cen);
    be.launch(K_DBSTAT, 2, dbNB, a, arena, cen.data, cen.data, arena);
    be.launch(K_DBFIN, 1, 1, a, arena, arena, arena, arena);
  }

  // 출력 커널 인자 (채널 노이즈 보기 포함)
  float nvSig[3]; ycrcb_sigma(P.sig0, nvSig);
  const int nvLbl = P.nvLabel ? std::max(2, (int)std::lround((J.dst.y2 - J.dst.y1) / 216.0)) : 0;   // 글자 한 칸 크기: 1080p 에서 5px
  auto finishArgs = [&](KArgs& f) {
    f.i[I_VIEW] = P.view; f.i[I_NVSRC] = P.nvSrc; f.i[I_NVPW] = nvPW; f.i[I_NVX0] = nvX0; f.i[I_NVLBL] = nvLbl;
    for (int k = 0; k < 3; ++k) f.f[F_NVG + k] = 0.12f * P.nvGain / std::max(1e-4f, nvSig[k]);
    for (int c = 0; c < 3; ++c) f.f[F_MIX + c] = P.mixOn ? P.mix * P.mixC[c] : 1.f;
    setImg(f, I_SRC_C, cen); setImg(f, I_DST, J.dst);
  };

  for (int y0 = RY1; y0 < RY2; y0 += coreH) for (int x0 = RX1; x0 < RX2; x0 += coreW) {
    const int x1 = std::min(x0 + coreW, RX2), y1 = std::min(y0 + coreH, RY2);
    auto floor32 = [](int v) { return (v >= 0 ? v / 32 : -((-v + 31) / 32)) * 32; };
    const int ex0 = floor32(x0 - Hh), ey0 = floor32(y0 - Hh), ew = (x1 + Hh) - ex0, eh = (y1 + Hh) - ey0; const int px = ew * eh;
    if (nvOnly) {
      KArgs a = mk(); a.i[I_EW] = ew; a.i[I_EH] = eh; a.i[I_MODE] = P.gammaMode; a.i[I_GX0] = ex0; a.i[I_GY0] = ey0; a.i[I_A] = 0; setImg(a, I_SRC_F, cen);
      be.launch(K_LOAD, ew, eh, a, arena, arena, cen.data, arena);
      KArgs f = mk(); f.i[I_EW] = ew; f.i[I_EH] = eh; f.i[I_MODE] = P.gammaMode; f.i[I_A] = 0; f.i[I_OX] = x0 - ex0; f.i[I_OY] = y0 - ey0; f.i[I_GX0] = x0; f.i[I_GY0] = y0; finishArgs(f);
      be.launch(K_FINISH, x1 - x0, y1 - y0, f, arena, cen.data, arena, J.dst.data);
      continue;
    }
    // arena 배치 (float 오프셋)
    const int oFr = 0, oCL = 3 * nU * px, oT = oCL + 3 * px, oG = oT + 3 * px, oM = oG + px, oN = oM + px, oD = oN + 3 * px, oO = oD + 3 * px, oS = oO + 3 * px;
    const int dsw = (ew + 3) / 4, dsh = (eh + 3) / 4, dsPx = dsw * dsh, cbw = (dsw + 7) / 8, cbh = (dsh + 7) / 8, bw = (ew + 15) / 16, bh = (eh + 15) / 16;
    const int oDB = oS + px;                                   // w2 전용: 레벨별 오라클 계수
    // 순/역 검사(fb)용: 역방향 벡터, 역방향 거친 벡터, 일치한 벡터(1차), 기본 벡터. 시간 필터가 끝날 때까지 비어 있는 작업 평면 oD(3 평면)를 빌린다
    const int oMVB = oD, oMVBC = oMVB + nNb * bw * bh * 2, oMVK = oMVBC + cbw * cbh * 2, oMVP = oMVK + bw * bh * 2;
    const int oMVG = oMVP + nNb * bw * bh * 2, oMVGS = oMVG + nNb * 4;   // 타일 지배 모션 (이웃마다 gx, gy, valid, -), 그 계산용 임시 공간
    if (fb && oMVGS + NR_MVG_SCR + 4 + NR_MVG_SCR5 + bw * bh > oD + 3 * px) { err = "internal layout overflow (fb)"; std::string e2; be.finish(e2); be.release(arena); return false; }
    const int oDS = (w2 ? oDB + 3 * px : oS + px), oMVC = oDS + nU * dsPx, oMVF = oMVC + nNb * cbw * cbh * 2, oMVE = oMVF + nNb * bw * bh * 2, oGd = oMVE, oPR = oGd + (tg ? nU * px : 0);
    const int cw4 = (ew + NR_DVC - 1) / NR_DVC, ch4 = (eh + NR_DVC - 1) / NR_DVC, oDV = oPR + (fine ? 3 * nU * px : 0), oMM = oDV + (fine ? (nNb + 1) * cw4 * ch4 * 2 : 0), oAN = oMM + (rmatch ? nNb * cw4 * ch4 : 0), oEnd = oAN + (aiNb ? 6 * px : 0);   // 벡터: 이웃마다 하나 + 임시 하나
    if ((size_t)oEnd > extPx * planes) { err = "internal layout overflow"; std::string e2; be.finish(e2); be.release(arena); return false; }
    auto base = [&](int) { KArgs a = mk(); a.i[I_EW] = ew; a.i[I_EH] = eh; a.i[I_MODE] = P.gammaMode; a.i[I_INFO] = (int)offInfo;
      for (int q = 0; q < 8; ++q) { a.f[F_CURVE + q] = P.curve[q]; a.f[F_CURVEC + q] = P.curveC[q]; } a.f[F_DETAIL] = P.detail; a.f[F_SU] = P.structUnit; return a; };

    // 단계마다 필요한 만큼만 계산한다: 출력(코어)에서 거꾸로 따라가며, 뒤 단계가 읽는 범위(코어 둘레 여유, px)까지만 실행한다. 결과는 타일 전체를 계산할 때와 같다.
    // 움직임 찾기까지의 앞 단계는 타일 전체를 쓴다(벡터가 가리키는 곳이 정해져 있지 않다). 커널이 읽는 범위를 넓히면 여기도 함께 고쳐야 한다 (tests/nr_region_test.cpp 가 검사)
    const int cx = J.fullTile ? 0 : x0 - ex0, cy = J.fullTile ? 0 : y0 - ey0, cw = J.fullTile ? ew : x1 - x0, ch = J.fullTile ? eh : y1 - y0;   // 코어의 타일 안 위치와 크기
    auto launchG = [&](int kid, KArgs& a, int gx0, int gy0, int gx1, int gy1) {   // 격자 [gx0,gx1) x [gy0,gy1) 만 실행 (NR_OFS 가 있는 커널)
      gx0 = std::max(0, gx0); gy0 = std::max(0, gy0); if (gx1 <= gx0 || gy1 <= gy0) return;
      a.f[F_LOFS] = (float)(gx0 + 4096 * gy0); be.launch(kid, gx1 - gx0, gy1 - gy0, a, arena, arena, arena, arena); };
    auto launchM = [&](int kid, KArgs& a, int mx, int my) { launchG(kid, a, cx - mx, cy - my, std::min(ew, cx + cw + mx), std::min(eh, cy + ch + my)); };   // 코어 + 여유 mx, my
    const bool runS = P.spatial || P.sharpen, runNlm = P.nlm > 0 && P.spatial; const int levels = P.spatial ? kBands : 3, wRad = P.spatialHigh ? 2 : 1, nlmR = std::min(P.nlm, 8);
    const int mFin = P.view >= 4 && P.view < 8 ? NR_NVR : 0;    // k_finish
    const int mAcc = mFin + (useAI && runS ? NR_AI_R : 0);      // 공간 단계의 결과
    const int mPre = mAcc + (dct ? 8 : 0);                      // DCT 위너의 입력
    int mDet[kBands + 2] = {}, mLow[kBands + 2] = {};           // 레벨 j 의 상세 계수, 저주파(다음 레벨의 입력)
    for (int j = levels, next = 0; j >= 1; --j) { const int st = 1 << (j - 1); mDet[j] = mPre + (w2 ? st : 0) + wRad * st; mLow[j] = std::max(mDet[j], next); next = mLow[j] + 2 * st; }
    const int mSp = runS ? mLow[1] + 2 : mFin;                  // 웨이블릿의 입력 = NLM 의 출력
    const int mTmp = runS ? mSp + std::max(3, runNlm ? nlmR + 6 : 0) : mFin;   // 시간 필터의 출력 (구조 게이트 3, NLM 탐색 + 가이드 블러 6)

    for (int s = 0; s < nU; ++s) {
      KArgs a = base(0); a.i[I_GX0] = ex0; a.i[I_GY0] = ey0; a.i[I_A] = oFr + 3 * s * px; setImg(a, I_SRC_F, fr[s]);
      be.launch(K_LOAD, ew, eh, a, arena, arena, fr[s].data, arena);
      if (dbk) {   // 블록 경계 계단 제거: 세로 경계(가로 계단) -> 가로 경계. 구간 계단은 아직 비어 있는 oD 에 둔다
        KArgs d = base(0); dbArgs(d); d.i[I_GX0] = ex0; d.i[I_GY0] = ey0; d.i[I_A] = oFr + 3 * s * px; d.i[I_C] = oD;
        d.i[I_FIRST] = 0; be.launch(K_DEBLOCK, ew / 8 + 2, eh / 8 + 3, d, arena, arena, arena, arena);
        d.i[I_FIRST] = 1; be.launch(K_DEBLOCK, ew, eh, d, arena, arena, arena, arena);
        d.i[I_FIRST] = 2; be.launch(K_DEBLOCK, eh / 8 + 2, ew / 8 + 3, d, arena, arena, arena, arena);
        d.i[I_FIRST] = 3; be.launch(K_DEBLOCK, ew, eh, d, arena, arena, arena, arena);
      }
    }
    int cenOff = oFr;                                         // 센터(또는 먼지 제거된) 평면 그룹
    if (P.dust && nNb >= 3) {
      KArgs a = base(0); a.i[I_A] = oFr; a.i[I_NB] = oFr + 3 * px; a.i[I_NN] = nNb; a.i[I_C] = oCL;
      a.f[F_DTHR] = P.dustAggr ? 2.5f + 3.5f * (1.f - P.dustThr) : 3.5f + 3.5f * (1.f - P.dustThr);
      a.f[F_DCONS] = P.dustAggr ? 3.f : 2.f; a.f[F_DAMT] = P.dustAmt; a.f[F_SIGY] = P.sig0[0];
      be.launch(K_DUST, ew, eh, a, arena, arena, arena, arena); cenOff = oCL;
    }
    if (tg) {                                                   // 가이드: 루마를 한 번(간격 1) 흐린 평면. 센터는 먼지 제거된 평면 기준
      for (int s2 = 0; s2 < nU; ++s2) {
        KArgs b = base(0); b.i[I_NCH] = 1; b.i[I_STEP] = 1; b.i[I_A] = s2 == 0 ? cenOff : oFr + 3 * s2 * px; b.i[I_B] = oD; b.i[I_RAD] = 1; be.launch(K_BLUR, ew, eh, b, arena, arena, arena, arena);
        b.i[I_A] = oD; b.i[I_B] = oGd + s2 * px; b.i[I_RAD] = 0; be.launch(K_BLUR, ew, eh, b, arena, arena, arena, arena);
      }
    }
    // 먼 프레임(센터와의 간격 > tFar): 정지·느린 장면에서 평균할 프레임 수를 늘리는 용도. 기본 벡터 0 에서 패치가 맞는 화소만 쓰이고 모션 추정은 하지 않는다
    int farMask = 0;
    if (P.tFar > 0) for (int n = 1; n < nU; ++n) if (std::abs(frIdx[n] - J.centerIdx) > P.tFar) farMask |= 1 << (n - 1);
    if (fine) for (int s = 0; s < nU; ++s) {                     // 한 장씩 노이즈 줄이기: 웨이블릿 수축만 (움직임과 일치 여부를 재는 용도라 이 정도면 충분하다). oT 는 시간 필터 전이라 비어 있다
      if (s > 0 && ((farMask >> (s - 1)) & 1)) continue;        // 먼 프레임은 세밀한 모션을 쓰지 않는다
      int cur = s == 0 ? cenOff : oFr + 3 * s * px, nxt = oN; const int acc = oPR + 3 * s * px;
      for (int j = 1; j <= P.dvBands; ++j) {
        KArgs a = base(0); a.i[I_STEP] = 1 << (j - 1);
        a.i[I_A] = cur; a.i[I_B] = oT; a.i[I_RAD] = 1; be.launch(K_BLUR, ew, eh, a, arena, arena, arena, arena);
        a.i[I_A] = oT; a.i[I_B] = nxt; a.i[I_RAD] = 0; a.i[I_HASB] = 1; a.i[I_L] = cur; a.i[I_C] = oD; be.launch(K_BLUR, ew, eh, a, arena, arena, arena, arena);
        KArgs k = base(0); k.i[I_A] = oD; k.i[I_B] = acc; k.i[I_L] = nxt; k.i[I_RAD] = 1; k.i[I_STEP] = 1 << (j - 1); k.i[I_FIRST] = (j == 1); k.i[I_HASB] = (j == P.dvBands);
        for (int c = 0; c < 3; ++c) { k.f[F_T0 + c] = P.sigma[c][j - 1]; k.f[F_AMT + c] = P.dvAmt; }
        be.launch(K_SHRINK, ew, eh, k, arena, arena, arena, arena);
        cur = nxt; nxt = nxt == oN ? oO : oN;
      }
    }
    if (useME) {                                                // 모션 추정: 1/4 해상도 거친 탐색 -> 풀해상도 정밀 탐색
      const int mrc = mv_radius_coarse(P);
      for (int s2 = 0; s2 < nU; ++s2) {
        KArgs a = base(0); a.i[I_A] = oFr + 3 * s2 * px; a.i[I_B] = oDS + s2 * dsPx; a.i[I_DSW] = dsw; a.i[I_DSH] = dsh;
        be.launch(K_DS, dsw, dsh, a, arena, arena, arena, arena);
      }
      // 이웃 프레임 간격 dt = |위치 - 센터|. 빠른 패닝: 간격이 큰 프레임의 거친 탐색은 같은 쪽 가까운 프레임(dt' < dt)의 거친 벡터 x dt/dt' 를 중심으로 +-mrc 를 찾는다
      // (가까운 프레임부터 처리). 전체 벡터는 mrc * min(dt, mvDt) 이내 (타일 여유가 이에 맞춰져 있다). mvDt <= 1 이면 이전 동작(항상 0 중심 +-mrc).
      const int dtCap = mv_dt_cap(P);
      int order[kMaxFrames], dtOf[kMaxFrames], predN[kMaxFrames]; float predS[kMaxFrames];
      for (int n = 1; n < nU; ++n) { order[n - 1] = n; dtOf[n] = std::abs(frIdx[n] - J.centerIdx); }
      std::sort(order, order + nNb, [&](int p, int q) { return dtOf[p] != dtOf[q] ? dtOf[p] < dtOf[q] : p < q; });
      for (int n = 1; n < nU; ++n) {
        predN[n] = 0; predS[n] = 0.f; int bestDt = 0;
        if (dtCap > 1) for (int m = 1; m < nU; ++m)
          if (m != n && (frIdx[m] > J.centerIdx) == (frIdx[n] > J.centerIdx) && dtOf[m] < dtOf[n] && dtOf[m] > bestDt) { bestDt = dtOf[m]; predN[n] = m; predS[n] = (float)dtOf[n] / (float)dtOf[m]; }
      }
      for (int oi = 0; oi < nNb; ++oi) {
        const int n = order[oi];
        if ((farMask >> (n - 1)) & 1) continue;                  // 먼 프레임: 모션 추정 없이 정지 내용만 평균한다
        KArgs a = base(0); a.i[I_A] = oDS; a.i[I_B] = oDS + n * dsPx; a.i[I_C] = oMVC + (n - 1) * cbw * cbh * 2;
        a.i[I_DSW] = dsw; a.i[I_DSH] = dsh; a.i[I_MRC] = mrc; a.i[I_CBW] = cbw; a.f[F_MEBIAS] = P.meBias * P.sig0[0]; a.f[F_MEZERO] = P.meZeroC * P.sig0[0];
        a.i[I_MCAP] = mrc * std::max(1, std::min(dtOf[n], dtCap));
        if (predN[n] > 0) {   // 예측: 가까운 프레임의 순/역 일치 벡터(진짜 움직임만, 풀해상도 px). fb 가 꺼져 있으면 그 프레임의 거친 벡터
          a.i[I_MPRED] = fb ? oMVP + (predN[n] - 1) * bw * bh * 2 : oMVC + (predN[n] - 1) * cbw * cbh * 2; a.i[I_FIRST] = fb ? 1 : 0; a.i[I_BW] = bw; a.i[I_BH] = bh; a.f[F_MPS] = predS[n]; }
        be.launch(K_MEC, cbw, cbh, a, arena, arena, arena, arena);
        KArgs f = base(0); f.i[I_A] = oFr; f.i[I_B] = oFr + 3 * n * px; f.i[I_C] = oMVC + (n - 1) * cbw * cbh * 2; f.i[I_MVF] = oMVF + (n - 1) * bw * bh * 2;
        f.i[I_CBW] = cbw; f.i[I_CBH] = cbh; f.i[I_BW] = bw; f.i[I_MFR] = 3; f.f[F_MEBIAS] = P.meBias * P.sig0[0]; f.f[F_MEZERO] = P.meZeroF * P.sig0[0];
        be.launch(K_MEF, bw, bh, f, arena, arena, arena, arena);
        if (fb) {   // 역방향: 이웃 -> 센터. 시간 필터가 끝날 때까지 oD(작업 평면)는 비어 있으므로 거기에 둔다
          KArgs c = a; c.i[I_A] = oDS + n * dsPx; c.i[I_B] = oDS; c.i[I_C] = oMVBC;
          c.i[I_MPRED] = 0; c.i[I_FIRST] = 0; if (predN[n] > 0) { c.i[I_MPRED] = oMVC + (n - 1) * cbw * cbh * 2; c.f[F_MPS] = -1.f; }   // 역방향: 방금 구한 순방향 거친 벡터의 반대를 중심으로
          be.launch(K_MEC, cbw, cbh, c, arena, arena, arena, arena);
          KArgs g = f; g.i[I_A] = oFr + 3 * n * px; g.i[I_B] = oFr; g.i[I_C] = oMVBC; g.i[I_MFR] = std::max(0, P.fbMfr); g.i[I_MVF] = oMVB + (n - 1) * bw * bh * 2;
          be.launch(K_MEF, bw, bh, g, arena, arena, arena, arena);
          KArgs k = base(0); k.i[I_BW] = bw; k.i[I_BH] = bh; k.i[I_MVF] = oMVF + (n - 1) * bw * bh * 2; k.i[I_MVB] = oMVB + (n - 1) * bw * bh * 2; k.f[F_FBTOL] = P.fbTol;
          k.i[I_FIRST] = 1; k.i[I_C] = oMVK; be.launch(K_MVPRED, bw, bh, k, arena, arena, arena, arena);
          if (P.mvGlob > 0.f) {   // 타일의 지배 모션(패닝): 후보 벡터(일치 블록 벡터 빈도 상위, 가까운 프레임의 지배 모션 x 간격비)를 영상 전체 루마 차이 분산으로 고른다
            KArgs gk = base(0); gk.i[I_BW] = bw; gk.i[I_BH] = bh; gk.i[I_B] = oMVGS; gk.i[I_C] = oMVG + (n - 1) * 4; gk.f[F_MVGSH] = P.mvGlob;
            gk.i[I_FIRST] = 2; gk.i[I_A] = oMVK; gk.i[I_M] = predN[n] > 0 ? oMVG + (predN[n] - 1) * 4 : 0; gk.f[F_MPS] = predS[n];
            gk.i[I_OX] = std::max(0, (cen.x1 - ex0 + 15) / 16); gk.i[I_OY] = std::max(0, (cen.y1 - ey0 + 15) / 16); gk.i[I_STEP] = std::min(bw, (cen.x2 - ex0) / 16); gk.i[I_RAD] = std::min(bh, (cen.y2 - ey0) / 16);
            gk.i[I_NB] = 0;
            if (predN[n] == 0) {   // 각 쪽의 가장 가까운 프레임: 1/4 해상도 전체 이동 탐색(블록 탐색 범위 밖의 빠른 패닝). 먼 프레임은 이 결과를 간격비로 늘린 후보를 쓴다
              KArgs d5 = gk; d5.i[I_FIRST] = 5; d5.i[I_A] = oDS; d5.i[I_NB] = oDS + n * dsPx; d5.i[I_B] = oMVGS + NR_MVG_SCR + 4; d5.i[I_DSW] = dsw;
              d5.i[I_OX] = std::max(0, cen.x1 - ex0); d5.i[I_OY] = std::max(0, cen.y1 - ey0); d5.i[I_STEP] = std::min(ew, cen.x2 - ex0); d5.i[I_RAD] = std::min(eh, cen.y2 - ey0);
              be.launch(K_MVPRED, 2 * NR_MVG_DSR + 1, 2 * NR_MVG_DSR + 1, d5, arena, arena, arena, arena);
              gk.i[I_NB] = oMVGS + NR_MVG_SCR + 4;
            }
            be.launch(K_MVPRED, 1, 1, gk, arena, arena, arena, arena);
            gk.i[I_FIRST] = 3; gk.i[I_A] = oFr; gk.i[I_NB] = oFr + 3 * n * px;
            gk.i[I_OX] = std::max(0, cen.x1 - ex0); gk.i[I_OY] = std::max(0, cen.y1 - ey0); gk.i[I_STEP] = std::min(ew, cen.x2 - ex0); gk.i[I_RAD] = std::min(eh, cen.y2 - ey0);
            be.launch(K_MVPRED, NR_MVG_NC, NR_MVG_CH, gk, arena, arena, arena, arena);
            gk.i[I_FIRST] = 4; be.launch(K_MVPRED, 1, 1, gk, arena, arena, arena, arena);
            gk.i[I_FIRST] = 8; be.launch(K_MVPRED, 1, 1, gk, arena, arena, arena, arena);   // 다듬기: 최선 후보 +-2 화소
            gk.i[I_FIRST] = 3; be.launch(K_MVPRED, NR_MVG_NC, NR_MVG_CH, gk, arena, arena, arena, arena);
            gk.i[I_FIRST] = 4; be.launch(K_MVPRED, 1, 1, gk, arena, arena, arena, arena);
            gk.i[I_FIRST] = 6; gk.i[I_M] = oMVGS + NR_MVG_SCR + 4 + NR_MVG_SCR5; be.launch(K_MVPRED, bw, bh, gk, arena, arena, arena, arena);
            gk.i[I_FIRST] = 7; gk.f[F_MVGZ] = P.mvGlobZ; be.launch(K_MVPRED, 1, 1, gk, arena, arena, arena, arena);
            k.i[I_G] = oMVG + (n - 1) * 4;
          }
          k.i[I_FIRST] = 0; k.i[I_A] = oMVK; k.i[I_C] = oMVP + (n - 1) * bw * bh * 2; k.i[I_RAD] = std::max(0, P.fbRad); k.i[I_STEP] = std::max(1, P.fbMin);
          be.launch(K_MVPRED, bw, bh, k, arena, arena, arena, arena);
        }
      }
    }
    // 부드러운 소수점 모션(k_flow): 블록 벡터를 최소제곱으로 다듬고, 질감이 노이즈보다 약해 0 으로 나온 블록도 넓은 영역의 움직임으로 채운다. 가까운 프레임부터 구해 먼 프레임의 시작값으로 쓴다
    const int oFL = oMVGS + NR_MVG_SCR + 4 + NR_MVG_SCR5 + bw * bh, oFLA = oFL + nNb * bw * bh * 4, oFLB = oFLA + bw * bh * 4, oFLE = oFLB + bw * bh * 4, oFLF = oFLE + bw * bh * 6, oFLEnd = oFLF + bw * bh * 6;
    const bool sub = P.subpel > 0 && fb && tg && useME && oFLEnd <= oD + 3 * px;
    auto pic = [&](KArgs& a) { a.i[I_FX1] = cen.x1 - ex0; a.i[I_FY1] = cen.y1 - ey0; a.i[I_FX2] = cen.x2 - ex0; a.i[I_FY2] = cen.y2 - ey0; };   // 영상 영역: 바깥(가장자리 화소 반복)은 측정에 쓰지 않는다
    if (sub) {
      int prev[2] = { 0, 0 };                                  // 양쪽에서 방금 구한 (가장 먼) 프레임
      for (int dt = 1; dt <= kMaxR; ++dt) for (int n = 1; n < nU; ++n) {
        const int d = frIdx[n] - J.centerIdx, side = d > 0; if (std::abs(d) != dt || ((farMask >> (n - 1)) & 1)) continue;
        KArgs a = base(0); pic(a); a.i[I_BW] = bw; a.i[I_BH] = bh; a.i[I_DSW] = dsw; a.i[I_DSH] = dsh; a.f[F_FLLAM] = P.flLam; a.i[I_MVP] = oMVP + (n - 1) * bw * bh * 2;
        const float ivG = 0.5f * inv[0] / std::max(1e-4f, 0.5f * K.tgD0); int cur = oFLA, nxt = oFLB;
        { KArgs i0 = a; i0.i[I_FIRST] = 2; i0.i[I_C] = cur; if (prev[side]) { i0.i[I_NB] = oFL + (prev[side] - 1) * bw * bh * 4; i0.f[F_MPS] = (float)dt / std::abs(frIdx[prev[side]] - J.centerIdx); }   // F_MPS 와 F_FLLAM 은 같은 칸이라 따로 복사
          be.launch(K_FLOW, bw, bh, i0, arena, arena, arena, arena); }
        auto eq = [&](int scale, int field, int out) {
          KArgs e = a; e.i[I_FIRST] = 0; e.i[I_OX] = scale; e.i[I_A] = scale > 1 ? oDS : oGd; e.i[I_B] = scale > 1 ? oDS + n * dsPx : oGd + n * px; e.i[I_M] = field; e.i[I_C] = out;
          e.f[F_FLIV] = scale > 1 ? P.flIvC * inv[0] : ivG; be.launch(K_FLOW, bw, bh, e, arena, arena, arena, arena); };
        for (int it = 0; it < P.flCoarse + P.subpel; ++it) {
          const bool c = it < P.flCoarse; eq(c ? 4 : 1, cur, oFLE);
          KArgs s = a; s.i[I_FIRST] = 1; s.i[I_A] = oFLE; s.i[I_M] = cur; s.i[I_C] = nxt; s.i[I_RAD] = c ? P.flPool : 1; s.f[F_FLSTEP] = c ? 2.f : 1.f; be.launch(K_FLOW, bw, bh, s, arena, arena, arena, arena); std::swap(cur, nxt);
        }
        KArgs z = a; z.i[I_FIRST] = 2; z.i[I_NB] = 0; z.i[I_C] = nxt; be.launch(K_FLOW, bw, bh, z, arena, arena, arena, arena);
        eq(1, nxt, oFLE); eq(1, cur, oFLF);
        KArgs f = a; f.i[I_FIRST] = 3; f.i[I_A] = oFLE; f.i[I_B] = oFLF; f.i[I_M] = cur; f.i[I_C] = oFL + (n - 1) * bw * bh * 4; f.i[I_RAD] = P.flRad; f.f[F_FLSIG] = P.flSig; be.launch(K_FLOW, bw, bh, f, arena, arena, arena, arena);
        prev[side] = n;
      }
    }
    if (fine) for (int n = 1; n < nU; ++n) {                     // 세밀한 모션: 블록 벡터에서 시작해 이웃 칸과 겨루고 소수점까지 다듬기를 되풀이
      if ((farMask >> (n - 1)) & 1) continue;
      const int out = oDV + (n - 1) * cw4 * ch4 * 2, tmp = oDV + nNb * cw4 * ch4 * 2;
      KArgs a = base(0); a.i[I_A] = oPR; a.i[I_B] = oPR + 3 * n * px; a.i[I_NBIDX] = n; a.f[F_INV] = inv[0]; a.i[I_BW] = bw; a.i[I_BH] = bh;
      int mC = mTmp + 2 * NR_DVC + (rmatch ? NR_DVC * (NR_MMR + 2) : 0), mIt[8];                        // 시간 필터가 이웃 칸까지 섞어 읽는다. 다듬기 한 번마다 I_STEP 칸 떨어진 벡터를 읽는다
      for (int it = P.dvIter - 1; it >= 0; --it) { mIt[it] = mC; mC += NR_DVC * (it < P.dvIter - 2 ? 2 : 1); }
      auto cells = [&](KArgs& k, int m) { launchG(K_DENSE, k, std::max(0, cx - m) / NR_DVC, std::max(0, cy - m) / NR_DVC, std::min(cw4, (cx + cw + m + NR_DVC - 1) / NR_DVC), std::min(ch4, (cy + ch + m + NR_DVC - 1) / NR_DVC)); };
      { KArgs z = a; z.i[I_MVF] = oMVF + (n - 1) * bw * bh * 2; z.i[I_MVP] = fb ? oMVP + (n - 1) * bw * bh * 2 : 0; z.i[I_FL] = sub ? oFL + (n - 1) * bw * bh * 4 : 0; z.f[F_MEZERO] = P.dvZero; z.i[I_C] = (P.dvIter & 1) ? tmp : out;
        cells(z, mC); }
      for (int it = 0; it < P.dvIter; ++it) {
        KArgs r = a; r.i[I_FIRST] = 1; r.i[I_STEP] = it < P.dvIter - 2 ? 2 : 1; r.f[F_FLLAM] = P.dvLam; r.f[F_FLSTEP] = P.dvLs; const bool toOut = ((P.dvIter - it) & 1) != 0;
        r.i[I_M] = toOut ? tmp : out; r.i[I_C] = toOut ? out : tmp; cells(r, mIt[it]);
      }
    }
    const int oLT = oFL + nNb * bw * bh * 4, oLTS = oLT + nNb * bw * bh * 4;   // 조명 변화 보정: 이웃마다 블록당 4값, 그 뒤 임시 평면 둘 (oD 의 남은 자리)
    const bool lt = P.light > 0.f && nNb > 0 && oLTS + 2 * bw * bh * 4 <= oD + 3 * px;
    if (lt) for (int n = 1; n < nU; ++n) {
      KArgs a = base(0); pic(a); a.i[I_BW] = bw; a.i[I_BH] = bh; a.f[F_INV] = inv[0];
      a.i[I_FIRST] = 0; a.i[I_A] = cenOff; a.i[I_B] = oFr + 3 * n * px; a.i[I_MVP] = fb && !((farMask >> (n - 1)) & 1) ? oMVP + (n - 1) * bw * bh * 2 : 0; a.i[I_C] = oLTS; be.launch(K_LIGHT, bw, bh, a, arena, arena, arena, arena);
      a.i[I_FIRST] = 1; a.i[I_A] = oLTS; a.i[I_C] = oLTS + bw * bh * 4; be.launch(K_LIGHT, bw, bh, a, arena, arena, arena, arena);
      a.i[I_FIRST] = 2; a.i[I_A] = oLTS + bw * bh * 4; a.i[I_C] = oLT + (n - 1) * bw * bh * 4; be.launch(K_LIGHT, bw, bh, a, arena, arena, arena, arena);
    }
    if (lt) {
      KArgs a = base(0); a.i[I_BW] = bw; a.i[I_BH] = bh; a.i[I_FIRST] = 3; a.i[I_NN] = nNb; a.i[I_C] = oLT;
      for (int c = 0; c < 3; ++c) a.f[F_LTT + c] = (c == 0 ? P.light : P.lightC) * 1.41421356f * P.sigma[c][kBands - 1];
      for (int n = 1; n < nU; ++n) a.f[F_LTDT + n - 1] = (float)(frIdx[n] - J.centerIdx);
      be.launch(K_LIGHT, bw, bh, a, arena, arena, arena, arena);
    }
    if (rmatch) for (int n = 1; n < nU; ++n) {                  // 영역 일치 검사. 임시 평면: 벡터를 다듬을 때 쓴 여분의 벡터장(칸당 2값)
      if ((farMask >> (n - 1)) & 1) continue;
      const int t0 = oDV + nNb * cw4 * ch4 * 2, t1 = t0 + cw4 * ch4, out = oMM + (n - 1) * cw4 * ch4;
      KArgs a = base(0); a.i[I_A] = oDS; a.i[I_B] = oDS + n * dsPx; a.i[I_NBIDX] = n; a.i[I_BW] = bw; a.i[I_BH] = bh; a.i[I_LT] = lt ? oLT + (n - 1) * bw * bh * 4 : 0;
      a.f[F_INV] = inv[0] / K.mmD0; a.f[F_MMTOL] = P.mmTol; a.f[F_MMCAP] = P.mmCap; a.f[F_MMOFS] = P.mmOfs; a.f[F_MMINV] = 1.f / P.mmW;
      const int in[4] = { oDV + (n - 1) * cw4 * ch4 * 2, t0, t1, t0 }, to[4] = { t0, t1, t0, out }, mx[4] = { NR_MMR + 1, NR_MMR, 0, 0 }, my[4] = { NR_MMR + 1, NR_MMR, NR_MMR, 0 };
      for (int q = 0; q < 4; ++q) { a.i[I_FIRST] = 2 + q; a.i[I_M] = in[q]; a.i[I_C] = to[q]; const int mX = mTmp + NR_DVC * (1 + mx[q]), mY = mTmp + NR_DVC * (1 + my[q]);
        launchG(K_DENSE, a, std::max(0, cx - mX) / NR_DVC, std::max(0, cy - mY) / NR_DVC, std::min(cw4, (cx + cw + mX + NR_DVC - 1) / NR_DVC), std::min(ch4, (cy + ch + mY + NR_DVC - 1) / NR_DVC)); }
    }
    {
      KArgs a = base(0); a.i[I_A] = cenOff; a.i[I_NB] = oFr + 3 * px; a.i[I_NN] = nNb; a.i[I_C] = oT; a.i[I_G] = oG; a.i[I_M] = oM; a.i[I_SEARCH] = P.searchR;
      a.i[I_LT] = lt ? oLT : 0; a.i[I_FL] = sub ? oFL : 0; a.f[F_FLMIN] = P.flMin;
      a.i[I_ME] = useME ? 1 : 0; a.i[I_MVF] = oMVF; a.i[I_BW] = bw; a.i[I_BH] = bh; a.i[I_TFAR] = farMask;
      if (farMask) {                                            // 먼 프레임: 같은 쪽에서 가장 먼 가까운 프레임을 기준으로, 그 프레임이 쓴 오프셋을 간격 비율로 늘린다
        for (int q = 0; q < 12; ++q) a.i[I_TFARP + q] = 0;
        a.i[I_TFARREF] = -1; a.i[I_TFARREF + 1] = -1;
        for (int n = 1; n < nU; ++n) {
          if (!((farMask >> (n - 1)) & 1)) continue;
          const int dn = frIdx[n] - J.centerIdx; int m = 0, dm = 0;
          for (int k = 1; k < nU; ++k) { const int dk = frIdx[k] - J.centerIdx; if (!((farMask >> (k - 1)) & 1) && (dk > 0) == (dn > 0) && std::abs(dk) > dm) { dm = std::abs(dk); m = k; } }
          if (m > 0) { a.i[I_TFARP + (n - 1) / 2] |= ((m - 1) | (std::abs(dn) << 5) | (dm << 10)) << (((n - 1) & 1) * 15); a.i[I_TFARREF + (dn > 0 ? 1 : 0)] = m - 1; }
        }
        if (useME) { a.i[I_DS] = oDS; a.i[I_DSW] = dsw; a.i[I_DSH] = dsh; } else a.i[I_DS] = 0;
        a.f[F_TFARR] = P.tFarR; a.f[F_TFARS] = P.tFarS;
      }
      if (fb) a.i[I_MVP] = oMVP;                                 // 기본 벡터 (순/역 일치 벡터 전파)
      for (int k = 0; k < 3; ++k) a.f[F_INV + k] = inv[k];
      // 가중치 = exp(-max(0, D - D0) / tau). 흰 노이즈에서 D0 = 2, tau = 0.5 (이전 값)와 같고, 상관된 노이즈는 분포 폭에 맞춰 넓어진다.
      const float tau = 0.5f * (K.tSD / tsdW) * std::max(0.1f, P.tLevel);
      a.f[F_INVTAU] = 1.f / tau; a.f[F_TD0] = K.tD0 + P.tOfs * K.tSD; a.f[F_TSD] = K.tSD; a.f[F_TSKIP] = K.tD0 + 1.38f * K.tSD;
      a.f[F_LF] = P.localFlicker; a.f[F_AMOUNT] = P.tAmount; a.f[F_MVSKIP] = P.mvSkip; a.f[F_PEN] = 0.3f * (K.tSD / tsdW);
      if (tg) { a.i[I_TGD] = oGd; a.f[F_TGD0] = K.tgD0 + P.tgOfs * K.tgSD; a.f[F_TGSKIP] = K.tgD0 + P.tgSkip * K.tgSD; a.f[F_TGINVT] = 1.f / std::max(1e-6f, P.tgW * K.tgSD); a.f[F_TGBIAS] = P.tgBias * K.tgSD; a.f[F_TGNW] = P.tgNW;
        a.f[F_TWD0] = K.twD0 + P.twOfs * K.twSD; a.f[F_TWINVT] = P.twW > 0.f ? 1.f / std::max(1e-6f, P.twW * K.twSD) : 0.f; }
      a.f[F_TCD0] = P.tcD0; a.f[F_TCINV] = P.tcW > 0.f ? 1.f / P.tcW : 0.f; a.f[F_TCMV] = P.tcMv;
      if (aiNb) {                                               // AI 보정에 넘길 표본: 센터 바로 앞과 뒤(간격 2 이하에서 가장 가까운) 프레임
        int sl[2] = { 0, 0 }, dl[2] = { 3, 3 };
        for (int n = 1; n < nU; ++n) { const int d = frIdx[n] - J.centerIdx, q = d > 0 ? 1 : 0; if (std::abs(d) < dl[q] && !((farMask >> (n - 1)) & 1)) { dl[q] = std::abs(d); sl[q] = n; } }
        a.i[I_AINB] = oAN; a.i[I_AINBS] = sl[0] | (sl[1] << 8);
      }
      if (rmatch) a.i[I_MM] = oMM;
      if (fine) { a.i[I_PR] = oPR; a.i[I_DV] = oDV; a.f[F_DVT] = P.dvT; a.f[F_DVF] = P.dvF; }
      // 넓은 영역 검사의 칸 평균 평면: 시간 필터가 끝날 때까지 비어 있는 작업 평면(oO, oS, oDB 는 붙어 있고 oN 은 따로)에 둔다. 자리가 모자라면(프레임이 많으면) 커널이 직접 평균한다
      const int wm1 = w2 ? 7 : 4;
      if (tg && P.twW > 0.f && nU <= wm1 + 3) {
        a.i[I_WM] = oO; a.i[I_WM2] = oN; a.i[I_WMN] = wm1;
        for (int s = 0; s < nU; ++s) { KArgs m = base(0); m.i[I_FIRST] = 1; m.i[I_A] = oGd + s * px; m.i[I_B] = s < wm1 ? oO + s * px : oN + (s - wm1) * px; be.launch(K_DS, ew, eh, m, arena, arena, arena, arena); }
      }
      launchM(K_TEMPORAL, a, mTmp, mTmp);
    }
    if (dct || useAI) {                                       // DCT 위너와 AI 보정의 입력: 시간 필터 결과를 oCL 에 보관 (oT 는 공간 단계가 덮어쓴다. oCL 은 먼지 제거 평면이라 시간 필터 뒤에는 비어 있다)
      KArgs c = base(0); c.i[I_FIRST] = 0; c.i[I_A] = oT; c.i[I_L] = oCL; launchM(K_DCTW, c, mPre, mPre);
    }
    if (P.spatial || P.sharpen) {   // 국소 SNR 게이트: 디테일이 뚜렷한 곳은 공간 NR을 약하게
      KArgs st = base(0); st.i[I_A] = oT; st.i[I_G] = oG; st.i[I_S] = oS; st.f[F_SIGY] = P.sig0[0]; launchM(K_STRUCT, st, mSp, mSp);
    }
    int stageOff = oT, spareOff = oO;                          // 시간 필터 결과가 놓인 평면 그룹 / 여유 그룹
    if (runNlm) {                              // 공간 NLM (미세~중간 스케일 노이즈)
      // 가이드: 시간 필터 결과의 루마를 레벨 2 까지 흐린 평면(oN 의 Y). 5x5 패치로는 노이즈에 묻히는 완만한 구조(어두운 주름, 그라데이션)를 지킨다.
      { KArgs b = base(0); b.i[I_NCH] = 1; const int mG = mSp + nlmR;
        b.i[I_STEP] = 1; b.i[I_A] = oT; b.i[I_B] = oD; b.i[I_RAD] = 1; launchM(K_BLUR, b, mG + 4, mG + 6);
        b.i[I_A] = oD; b.i[I_B] = oN; b.i[I_RAD] = 0; launchM(K_BLUR, b, mG + 4, mG + 4);
        b.i[I_STEP] = 2; b.i[I_A] = oN; b.i[I_B] = oD; b.i[I_RAD] = 1; launchM(K_BLUR, b, mG, mG + 4);
        b.i[I_A] = oD; b.i[I_B] = oN; b.i[I_RAD] = 0; launchM(K_BLUR, b, mG, mG); }
      KArgs a = base(0); a.i[I_GUIDE] = P.nlmGuide > 0.f ? oN : 0;
      for (int r = 0; r < 8; ++r) a.f[F_GD0 + r] = K.gD0[r];
      a.f[F_GH] = P.nlmGuide > 0.f ? P.nlmGuide / std::max(1e-4f, K.gSD) : 0.f; a.i[I_A] = oT; a.i[I_B] = oO; a.i[I_G] = oG; a.i[I_S] = oS; a.i[I_RAD] = nlmR; a.f[F_SIGY] = P.sig0[0];
      a.f[F_NLMH] = P.nlmH * (nsdW / std::max(0.05f, K.nSD)); for (int r = 0; r < 8; ++r) a.f[F_ND0 + r] = K.nD0[r];
      for (int c = 0; c < 3; ++c) a.f[F_AMT + c] = std::min(1.f, P.sAmtC[c]);
      for (int k = 0; k < 3; ++k) a.f[F_INV + k] = inv[k];
      a.f[F_NCT] = P.ncT; a.f[F_NCW] = P.ncW;
      const int mQ = mSp + nlmR, nx1 = std::min(ew, cx + cw + mSp);
      if (P.ncW > 0.f) { a.i[I_FIRST] = 1; a.i[I_C] = oD; launchM(K_NLM, a, mQ, mQ); a.i[I_FIRST] = 0; }   // 색차의 이웃 평균 2장
      launchG(K_NLM, a, std::max(0, cx - mSp) / NR_NLW, cy - mSp, (nx1 + NR_NLW - 1) / NR_NLW, std::min(eh, cy + ch + mSp)); stageOff = oO; spareOff = oT;
    }
    // 공간 필터 + 샤프닝
    int curOff = stageOff, nxtOff = oN, resOff = stageOff, accOff = spareOff;
    if (runS) {
      for (int j = 1; j <= levels; ++j) {
        KArgs a = base(0); a.i[I_STEP] = 1 << (j - 1);
        const int st = 1 << (j - 1), mL = mLow[j], oH = w2 ? oDB : oD;   // oDB 는 이 레벨의 오라클을 쓰기 전이라 비어 있다: 상세 계수를 세로 블러와 한 번에 구한다
        a.i[I_A] = curOff; a.i[I_B] = oH; a.i[I_RAD] = 1; launchM(K_BLUR, a, mL, mL + 2 * st);
        a.i[I_A] = oH; a.i[I_B] = nxtOff; a.i[I_RAD] = 0; if (w2) { a.i[I_HASB] = 1; a.i[I_L] = curOff; a.i[I_C] = oD; } launchM(K_BLUR, a, mL, mL);
        if (!w2) { KArgs s = base(0); s.i[I_A] = curOff; s.i[I_B] = nxtOff; s.i[I_C] = oD; launchM(K_SUB, s, mDet[j], mDet[j]); }
        KArgs h = base(0); h.i[I_A] = oD; h.i[I_B] = accOff; h.i[I_G] = oG; h.i[I_S] = oS; h.i[I_L] = nxtOff; h.i[I_RAD] = wRad; h.i[I_STEP] = 1 << (j - 1); h.i[I_FIRST] = (j == 1); h.i[I_NOOVER] = P.noOver;
        for (int c = 0; c < 3; ++c) {
          h.f[F_T0 + c] = P.sigma[c][j - 1] * P.sLevelC[c] * P.sLevelB[j - 1];
          h.f[F_AMT + c] = P.spatial ? std::min(1.f, P.sAmtC[c] * (c == 0 ? P.sAmtB[j - 1] : P.sAmtBC[j - 1]) * ((P.nlm > 0 && j <= P.nlmSkipBands) ? 0.f : 1.f)) : 0.f;
          h.f[F_SH + c] = (P.sharpen && j <= 3) ? P.shB[j - 1] * P.shC[c] : 0.f;
        }
        if (w2) {   // 2단계(오라클 위너): 1단계 수축 결과를 오라클 계수로 oDB 에 쓰고, 같은 레벨의 원래 계수에 위너 이득을 다시 계산
          KArgs o = h; o.i[I_B] = oDB; o.i[I_FIRST] = 1; for (int c = 0; c < 3; ++c) o.f[F_SH + c] = 0.f;
          launchM(K_SHRINK, o, mPre + st, mPre + st);
          KArgs w = h; w.i[I_C] = oDB; w.i[I_RAD] = 1; w.i[I_HASB] = (P.nlm > 0 && j <= P.nlmSkipBands) ? 1 : 0; w.f[F_W2K] = P.w2k; w.f[F_W2GATE] = P.w2gate;
          for (int c = 0; c < 3; ++c) w.f[F_AMT + c] = std::min(1.f, P.sAmtC[c] * (c == 0 ? P.sAmtB[j - 1] : P.sAmtBC[j - 1]));
          launchM(K_WIEN2, w, mPre, mPre);
        } else launchM(K_SHRINK, h, mPre, mPre);
        std::swap(curOff, nxtOff);                              // 다음 레벨 입력 = 이번 레벨의 저주파
      }
      resOff = curOff;
      if (dct) {   // 8x8 DCT 위너: 파일럿 = 지금까지의 결과(accOff + resOff), 입력 = 시간 필터 결과(oCL). 누적은 oD(3) + 가중치 nxtOff(레벨 루프가 끝나 비어 있음, 1 평면), 구조 게이트 oS, 결과는 accOff 에 (resOff 를 뺀 값으로) 쓴다
        KArgs d = base(0); d.i[I_A] = oCL; d.i[I_B] = accOff; d.i[I_C] = resOff; d.i[I_G] = oG; d.i[I_L] = oD; d.i[I_S] = nxtOff; d.i[I_M] = oS;
        d.i[I_FIRST] = 1; launchM(K_DCTW, d, mAcc, mAcc);
        const int st = P.dctStep; d.i[I_FIRST] = 2; d.i[I_STEP] = st;
        d.f[F_DCTK] = P.dctK; d.f[F_DCTB] = P.dctBeta; d.f[F_DCTLOW] = P.dctLow; d.f[F_DCTR] = P.dctR; d.f[F_DCTRA] = P.dctRA; d.f[F_DCTRG] = P.dctRG;
        for (int c = 0; c < 3; ++c) { d.f[F_AMT + c] = std::min(1.f, P.sAmtC[c]); for (int k = 0; k < 36; ++k) d.f[F_DCTS + c * 36 + k] = K.dctS[c][k]; }
        for (int oy = 0; oy < 8; oy += st) for (int ox = 0; ox < 8; ox += st) { d.i[I_OX] = ox; d.i[I_OY] = oy;
          // 블록 k 의 왼쪽 위 = o - 8 + st + 8k: 결과 영역에 걸치는 블록만
          const int bx = 8 - st - ox, by = 8 - st - oy; launchG(K_DCTW, d, std::max(0, cx - mAcc + bx - 7) / 8, std::max(0, cy - mAcc + by - 7) / 8, (std::min(ew, cx + cw + mAcc) + bx + 7) / 8, (std::min(eh, cy + ch + mAcc) + by + 7) / 8); }
        d.i[I_FIRST] = 3; launchM(K_DCTW, d, mAcc, mAcc);
      }
    }
    if (useAI && runS) {   // AI 보정: 띠마다 특징 -> U-Net -> 보정(노이즈 std 단위 x sigma x 세기)을 oD 에 모은 뒤 결과(accOff)에 더한다
      // 망이 한 화소에서 보는 반경이 31 이라 결과 영역 둘레 NR_AI_PAD 까지만 넣는다 (4 px 격자는 타일 원점 기준 그대로)
      const int ax0 = std::max(0, cx - mFin - NR_AI_PAD) & ~3, ax1 = std::min((ew + 3) & ~3, (cx + cw + mFin + NR_AI_PAD + 3) & ~3), sw = ax1 - ax0, ay0 = std::max(0, cy - mFin) & ~3, ay1 = std::min(eh, cy + ch + mFin); int buf[3][2]; size_t bo = offAiS;   // 단계 l 의 두 버퍼: 합성곱마다 번갈아 쓰고, 내려가기 직전 결과는 올라올 때 더할 때까지 그대로 둔다
      for (int l = 0; l < 3; ++l) for (int q = 0; q < 2; ++q) { buf[l][q] = (int)bo; bo += (size_t)kAiCh[l] * (sw >> l) * (NR_AI_STRIP >> l); }
      for (int r0 = ay0 - NR_AI_PAD; r0 + NR_AI_PAD < ay1; r0 += NR_AI_STRIP - 2 * NR_AI_PAD) {
        KArgs fa = base(0); fa.i[I_FIRST] = 1; fa.i[I_A] = accOff; fa.i[I_B] = resOff; fa.i[I_C] = oFr; fa.i[I_AIT] = oCL; fa.i[I_AIGN] = oG; fa.i[I_AINB] = oAN; fa.i[I_AIOUT] = buf[0][0]; fa.i[I_AISW] = sw; fa.i[I_AISH] = NR_AI_STRIP; fa.i[I_OX] = ax0; fa.i[I_OY] = r0;
        for (int c = 0; c < 3; ++c) fa.f[F_AIS0 + c] = P.sig0[c];
        // 층마다 뒤 층이 읽는 행만 계산한다: 결과로 쓰는 행 [NR_AI_PAD, NR_AI_PAD + nOut) 에서 거꾸로 따라간다 (3x3 은 위아래 한 행, 단계를 오르내리면 행 번호가 반 또는 두 배)
        const int nOut = std::min(NR_AI_STRIP - 2 * NR_AI_PAD, ay1 - (r0 + NR_AI_PAD)); int ya[kAiLayers + 1], yb[kAiLayers + 1], sa[3] = {}, sb[3] = {}; ya[kAiLayers] = NR_AI_PAD; yb[kAiLayers] = NR_AI_PAD + nOut;   // [l]: 층 l 의 입력, [l + 1]: 출력
        for (int l = kAiLayers - 1, lv = 0; l >= 0; --l) { const int m = kAiLayer[l].mode, a1 = ya[l + 1], b1 = yb[l + 1];
          if (m == 5) { sa[lv] = a1; sb[lv] = b1; ++lv; ya[l] = a1 / 2; yb[l] = (b1 + 1) / 2; }
          else if (m == 4) { --lv; ya[l] = std::min(2 * a1, sa[lv]); yb[l] = std::max(2 * b1, sb[lv]); }   // 올라올 때 더하는 데도 쓰인다
          else { ya[l] = std::max(0, a1 - 1); yb[l] = std::min(NR_AI_STRIP >> lv, b1 + 1); } }
        { KArgs f1 = fa; f1.i[I_OY] = r0 + ya[0]; f1.i[I_AIOUT] += ya[0] * sw; be.launch(K_AI, sw, yb[0] - ya[0], f1, arena, arena, arena, arena); }
        int lv = 0, cur = 0, skip[3] = {};
        for (int l = 0; l < kAiLayers; ++l) {
          const AiLayer& L = kAiLayer[l]; KArgs cv = base(0); cv.i[I_FIRST] = L.mode; cv.i[I_AIW] = (int)offAiW + L.off; cv.i[I_AICIN] = L.cin; cv.i[I_AICOUT] = L.cout; cv.i[I_AIRELU] = L.relu; cv.i[I_AIIN] = buf[lv][cur];
          if (L.mode == 4) { skip[lv] = cur; ++lv; cur = 0; } else if (L.mode == 5) { --lv; cv.i[I_AISKIP] = buf[lv][skip[lv]]; cur = 1 - skip[lv]; } else cur = 1 - cur;
          cv.i[I_AIOUT] = buf[lv][cur]; cv.i[I_AISW] = sw >> lv; cv.i[I_AISH] = NR_AI_STRIP >> lv; cv.i[I_AIY0] = ya[l + 1]; cv.i[I_AIYN] = yb[l + 1] - ya[l + 1];
          be.launch(K_AI, sw >> lv, cv.i[I_AIYN] * ((L.cout + NR_AI_G - 1) / NR_AI_G), cv, arena, arena, arena, arena);
        }
        KArgs fo = fa; fo.i[I_FIRST] = 3; fo.i[I_AIIN] = buf[0][cur] + NR_AI_PAD * sw; fo.i[I_OY] = r0 + NR_AI_PAD; fo.i[I_AIOUT] = oD; fo.f[F_AIAMT] = P.aiAmt;
        be.launch(K_AI, std::min(sw, ew - ax0), nOut, fo, arena, arena, arena, arena);
      }
      KArgs s = base(0); s.i[I_A] = accOff; s.i[I_B] = oD; s.i[I_C] = accOff; s.i[I_HASB] = 1; launchM(K_SUB, s, mFin, mFin);
    }
    KArgs f = base(0); f.i[I_A] = oFr; f.i[I_B] = runS ? accOff : stageOff; f.i[I_C] = resOff; f.i[I_HASB] = runS ? 1 : 0; f.i[I_M] = oM;
    if (P.view == 8) { f.i[I_B] = oT; f.i[I_G] = oG; }
    if (P.view >= 9) f.i[I_B] = oAN + 3 * (P.view - 9) * px;
    f.i[I_OX] = x0 - ex0; f.i[I_OY] = y0 - ey0; f.i[I_GX0] = x0; f.i[I_GY0] = y0; finishArgs(f);
    be.launch(K_FINISH, x1 - x0, y1 - y0, f, arena, cen.data, arena, J.dst.data);
  }
  bool ok = be.finish(err);
  be.release(arena);
  return ok;
}
}  // namespace nr
