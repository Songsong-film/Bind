// nr_types.h - 호스트 전용 타입/상수
#pragma once
#include <cmath>
#include <cstddef>
#include <vector>
#include "nr_kargs.h"   // NR_NVR
namespace nr {
constexpr int kBands = 5;                 // High, Mid, Low, VeryLow, UltraLow
constexpr int kMaxR = 12;                  // 시간 필터 최대 반경
constexpr int kMaxFrames = 2 * kMaxR + 1;

// 이미지 참조. CPU/CUDA: 데이터 포인터, OpenCL: cl_mem, Metal: id<MTLBuffer> (모두 void*로 전달)
struct ImgRef { void* data = nullptr; int rowBytes = 0; int x1 = 0, y1 = 0, x2 = 0, y2 = 0; };

struct Params {
  int   gammaMode;               // 0: 그대로(감마/로그), 1: 리니어(분산 안정화 변환 적용)
  float sigma[3][kBands];        // 노이즈 프로파일: 채널(Y,Cb,Cr) x 주파수 밴드별 표준편차
  float sig0[3];                 // 채널별 전체 표준편차 (시간 필터용)
  int   radius, searchR;
  float tLevel, tAmount, localFlicker, frameFlicker, repeatRate;
  int   dust, dustAggr; float dustThr, dustAmt;
  int   spatial, spatialHigh;
  float sLevelC[3], sAmtC[3], sLevelB[kBands], sAmtB[kBands];
  float sAmtBC[kBands];          // 색차 채널의 대역별 제거량 (색 얼룩은 거친 대역에 몰려 있고, 색 디테일 손실은 눈에 덜 띈다)
  int   sharpen, noOver; float shB[3], shC[3];
  int   mixOn; float mix, mixC[3];
  int   view;                    // 0 결과, 1 원본, 2 제거된 노이즈, 3 시간필터 마스크, 4 Y / 5 Cr / 6 Cb 노이즈 강조, 7 Y|Cr|Cb 세 패널, 8 시간 필터 결과(알파 = 노이즈 배율), 9 / 10 위치를 맞춘 앞 / 뒤 프레임(알파 0 = 없음). 8~10 은 학습 표본용이라 메뉴에는 없다
  int   nvSrc;                   // 채널 노이즈 보기(view 4..7)의 대상: 0 입력 프레임(노이즈 처리를 건너뛰어 빠름), 1 노이즈 리덕션 결과
  float nvGain;                  // 채널 노이즈 보기 대비 배율 (1 = 노이즈 표준편차를 화면 밝기 0.12 로)
  float nvPos;                   // 세 패널 보기: 패널에 보여 줄 세로 띠의 가로 위치 (0 왼쪽 .. 1 오른쪽)
  int   nvLabel;                 // 채널 노이즈 보기에 Y / Cr / Cb 글자 표시 (프로파일러 창은 자체 글자를 쓰므로 0)
  float curve[8];                // 밝기(루마 0..1, 8점)별 노이즈 배율. 0이면 모두 1로 간주
  float curveC[8];               // 색차 노이즈의 밝기 곡선 (같은 형식). 0이면 루마 곡선을 쓴다 (색 곡선이 없는 예전 프로파일)
  float detail;                  // 디테일 보호 0..1 (구조가 뚜렷한 곳은 수축을 줄임)
  int   ai;                      // AI 보정: 작은 U-Net 이 고전 결과를 한 번 더 다듬는다 (k_ai, 공간 단계가 켜져 있을 때만)
  float aiAmt;                   // AI 보정 세기 0..1
  int   motionRange;             // 모션 탐색 범위(px): 0=끔, 8/16/32
  int   nlm;                     // 공간 NLM 탐색 반경(0=끔)
  int   nlmSkipBands;            // NLM 사용 시 웨이블릿 수축을 건너뛸 하위 밴드 수 (예: 2 = High/Mid)
  float nlmH;                    // NLM 가중치 날카로움 (클수록 디테일 보존)
  float nlmGuide;                // NLM 가이드 엄격도 (0 = 끔). 클수록 완만한 구조를 강하게 지킨다
  float structUnit;              // 레벨2 루마 기울기의 노이즈 단위 (finalize_params에서 계산)
  float tOfs;                    // 시간 필터: 순수 노이즈 거리 허용폭 (표준편차 배수)
  float wien2, w2k, w2gate;      // 2단계 오라클 위너: 사용(>0), 노이즈 배수, 구조 보호 비율
  int   profTemporal;            // 1 = 프로파일이 프레임 간 차이로 측정됨(구조 오염 없음) -> 거친 대역 상한을 적용하지 않는다
  int   tGuide;                  // 시간 필터 가이드 매칭: 1 = 각 프레임을 가볍게 흐린 루마(가이드)로 모션 후보/오프셋을 고르고 거리 가중치를 더한다 (선택 편향 감소). 0 = 이전 방식
  float tScMax;                  // 프레임 쌍별로 잰 패치 거리 배율(실제/모델)의 상한. 0 = 재지 않음
  float mvSkip;                  // > 0: 블록 모션 벡터가 0 이 아닌 곳은 원본 패치 거리가 노이즈 수준이어도 오프셋 탐색을 한다 (완만한 그라디언트가 움직인 경우)
  float tFarS;                   // > 0: 먼 프레임은 정지 화소에서만 (기준 프레임 쌍의 움직임 비율 <= tFarS, 기준 프레임 오프셋 0, 주변 2블록에 일치 모션 없음). 0 = 오프셋을 늘려 움직임도 따라간다
  float twOfs, twW;              // 넓은 영역(12x12 px) 일치 검사: 허용 거리(순수 노이즈 평균 + twOfs x 표준편차), 가중치가 줄어드는 폭(표준편차 배수). twW <= 0 = 끔
  // 세밀한 모션(k_dense): 프레임마다 먼저 한 장씩 노이즈를 줄이고, 그 위에서 4x4 화소마다 움직임을 찾아 움직이는 곳의 시간 필터에 쓴다. 섞는 값은 원본 프레임
  int fineMotion, dvIter, dvBands;   // 사용(0/1), 벡터를 다듬는 횟수, 먼저 줄이는 노이즈의 대역 수
  float dvT, dvF, dvLam, dvLs, dvZero, dvAmt;   // 가중치 폭과 허용 불일치(노이즈 분산 단위), 이웃 벡터 쪽으로 당기는 세기(후보 비교 / 최소제곱), 0 이 아닌 벡터의 비용, 먼저 줄이는 노이즈 비율
  // 영역 일치 검사(k_dense 2..5): 세밀한 모션의 벡터를 따라 36x36 px 영역의 완만한 성분이 맞는지 본다. 탐색 범위보다 빠른 피사체의 무늬(옷의 로고)가 지워지지 않게 한다
  float mmOfs, mmW, mmTol, mmCap;   // 허용하는 불일치(순수 노이즈 = 1), 가중치가 줄어드는 폭 (<= 0: 끔), 불일치로 보지 않는 어긋남(px), 칸 하나의 상한
  float tcD0, tcW, tcMv;         // 시간 필터의 색차 검사: 채널별 3x3 패치 거리의 허용값(순수 노이즈 = 2)과 가중치가 줄어드는 폭 (tcW <= 0 = 끔), 움직임으로 보는 최소 오프셋(px)
  float ncT, ncW;                // 공간 NLM 의 색차 검사: 허용하는 색 차이(남은 노이즈 분산 배수), 가중치 날카로움 (0 = 끔)
  float tFarR;                   // 먼 프레임 저주파 검사 배율 (1/4 해상도 3x3 거리 <= tFarR x 가장 가까운 프레임의 거리). 음수 = 가까운 프레임 정지 조건도 요구
  float mvGlob, mvGlobZ;         // 타일 지배 모션(패닝): 영상 전체 루마 차이 분산이 0 벡터의 mvGlob 배 미만인 (0 아닌) 후보이고, 그 벡터를 확실히 선호하는 블록이 0 을 선호하는 블록의 mvGlobZ 배 이상이면, 주변에 일치 벡터가 없는 블록의 기본 벡터로 쓴다. mvGlob 0 = 끔
  int tFar;                      // 먼 프레임 기준 간격: 센터와 간격이 이보다 크면 모션 추정 없이 정지 내용만 평균 (0 = 모든 프레임 모션 추정)
  // 부드러운 소수점 모션(k_flow): 블록 벡터를 넓은 영역의 최소제곱으로 다듬고, 질감이 노이즈보다 약해 0 이 나온 블록도 주변 움직임으로 채운다
  int subpel, flCoarse;          // 가이드 평면(풀해상도) 반복 횟수 (0 = 끔, 이전 동작), 그 전에 1/4 해상도에서 하는 반복 횟수
  int flPool, flRad;             // 1/4 해상도에서 블록을 모으는 간격, 채택 검사에서 모으는 최대 간격 (블록)
  float flLam, flIvC;            // 이웃 블록 흐름 쪽으로 당기는 세기, 1/4 해상도 평면의 노이즈 역분산 배율 (풀해상도 루마 기준)
  float flSig, flMin;            // 기본 벡터를 바꾸는 최소 오차 감소(노이즈 분산 단위), 정수 화소와의 차이가 이보다 작으면 보간하지 않음
  float light, lightC;           // 조명 변화 보정: 이웃 프레임과의 완만한 밝기/색 차이를 블록 단위로 재서 빼고 평균한다. 값 = 저주파 노이즈로 보고 무시하는 문턱(가장 거친 대역 σ 배수, 루마 / 색차). light 0 = 끔
  float tFrameW;                 // 프레임별 노이즈 수준 가중: (센터 대비 프레임 노이즈 파워)^-tFrameW 를 시간 평균 가중치에 곱한다. 0 = 같은 가중 (이전 동작)
  int mvDt;                      // 빠른 패닝: 이웃 프레임 간격 dt 의 거친 탐색을 같은 쪽 가까운 프레임 벡터(x dt/dt')로 예측해 +-motion 범위를 프레임당 속도로 쓴다. 값 = 범위를 키우는 최대 간격 배수 (0/1 = 끔, 이전 동작)
  float fbTol; int fbRad, fbMin, fbMfr;  // 순/역 모션 일관성(기본 벡터 전파): 허용 오차(px, 0 = 끔), 기본 벡터를 모으는 블록 반경, 최소 일치 블록 수, 역방향 정밀 탐색 반경
  float meBias, meZeroC, meZeroF;   // 모션 추정: 벡터 크기당 비용(sig0 배수), 0 이 아닌 벡터의 추가 비용(sig0 배수; 거친/정밀 단계). 노이즈가 정지 영역에 가짜 모션을 만들지 못하게 한다
  float dctw, dctK, dctBeta, dctLow, dctR, dctRA, dctRG; int dctStep;   // 8x8 DCT 위너(공간 2단계, 방향 구분): 사용(>0), 노이즈 배수, 부분 노이즈 복원 beta, 파일럿에서 가져오는 저주파 계수(u+v < dctLow), 블록 간격(px, 2 또는 4)
  int deblock; float dbKY, dbKC, dbGain;  // 압축 블록(8x8 DCT 격자) 디블로킹: 사용, 루마 게이트(σY 배수), 색차 게이트(σC 배수), 측정 강도 배율. 격자는 센터 프레임에서 자동 감지, 없으면 아무것도 안 함
  float tgW, tgOfs, tgBias, tgSkip, tgNW;   // 가이드 거리 폭(sd 배수), 허용 오프셋(sd 배수), 탐색 오프셋이 이겨야 하는 여유(sd 배수), 탐색 시작 문턱(sd 배수), 노이즈 패치 거리 폭 배율
};
// 노이즈 스펙트럼(프로파일의 대역별 sigma)에 맞춘 패치 거리 분포. 흰 노이즈 가정 대신 이 값으로 가중치를 정한다.
// (카메라 노이즈는 디모자이크/압축으로 공간 상관이 있어 같은 패치 거리라도 분포가 훨씬 넓다)
struct NoiseCalib {
  float tD0, tSD;                // 시간 필터 3x3 패치 거리(Y 0.5 + Cb 0.25 + Cr 0.25)의 평균/표준편차 (순수 노이즈)
  float nD0[8], nSD;             // NLM 5x5 루마 패치 거리: 탐색 링(1..8)별 평균, 표준편차
  float gD0[8], gSD;             // NLM 가이드(흐린 루마) 차이의 제곱: 링별 평균, 표준편차
  float tQ, tgQ;                 // 위 두 거리(원본 패치/가이드 패치)의 25% 분위수 (순수 노이즈). 실제 프레임 간 거리의 25% 분위수와 비교해 노이즈 모델의 어긋남을 잰다
  float tgD0, tgSD;              // 시간 필터 가이드 패치(3x3, 한 번 흐린 루마) 거리의 평균/표준편차 (순수 노이즈)
  float twD0, twSD;              // 시간 필터 넓은 영역 검사(nr_distWide, 가이드 평면) 거리의 평균/표준편차 (순수 노이즈)
  float mmD0;                    // 영역 일치 검사: 4x4 평균 루마의 프레임 차이를 3x3 칸으로 흐린 값의 제곱 평균 (순수 노이즈)
  float dctS[3][36];             // 8x8 DCT 계수별 노이즈 표준편차 (채널별, (u,v)=(v,u) 대칭 36개: NR_DCT_TRI). 프로파일 스펙트럼으로 합성한 노이즈에서 잰다
};
NoiseCalib calibrate_noise(const Params& P);   // nr_pipeline.cpp (결과는 프로파일별로 캐시)
inline void finalize_params(Params& P) {
  for (int c = 0; c < 3; ++c) { double s = 0; for (int b = 0; b < kBands; ++b) s += (double)P.sigma[c][b] * P.sigma[c][b]; P.sig0[c] = (float)std::sqrt(s); }
  bool allZero = true; for (int i = 0; i < 8; ++i) if (P.curve[i] != 0.f) allZero = false;
  if (allZero) for (int i = 0; i < 8; ++i) P.curve[i] = 1.f;
  bool cZero = true; for (int i = 0; i < 8; ++i) if (P.curveC[i] != 0.f) cZero = false;
  if (cZero) for (int i = 0; i < 8; ++i) P.curveC[i] = P.curve[i];
  // 레벨2 블러([1 4 6 4 1]/16 을 간격 1, 2로 연속 적용)의 2D 노이즈 이득과 중앙차분(±2px) 기울기 노이즈 단위
  const double k1[5] = { 1.0 / 16, 4.0 / 16, 6.0 / 16, 4.0 / 16, 1.0 / 16 };
  double comb[13] = {0}; for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) comb[i + 2 * j] += k1[i] * k1[j];
  double n1 = 0; for (int i = 0; i < 13; ++i) n1 += comb[i] * comb[i]; n1 = std::sqrt(n1);
  P.structUnit = (float)(P.sig0[0] * n1 * n1 * 0.3536);
}
// 화이트 노이즈에 대한 à-trous 밴드별 표준편차 이득 (제너릭 프로파일용)
inline void white_band_gain_compute(float out[kBands]) {
  const float k1[5] = { 1.f / 16, 4.f / 16, 6.f / 16, 4.f / 16, 1.f / 16 };
  const int N = 2 * 64 + 1, C = 64;
  std::vector<double> prev(N * N, 0.0), cur(N * N), tmp(N * N);
  prev[C * N + C] = 1.0;
  for (int j = 1; j <= kBands; ++j) {
    int st = 1 << (j - 1);
    for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x) { double s = 0; for (int t = -2; t <= 2; ++t) { int xx = x + t * st; if (xx >= 0 && xx < N) s += k1[t + 2] * prev[y * N + xx]; } tmp[y * N + x] = s; }
    for (int y = 0; y < N; ++y) for (int x = 0; x < N; ++x) { double s = 0; for (int t = -2; t <= 2; ++t) { int yy = y + t * st; if (yy >= 0 && yy < N) s += k1[t + 2] * tmp[yy * N + x]; } cur[y * N + x] = s; }
    double e = 0; for (int i = 0; i < N * N; ++i) { double d = prev[i] - cur[i]; e += d * d; }
    out[j - 1] = (float)std::sqrt(e); prev = cur;
  }
}
inline void white_band_gain(float out[kBands]) {
  static float cache[kBands]; static bool ready = [] { white_band_gain_compute(cache); return true; }(); (void)ready;
  for (int i = 0; i < kBands; ++i) out[i] = cache[i];
}
inline int mv_radius_coarse(const Params& P) { return (P.motionRange + 3) / 4; }
// 출력 한 픽셀이 읽는 입력 범위(픽셀). 단계별 반경의 합: 시간 필터(패치 + 탐색 + 모션 벡터) + NLM(패치 + 탐색) + 웨이블릿.
// 웨이블릿 L 레벨: 블러 사슬 2*(2^L - 1) + 가장 거친 레벨의 수축 창 rad * 2^(L-1) + 국소 SNR 창 3.
// (이전 버전의 고정값 66 은 가장 거친 레벨의 수축 창을 빠뜨려 타일 경계에서 아주 작은 차이가 생길 수 있었다)
// 노이즈 프로파일(반대색 공간 Y,c1,c2 의 독립 노이즈 표준편차) -> BT.709 Y, Cr, Cb 노이즈 표준편차 (채널 노이즈 보기의 대비, 프로파일러 그래프)
inline void ycrcb_sigma(const float opp[3], float out[3]) {
  const double A[3][3] = { { 0.57735027, 0.70710678, 0.40824829 }, { 0.57735027, 0.0, -0.81649658 }, { 0.57735027, -0.70710678, 0.40824829 } };   // rgb = A * (y, c1, c2) (nr_ycc2rgb)
  const double Yw[3] = { 0.2126, 0.7152, 0.0722 };
  double rows[3][3]; for (int k = 0; k < 3; ++k) { rows[0][k] = Yw[k]; rows[1][k] = ((k == 0 ? 1.0 : 0.0) - Yw[k]) / 1.5748; rows[2][k] = ((k == 2 ? 1.0 : 0.0) - Yw[k]) / 1.8556; }
  for (int r = 0; r < 3; ++r) { double v = 0; for (int c = 0; c < 3; ++c) { double t = 0; for (int k = 0; k < 3; ++k) t += rows[r][k] * A[k][c]; v += t * t * (double)opp[c] * opp[c]; } out[r] = (float)std::sqrt(v); }
}
inline bool noise_view_only(const Params& P) { return P.view >= 4 && P.view < 8 && P.nvSrc == 0; }   // 입력 프레임의 채널 노이즈 보기: 노이즈 처리 단계를 모두 건너뛴다
// 거친 탐색 범위가 늘어나는 최대 프레임 간격 배수 (프레임당 속도 +-motion 을 dt 배까지 허용)
inline int mv_dt_cap(const Params& P) { return std::max(1, std::min(P.mvDt, P.radius)); }
inline int halo_for(const Params& P) {
  if (noise_view_only(P)) return NR_NVR + 2;
  int h = P.view >= 4 && P.view < 8 ? NR_NVR : 0;   // 채널 노이즈 보기: 국소 평균 창
  if (P.radius > 0) { h += P.searchR + 2 + 1 + (P.tGuide ? 2 : 0) + (P.tGuide && P.twW > 0.f ? 5 : 0);   // 넓은 영역 검사(nr_distWide)는 화소에서 6px 까지 읽는다
    if (P.motionRange > 0) h += 4 * mv_radius_coarse(P) * mv_dt_cap(P) + 3 + 2; }
  if (P.fineMotion && P.radius > 0 && P.motionRange > 0) h += 2 * ((1 << P.dvBands) - 1) + (1 << (P.dvBands - 1)) + 24 + (P.mmW > 0.f ? NR_DVC * (NR_MMR + 2) : 0);   // 한 장씩 노이즈 줄이기(웨이블릿) + 세밀한 모션의 창과 전파
  if (P.nlm > 0 && P.spatial) h += P.nlm + 2;
  if (P.spatial || P.sharpen) { int L = P.spatial ? kBands : 3, rad = P.spatialHigh ? 2 : 1; h += 2 * ((1 << L) - 1) + rad * (1 << (L - 1)) + 4; }
  if (P.spatial && P.wien2 > 0.f) h += (1 << (kBands - 1)) + 2;   // 2단계: 오라클 계수의 이웃 창 (가장 거친 레벨 간격)
  if (P.spatial && P.dctw > 0.f) h += 8;                             // DCT 위너: 8x8 블록이 한 화소를 덮는 범위
  if (P.spatial && P.ai) h += 34;                                    // AI 보정: U-Net 이 한 화소에서 보는 반경 31 + 특징의 5x5 상자 2 + 1 (NR_AI_R)
  if (P.deblock && !noise_view_only(P)) h += 24;                      // 블록 디블로킹: 경계 계단(+-4px)과 반 블록 램프(8px), 구간 보간(블록 하나)
  return h < 2 ? 2 : h;
}
}  // namespace nr
