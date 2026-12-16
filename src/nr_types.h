// nr_types.h - 호스트 전용 타입/상수
#pragma once
#include <cmath>
#include <cstddef>
#include <vector>
namespace nr {
constexpr int kBands = 5;                 // High, Mid, Low, VeryLow, UltraLow
constexpr int kMaxR = 6;                  // 시간 필터 최대 반경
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
  int   view;                    // 0 결과, 1 원본, 2 제거된 노이즈, 3 시간필터 마스크
  float curve[8];                // 밝기(루마 0..1, 8점)별 노이즈 배율. 0이면 모두 1로 간주
  float detail;                  // 디테일 보호 0..1 (구조가 뚜렷한 곳은 수축을 줄임)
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
  float fbTol; int fbRad, fbMin, fbMfr;  // 순/역 모션 일관성(기본 벡터 전파): 허용 오차(px, 0 = 끔), 기본 벡터를 모으는 블록 반경, 최소 일치 블록 수, 역방향 정밀 탐색 반경
  float meBias, meZeroC, meZeroF;   // 모션 추정: 벡터 크기당 비용(sig0 배수), 0 이 아닌 벡터의 추가 비용(sig0 배수; 거친/정밀 단계). 노이즈가 정지 영역에 가짜 모션을 만들지 못하게 한다
  float dctw, dctK, dctBeta, dctLow, dctR, dctRA, dctRG; int dctStep;   // 8x8 DCT 위너(공간 2단계, 방향 구분): 사용(>0), 노이즈 배수, 부분 노이즈 복원 beta, 파일럿에서 가져오는 저주파 계수(u+v < dctLow), 블록 간격(px, 2 또는 4)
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
  float dctS[3][36];             // 8x8 DCT 계수별 노이즈 표준편차 (채널별, (u,v)=(v,u) 대칭 36개: NR_DCT_TRI). 프로파일 스펙트럼으로 합성한 노이즈에서 잰다
};
NoiseCalib calibrate_noise(const Params& P);   // nr_pipeline.cpp (결과는 프로파일별로 캐시)
inline void finalize_params(Params& P) {
  for (int c = 0; c < 3; ++c) { double s = 0; for (int b = 0; b < kBands; ++b) s += (double)P.sigma[c][b] * P.sigma[c][b]; P.sig0[c] = (float)std::sqrt(s); }
  bool allZero = true; for (int i = 0; i < 8; ++i) if (P.curve[i] != 0.f) allZero = false;
  if (allZero) for (int i = 0; i < 8; ++i) P.curve[i] = 1.f;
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
inline int halo_for(const Params& P) {
  int h = 0;
  if (P.radius > 0) { h += P.searchR + 2 + 1 + (P.tGuide ? 2 : 0); if (P.motionRange > 0) h += 4 * mv_radius_coarse(P) + 3 + 2; }
  if (P.nlm > 0 && P.spatial) h += P.nlm + 2;
  if (P.spatial || P.sharpen) { int L = P.spatial ? kBands : 3, rad = P.spatialHigh ? 2 : 1; h += 2 * ((1 << L) - 1) + rad * (1 << (L - 1)) + 4; }
  if (P.spatial && P.wien2 > 0.f) h += (1 << (kBands - 1)) + 2;   // 2단계: 오라클 계수의 이웃 창 (가장 거친 레벨 간격)
  if (P.spatial && P.dctw > 0.f) h += 8;                             // DCT 위너: 8x8 블록이 한 화소를 덮는 범위
  return h < 2 ? 2 : h;
}
}  // namespace nr
