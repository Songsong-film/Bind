// nr_settings.h - 단순화된 사용자 설정(key=value) -> 엔진 Params. 플러그인과 프로파일러가 같은 함수를 써서 미리보기 == 실제 렌더.
#pragma once
#include "nr_types.h"
#include "rimg.h"
#include <algorithm>
namespace nr {
// 설정 키: gamma(0/1) lumaNR chromaNR (%) temporal(0..6) detail(%) sharpen(%) blend(%) quality(0 Fast/1 Balanced/2 High)
//          (고급/실험) tLevel(%) 시간 필터 허용 폭, sLevel(%) 공간 임계값, coarseC(%) 색차 거친 대역, guide(%) NLM 가이드, nlmSkip
//          motion(0 Off/1 8px/2 16px/3 32px) noiseLevel(%, -50..+50) coarse(%) genericNoise(%) flicker(%) repeat(%) dust(0/1) view(0..3)
//          hasProfile(0/1) profTemporal(0/1) sigma(15 floats: Y[5] Cb[5] Cr[5]) curve(8 floats)
inline void params_from_settings(const KV& kv, Params& P) {
  std::memset(&P, 0, sizeof(P));
  P.gammaMode = (int)kv_d(kv, "gamma", 0);
  std::vector<float> sg = kv_floats(kv, "sigma"), cv = kv_floats(kv, "curve");
  bool has = kv_d(kv, "hasProfile", 0) > 0.5 && sg.size() == 15 && sg[0] > 0.f;
  float g[kBands]; white_band_gain(g); float gn = (float)(kv_d(kv, "genericNoise", 2.0) / 100.0);
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) P.sigma[c][b] = has ? sg[c * kBands + b] : gn * g[b];
  if (has && cv.size() == 8) for (int i = 0; i < 8; ++i) P.curve[i] = cv[i];
  const int quality = (int)kv_d(kv, "quality", 1);
  // Preserve Detail(UI 0..100) -> 내부 강도. 노이즈 분포 보정 이후 같은 값이라도 효과가 달라져서, UI 기본 50 이 벤치마크에서 고른 지점(내부 0.30)이 되도록 맞춘다.
  const float detailUI = std::min(1.f, std::max(0.f, (float)(kv_d(kv, "detail", 50) / 100.0)));
  const float detail = 0.6f * detailUI, coarse = (float)(kv_d(kv, "coarse", 60) / 100.0);
  // 거친 대역 σ 상한: 질감/큰 구조(커튼 주름 등)가 평탄 영역 측정에 섞이면 거친 대역 σ가 화이트 노이즈 이론값보다 수십 배 커져
  // 신호를 노이즈로 오인해 지운다. 가는 대역(b1)에서 외삽한 이론값의 배수로 상한을 둔다. 루마는 보수적으로, 색차는 저주파 노이즈가 흔하므로 느슨하게.
#ifndef NR_NO_SIGMA_CAP     // (실험/검증용: 정의하면 상한을 끈다)
  P.profTemporal = has && kv_d(kv, "profTemporal", 0) > 0.5;
  if (!P.profTemporal) {   // 프레임 간 차이로 잰 프로파일은 구조 오염이 없으므로 상한이 필요 없다
    static const float kl[kBands] = { 1.f, 2.5f, 2.0f, 1.5f, 1.2f }, kc[kBands] = { 1.f, 6.f, 8.f, 8.f, 8.f };
    for (int c = 0; c < 3; ++c) { const float* kk = c == 0 ? kl : kc;
      for (int b = 1; b < kBands; ++b) { float cap = kk[b] * P.sigma[c][0] * (g[b] / g[0]); if (P.sigma[c][b] > cap) P.sigma[c][b] = cap; } } }
#endif
  { float nl = (float)(1.0 + kv_d(kv, "noiseLevel", 0) / 100.0); nl = std::max(0.2f, nl); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) P.sigma[c][b] *= nl; }   // 노이즈 레벨 미세 조정 (과대 추정 시 낮춰서 디테일 보존)
  P.radius = (int)kv_d(kv, "temporal", 2); P.radius = std::max(0, std::min(kMaxR, P.radius));
  static const int mr[4] = { 0, 8, 16, 32 }; int m = (int)kv_d(kv, "motion", 2); P.motionRange = mr[std::max(0, std::min(3, m))];
  P.searchR = quality >= 2 ? 2 : 1; P.tLevel = (float)(kv_d(kv, "tLevel", 500) / 100.0); P.tAmount = 1.f;   // tLevel: 시간 필터 노이즈 허용 폭(%)
  P.localFlicker = P.frameFlicker = (float)(kv_d(kv, "flicker", 0) / 100.0); P.repeatRate = (float)(kv_d(kv, "repeat", 0) / 100.0);
  P.dust = (int)kv_d(kv, "dust", 0); P.dustAggr = 0; P.dustThr = 0.5f; P.dustAmt = 1.f;
  P.spatial = 1; P.spatialHigh = quality >= 2 ? 1 : 0;
  float luma = (float)(kv_d(kv, "lumaNR", 0) / 100.0), chroma = (float)(kv_d(kv, "chromaNR", 0) / 100.0);
  P.sAmtC[0] = luma; P.sAmtC[1] = P.sAmtC[2] = chroma;
  { float sl = (float)(kv_d(kv, "sLevel", 100) / 100.0); for (int c = 0; c < 3; ++c) { P.sLevelC[c] = sl; P.mixC[c] = 1.f; } }   // sLevel: 공간 필터 임계값 배율(%)
  const float coarseC = (float)(kv_d(kv, "coarseC", 100) / 100.0);
  for (int b = 0; b < kBands; ++b) { P.sLevelB[b] = 1.f; P.sAmtB[b] = b < 3 ? 1.f : (b == 3 ? coarse : coarse * 0.3f); P.sAmtBC[b] = b < 3 ? 1.f : coarseC; }
  P.detail = detail;
  P.tOfs = (float)kv_d(kv, "tOfs", 1);
  P.wien2 = (float)kv_d(kv, "wien2", 1); P.w2k = (float)kv_d(kv, "w2k", 1.5); P.w2gate = (float)kv_d(kv, "w2gate", 0);
  if (quality >= 1) { P.nlm = quality >= 2 ? 5 : 3; P.nlmSkipBands = (int)kv_d(kv, "nlmSkip", 2); P.nlmH = 1.f / (1.f - 0.75f * detail); P.nlmGuide = (float)(kv_d(kv, "guide", 120) / 100.0) * (0.5f + detailUI); }   // NLM: 미세~중간 스케일, 웨이블릿: 거친 스케일
  float sh = (float)(kv_d(kv, "sharpen", 0) / 100.0);
  P.sharpen = sh > 0.f ? 1 : 0; P.noOver = 1; P.shB[0] = sh; P.shB[1] = sh; P.shB[2] = sh * 0.5f; P.shC[0] = 1.f; P.shC[1] = 0.f; P.shC[2] = 0.f;
  float blend = (float)(kv_d(kv, "blend", 0) / 100.0); P.mixOn = blend > 0.f; P.mix = 1.f - blend;
  P.view = (int)kv_d(kv, "view", 0);
  finalize_params(P);
}
// 반복 프레임 허용 시 가져와야 하는 프레임 반경
inline int effective_radius(const KV& kv) {
  int R = std::max(0, std::min(kMaxR, (int)kv_d(kv, "temporal", 2))); double rr = kv_d(kv, "repeat", 0) / 100.0;
  if (R > 0 && rr > 0) R = std::min(kMaxR, R + (int)std::lround(R * rr / (1.0 - rr)));
  return R;
}
// 분석 결과(프로파일)에 맞춘 자동 설정. 플러그인의 Quick Auto Profile 과 프로파일러의 Auto Profile 이 같은 함수를 쓴다.
// 루마 노이즈 총량(sigma)에서 0..1 의 "노이즈 정도" t 를 구하고(0.3% -> 0, 2.4% -> 1) 제거량·시간 프레임 수·디테일 보호를 정한다.
// hasNeighbours = false(단일 프레임/정지 이미지)면 시간 필터는 0.
struct AutoTune { double lumaNR, chromaNR, detail; int temporal; };
inline AutoTune auto_tune(const float sg[3][kBands], bool hasNeighbours) {
  double s2 = 0; for (int b = 0; b < kBands; ++b) s2 += (double)sg[0][b] * sg[0][b];
  double s = std::sqrt(s2), t = std::log2(std::max(1e-6, s) / 0.003) / 3.0; t = std::min(1.0, std::max(-0.4, t));
  // 동영상(이웃 프레임 있음): 시간 필터가 노이즈 대부분을 지우므로 공간 제거량을 낮춰 디테일 우선. 단일 프레임은 공간 필터가 주 수단
  AutoTune r; r.lumaNR = hasNeighbours ? std::max(30.0, std::min(70.0, 35.0 + 35.0 * t)) : std::max(40.0, std::min(85.0, 45.0 + 40.0 * t));
  r.chromaNR = std::min(100.0, std::max(60.0, 70.0 + 30.0 * t));
  r.detail = 55.0 - 15.0 * std::min(1.0, std::max(0.0, t)); r.temporal = hasNeighbours ? std::max(1, std::min(kMaxR, (int)std::lround(1.0 + 3.0 * std::max(0.0, t)))) : 0;
  return r;
}
// 호스트가 축소 해상도로 렌더할 때(프록시/재생 해상도 낮춤) 전체 해상도에서 측정한 프로파일을 맞춘다.
// 흰 노이즈는 2배 축소마다 sigma 가 절반, 상관된 노이즈(색 얼룩 등)는 한 대역 아래로 내려온다 -> 두 근사 중 큰 값.
inline void apply_render_scale(Params& P, double scale) {
  if (!(scale > 0.0) || scale >= 0.999) return;
  const int k = std::max(0, std::min(kBands - 1, (int)std::lround(-std::log2(scale))));
  float out[3][kBands];
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) out[c][b] = std::max((float)scale * P.sigma[c][b], P.sigma[c][std::min(kBands - 1, b + k)]);
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) P.sigma[c][b] = out[c][b];
  P.motionRange = std::max(P.motionRange > 0 ? 8 : 0, (int)std::lround(P.motionRange * scale));
  finalize_params(P);
}
inline int effective_halo(const KV& kv, double scale = 1.0) { Params P; params_from_settings(kv, P); apply_render_scale(P, scale); return halo_for(P); }
}  // namespace nr
