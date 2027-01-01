// nr_settings.h - 단순화된 사용자 설정(key=value) -> 엔진 Params. 플러그인과 프로파일러가 같은 함수를 써서 미리보기 == 실제 렌더.
#pragma once
#include "nr_types.h"
#include "rimg.h"
#include <algorithm>
#include <cstring>
#include <string>
namespace nr {
// 설정 키: gamma(0/1) lumaNR chromaNR (%) temporal(0..6) detail(%) sharpen(%) blend(%) quality(0 Fast/1 Balanced/2 High)
//          (고급/실험) tLevel(%) 시간 필터 허용 폭, sLevel(%) 공간 임계값, coarseC(%) 색차 거친 대역, guide(%) NLM 가이드, nlmSkip
//          fb(0/1) 순/역 모션 일관성으로 기본 벡터 전파, fbTol(px) fbRad(블록) fbMin fbMfr(역방향 정밀 탐색 반경)
//          tFar(0..12) 센터와 간격이 이보다 큰 "먼 프레임"은 모션 추정 없이, 움직임이 없는 곳에서만 평균 (0 = 모든 프레임 모션 추정). tFarS tFarR: 먼 프레임 조건
//          twOfs twW 넓은 영역 일치 검사의 허용 거리와 폭 (노이즈 표준편차 배수), twW = 0: 끔
//          mmOfs mmW mmTol mmCap 영역 일치 검사: 허용 불일치(순수 노이즈 = 1), 폭(0 = 끔), 허용하는 어긋남(px), 칸 하나의 상한 (fine 이 켜져 있을 때만)
//          tcD0 tcW tcMv 움직이는 곳의 색차 일치 검사, ncT ncW 공간 NLM 의 색차 검사 (tcW = 0, ncW = 0: 끔)
//          fine(0/1) 세밀한 모션(고화질 움직임, 기본 켬): dvBands dvAmt(먼저 줄이는 노이즈) dvIter dvLam dvLs dvZero(벡터 찾기) dvT dvF(섞는 비율)
//          tFrameW(0..2) 프레임별 노이즈 수준 가중의 지수 (1 = 역분산, 0 = 끔)
//          subpel(0..4) 부드러운 소수점 모션의 반복 횟수 (0 = 끔), flCoarse flPool flRad flLam flIvC flSig flMin: 그 세부 값 (nr_types.h)
//          light(σ 배수) 이웃 프레임과의 완만한 밝기 차이(조명 변화) 보정의 문턱, 0 = 끔. lightC: 색차 문턱
//          mvDt(0..6) 빠른 패닝: 먼 이웃 프레임의 모션 탐색 범위를 프레임 간격에 비례해 넓힌다 (최대 배수, 0/1 = 끔)
//          deblock(0/1) 압축 블록 격자 디블로킹(색차), dbKY dbKC
//          dctw(0/1) 8x8 DCT 위너, dctBeta(부분 노이즈 복원) dctK dctR dctRA dctRG dctStep(px) dctLow, nlmR(NLM 탐색 반경)
//          motion(0 Off/1 8px/2 16px/3 32px) noiseLevel(%, -50..+50) coarse(%) genericNoise(%) flicker(%) repeat(%) dust(0/1) view(0..7, 학습 표본용: 8 = 시간 필터 결과, 9/10 = 위치를 맞춘 앞/뒤 프레임)
//          (채널 노이즈 보기, view 4 Y / 5 Cr / 6 Cb / 7 세 패널) nvSrc(0 입력/1 결과) nvGain(%) nvPos(%, 세 패널의 띠 위치) nvLabel(0/1)
//          ai(0/1) AI 보정(작은 CNN, GPU 권장) aiAmt(%, 기본 100)
//          hasProfile(0/1) profTemporal(0/1) locked(0/1, 자동 분석이 고정 촬영으로 판정: 먼 프레임을 더 쓴다) sigma(15 floats: Y[5] Cb[5] Cr[5]) curve(8 floats) curveC(8 floats, 색차 곡선; 없으면 curve)
// 거친 대역 σ 상한(공간 추정 프로파일 전용): 질감/큰 구조(커튼 주름 등)가 평탄 영역 측정에 섞이면 거친 대역 σ가 화이트 노이즈 이론값보다
// 수십 배 커져 신호를 노이즈로 오인해 지운다. 가는 대역(b1)에서 외삽한 이론값의 배수로 상한을 둔다. 루마는 보수적으로, 색차는 저주파 노이즈가 흔하므로 느슨하게.
// params_from_settings(렌더)와 auto_tune(노이즈 정도 판단)이 같은 값을 보도록 한 곳에 둔다.
inline void cap_coarse_sigma(float sigma[3][kBands]) {
  float g[kBands]; white_band_gain(g);
  static const float kl[kBands] = { 1.f, 2.5f, 2.0f, 1.5f, 1.2f }, kc[kBands] = { 1.f, 6.f, 8.f, 8.f, 8.f };
  for (int c = 0; c < 3; ++c) { const float* kk = c == 0 ? kl : kc;
    for (int b = 1; b < kBands; ++b) { float cap = kk[b] * sigma[c][0] * (g[b] / g[0]); if (sigma[c][b] > cap) sigma[c][b] = cap; } }
}
inline void params_from_settings(const KV& kv, Params& P) {
  std::memset(&P, 0, sizeof(P));
  P.gammaMode = (int)kv_d(kv, "gamma", 0);
  std::vector<float> sg = kv_floats(kv, "sigma"), cv = kv_floats(kv, "curve"), cvC = kv_floats(kv, "curveC");
  bool has = kv_d(kv, "hasProfile", 0) > 0.5 && sg.size() == 15 && sg[0] > 0.f;
  float g[kBands]; white_band_gain(g); float gn = (float)(kv_d(kv, "genericNoise", 2.0) / 100.0);
  for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) P.sigma[c][b] = has ? sg[c * kBands + b] : gn * g[b];
  if (has && cv.size() == 8) for (int i = 0; i < 8; ++i) P.curve[i] = cv[i];
  if (has && cvC.size() == 8) for (int i = 0; i < 8; ++i) P.curveC[i] = cvC[i];
  const int quality = (int)kv_d(kv, "quality", 1);
  // Preserve Detail(UI 0..100) -> 내부 강도. 노이즈 분포 보정 이후 같은 값이라도 효과가 달라져서, UI 기본 50 이 벤치마크에서 고른 지점(내부 0.30)이 되도록 맞춘다.
  const float detailUI = std::min(1.f, std::max(0.f, (float)(kv_d(kv, "detail", 50) / 100.0)));
  const float detail = 0.6f * detailUI, coarse = (float)(kv_d(kv, "coarse", 60) / 100.0);
  // 거친 대역 σ 상한은 cap_coarse_sigma 참고
#ifndef NR_NO_SIGMA_CAP     // (실험/검증용: 정의하면 상한을 끈다)
  P.profTemporal = has && kv_d(kv, "profTemporal", 0) > 0.5;
  if (!P.profTemporal) cap_coarse_sigma(P.sigma);   // 프레임 간 차이로 잰 프로파일은 구조 오염이 없으므로 상한이 필요 없다
#endif
  { float nl = (float)(1.0 + kv_d(kv, "noiseLevel", 0) / 100.0); nl = std::max(0.2f, nl); for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) P.sigma[c][b] *= nl; }   // 노이즈 레벨 미세 조정 (과대 추정 시 낮춰서 디테일 보존)
  P.radius = (int)kv_d(kv, "temporal", 2); P.radius = std::max(0, std::min(kMaxR, P.radius));
  static const int mr[4] = { 0, 8, 16, 32 }; int m = (int)kv_d(kv, "motion", 2); P.motionRange = mr[std::max(0, std::min(3, m))];
  // 화소별 오프셋 탐색(±searchR): 노이즈 낀 패치 거리의 최소값으로 고르면 센터와 노이즈가 닮은 이웃 표본이 뽑히는 선택 편향이 생겨 노이즈가 덜 평균된다
  // (실촬영 영상 2종의 홀드아웃 오차와 클립 노이즈 합성 벤치에서 모두 탐색을 줄일수록 좋았다). 움직임은 블록 모션 벡터 후보(자기 + 이웃 블록)로 따라간다. tSearch 로 이전 값(1~2)을 쓸 수 있다.
  const bool tg = kv_d(kv, "tGuide", 1) > 0.5;
  P.searchR = (int)kv_d(kv, "tSearch", 0);
  P.tLevel = (float)(kv_d(kv, "tLevel", 500) / 100.0); P.tAmount = 1.f;   // tLevel: 시간 필터 노이즈 허용 폭(%)
  P.localFlicker = P.frameFlicker = (float)(kv_d(kv, "flicker", 0) / 100.0); P.repeatRate = (float)(kv_d(kv, "repeat", 0) / 100.0);
  P.ai = kv_d(kv, "ai", 0) > 0.5 ? 1 : 0; P.aiAmt = std::min(1.f, std::max(0.f, (float)(kv_d(kv, "aiAmt", 100) / 100.0)));   // AI 보정 (파라미터 기본값은 끔, 자동 분석이 켠다. 세기 100%)
  if (P.aiAmt <= 0.f) P.ai = 0;   // 세기 0 은 끈 것과 같다: 계산을 생략하고, 타일 여유도 같게 해 결과가 비트까지 같다
  P.dust = (int)kv_d(kv, "dust", 0); P.dustAggr = 0; P.dustThr = 0.5f; P.dustAmt = 1.f;
  P.spatial = 1; P.spatialHigh = quality >= 2 ? 1 : 0;
  float luma = (float)(kv_d(kv, "lumaNR", 0) / 100.0), chroma = (float)(kv_d(kv, "chromaNR", 0) / 100.0);
  // Preserve Detail 이 50 을 넘으면 루마 공간 제거량을 직접 줄인다(50 -> 100 이면 x1.0 -> x0.6). 질감이 노이즈보다 약한 평탄부에서는 구조 게이트가 못 막아 슬라이더만으로는 효과가 거의 없었다.
  const float lumaKeep = 1.f - 0.8f * std::max(0.f, detailUI - 0.5f);
  P.sAmtC[0] = luma * lumaKeep; P.sAmtC[1] = P.sAmtC[2] = chroma;
  { float sl = (float)(kv_d(kv, "sLevel", 100) / 100.0); for (int c = 0; c < 3; ++c) { P.sLevelC[c] = sl; P.mixC[c] = 1.f; } }   // sLevel: 공간 필터 임계값 배율(%)
  const float coarseC = (float)(kv_d(kv, "coarseC", 100) / 100.0);
  for (int b = 0; b < kBands; ++b) { P.sLevelB[b] = 1.f; P.sAmtB[b] = b < 3 ? 1.f : (b == 3 ? coarse : coarse * 0.3f); P.sAmtBC[b] = b < 3 ? 1.f : coarseC; }
  P.detail = detail;
  P.tOfs = (float)kv_d(kv, "tOfs", 1);
  P.mvSkip = (float)kv_d(kv, "mvSkip", 1);
  P.tScMax = (float)kv_d(kv, "tScale", 3.0);
  P.fbTol = (float)kv_d(kv, "fbTol", 1.0); P.fbRad = (int)kv_d(kv, "fbRad", 3); P.fbMin = (int)kv_d(kv, "fbMin", 3); P.fbMfr = (int)kv_d(kv, "fbMfr", 1); if (kv_d(kv, "fb", 1) < 0.5) P.fbTol = 0.f;
  // 순/역 모션 일관성: 순방향(센터->이웃)과 역방향(이웃->센터) 블록 벡터가 서로 되돌아오는 곳만 진짜 움직임으로 보고, 그 벡터를 주변(fbRad 블록) 평탄 블록의
  // 기본 벡터로 쓴다(정지 장면의 0 벡터 자리). 노이즈만 있는 평탄부는 블록 SAD 로 벡터를 못 정해 패닝에서도 0 벡터로 평균하며 저주파가 번졌다. 일치하는 벡터가 없으면 0 이라 정지 장면은 그대로.
  P.mvDt = (int)kv_d(kv, "mvDt", 3);
  P.tFrameW = (float)kv_d(kv, "tFrameW", 1.0);
  // 카메라가 움직이면 표면마다 소수점 단위로 다르게 이동한다. 정수 벡터(노이즈보다 약한 질감에서는 0 벡터)로 평균하면 그 질감이 번져 사라진다
  P.subpel = std::max(0, std::min(4, (int)kv_d(kv, "subpel", 2))); P.flCoarse = std::max(0, std::min(16, (int)kv_d(kv, "flCoarse", 5)));
  P.flPool = std::max(1, (int)kv_d(kv, "flPool", 2)); P.flRad = std::max(1, (int)kv_d(kv, "flRad", 3));
  P.flLam = (float)kv_d(kv, "flLam", 0.1); P.flIvC = (float)kv_d(kv, "flIvC", 3.0); P.flSig = (float)kv_d(kv, "flSig", 0.05); P.flMin = (float)kv_d(kv, "flMin", 0.06);
  // 조명 변화: 색차는 저주파 노이즈가 커서 문턱을 더 높게 둔다
  P.light = (float)kv_d(kv, "light", 3.0); P.lightC = (float)kv_d(kv, "lightC", 5.0);
  // 타일 지배 모션(패닝): 평탄 블록은 주변에 일치 벡터가 없어 0 벡터로 평균했다(패닝에서 번짐/평균 실패). 질감 부분이 정하는 영상 전체의 움직임을
  // 그 자리의 기본 벡터로 쓴다. 고정 촬영에서 움직이는 물체 하나는 배경의 약한 질감이 0 을 선호해 걸러진다(mvGlobZ)
  P.mvGlob = (float)kv_d(kv, "mvGlob", 0.97); P.mvGlobZ = (float)kv_d(kv, "mvGlobZ", 4.0);
  // 넓은 영역 일치 검사: 3x3 패치는 노이즈보다 약한 무늬(손금, 옷 주름)가 어긋난 것을 노이즈로 본다. 12x12 px 를 칸별로 평균해 한 번 더 비교하고 어긋난 프레임은 덜 섞는다
  P.twOfs = (float)kv_d(kv, "twOfs", 6.0); P.twW = (float)kv_d(kv, "twW", 6.0);
  // 세밀한 모션: 벡터를 이웃 칸에 강하게 묶을수록(dvLam, dvLs) 좋았다. 느슨하면 노이즈가 닮은 자리를 골라 덜 평균된다. dvT 를 낮추면 결과 색이 더 살고 패닝·정지에서 노이즈가 더 남는다
  P.fineMotion = kv_d(kv, "fine", 1) > 0.5 ? 1 : 0; P.dvIter = std::max(0, std::min(8, (int)kv_d(kv, "dvIter", 4))); P.dvBands = std::max(1, std::min(kBands, (int)kv_d(kv, "dvBands", 3)));
  P.dvT = std::max(0.01f, (float)kv_d(kv, "dvT", 6.0)); P.dvF = (float)kv_d(kv, "dvF", 0.1); P.dvAmt = (float)kv_d(kv, "dvAmt", 0.9);
  P.dvLam = (float)kv_d(kv, "dvLam", 1.0); P.dvLs = std::max(1e-3f, (float)kv_d(kv, "dvLs", 3.0)); P.dvZero = (float)kv_d(kv, "dvZero", 0.02);
  P.mmOfs = (float)kv_d(kv, "mmOfs", kv_d(kv, "hasProfile", 0) > 0.5 && kv_d(kv, "locked", 0) > 0.5 ? 3.5 : 1.8); P.mmW = (float)kv_d(kv, "mmW", 0.5); P.mmTol = (float)kv_d(kv, "mmTol", 0.75); P.mmCap = (float)kv_d(kv, "mmCap", 8.0);
  // 색 번짐: 패치 거리는 대부분 루마라서, 밝기는 맞고 색만 어긋난 표본도 그대로 섞여 움직이는 색 경계가 번졌다. 색차는 따로 검사한다 (시간 필터는 움직이는 곳에서만)
  P.tcD0 = (float)kv_d(kv, "tcD0", 8.0); P.tcW = (float)kv_d(kv, "tcW", 3.0); P.tcMv = (float)kv_d(kv, "tcMv", 0.25);
  P.ncT = (float)kv_d(kv, "ncT", 2.0); P.ncW = (float)kv_d(kv, "ncW", 0.5);
  P.tFar = (int)kv_d(kv, "tFar", 4);
  P.tFarR = (float)kv_d(kv, "tFarR", 2.5);
  // 먼 프레임을 쓸 수 있는 움직임 비율의 상한. 이 비율은 노이즈가 프로파일보다 큰 어두운 곳도 움직임으로 세므로 고정 촬영에서도 0.1 을 넘는다(실측 F-log2 0.13~0.16, ALEXA MINI 0.10~0.29).
  // 자동 분석이 카메라가 멈춘 것을 확인했으면(locked) 0.35 까지 허용한다. 움직이는 촬영도 0.19~0.49 라(실측, 간격 4장) 이 값만으로는 고정 촬영과 가를 수 없다. 카메라의 움직임은 tripod_cpu 가 판정한다
  P.tFarS = (float)kv_d(kv, "tFarS", kv_d(kv, "hasProfile", 0) > 0.5 && kv_d(kv, "locked", 0) > 0.5 ? 0.35 : 0.1);
  P.meBias = (float)kv_d(kv, "meBias", 0.03); P.meZeroC = (float)kv_d(kv, "meZC", 0.5); P.meZeroF = (float)kv_d(kv, "meZF", 0.5);
  P.tGuide = tg ? 1 : 0; P.tgW = (float)kv_d(kv, "tgW", 6.0); P.tgOfs = (float)kv_d(kv, "tgOfs", 3.0); P.tgBias = (float)kv_d(kv, "tgBias", 1.0); P.tgSkip = (float)kv_d(kv, "tgSkip", 2.0); P.tgNW = (float)kv_d(kv, "tgNW", 0.6);
  // 8x8 DCT 위너(dctw): NLM + 웨이블릿 결과를 파일럿으로 삼아, 시간 필터 결과를 겹치는 8x8 DCT 계수마다 위너 이득으로 다시 거른다(Balanced 4px, High 2px 간격).
  P.dctw = quality >= 1 ? (float)kv_d(kv, "dctw", 1) : 0.f; P.dctK = (float)kv_d(kv, "dctK", 1.0); P.dctBeta = (float)kv_d(kv, "dctBeta", 0.5); P.dctLow = (float)kv_d(kv, "dctLow", 1); P.dctR = (float)kv_d(kv, "dctR", 0); P.dctRA = (float)kv_d(kv, "dctRA", 2); P.dctRG = (float)kv_d(kv, "dctRG", 1.2);
  P.dctStep = (int)kv_d(kv, "dctStep", quality >= 2 ? 2 : 4); P.dctStep = P.dctStep <= 2 ? 2 : (P.dctStep >= 8 ? 8 : 4);
  // 압축 블록 디블로킹(deblock): 인트라 코덱(ProRes/DNxHR 등)의 색차 8x8 DCT 블록 격자(4:2:2 면 화면 16x8)에서 프레임마다 생기는 경계 계단을 각 프레임을 불러온 직후에 지운다.
  // 격자 주기/위상과 강도는 센터 프레임에서 자동으로 잰다(격자가 없거나 클립을 확대/축소해 주기가 8/16 이 아니면 아무것도 안 함). dbKY/dbKC: 구조로 보는 루마/색차 계단(σ 배수)
  P.deblock = kv_d(kv, "deblock", 1) > 0.5 ? 1 : 0; P.dbKY = (float)kv_d(kv, "dbKY", 1.5); P.dbKC = (float)kv_d(kv, "dbKC", 4.0); P.dbGain = (float)kv_d(kv, "dbGain", 1.0);
  P.wien2 = (float)kv_d(kv, "wien2", 1); P.w2k = (float)kv_d(kv, "w2k", 1.5); P.w2gate = (float)kv_d(kv, "w2gate", 0);
  if (quality >= 1) { P.nlm = (int)kv_d(kv, "nlmR", quality >= 2 ? 5 : 3); P.nlmSkipBands = (int)kv_d(kv, "nlmSkip", 2); P.nlmH = 1.f / (1.f - 0.75f * detail); P.nlmGuide = (float)(kv_d(kv, "guide", 120) / 100.0) * (0.5f + detailUI); }   // NLM: 미세~중간 스케일, 웨이블릿: 거친 스케일
  float sh = (float)(kv_d(kv, "sharpen", 0) / 100.0);
  P.sharpen = sh > 0.f ? 1 : 0; P.noOver = 1; P.shB[0] = sh; P.shB[1] = sh; P.shB[2] = sh * 0.5f; P.shC[0] = 1.f; P.shC[1] = 0.f; P.shC[2] = 0.f;
  float blend = (float)(kv_d(kv, "blend", 0) / 100.0); P.mixOn = blend > 0.f; P.mix = 1.f - blend;
  P.view = std::max(0, std::min(10, (int)kv_d(kv, "view", 0)));
  if (P.view >= 8) { P.spatial = 0; P.sharpen = 0; }   // 시간 필터까지만
  P.nvSrc = kv_d(kv, "nvSrc", 0) > 0.5 ? 1 : 0; P.nvGain = (float)std::max(0.05, kv_d(kv, "nvGain", 100) / 100.0); P.nvPos = (float)std::max(0.0, std::min(1.0, kv_d(kv, "nvPos", 50) / 100.0));
  P.nvLabel = kv_d(kv, "nvLabel", 1) > 0.5 ? 1 : 0;
  finalize_params(P);
}
// 반복 프레임 허용 시 가져와야 하는 프레임 반경
inline int effective_radius(const KV& kv) {
  if (kv_d(kv, "view", 0) >= 4 && kv_d(kv, "view", 0) < 8 && kv_d(kv, "nvSrc", 0) < 0.5) return 0;   // 입력 프레임의 채널 노이즈 보기: 이웃 프레임이 필요 없다
  int R = std::max(0, std::min(kMaxR, (int)kv_d(kv, "temporal", 2))); double rr = kv_d(kv, "repeat", 0) / 100.0;
  if (R > 0 && rr > 0) R = std::min(kMaxR, R + (int)std::lround(R * rr / (1.0 - rr)));
  return R;
}
// 분석 결과(프로파일)에 맞춘 자동 설정. 플러그인의 Quick Auto Profile 과 프로파일러의 Auto Profile 이 같은 함수를 쓴다.
// 루마 노이즈 총량(sigma)에서 0..1 의 "노이즈 정도" t 를 구하고(0.3% -> 0, 2.4% -> 1) 제거량·시간 프레임 수·디테일 보호를 정한다.
// hasNeighbours = false(단일 프레임/정지 이미지)면 시간 필터는 0.
struct AutoTune { double lumaNR, chromaNR, detail; int temporal, ai; };   // ai: 이웃 프레임이 있으면 AI 보정을 켠다 (앞뒤 2장으로 줄어든 시간 평균을 메운다). 파라미터 기본값은 끔 그대로라 저장된 프로젝트의 결과는 바뀌지 않는다
constexpr int kAutoMaxR = 2;   // 자동 설정의 시간 필터 반경 상한 (센터 양쪽 2장 = 5프레임, 움직임 많은 영상 기준. 사용자 결정 2026-12-28, 이전 4). 고정 촬영은 kAutoMaxRTripod. 그 이상은 사용자가 직접 올린다(렌더 시간·메모리 증가).
constexpr int kAutoMaxRTripod = 7;   // 고정 촬영(ProfileInfo::tripod)의 상한 (15프레임). 멈춘 배경은 먼 프레임도 그대로 겹쳐 노이즈가 줄고 약한 결이 더 남는다. 움직이는 촬영은 이득이 없다
// auto_tune 계수. 기본값이 출시 값이고, tests/nr_real_eval, nr_bench 가 값을 바꿔 가며 비교할 때만 다른 값을 넘긴다.
//  still = 단일 프레임(정지 이미지): 실촬영 노이즈/기준 쌍(tools/fetch_real_noise.py, NIND)으로 조정. video = 이웃 프레임 있음: 합성 벤치 + 삼각대 실촬영(F-log2 ISO 6400, tools/static_eval.py)으로 조정. 시간 프레임 수와 루마 제거량을 늘려도 디테일 지표(keep)가 거의 그대로라 강하게 잡았다(docs/DEV_GUIDE_KO.md 8장).
//  t = clamp(log2(s / sRef) / tDiv, tMin, 1)  (s = 루마 노이즈 총량 σ).  제거량 = clamp(base + slope * t, [min, max]) (%)
struct AutoTuneMode {
  double sRef, tDiv, tMin;
  double luma[4], chroma[4];   // base, slope, min, max
  double detail[2];            // 디테일 보호: base + slope * clamp(t, 0, 1)
  double temporal[2];          // 시간 필터 프레임 수: base + slope * max(0, t)
};
struct AutoTuneCoef {
  bool capSigma = true;        // 단일 프레임: 렌더와 같은 거친 대역 상한을 적용한 σ 로 t 를 계산 (질감이 섞인 거친 대역이 노이즈 정도를 부풀리지 않도록)
  AutoTuneMode still = { 0.003, 5.0, -0.4, { 45.0, 40.0, 40.0, 85.0 }, { 70.0, 30.0, 60.0, 100.0 }, { 70.0, -10.0 }, { 0.0, 0.0 } };
  AutoTuneMode video = { 0.003, 3.0, -0.4, { 36.0, 30.0, 28.0, 62.0 }, { 70.0, 30.0, 60.0, 100.0 }, { 55.0, -15.0 }, { 1.0, 5.0 } };
};
// "이름=값" 으로 계수 하나를 바꾼다(평가 도구용). 이름: capSigma, {still|video}.{sRef|tDiv|tMin|luma0..3|chroma0..3|detail0..1|temporal0..1}. 알 수 없는 이름이면 false.
inline bool set_auto_tune_coef(AutoTuneCoef& k, const std::string& name, double v) {
  if (name == "capSigma") { k.capSigma = v > 0.5; return true; }
  size_t d = name.find('.'); if (d == std::string::npos) return false;
  std::string m = name.substr(0, d), f = name.substr(d + 1); AutoTuneMode* a = m == "still" ? &k.still : m == "video" ? &k.video : nullptr; if (!a) return false;
  if (f == "sRef") { a->sRef = v; return true; } if (f == "tDiv") { a->tDiv = v; return true; } if (f == "tMin") { a->tMin = v; return true; }
  struct A { const char* n; double* p; int len; } arr[] = { { "luma", a->luma, 4 }, { "chroma", a->chroma, 4 }, { "detail", a->detail, 2 }, { "temporal", a->temporal, 2 } };
  for (auto& e : arr) { size_t n = std::strlen(e.n); if (f.compare(0, n, e.n) == 0 && f.size() == n + 1 && f[n] >= '0' && f[n] < '0' + e.len) { e.p[f[n] - '0'] = v; return true; } }
  return false;
}
inline AutoTune auto_tune(const float sg[3][kBands], bool hasNeighbours, const AutoTuneCoef& k = AutoTuneCoef(), bool tripod = false) {
  const AutoTuneMode& m = hasNeighbours ? k.video : k.still;
  // 공간 추정 프로파일은 렌더가 쓰는 것과 같은 상한을 거친 값으로 판단한다. 프레임 간 차이 프로파일(이웃 프레임 있음)은 오염이 없다.
  float eff[3][kBands]; for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) eff[c][b] = sg[c][b];
#ifndef NR_NO_SIGMA_CAP
  if (!hasNeighbours && k.capSigma) cap_coarse_sigma(eff);
#endif
  double s2 = 0; for (int b = 0; b < kBands; ++b) s2 += (double)eff[0][b] * eff[0][b];
  double s = std::sqrt(s2), t = std::log2(std::max(1e-6, s) / m.sRef) / m.tDiv; t = std::min(1.0, std::max(m.tMin, t));
  auto lin = [&](const double* c) { return std::max(c[2], std::min(c[3], c[0] + c[1] * t)); };
  // 동영상(이웃 프레임 있음): 시간 필터가 노이즈 대부분을 지우므로 공간 제거량을 낮춰 디테일 우선. 단일 프레임은 공간 필터가 주 수단
  AutoTune r; r.lumaNR = lin(m.luma); r.chromaNR = lin(m.chroma);
  r.detail = m.detail[0] + m.detail[1] * std::min(1.0, std::max(0.0, t));
  const int maxR = tripod ? kAutoMaxRTripod : kAutoMaxR; const double want = (m.temporal[0] + m.temporal[1] * std::max(0.0, t)) * maxR / kAutoMaxR;   // 고정 촬영은 같은 비율로 늘린다
  r.temporal = hasNeighbours ? std::max(1, std::min(maxR, (int)std::lround(want))) : 0;
  r.ai = hasNeighbours ? 1 : 0;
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
