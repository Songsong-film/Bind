// plugin.cpp - OpenFX(DaVinci Resolve) 래퍼. OpenFX C API만 사용한다. 단순화된 메뉴 + 노이즈 프로파일러(별도 창) 연동.
#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMessage.h"
#if defined(__has_include)
  #if __has_include("ofxGPURender.h")
    #include "ofxGPURender.h"
  #endif
#endif
#ifndef kOfxStatGPUOutOfMemory
  #define kOfxStatGPUOutOfMemory ((int)1001)     // 호스트가 GPU 메모리를 비우고 재시도하거나 CPU 로 폴백하게 한다 (OFX 1.5 ofxGPURender.h)
#endif
#ifndef kOfxStatGPURenderFailed
  #define kOfxStatGPURenderFailed ((int)1002)
#endif
#include "nr_api.h"
#include "nr_settings.h"
#include "rimg.h"
#include "nr_scan.h"
#include "platform_proc.h"
#include "bind_config.h"
#include <map>
#include <memory>
#include <algorithm>
#include <string>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <ctime>
#include <atomic>

#if defined(_WIN32)
  #define NR_EXPORT extern "C" __declspec(dllexport)
#else
  #define NR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static OfxHost* gHost; static OfxPropertySuiteV1* gProp; static OfxImageEffectSuiteV1* gEff; static OfxParameterSuiteV1* gParam; static OfxMessageSuiteV1* gMsg;
static const char* kPluginId = BIND_PLUGIN_ID;   // bind_config.h (CMake 가 생성)
static void anchorFn() {}
// 로그 파일: Windows C:\\Users\\Public\\Bind\\bind.log, macOS/Linux /tmp/Bind-<uid>/bind.log (GUI 실행에서는 stderr 가 보이지 않으므로 파일에 남긴다)
static void nr_log(const std::string& msg) {
  std::fprintf(stderr, "[Bind] %s\n", msg.c_str());
  try {
    std::string dir = nr::session_dir(); size_t k = dir.find_last_of("\\/"); if (k != std::string::npos) dir = dir.substr(0, k);
    nr::make_dirs(dir); FILE* f = std::fopen((dir + "/bind.log").c_str(), "ab"); if (!f) return;
    std::time_t t = std::time(nullptr); std::tm tmv; char ts[32];
#if defined(_WIN32)
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);      // 렌더 스레드 여러 개가 동시에 로그를 남기므로 스레드 안전한 버전을 쓴다
#endif
    std::strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &tmv); std::fprintf(f, "%s  %s\n", ts, msg.c_str()); std::fclose(f);
  } catch (...) {}
}

struct Inst { OfxImageEffectHandle eff; OfxParamSetHandle ps; OfxImageClipHandle src, dst; std::map<std::string, OfxParamHandle> p; };
static void notify(Inst* i, const std::string& text, bool error) {
  if (gMsg) gMsg->message(i->eff, error ? kOfxMessageError : kOfxMessageMessage, "bind", "%s", text.c_str());
  else std::fprintf(stderr, "[Bind] %s\n", text.c_str());
}

// ------------------------------------------------------------------ 파라미터 정의 헬퍼
static OfxPropertySetHandle defP(OfxParamSetHandle ps, const char* type, const std::string& name, const char* label, const char* parent) {
  OfxPropertySetHandle p; gParam->paramDefine(ps, type, name.c_str(), &p);
  gProp->propSetString(p, kOfxPropLabel, 0, label); if (parent) gProp->propSetString(p, kOfxParamPropParent, 0, parent); return p;
}
static void dD(OfxParamSetHandle ps, const std::string& n, const char* l, double def, double mn, double mx, const char* par, bool secret = false) {
  auto p = defP(ps, kOfxParamTypeDouble, n, l, par);
  gProp->propSetDouble(p, kOfxParamPropDefault, 0, def); gProp->propSetDouble(p, kOfxParamPropMin, 0, mn); gProp->propSetDouble(p, kOfxParamPropMax, 0, mx);
  gProp->propSetDouble(p, kOfxParamPropDisplayMin, 0, mn); gProp->propSetDouble(p, kOfxParamPropDisplayMax, 0, mx);
  if (secret) gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
}
static void dI(OfxParamSetHandle ps, const std::string& n, const char* l, int def, int mn, int mx, const char* par) {
  auto p = defP(ps, kOfxParamTypeInteger, n, l, par);
  gProp->propSetInt(p, kOfxParamPropDefault, 0, def); gProp->propSetInt(p, kOfxParamPropMin, 0, mn); gProp->propSetInt(p, kOfxParamPropMax, 0, mx);
  gProp->propSetInt(p, kOfxParamPropDisplayMin, 0, mn); gProp->propSetInt(p, kOfxParamPropDisplayMax, 0, mx);
}
static void dB(OfxParamSetHandle ps, const std::string& n, const char* l, int def, const char* par, bool secret = false) {
  auto p = defP(ps, kOfxParamTypeBoolean, n, l, par); gProp->propSetInt(p, kOfxParamPropDefault, 0, def); if (secret) gProp->propSetInt(p, kOfxParamPropSecret, 0, 1);
}
static void dC(OfxParamSetHandle ps, const std::string& n, const char* l, int def, std::vector<const char*> opts, const char* par) {
  auto p = defP(ps, kOfxParamTypeChoice, n, l, par);
  for (size_t i = 0; i < opts.size(); ++i) gProp->propSetString(p, kOfxParamPropChoiceOption, (int)i, opts[i]);
  gProp->propSetInt(p, kOfxParamPropDefault, 0, def);
}
static void dBtn(OfxParamSetHandle ps, const char* n, const char* l, const char* par) { defP(ps, kOfxParamTypePushButton, n, l, par); }

static OfxStatus describe(OfxImageEffectHandle eff) {
  OfxPropertySetHandle p; gEff->getPropertySet(eff, &p);
  gProp->propSetString(p, kOfxPropLabel, 0, "Bind");
  gProp->propSetString(p, kOfxImageEffectPluginPropGrouping, 0, "Denoise");
  gProp->propSetString(p, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
  gProp->propSetString(p, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
  gProp->propSetInt(p, kOfxImageEffectPropTemporalClipAccess, 0, 1);
  gProp->propSetInt(p, kOfxImageEffectPropSupportsTiles, 0, 0);
  gProp->propSetInt(p, kOfxImageEffectPropSupportsMultipleClipDepths, 0, 0);
  gProp->propSetString(p, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
#ifdef NR_HAVE_CUDA
  gProp->propSetString(p, "OfxImageEffectPropCudaRenderSupported", 0, "true");
  gProp->propSetString(p, "OfxImageEffectPropCudaStreamSupported", 0, "true");
#else
  gProp->propSetString(p, "OfxImageEffectPropCudaRenderSupported", 0, "false");
#endif
#ifdef NR_HAVE_OPENCL
  gProp->propSetString(p, "OfxImageEffectPropOpenCLRenderSupported", 0, "true");
#else
  gProp->propSetString(p, "OfxImageEffectPropOpenCLRenderSupported", 0, "false");
#endif
#ifdef NR_HAVE_METAL
  gProp->propSetString(p, "OfxImageEffectPropMetalRenderSupported", 0, "true");
#else
  gProp->propSetString(p, "OfxImageEffectPropMetalRenderSupported", 0, "false");
#endif
  return kOfxStatOK;
}

static OfxStatus describeInContext(OfxImageEffectHandle eff) {
  OfxPropertySetHandle cp;
  gEff->clipDefine(eff, kOfxImageEffectOutputClipName, &cp); gProp->propSetString(cp, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
  gEff->clipDefine(eff, kOfxImageEffectSimpleSourceClipName, &cp); gProp->propSetString(cp, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
  OfxParamSetHandle ps; gEff->getParamSet(eff, &ps);

  // --- 노이즈 프로파일 (Neat Video 의 Device Noise Profile 에 해당): 별도 창에서 노이즈를 시각화하며 만든다
  dBtn(ps, "openProfiler", "Open Noise Profiler...", nullptr);
  { OfxPropertySetHandle h = defP(ps, kOfxParamTypePushButton, "importProfile", "Import Profile from Profiler", nullptr); gProp->propSetInt(h, kOfxParamPropSecret, 0, 1); }   // 숨김: 프로파일러의 Apply 가 자동으로 적용 (이전 프로젝트 호환용으로만 유지)
  dBtn(ps, "quickProfile", "Quick Auto Profile (current frame)", nullptr);
  dBtn(ps, "resetProfile", "Reset Profile (use generic)", nullptr);
  // --- 핵심 컨트롤 6개
  dD(ps, "lumaNR", "Luma Noise Reduction (%)", 0, 0, 100, nullptr);
  dD(ps, "chromaNR", "Chroma Noise Reduction (%)", 0, 0, 100, nullptr);
  dI(ps, "temporal", "Temporal Frames (+/-)", 0, 0, nr::kMaxR, nullptr);
  dD(ps, "detail", "Preserve Detail (%)", 50, 0, 100, nullptr);
  dD(ps, "sharpen", "Sharpen (%)", 0, 0, 200, nullptr);
  dD(ps, "blend", "Blend Original (%)", 0, 0, 100, nullptr);
  // AI 보정: 작은 U-Net 이 고전 결과를 한 번 더 다듬는다. 계산량이 커서 GPU 권장 (CPU 는 4K 프레임당 1분 이상)
  dB(ps, "ai", "AI Refinement (GPU recommended)", 0, nullptr);
  dD(ps, "aiAmt", "AI Strength (%)", 100, 0, 100, nullptr);
  // 움직이는 곳의 화질: 프레임마다 먼저 노이즈를 줄이고 4x4 화소 단위로 움직임을 맞춘다. 시간 필터(Temporal Frames > 0)와 Motion Range 가 켜져 있을 때만 작동. 기본 켬(사용자 요청)
  dB(ps, "fineMotion", "High Quality Motion (slower)", 1, nullptr);
  // View 4..7: YCbCr 채널별 노이즈 보기 (Neat Video 프로파일 창의 Y / Cr / Cb Enhanced 패널에 해당). 항목은 끝에만 추가한다(저장된 프로젝트의 값 유지)
  dC(ps, "view", "View", 0, { "Result", "Original", "Removed Noise (x8)", "Temporal Mask", "Y Noise (Enhanced)", "Cr Noise (Enhanced)", "Cb Noise (Enhanced)", "Y | Cr | Cb Noise Panels" }, nullptr);
  { OfxPropertySetHandle g = defP(ps, kOfxParamTypeGroup, "nvGroup", "Channel Noise View", nullptr); gProp->propSetInt(g, "OfxParamPropGroupOpen", 0, 0); }   // 접힌 상태
  dC(ps, "nvSrc", "Noise View Source", 0, { "Input (before NR)", "Result (after NR)" }, "nvGroup");
  dD(ps, "nvGain", "Noise View Contrast (%)", 100, 25, 400, "nvGroup");
  dD(ps, "nvPos", "Panels: Strip Position (%)", 50, 0, 100, "nvGroup");
  // --- 고급 (접힘)
  { OfxPropertySetHandle g = defP(ps, kOfxParamTypeGroup, "adv", "Advanced", nullptr); gProp->propSetInt(g, "OfxParamPropGroupOpen", 0, 0); }   // 접힌 상태
  dC(ps, "quality", "Quality", 1, { "Fast", "Balanced", "High (slower)" }, "adv");
  dC(ps, "gammaMode", "Input Data Gamma", 0, { "Gamma Corrected / Log", "Linear" }, "adv");
  dD(ps, "noiseLevel", "Noise Level Adjust (%)", 0, -50, 50, "adv");
  dD(ps, "genericNoise", "Generic Noise (%) (no profile)", 2.0, 0.2, 12.0, "adv");
  dC(ps, "motion", "Motion Range", 2, { "Off", "8 px", "16 px", "32 px" }, "adv");
  dD(ps, "coarse", "Coarse Noise Reduction (%)", 60, 0, 100, "adv");
  dD(ps, "flicker", "Flicker Compensation (%)", 0, 0, 100, "adv");
  dD(ps, "repeat", "Repeated Frames (%)", 0, 0, 80, "adv");
  dB(ps, "dust", "Dust and Scratches", 0, "adv");
  dB(ps, "deblock", "Compression Block Reduction", 1, "adv");   // 인트라 코덱(ProRes/DNxHR 등) 색차 블록 격자 경계 제거. 격자가 없으면 자동으로 아무것도 안 함
  dI(ps, "tileMB", "GPU/CPU Tile Memory (MB)", 1536, 128, 32768, "adv");
  // --- 저장되는 프로파일 (숨김)
  dB(ps, "hasProfile", "hasProfile", 0, nullptr, true);
  dB(ps, "profTemporal", "profTemporal", 0, nullptr, true);   // 프로파일이 프레임 간 차이로 측정되었는지
  dB(ps, "locked", "locked", 0, nullptr, true);   // 자동 분석이 고정 촬영으로 판정했는지
  for (int c = 0; c < 3; ++c) for (int b = 0; b < nr::kBands; ++b) dD(ps, "prof_" + std::to_string(c) + "_" + std::to_string(b), "profile", 0.0, 0.0, 1.0, nullptr, true);
  for (int k = 0; k < 8; ++k) dD(ps, "curve_" + std::to_string(k), "curve", 1.0, 0.0, 10.0, nullptr, true);
  // 색차 노이즈 밝기 곡선 (0 = 없음: 예전 프로파일은 루마 곡선을 그대로 쓴다)
  for (int k = 0; k < 8; ++k) dD(ps, "curveC_" + std::to_string(k), "curveC", 0.0, 0.0, 10.0, nullptr, true);
  return kOfxStatOK;
}

// ------------------------------------------------------------------ 인스턴스
static Inst* getInst(OfxImageEffectHandle eff) { OfxPropertySetHandle p; gEff->getPropertySet(eff, &p); void* d = nullptr; gProp->propGetPointer(p, kOfxPropInstanceData, 0, &d); return (Inst*)d; }
static OfxStatus createInstance(OfxImageEffectHandle eff) {
  Inst* i = new Inst(); i->eff = eff; gEff->getParamSet(eff, &i->ps);
  gEff->clipGetHandle(eff, kOfxImageEffectSimpleSourceClipName, &i->src, nullptr);
  gEff->clipGetHandle(eff, kOfxImageEffectOutputClipName, &i->dst, nullptr);
  auto add = [&](const std::string& n) { OfxParamHandle h = nullptr; gParam->paramGetHandle(i->ps, n.c_str(), &h, nullptr); i->p[n] = h; };
  for (const char* n : { "lumaNR", "chromaNR", "temporal", "detail", "sharpen", "blend", "view", "nvSrc", "nvGain", "nvPos", "quality", "gammaMode", "noiseLevel", "genericNoise", "motion", "coarse", "flicker", "repeat", "dust", "deblock", "fineMotion", "tileMB", "hasProfile", "profTemporal", "locked", "ai", "aiAmt" }) add(n);
  for (int c = 0; c < 3; ++c) for (int b = 0; b < nr::kBands; ++b) add("prof_" + std::to_string(c) + "_" + std::to_string(b));
  for (int k = 0; k < 8; ++k) add("curve_" + std::to_string(k));
  for (int k = 0; k < 8; ++k) add("curveC_" + std::to_string(k));
  OfxPropertySetHandle p; gEff->getPropertySet(eff, &p); gProp->propSetPointer(p, kOfxPropInstanceData, 0, i);
  return kOfxStatOK;
}
static OfxStatus destroyInstance(OfxImageEffectHandle eff) { delete getInst(eff); return kOfxStatOK; }

static double gD(Inst* i, const std::string& n, double t) { double v = 0; gParam->paramGetValueAtTime(i->p[n], t, &v); return v; }
static int gI(Inst* i, const std::string& n, double t) { int v = 0; gParam->paramGetValueAtTime(i->p[n], t, &v); return v; }
static void setD(Inst* i, const std::string& n, double v) { gParam->paramSetValue(i->p[n], v); }
static void setI(Inst* i, const std::string& n, int v) { gParam->paramSetValue(i->p[n], v); }

// 호스트 파라미터 -> 단순화된 설정(key=value). 프로파일러와 동일한 형식이라 미리보기 == 실제 렌더.
static nr::KV current_settings(Inst* i, double t) {
  nr::KV kv; auto num = [&](const char* k, double v) { char b[64]; std::snprintf(b, sizeof b, "%.8g", v); kv[k] = b; };
  num("gamma", gI(i, "gammaMode", t)); num("lumaNR", gD(i, "lumaNR", t)); num("chromaNR", gD(i, "chromaNR", t)); num("temporal", gI(i, "temporal", t));
  num("detail", gD(i, "detail", t)); num("sharpen", gD(i, "sharpen", t)); num("blend", gD(i, "blend", t)); num("view", gI(i, "view", t));
  num("nvSrc", gI(i, "nvSrc", t)); num("nvGain", gD(i, "nvGain", t)); num("nvPos", gD(i, "nvPos", t));
  num("quality", gI(i, "quality", t)); num("motion", gI(i, "motion", t)); num("coarse", gD(i, "coarse", t)); num("flicker", gD(i, "flicker", t));
  num("repeat", gD(i, "repeat", t)); num("noiseLevel", gD(i, "noiseLevel", t)); num("dust", gI(i, "dust", t)); num("deblock", gI(i, "deblock", t)); num("fine", gI(i, "fineMotion", t)); num("genericNoise", gD(i, "genericNoise", t)); num("ai", gI(i, "ai", t)); num("aiAmt", gD(i, "aiAmt", t));
  bool has = gI(i, "hasProfile", t) != 0 && gD(i, "prof_0_0", t) > 0.0; kv["hasProfile"] = has ? "1" : "0"; kv["profTemporal"] = (has && gI(i, "profTemporal", t)) ? "1" : "0"; kv["locked"] = (has && gI(i, "locked", t)) ? "1" : "0";
  if (has) { float s[15], c[8]; for (int q = 0; q < 15; ++q) s[q] = (float)gD(i, "prof_" + std::to_string(q / nr::kBands) + "_" + std::to_string(q % nr::kBands), t); for (int q = 0; q < 8; ++q) c[q] = (float)gD(i, "curve_" + std::to_string(q), t);
    kv["sigma"] = nr::floats_to_str(s, 15); kv["curve"] = nr::floats_to_str(c, 8);
    float cc[8]; bool any = false; for (int q = 0; q < 8; ++q) { cc[q] = (float)gD(i, "curveC_" + std::to_string(q), t); any = any || cc[q] > 0.f; }
    if (any) kv["curveC"] = nr::floats_to_str(cc, 8); }
  return kv;
}

// ------------------------------------------------------------------ 이미지 접근
struct Img { OfxPropertySetHandle h = nullptr; void* data = nullptr; int b[4] = {0,0,0,0}; int rb = 0; bool ok = false; };
static Img fetch(OfxImageClipHandle clip, double t) {
  Img m; if (gEff->clipGetImage(clip, t, nullptr, &m.h) != kOfxStatOK || !m.h) { m.h = nullptr; return m; }
  gProp->propGetPointer(m.h, kOfxImagePropData, 0, &m.data);
  for (int k = 0; k < 4; ++k) gProp->propGetInt(m.h, kOfxImagePropBounds, k, &m.b[k]);
  gProp->propGetInt(m.h, kOfxImagePropRowBytes, 0, &m.rb);
  char* s = nullptr; gProp->propGetString(m.h, kOfxImageEffectPropPixelDepth, 0, &s); bool fl = s && !std::strcmp(s, kOfxBitDepthFloat);
  gProp->propGetString(m.h, kOfxImageEffectPropComponents, 0, &s); bool rgba = s && !std::strcmp(s, kOfxImageComponentRGBA);
  m.ok = m.data && fl && rgba; return m;
}

// ------------------------------------------------------------------ 렌더
static OfxStatus render(Inst* i, OfxPropertySetHandle in) {
  double t = 0; gProp->propGetDouble(in, kOfxPropTime, 0, &t);
  int rw[4]; for (int k = 0; k < 4; ++k) gProp->propGetInt(in, kOfxImageEffectPropRenderWindow, k, &rw[k]);
  int cuda = 0, ocl = 0, mtl = 0;   // 호스트(Resolve)가 선택한 GPU 처리 모드
  gProp->propGetInt(in, "OfxImageEffectPropCudaEnabled", 0, &cuda);
  gProp->propGetInt(in, "OfxImageEffectPropOpenCLEnabled", 0, &ocl);
  gProp->propGetInt(in, "OfxImageEffectPropMetalEnabled", 0, &mtl);

  double rs[2] = { 1.0, 1.0 }; gProp->propGetDouble(in, kOfxImageEffectPropRenderScale, 0, &rs[0]); gProp->propGetDouble(in, kOfxImageEffectPropRenderScale, 1, &rs[1]);
  const double scale = std::min(rs[0], rs[1]);
  nr::KV kv = current_settings(i, t);
  nr::RenderJob J; nr::params_from_settings(kv, J.P); nr::apply_render_scale(J.P, scale); J.tileBytes = (size_t)gI(i, "tileMB", t) << 20;
  int R = nr::effective_radius(kv); std::vector<Img> imgs; bool good = true;
  for (int k = -R; k <= R; ++k) {
    Img m = fetch(i->src, t + k);
    if (!m.h) { if (k == 0) good = false; continue; }
    imgs.push_back(m);
    if (!m.ok) { if (k == 0) { good = false; nr_log("error: the current frame is not 32-bit float RGBA (set the project/node to float RGBA)"); } continue; }   // 이웃 프레임은 못 읽어도 렌더는 계속한다(센터만 필수)
    if (J.nFrames < nr::kMaxFrames) {
      J.frames[J.nFrames] = nr::ImgRef{ m.data, m.rb, m.b[0], m.b[1], m.b[2], m.b[3] };
      if (k == 0) { J.centerIdx = J.nFrames; }
      J.nFrames++;
    }
  }
  Img d = fetch(i->dst, t); OfxStatus st = kOfxStatFailed;
  if (good && d.ok) {
    J.dst = nr::ImgRef{ d.data, d.rb, d.b[0], d.b[1], d.b[2], d.b[3] };
    J.rx1 = std::max(rw[0], d.b[0]); J.ry1 = std::max(rw[1], d.b[1]); J.rx2 = std::min(rw[2], d.b[2]); J.ry2 = std::min(rw[3], d.b[3]);
    std::string err; bool ok = false; std::unique_ptr<nr::Backend> be; void* h = nullptr;
    // NVIDIA -> CUDA, 그 외 GPU -> OpenCL, Mac -> Metal (Resolve의 GPU 처리 모드에 따라 호스트가 하나를 선택). 모두 아니면 CPU.
#ifdef NR_HAVE_CUDA
    if (!be && cuda) { gProp->propGetPointer(in, "OfxImageEffectPropCudaStream", 0, &h); be = nr::make_cuda_backend(h, err); }
#endif
#ifdef NR_HAVE_OPENCL
    if (!be && ocl) { gProp->propGetPointer(in, "OfxImageEffectPropOpenCLCommandQueue", 0, &h); be = nr::make_opencl_backend(h, err); }
#endif
#ifdef NR_HAVE_METAL
    if (!be && mtl) { gProp->propGetPointer(in, "OfxImageEffectPropMetalCommandQueue", 0, &h); be = nr::make_metal_backend(h, err); }
#endif
    if (!be && !cuda && !ocl && !mtl) be = nr::make_cpu_backend();     // 호스트 메모리 -> CPU 폴백
    bool oom = false;
    if (be) {
      static std::atomic<bool> logged(false); if (!logged.exchange(true)) nr_log(std::string("backend: ") + be->name() + " (host GPU mode: cuda=" + std::to_string(cuda) + " opencl=" + std::to_string(ocl) + " metal=" + std::to_string(mtl) + ")");
      auto t0 = std::chrono::steady_clock::now(); ok = nr::run_pipeline(*be, J, err, &oom);
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();   // CUDA 스트림이 있으면 제출 시간만(완료를 기다리지 않음)
      static std::atomic<int> count(0); if (!ok || (count.fetch_add(1) % 30) == 0) { char b[240]; std::snprintf(b, sizeof b, "render %dx%d scale=%.2f frames=%d backend=%s %.1f ms %s", J.rx2 - J.rx1, J.ry2 - J.ry1, scale, J.nFrames, be->name(), ms, ok ? "ok" : "FAILED"); nr_log(b); }
    } else { err = (err.empty() ? std::string() : err + "; ") + "no backend available for this host GPU mode (cuda=" + std::to_string(cuda) + " opencl=" + std::to_string(ocl) + " metal=" + std::to_string(mtl) + ")"; }
    const bool gpu = cuda || ocl || mtl;
    if (ok) st = kOfxStatOK;
    else { nr_log("error: " + err); if (gpu) st = oom ? kOfxStatGPUOutOfMemory : kOfxStatGPURenderFailed; }   // GPU 실패는 호스트가 재시도/CPU 폴백할 수 있게 알린다
  }
  for (auto& m : imgs) if (m.h) gEff->clipReleaseImage(m.h);
  if (d.h) gEff->clipReleaseImage(d.h);
  return st;
}

static OfxStatus getROI(Inst* i, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  double t = 0, roi[4]; gProp->propGetDouble(in, kOfxPropTime, 0, &t);
  for (int k = 0; k < 4; ++k) gProp->propGetDouble(in, kOfxImageEffectPropRegionOfInterest, k, &roi[k]);
  double rs[2] = { 1.0, 1.0 }; gProp->propGetDouble(in, kOfxImageEffectPropRenderScale, 0, &rs[0]); gProp->propGetDouble(in, kOfxImageEffectPropRenderScale, 1, &rs[1]);
  const double scale = std::max(1e-3, std::min(rs[0], rs[1]));
  nr::KV kv = current_settings(i, t); double h = nr::effective_halo(kv, scale) / scale;   // ROI 는 정규(canonical) 좌표
  if (nr::kv_d(kv, "view", 0) == 7) {   // 세 패널 보기: 출력 위치와 다른 원본 띠를 읽으므로 원본 가로 전체가 필요하다
    OfxRectD rod; if (gEff->clipGetRegionOfDefinition(i->src, t, &rod) == kOfxStatOK) { roi[0] = std::min(roi[0], rod.x1); roi[2] = std::max(roi[2], rod.x2); }
  }
  gProp->propSetDouble(out, "OfxImageClipPropRoI_Source", 0, roi[0] - h); gProp->propSetDouble(out, "OfxImageClipPropRoI_Source", 1, roi[1] - h);
  gProp->propSetDouble(out, "OfxImageClipPropRoI_Source", 2, roi[2] + h); gProp->propSetDouble(out, "OfxImageClipPropRoI_Source", 3, roi[3] + h);
  return kOfxStatOK;
}
static OfxStatus getFramesNeeded(Inst* i, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  double t = 0; gProp->propGetDouble(in, kOfxPropTime, 0, &t); int R = nr::effective_radius(current_settings(i, t));
  gProp->propSetDouble(out, "OfxImageClipPropFrameRange_Source", 0, t - R); gProp->propSetDouble(out, "OfxImageClipPropFrameRange_Source", 1, t + R);
  return kOfxStatOK;
}

// ------------------------------------------------------------------ 버튼 동작
static void store_profile(Inst* i, const float sg[3][nr::kBands], const float cv[8], const float cvC[8], bool temporal, bool locked) {
  for (int c = 0; c < 3; ++c) for (int b = 0; b < nr::kBands; ++b) setD(i, "prof_" + std::to_string(c) + "_" + std::to_string(b), sg[c][b]);
  for (int k = 0; k < 8; ++k) setD(i, "curve_" + std::to_string(k), cv[k]);
  for (int k = 0; k < 8; ++k) setD(i, "curveC_" + std::to_string(k), cvC ? cvC[k] : 0.0);
  setI(i, "profTemporal", temporal ? 1 : 0); setI(i, "locked", locked ? 1 : 0); setI(i, "hasProfile", 1);
}
static OfxStatus quickProfile(Inst* i, double t) {
  Img m = fetch(i->src, t); if (!m.ok) { if (m.h) gEff->clipReleaseImage(m.h); notify(i, "Cannot read the current frame.", true); return kOfxStatFailed; }
  // 이웃 프레임(±1, ±2)이 있으면 프레임 간 차이로 노이즈를 잰다: 질감/주름이 노이즈로 오인되지 않는다
  std::vector<Img> nbImgs; std::vector<nr::ImgRef> nbs;
  for (int k : { -1, 1, -2, 2 }) { Img n = fetch(i->src, t + k); if (!n.h) continue; nbImgs.push_back(n);
    if (n.ok && n.b[2] - n.b[0] == m.b[2] - m.b[0] && n.b[3] - n.b[1] == m.b[3] - m.b[1]) nbs.push_back(nr::ImgRef{ n.data, n.rb, n.b[0], n.b[1], n.b[2], n.b[3] }); }
  nr::ImgRef s{ m.data, m.rb, m.b[0], m.b[1], m.b[2], m.b[3] }; float sg[3][nr::kBands], cv[8]; std::string err; nr::ProfileInfo info;
  bool ok = nr::analyze_cpu(s, gI(i, "gammaMode", t), sg, cv, err, nullptr, nullptr, nbs.empty() ? nullptr : nbs.data(), (int)nbs.size(), &info);
  for (auto& n : nbImgs) gEff->clipReleaseImage(n.h);
  gEff->clipReleaseImage(m.h);
  if (!ok) { notify(i, "Auto Profile failed: " + err, true); return kOfxStatFailed; }
  store_profile(i, sg, cv, info.curveC, info.temporal, info.tripod);
  { nr::AutoTune at = nr::auto_tune(sg, !nbs.empty(), nr::AutoTuneCoef(), info.tripod); setD(i, "lumaNR", at.lumaNR); setD(i, "chromaNR", at.chromaNR); setD(i, "detail", at.detail); setI(i, "temporal", at.temporal); setI(i, "ai", at.ai);
    nr_log("auto settings: luma " + std::to_string((int)at.lumaNR) + "% chroma " + std::to_string((int)at.chromaNR) + "% temporal " + std::to_string(at.temporal) + " ai " + std::to_string(at.ai) + " detail " + std::to_string((int)at.detail) + "%");
    char b[96]; std::snprintf(b, sizeof b, "quick profile: camera %s (%.2f px, still %.0f%%)", info.tripod ? "locked" : "moving or undecided", info.moved, info.still * 100); nr_log(b); }
  nr_log(std::string("quick profile: ") + (info.temporal ? "temporal" : "spatial (single frame)") + ", blocks=" + std::to_string(info.blocks));
  return kOfxStatOK;
}
static OfxStatus importProfile(Inst* i, bool quiet);
// 프레임 t 를 세션 폴더에 내보낸다: 전체 프레임 + 앞뒤 R 장의 크롭(최대 1920x1080). center: 크롭의 중심 (위에서 아래 좌표, nullptr 이면 프레임 가운데)
// held: 이미 읽어 둔 프레임 (시간 오프셋 -> 이미지, 해제는 부른 쪽이 한다). 호스트가 같은 프레임을 다시 디코딩하지 않게 한다
static bool export_session(Inst* i, double t, int R, const int* center, const std::string& dir, std::string& err, std::string& desc, const std::map<int, Img>& held = {}) {
  auto get = [&](int k) { auto it = held.find(k); return it != held.end() ? it->second : fetch(i->src, t + k); };
  auto release = [&](int k, const Img& m) { if (m.h && !held.count(k)) gEff->clipReleaseImage(m.h); };
  Img c = get(0); if (!c.ok) { release(0, c); err = "cannot read the frame"; return false; }
  const int W = c.b[2] - c.b[0], H = c.b[3] - c.b[1], cw = std::min(W, 1920), ch = std::min(H, 1080);
  const int cx0 = std::max(0, std::min(W - cw, (center ? center[0] : W / 2) - cw / 2)), cy0 = std::max(0, std::min(H - ch, (center ? center[1] : H / 2) - ch / 2));   // 위에서 아래 좌표계의 미리보기 크롭
  bool ok = nr::write_rimg(dir + "/center.rimg", c.data, c.rb, c.b[0], c.b[1], c.b[0], c.b[1], c.b[2], c.b[3], err);
  std::string offs;
  for (int k = -R; k <= R && ok; ++k) {
    if (k == 0) continue;
    Img n = get(k); if (!n.ok || n.b[2] - n.b[0] != W || n.b[3] - n.b[1] != H) { release(k, n); continue; }
    // 이웃 프레임은 크롭 영역만 (OFX 좌표는 아래에서 위로)
    int rx1 = n.b[0] + cx0, rx2 = rx1 + cw, ry2 = n.b[3] - cy0, ry1 = ry2 - ch;
    if (nr::write_rimg(dir + "/n_" + std::to_string(k) + ".rimg", n.data, n.rb, n.b[0], n.b[1], rx1, ry1, rx2, ry2, err)) offs += (offs.empty() ? "" : " ") + std::to_string(k);
    release(k, n);
  }
  release(0, c);
  if (!ok) return false;
  nr::KV meta; meta["crop"] = std::to_string(cx0) + " " + std::to_string(cy0) + " " + std::to_string(cw) + " " + std::to_string(ch); meta["offsets"] = offs; meta["scan"] = "1"; nr::write_kv(dir + "/session.txt", meta);
  desc = "frame=" + std::to_string(W) + "x" + std::to_string(H) + " neighbour offsets=[" + offs + "]"; return true;
}
// 훑을 클립 범위. 호스트가 범위를 알려 주지 않거나 현재 시간이 들어 있지 않으면 현재 프레임 앞뒤 48 프레임 (읽을 수 없는 프레임은 건너뛴다)
static bool clip_range(Inst* i, double t, double r[2]) {   // false: 범위를 모름
  OfxPropertySetHandle cp = nullptr; r[0] = r[1] = 0;
  const bool ok = gEff->clipGetPropertySet(i->src, &cp) == kOfxStatOK && cp && gProp->propGetDouble(cp, kOfxImageEffectPropFrameRange, 0, &r[0]) == kOfxStatOK && gProp->propGetDouble(cp, kOfxImageEffectPropFrameRange, 1, &r[1]) == kOfxStatOK;
  if (!ok || !(r[1] > r[0]) || !(r[1] - r[0] < 1e6) || t < r[0] || t > r[1]) { nr_log("scan: no usable clip range from the host (" + std::to_string(r[0]) + ".." + std::to_string(r[1]) + ")"); r[0] = t - 48; r[1] = t + 48; return false; }
  return true;
}
// 프로파일러 창의 Auto Profile 요청: 클립에서 노이즈가 가장 많은 프레임과 지점을 찾아 그 지점을 분석하고, 그 프레임을 창에 보낸다 (nr_scan.h)
static void serve_scan(Inst* i, double t, int R, const std::string& dir) {
  nr::KV req; if (!nr::file_exists(dir + nr::kScanReq) || !nr::read_msg(dir + nr::kScanReq, req)) return;
  nr::remove_file(dir + nr::kScanReq); const std::string id = req["id"]; const int gamma = (int)nr::kv_d(req, "gamma", 0);
  nr::KV res; res["id"] = id; res["ok"] = "0"; auto tp = std::chrono::steady_clock::now();
  double r[2]; const bool known = clip_range(i, t, r); nr::ScanResult sr; std::string err;
  nr::ScanHost host;
  host.get = [&](double ft, nr::ImgRef& img, void*& h) { Img m = fetch(i->src, ft); if (!m.ok) { if (m.h) gEff->clipReleaseImage(m.h); return false; }
    img = nr::ImgRef{ m.data, m.rb, m.b[0], m.b[1], m.b[2], m.b[3] }; h = m.h; return true; };
  host.release = [&](void* h) { gEff->clipReleaseImage((OfxPropertySetHandle)h); };
  host.progress = [&](int done, int total) { nr::keep_responsive(); nr::KV p; p["id"] = id; p["done"] = std::to_string(done); p["total"] = std::to_string(total); nr::write_msg(dir + nr::kScanProg, p); return !nr::file_exists(dir + nr::kScanCancel) && !nr::file_exists(dir + nr::kScanReq); };   // 창에서 멈췄거나 새로 요청했으면 그만둔다
  try {
    if (!nr::scan_noisiest(r[0], r[1], t, gamma, host, sr)) err = sr.cancelled ? "cancelled" : "no readable frame of at least 128x128";
    else {
      struct Held { std::map<int, Img> v; ~Held() { for (auto& m : v) if (m.second.h) gEff->clipReleaseImage(m.second.h); } } im;   // 예외가 나도 이미지를 돌려준다
      std::vector<nr::ImgRef> nbs; const Img c = fetch(i->src, sr.time); im.v[0] = c; float sg[3][nr::kBands], cv[8]; nr::ProfileInfo info; std::vector<int> used; std::string desc; int mid[2] = { 0, 0 };
      if (!c.ok) err = "cannot read the frame";
      else {
        for (int k : { -1, 1, -2, 2 }) { if (sr.time + k < r[0] || sr.time + k > r[1]) continue; Img n = fetch(i->src, sr.time + k); if (!n.h) continue; im.v[k] = n;
          if (n.ok && n.b[2] - n.b[0] == c.b[2] - c.b[0] && n.b[3] - n.b[1] == c.b[3] - c.b[1]) nbs.push_back(nr::ImgRef{ n.data, n.rb, n.b[0], n.b[1], n.b[2], n.b[3] }); }
        nr::keep_responsive();
        if (nr::analyze_spot_cpu(nr::ImgRef{ c.data, c.rb, c.b[0], c.b[1], c.b[2], c.b[3] }, gamma, sr.spot, sg, cv, err, &used, nbs.empty() ? nullptr : nbs.data(), (int)nbs.size(), &info)) {
          // 창은 위에서 아래 좌표를 쓴다
          const int x1 = sr.spot.x1 - c.b[0], y1 = c.b[3] - sr.spot.y2, w = sr.spot.x2 - sr.spot.x1, h = sr.spot.y2 - sr.spot.y1; mid[0] = x1 + w / 2; mid[1] = y1 + h / 2;
          std::string us; for (size_t k = 0; k + 1 < used.size(); k += 2) us += (us.empty() ? "" : " ") + std::to_string(used[k] - c.b[0]) + " " + std::to_string(c.b[3] - used[k + 1] - 128);
          res["used"] = us; res["spot"] = std::to_string(x1) + " " + std::to_string(y1) + " " + std::to_string(x1 + w) + " " + std::to_string(y1 + h);
          res["sigma"] = nr::floats_to_str(&sg[0][0], 15); res["curve"] = nr::floats_to_str(cv, 8); res["curveC"] = nr::floats_to_str(info.curveC, 8); res["profTemporal"] = info.temporal ? "1" : "0"; res["neighbours"] = nbs.empty() ? "0" : "1";
          const bool tripod = sr.tripod(info.tripod); res["tripod"] = tripod ? "1" : "0"; if (tripod) R = std::max(R, nr::kAutoMaxRTripod);   // 창이 늘어난 프레임 수를 고르고 미리 볼 수 있게 더 보낸다
          { char b[160]; std::snprintf(b, sizeof b, "scan: camera %s (%.2f px, still %.0f%%, frames still %d moving %d)", tripod ? "locked" : "moving or undecided", info.moved, info.still * 100, sr.camStill, sr.camMoved); nr_log(b); }
          if (known) { res["frame"] = std::to_string((long long)std::llround(sr.time - r[0]) + 1); res["frames"] = std::to_string((long long)std::llround(r[1] - r[0]) + 1); }
          res["offset"] = std::to_string((long long)std::llround(sr.time - t)); res["scanned"] = std::to_string(sr.scanned);
        } }
      if (err.empty() && export_session(i, sr.time, R, mid, dir, err, desc, im.v)) res["ok"] = "1";
    }
  } catch (const std::exception& e) { err = e.what(); }
  if (res["ok"] != "1") res["err"] = err.empty() ? "unknown error" : err;
  nr::remove_file(dir + nr::kScanCancel); nr::write_msg(dir + nr::kScanRes, res);
  { char b[320]; std::snprintf(b, sizeof b, "scan: range %.0f..%.0f, %d frames read, %.1f s, %s time=%.0f spot=[%s] sigma=%.3f%%", r[0], r[1], sr.scanned, std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count(), res["ok"] == "1" ? "ok" : res["err"].c_str(), sr.time, res["spot"].c_str(), sr.spot.sigma * 100); nr_log(b); }
}
static OfxStatus openProfiler(Inst* i, double t) {
  std::string dir = nr::session_dir(); nr::make_dirs(dir);
  std::string exe = nr::module_dir((const void*)&anchorFn) +
#if defined(_WIN32)
    "\\BindProfiler.exe";
#else
    "/BindProfiler";
#endif
  if (!nr::file_exists(exe)) { notify(i, "BindProfiler was not found next to the plugin:\n" + exe, true); return kOfxStatFailed; }
  nr::KV kv = current_settings(i, t); int R = std::max(3, nr::effective_radius(kv));   // 초기 설정(Temporal 0)에서도 시간 프로파일링을 위해 이웃 프레임을 보낸다
  std::string err, desc; for (const char* f : { "/result.txt", nr::kScanReq, nr::kScanCancel, nr::kScanProg, nr::kScanRes }) nr::remove_file(dir + f);
  // 고정 촬영이면 자동 설정이 고르는 만큼(kAutoMaxRTripod) 이웃 프레임을 보낸다. 읽은 프레임은 내보낼 때 다시 쓴다
  struct Held { std::map<int, Img> v; ~Held() { for (auto& m : v) if (m.second.h) gEff->clipReleaseImage(m.second.h); } } im; std::vector<nr::ImgRef> nbs;
  for (int k : { 0, -1, 1, -2, 2 }) { const Img n = fetch(i->src, t + k); if (!n.h) continue; im.v[k] = n; const Img& c = im.v[0];
    if (k && n.ok && c.ok && n.b[2] - n.b[0] == c.b[2] - c.b[0] && n.b[3] - n.b[1] == c.b[3] - c.b[1]) nbs.push_back(nr::ImgRef{ n.data, n.rb, n.b[0], n.b[1], n.b[2], n.b[3] }); }
  if (!nbs.empty()) { const Img& c = im.v[0]; if (nr::tripod_cpu(nr::ImgRef{ c.data, c.rb, c.b[0], c.b[1], c.b[2], c.b[3] }, (int)nr::kv_d(kv, "gamma", 0), nbs.data(), (int)nbs.size())) R = std::max(R, nr::kAutoMaxRTripod); }
  const bool sent = export_session(i, t, R, nullptr, dir, err, desc, im.v); for (auto& m : im.v) if (m.second.h) gEff->clipReleaseImage(m.second.h);
  im.v.clear();   // 창이 떠 있는 동안 붙잡지 않는다
  if (!sent) { notify(i, "Could not prepare the profiler session: " + err, true); return kOfxStatFailed; }
  nr::write_kv(dir + "/settings.txt", kv);
  // 프로파일러 창이 닫힐 때까지 기다린 뒤(모달), Apply 로 닫혔으면 결과를 바로 파라미터에 넣는다. Cancel/창 닫기는 아무것도 바꾸지 않는다.
  nr_log("profiler: starting " + exe + " session=" + dir + " " + desc);
  auto tp = std::chrono::steady_clock::now(); int code = -99;
  if (!nr::run_process_wait(exe, dir, err, &code, [&] { serve_scan(i, t, R, dir); })) { nr_log("profiler: start failed: " + err); notify(i, "Could not start the profiler: " + err, true); return kOfxStatFailed; }
  nr::KV res = nr::read_kv(dir + "/result.txt");
  { char b[320]; std::snprintf(b, sizeof b, "profiler: closed after %.1f s, exit code %d%s, result.txt %s applied=%s", std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count(), code,
      code == 3 ? " (cannot read session files)" : code == 4 ? " (GLFW init failed)" : code == 5 ? " (window creation failed / OpenGL unavailable)" : "", res.empty() ? "missing" : "found", res.count("applied") ? res["applied"].c_str() : "-"); nr_log(b); }
  if (!res.empty() && res["applied"] == "1") { nr_log("profiler: applied"); return importProfile(i, true); }
  nr_log("profiler: cancelled (no changes)");
  return kOfxStatOK;
}
static OfxStatus importProfile(Inst* i, bool quiet) {
  nr::KV kv = nr::read_kv(nr::session_dir() + "/result.txt");
  if (kv.empty() || kv["applied"] != "1") { if (!quiet) notify(i, "No profiler result found.\nOpen the profiler, adjust, and press 'Apply' first.", false); return kOfxStatOK; }
  struct M { const char* key; const char* param; bool isInt; };
  static const M map[] = { { "lumaNR", "lumaNR", false }, { "chromaNR", "chromaNR", false }, { "temporal", "temporal", true }, { "detail", "detail", false }, { "sharpen", "sharpen", false },
    { "blend", "blend", false }, { "quality", "quality", true }, { "motion", "motion", true }, { "ai", "ai", true }, { "coarse", "coarse", false }, { "flicker", "flicker", false }, { "repeat", "repeat", false },
    { "dust", "dust", true }, { "noiseLevel", "noiseLevel", false }, { "genericNoise", "genericNoise", false }, { "gamma", "gammaMode", true } };
  for (const M& m : map) { if (!kv.count(m.key)) continue; double v = nr::kv_d(kv, m.key, 0); if (m.isInt) setI(i, m.param, (int)std::lround(v)); else setD(i, m.param, v); }
  std::vector<float> sg = nr::kv_floats(kv, "sigma"), cv = nr::kv_floats(kv, "curve"), cvC = nr::kv_floats(kv, "curveC");
  if (nr::kv_d(kv, "hasProfile", 0) > 0.5 && sg.size() == 15 && cv.size() == 8) { float s[3][nr::kBands]; for (int q = 0; q < 15; ++q) s[q / nr::kBands][q % nr::kBands] = sg[q]; store_profile(i, s, cv.data(), cvC.size() == 8 ? cvC.data() : nullptr, nr::kv_d(kv, "profTemporal", 0) > 0.5, nr::kv_d(kv, "locked", 0) > 0.5); }
  else setI(i, "hasProfile", 0);
  nr_log(std::string("profile imported: hasProfile=") + (nr::kv_d(kv, "hasProfile", 0) > 0.5 && sg.size() == 15 && cv.size() == 8 ? "1" : "0") + " luma=" + std::to_string((int)nr::kv_d(kv, "lumaNR", 0)) + "% chroma=" + std::to_string((int)nr::kv_d(kv, "chromaNR", 0)) + "% temporal=" + std::to_string((int)nr::kv_d(kv, "temporal", 0)));
  return kOfxStatOK;
}
static OfxStatus instanceChanged(Inst* i, OfxPropertySetHandle in) {
  char* type = nullptr; char* name = nullptr; double t = 0;
  gProp->propGetString(in, kOfxPropType, 0, &type); gProp->propGetString(in, kOfxPropName, 0, &name); gProp->propGetDouble(in, kOfxPropTime, 0, &t);
  if (!type || !name || std::strcmp(type, kOfxTypeParameter)) return kOfxStatReplyDefault;
  if (!std::strcmp(name, "openProfiler")) return openProfiler(i, t);
  if (!std::strcmp(name, "importProfile")) return importProfile(i, false);
  if (!std::strcmp(name, "quickProfile")) return quickProfile(i, t);
  if (!std::strcmp(name, "resetProfile")) { setI(i, "hasProfile", 0); setD(i, "lumaNR", 0); setD(i, "chromaNR", 0); setI(i, "temporal", 0); setI(i, "ai", 0); setD(i, "detail", 50); return kOfxStatOK; }
  return kOfxStatReplyDefault;
}

// ------------------------------------------------------------------ 엔트리
static OfxStatus mainEntry(const char* action, const void* handle, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  try {
    OfxImageEffectHandle eff = (OfxImageEffectHandle)handle;
    if (!std::strcmp(action, kOfxActionLoad)) {
      gProp = (OfxPropertySuiteV1*)gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1);
      gEff = (OfxImageEffectSuiteV1*)gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1);
      gParam = (OfxParameterSuiteV1*)gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1);
      gMsg = (OfxMessageSuiteV1*)gHost->fetchSuite(gHost->host, kOfxMessageSuite, 1);
      { char* hn = nullptr; char* hv = nullptr;
        if (gProp && gHost && gHost->host) { gProp->propGetString(gHost->host, kOfxPropName, 0, &hn); gProp->propGetString(gHost->host, kOfxPropVersionLabel, 0, &hv); }
        nr_log(std::string("load: ") + kPluginId + " host=" + (hn ? hn : "?") + " " + (hv ? hv : "") + " module=" + nr::module_dir((const void*)&anchorFn) + " built-backends:"
#ifdef NR_HAVE_CUDA
          " cuda"
#endif
#ifdef NR_HAVE_OPENCL
          " opencl"
#endif
#ifdef NR_HAVE_METAL
          " metal"
#endif
          " cpu" + std::string(gMsg ? "" : " (no message suite)") + std::string((gProp && gEff && gParam) ? "" : " MISSING HOST SUITE")); }
      return (gProp && gEff && gParam) ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    }
    if (!std::strcmp(action, kOfxActionDescribe)) return describe(eff);
    if (!std::strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeInContext(eff);
    if (!std::strcmp(action, kOfxActionCreateInstance)) return createInstance(eff);
    if (!std::strcmp(action, kOfxActionDestroyInstance)) return destroyInstance(eff);
    if (!std::strcmp(action, kOfxImageEffectActionRender)) return render(getInst(eff), in);
    if (!std::strcmp(action, kOfxImageEffectActionGetRegionsOfInterest)) return getROI(getInst(eff), in, out);
    if (!std::strcmp(action, kOfxImageEffectActionGetFramesNeeded)) return getFramesNeeded(getInst(eff), in, out);
    if (!std::strcmp(action, kOfxActionInstanceChanged)) return instanceChanged(getInst(eff), in);
  } catch (...) { return kOfxStatFailed; }
  return kOfxStatReplyDefault;
}
static void setHost(OfxHost* h) { gHost = h; }
static OfxPlugin gPlugin = { kOfxImageEffectPluginApi, 1, kPluginId, BIND_OFX_MAJOR, BIND_OFX_MINOR, setHost, mainEntry };
NR_EXPORT int OfxGetNumberOfPlugins(void) { return 1; }
NR_EXPORT OfxPlugin* OfxGetPlugin(int n) { return n == 0 ? &gPlugin : nullptr; }
