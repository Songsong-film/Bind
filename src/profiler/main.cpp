// Bind Noise Profiler - 플러그인과 별도 프로세스로 뜨는 Neat Video 스타일 창 (Dear ImGui + GLFW + OpenGL)
// 흐름: 플러그인이 현재 프레임/주변 프레임을 세션 폴더에 내보냄 -> 이 창에서 프로파일/설정 조정, 노이즈 시각화, 미리보기 -> Apply 로 result.txt 저장
#include "profiler_core.h"
#include "../nr_scan.h"
#include "../platform_proc.h"
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cfloat>
#include <algorithm>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#if defined(__APPLE__) && !defined(GL_SILENCE_DEPRECATION)
  #define GL_SILENCE_DEPRECATION
#endif
#include <GLFW/glfw3.h>
#ifndef GL_CLAMP_TO_EDGE
  #define GL_CLAMP_TO_EDGE 0x812F
#endif
using namespace nr;

struct Tex { GLuint id = 0; int w = 0, h = 0; };
static void upload(Tex& t, const uint8_t* d, int w, int h, bool nearestMag) {
  if (!t.id) glGenTextures(1, &t.id);
  glBindTexture(GL_TEXTURE_2D, t.id); glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, nearestMag ? GL_NEAREST : GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, d); t.w = w; t.h = h;
}
static ImTextureID tid(const Tex& t) { return (ImTextureID)(intptr_t)t.id; }

struct UI {                      // 사용자 설정 (플러그인의 단순화된 메뉴와 동일)
  int gamma = 0, quality = 1, motion = 2, temporal = 2, dust = 0, ai = 0;
  float lumaNR = 0, chromaNR = 0, detail = 50, noiseLevel = 0, sharpen = 0, blend = 0, coarse = 60, genericNoise = 2, flicker = 0, repeat = 0, aiAmt = 100;   // aiAmt 는 플러그인 값을 미리보기에만 쓴다
};
struct App {
  std::string dir; UI ui; KV base; FrameF center; std::vector<FrameF> crops; int ci = 0, cropX = 0, cropY = 0, maxT = 0;
  Tex texFrame, texHeat, texPrev, texPan[3]; int dsFactor = 1;
  bool showPanels = true; int panelSrc = 0; float panelGain = 100.f;   // Y / Cr / Cb 노이즈 패널 (Neat Video 프로파일 창의 Enhanced 패널처럼): 대상 0 입력 / 1 디노이즈, 대비(%)
  std::vector<float> nmap; int ncw = 0, nch = 0; float nvmax = 0, frameSigma = 0;
  float sigma[3][kBands] = {}; float curve[8] = { 1, 1, 1, 1, 1, 1, 1, 1 }, curveC[8] = {}; bool hasProfile = false, profTemporal = false, locked = false; std::vector<int> used; std::string msg;
  float zoom = 1.f, panX = 0, panY = 0; bool fitted = false; int tool = 0, viewMode = 2; bool showMap = true, showSamples = true; float mapAlpha = 0.55f, split = 0.5f;
  bool canScan = false, scanning = false; int scanId = 0, scanDone = 0, scanTotal = 0; double scanPoll = 0; int spot[4] = { 0, 0, 0, 0 }; bool hasSpot = false;   // Auto Profile: 플러그인에 요청한 클립 훑기와 찾은 지점
  int roi[4] = { 0, 0, 0, 0 }; bool hasRoi = false; int prev[4] = { 0, 0, 0, 0 };
  // 미리보기 작업자
  std::mutex m; std::condition_variable cv; bool have = false, quit = false; std::chrono::steady_clock::time_point stamp; KV pendSt; int pendRect[4] = { 0, 0, 0, 0 };
  bool resReady = false; std::vector<uint8_t> resDen, resRem, resPan[2][3]; int resW = 0, resH = 0, panW = 0, panH = 0, panRect[4] = { 0, 0, 0, 0 }; bool panOk = false; float nBefore = 0, nAfter = 0; std::atomic<bool> busy{ false }; std::string resErr;
  std::thread worker;
};

static KV to_kv(const App& a, bool withResult) {
  KV kv; auto set = [&](const char* k, double v) { char b[64]; std::snprintf(b, sizeof b, "%.6g", v); kv[k] = b; };
  set("gamma", a.ui.gamma); set("quality", a.ui.quality); set("motion", a.ui.motion); set("temporal", a.ui.temporal); set("dust", a.ui.dust); set("ai", a.ui.ai); set("aiAmt", a.ui.aiAmt);
  set("noiseLevel", a.ui.noiseLevel); set("lumaNR", a.ui.lumaNR); set("chromaNR", a.ui.chromaNR); set("detail", a.ui.detail); set("sharpen", a.ui.sharpen); set("blend", a.ui.blend);
  set("coarse", a.ui.coarse); set("genericNoise", a.ui.genericNoise); set("flicker", a.ui.flicker); set("repeat", a.ui.repeat);
  kv["hasProfile"] = a.hasProfile ? "1" : "0"; kv["profTemporal"] = (a.hasProfile && a.profTemporal) ? "1" : "0"; kv["locked"] = (a.hasProfile && a.locked) ? "1" : "0";
  if (a.hasProfile) { kv["sigma"] = floats_to_str(&a.sigma[0][0], 15); kv["curve"] = floats_to_str(a.curve, 8); if (a.curveC[0] > 0.f) kv["curveC"] = floats_to_str(a.curveC, 8); }
  if (withResult) kv["applied"] = "1";
  return kv;
}
static void from_kv(App& a, const KV& kv) {
  a.ui.gamma = (int)kv_d(kv, "gamma", 0); a.ui.quality = (int)kv_d(kv, "quality", 1); a.ui.motion = (int)kv_d(kv, "motion", 2); a.ui.temporal = (int)kv_d(kv, "temporal", 2); a.ui.dust = (int)kv_d(kv, "dust", 0); a.ui.ai = (int)kv_d(kv, "ai", 0); a.ui.aiAmt = (float)kv_d(kv, "aiAmt", 100);
  a.ui.lumaNR = (float)kv_d(kv, "lumaNR", 0); a.ui.chromaNR = (float)kv_d(kv, "chromaNR", 0); a.ui.detail = (float)kv_d(kv, "detail", 50); a.ui.noiseLevel = (float)kv_d(kv, "noiseLevel", 0); a.ui.sharpen = (float)kv_d(kv, "sharpen", 0);
  a.ui.blend = (float)kv_d(kv, "blend", 0); a.ui.coarse = (float)kv_d(kv, "coarse", 60); a.ui.genericNoise = (float)kv_d(kv, "genericNoise", 2); a.ui.flicker = (float)kv_d(kv, "flicker", 0); a.ui.repeat = (float)kv_d(kv, "repeat", 0);
  std::vector<float> sg = kv_floats(kv, "sigma"), cv = kv_floats(kv, "curve"), cvC = kv_floats(kv, "curveC");
  if (kv_d(kv, "hasProfile", 0) > 0.5 && sg.size() == 15) { a.hasProfile = true; a.profTemporal = kv_d(kv, "profTemporal", 0) > 0.5; a.locked = kv_d(kv, "locked", 0) > 0.5; for (int i = 0; i < 15; ++i) (&a.sigma[0][0])[i] = sg[i]; if (cv.size() == 8) for (int i = 0; i < 8; ++i) a.curve[i] = cv[i]; if (cvC.size() == 8) for (int i = 0; i < 8; ++i) a.curveC[i] = cvC[i]; }
}

static void request_preview_locked(App& a) {   // a.m 을 잡은 상태에서 부른다
  a.pendSt = to_kv(a, false); { char b[32]; std::snprintf(b, sizeof b, "%.6g", a.panelGain); a.pendSt["nvGain"] = b; } std::memcpy(a.pendRect, a.prev, sizeof(a.prev)); a.have = true; a.stamp = std::chrono::steady_clock::now(); a.cv.notify_all();
}
static void request_preview(App& a) { std::lock_guard<std::mutex> g(a.m); request_preview_locked(a); }
static void worker_main(App* ap) {
  App& a = *ap;
  for (;;) {
    std::unique_lock<std::mutex> lk(a.m);
    a.cv.wait(lk, [&] { return a.quit || a.have; }); if (a.quit) return;
    for (;;) { auto due = a.stamp + std::chrono::milliseconds(350); if (a.quit) return; if (std::chrono::steady_clock::now() >= due) break; a.cv.wait_until(lk, due); }   // 디바운스
    KV st = a.pendSt; int r[4]; std::memcpy(r, a.pendRect, sizeof(r)); a.have = false; a.busy = true; lk.unlock();
    FrameF out; std::string err; bool ok = render_preview(st, a.crops, a.ci, a.cropX, a.cropY, r[0], r[1], r[2], r[3], out, err);
    std::vector<uint8_t> den, rem; float nb = 0, na = 0;
    if (ok) {
      int gm = (int)kv_d(st, "gamma", 0); to_display(out, gm, den);
      const FrameF& c = a.crops[a.ci]; int w = out.w, h = out.h; rem.resize((size_t)w * h * 4);
      for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int ch = 0; ch < 4; ++ch) {
        float o = c.rgba[((size_t)(y + r[1] - a.cropY) * c.w + (x + r[0] - a.cropX)) * 4 + (ch < 3 ? ch : 0)], d = out.rgba[((size_t)y * w + x) * 4 + (ch < 3 ? ch : 0)];
        float v = ch == 3 ? 1.f : 0.5f + 8.f * (o - d); rem[((size_t)y * w + x) * 4 + ch] = (uint8_t)(std::min(1.f, std::max(0.f, v)) * 255.f + 0.5f); }
      nb = noise_sigma_rect(c, gm, r[0] - a.cropX, r[1] - a.cropY, r[2] - a.cropX, r[3] - a.cropY); na = noise_sigma_rect(out, gm, 0, 0, w, h);
    }
    // Y / Cr / Cb 패널: 같은 미리보기 영역을 입력 프레임과 디노이즈 결과에서 각각 (플러그인 View 의 채널 노이즈 보기와 같은 커널)
    std::vector<uint8_t> pan[2][3]; bool pok = false;
    if (ok) { std::string e2; pok = channel_views(st, a.center, 0, 0, r[0], r[1], r[2], r[3], pan[0], e2) && channel_views(st, out, r[0], r[1], r[0], r[1], r[2], r[3], pan[1], e2); if (!pok) err = e2; }
    lk.lock(); if (pok) { for (int s2 = 0; s2 < 2; ++s2) for (int k = 0; k < 3; ++k) a.resPan[s2][k].swap(pan[s2][k]); a.panW = r[2] - r[0]; a.panH = r[3] - r[1]; std::memcpy(a.panRect, r, sizeof r); } a.panOk = pok;
    a.resReady = ok; a.resErr = err; a.resDen.swap(den); a.resRem.swap(rem); a.resW = out.w; a.resH = out.h; a.nBefore = nb; a.nAfter = na; a.busy = false;
  }
}

static void clamp_preview(App& a) {
  const int cw = a.crops[0].w, ch = a.crops[0].h, halo = effective_halo(to_kv(a, false)), ix = std::min(halo, std::max(0, (cw - 64) / 2 - 1)), iy = std::min(halo, std::max(0, (ch - 64) / 2 - 1));
  // 크롭 가장자리에서는 필터가 쓸 주변 화소만큼 안쪽으로 둔다. 프레임 가장자리와 맞닿은 쪽은 실제 렌더와 조건이 같으므로 끝까지 허용한다 (노이즈가 가장 많은 지점은 구석인 경우가 많다)
  int x1 = a.cropX > 0 ? a.cropX + ix : 0, y1 = a.cropY > 0 ? a.cropY + iy : 0;
  int x2 = a.cropX + cw < a.center.w ? a.cropX + cw - ix : a.center.w, y2 = a.cropY + ch < a.center.h ? a.cropY + ch - iy : a.center.h;
  int w = std::max(64, std::min(a.prev[2] - a.prev[0], x2 - x1)), h = std::max(64, std::min(a.prev[3] - a.prev[1], y2 - y1));
  a.prev[0] = std::max(x1, std::min(a.prev[0], x2 - w)); a.prev[1] = std::max(y1, std::min(a.prev[1], y2 - h)); a.prev[2] = a.prev[0] + w; a.prev[3] = a.prev[1] + h;
}
// 세션 폴더의 프레임들 (플러그인이 내보낸 전체 프레임 + 앞뒤 프레임의 크롭)
struct Frames { FrameF center; std::vector<FrameF> crops; int ci = 0, cropX = 0, cropY = 0, maxT = 0; bool canScan = false; };
static bool load_frames(const std::string& dir, Frames& a, std::string& err) {
  KV meta = read_kv(dir + "/session.txt"); a.canScan = kv_d(meta, "scan", 0) > 0.5;
  if (!read_rimg(dir + "/center.rimg", a.center.w, a.center.h, a.center.rgba, err)) return false;
  std::vector<float> cr = kv_floats(meta, "crop"); if (cr.size() == 4) { a.cropX = (int)cr[0]; a.cropY = (int)cr[1]; }
  int cw = cr.size() == 4 ? (int)cr[2] : a.center.w, chh = cr.size() == 4 ? (int)cr[3] : a.center.h; cw = std::min(cw, a.center.w); chh = std::min(chh, a.center.h);
  std::vector<float> offs = kv_floats(meta, "offsets");   // 이웃 프레임 시간 오프셋 (센터 제외)
  std::vector<int> ks; for (float o : offs) ks.push_back((int)o); ks.push_back(0); std::sort(ks.begin(), ks.end());
  int before = 0, after = 0;
  for (int k : ks) { FrameF f; if (k == 0) { f.w = cw; f.h = chh; f.rgba.resize((size_t)cw * chh * 4);
      for (int y = 0; y < chh; ++y) std::memcpy(&f.rgba[(size_t)y * cw * 4], &a.center.rgba[((size_t)(y + a.cropY) * a.center.w + a.cropX) * 4], (size_t)cw * 16); a.ci = (int)a.crops.size(); }
    else if (!read_rimg(dir + "/n_" + std::to_string(k) + ".rimg", f.w, f.h, f.rgba, err)) continue;
    if (k < 0) ++before;
    if (k > 0) ++after; a.crops.push_back(std::move(f)); }
  a.maxT = std::min(kMaxR, std::max(before, after)); return true;   // 클립의 처음과 끝에서는 한쪽 프레임만 있다 (렌더도 같다)
}
static void take_frames(App& a, Frames& f) {
  a.center = std::move(f.center); a.crops = std::move(f.crops); a.ci = f.ci; a.cropX = f.cropX; a.cropY = f.cropY; a.maxT = f.maxT; a.canScan = f.canScan; a.ui.temporal = std::min(a.ui.temporal, a.maxT);
}
static void upload_frame(App& a) {
  // 프레임 텍스처 (GL 최대 크기를 넘으면 간격 샘플링으로 축소)
  { GLint mx = 8192; glGetIntegerv(GL_MAX_TEXTURE_SIZE, &mx); a.dsFactor = std::max(1, (std::max(a.center.w, a.center.h) + mx - 1) / mx);
    std::vector<uint8_t> d; to_display(a.center, a.ui.gamma, d); if (a.dsFactor == 1) upload(a.texFrame, d.data(), a.center.w, a.center.h, true);
    else { int w = a.center.w / a.dsFactor, h = a.center.h / a.dsFactor; std::vector<uint8_t> s((size_t)w * h * 4); for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) std::memcpy(&s[((size_t)y * w + x) * 4], &d[((size_t)(y * a.dsFactor) * a.center.w + x * a.dsFactor) * 4], 4); upload(a.texFrame, s.data(), w, h, true); } }
  noise_map(a.center, a.ui.gamma, 32, a.nmap, a.ncw, a.nch); { std::vector<uint8_t> hm; a.nvmax = heatmap(a.nmap, a.ncw, a.nch, 0.f, 255, hm); upload(a.texHeat, hm.data(), a.ncw, a.nch, true);
    std::vector<float> t; for (float v : a.nmap) if (v > 0) t.push_back(v); if (!t.empty()) { std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end()); a.frameSigma = t[t.size() / 2]; } }
}
static void set_auto_tune(App& a, bool hasNeighbours, bool tripod) {   // 분석값에 맞춰 설정 자동 조정 (고정 촬영이면 앞뒤 프레임을 더 쓴다)
  a.locked = tripod;
  AutoTune at = auto_tune(a.sigma, hasNeighbours, AutoTuneCoef(), tripod); a.ui.lumaNR = (float)at.lumaNR; a.ui.chromaNR = (float)at.chromaNR; a.ui.detail = (float)at.detail; a.ui.temporal = std::min(at.temporal, a.maxT); a.ui.ai = at.ai && a.ui.temporal > 0;
}
static void run_profile(App& a, bool useRoi) {
  ImgRef img{ a.center.rgba.data(), a.center.w * 16, 0, 0, a.center.w, a.center.h }; std::string err; std::vector<int> used; float sg[3][kBands], cv[8];
  if (useRoi && (!a.hasRoi || a.roi[2] - a.roi[0] < 128 || a.roi[3] - a.roi[1] < 128)) { a.msg = "Select an area of at least 128x128 with the 'Analysis area' tool first."; return; }
  // 이웃 프레임은 미리보기 크롭 영역만 있으므로, 시간 프로파일은 그 영역 안에서 한다 (선택 영역은 크롭과 겹치는 부분)
  const int cw = a.crops[0].w, ch = a.crops[0].h; int crop[4] = { a.cropX, a.cropY, a.cropX + cw, a.cropY + ch }, r[4];
  std::vector<ImgRef> nbs; for (int d = 1; d < (int)a.crops.size(); ++d) for (int k : { a.ci - d, a.ci + d }) if (k >= 0 && k < (int)a.crops.size()) nbs.push_back(ImgRef{ a.crops[k].rgba.data(), cw * 16, a.cropX, a.cropY, a.cropX + cw, a.cropY + ch });   // 가까운 프레임부터 (분석은 앞의 4장만 쓴다)
  const int* roi = useRoi ? a.roi : nullptr;
  if (!nbs.empty()) { if (useRoi) { r[0] = std::max(a.roi[0], crop[0]); r[1] = std::max(a.roi[1], crop[1]); r[2] = std::min(a.roi[2], crop[2]); r[3] = std::min(a.roi[3], crop[3]); } else std::memcpy(r, crop, sizeof r);
    if (r[2] - r[0] >= 128 && r[3] - r[1] >= 128) roi = r; else nbs.clear(); }
  ProfileInfo info;
  bool ok = analyze_cpu(img, a.ui.gamma, sg, cv, err, roi, &used, nbs.empty() ? nullptr : nbs.data(), (int)nbs.size(), &info);
  if (!ok) { a.msg = "Auto Profile failed: " + err; return; }
  std::memcpy(a.sigma, sg, sizeof(sg)); std::memcpy(a.curve, cv, sizeof(cv)); std::memcpy(a.curveC, info.curveC, sizeof(a.curveC)); a.hasProfile = true; a.profTemporal = info.temporal; a.used = used;
  a.hasSpot = false; set_auto_tune(a, !nbs.empty(), info.tripod);
  a.msg = std::string(info.temporal ? "Profile measured from frame differences (texture-safe), " : "Single-frame profile (no neighbouring frames), ") + std::to_string(used.size() / 2) + " blocks." + (a.locked ? " Locked camera: more temporal frames." : "");
  request_preview(a);
}

// Auto Profile: 클립에서 노이즈가 가장 많은 프레임과 지점을 찾아 그 지점을 분석한다. 프레임은 호스트만 읽을 수 있어 기다리고 있는 플러그인에 맡긴다 (nr_scan.h).
static void start_scan(App& a) {
  if (!a.canScan) { run_profile(a, false); return; }   // 플러그인 없이 세션 폴더만 연 경우: 가진 프레임으로 분석
  remove_file(a.dir + kScanCancel); remove_file(a.dir + kScanProg); remove_file(a.dir + kScanRes);
  KV rq; rq["id"] = std::to_string(++a.scanId); rq["gamma"] = std::to_string(a.ui.gamma);
  if (!write_msg(a.dir + kScanReq, rq)) { a.msg = "Auto Profile failed: cannot write to the session folder."; return; }
  a.scanning = true; a.scanDone = a.scanTotal = 0; a.msg.clear();
}
static void cancel_scan(App& a) { remove_file(a.dir + kScanReq); KV c; c["id"] = std::to_string(a.scanId); write_msg(a.dir + kScanCancel, c); a.scanning = false; ++a.scanId; a.msg = "Auto Profile cancelled."; }
static void poll_scan(App& a, double now) {
  if (!a.scanning || now - a.scanPoll < 0.1) return; a.scanPoll = now; const std::string id = std::to_string(a.scanId); KV kv;
  if (!file_exists(a.dir + kScanRes)) { if (read_msg(a.dir + kScanProg, kv) && kv["id"] == id) { a.scanDone = (int)kv_d(kv, "done", 0); a.scanTotal = (int)kv_d(kv, "total", 0); } return; }
  { std::lock_guard<std::mutex> g(a.m); a.have = false; if (a.busy) return; }   // 미리보기 작업자가 지금 프레임을 쓰는 중이면 끝난 뒤에 바꾼다
  if (!read_msg(a.dir + kScanRes, kv)) return;
  remove_file(a.dir + kScanRes); if (kv["id"] != id) return;
  a.scanning = false; std::string err; std::vector<float> sg = kv_floats(kv, "sigma"), cv = kv_floats(kv, "curve"), cvC = kv_floats(kv, "curveC"), sp = kv_floats(kv, "spot"); Frames f;
  if (kv["ok"] != "1" || sg.size() != 15 || cv.size() != 8 || cvC.size() != 8 || sp.size() != 4) { a.msg = "Auto Profile failed: " + kv["err"]; request_preview(a); return; }
  if (!load_frames(a.dir, f, err)) { a.msg = "Auto Profile failed: " + err; request_preview(a); return; }
  { std::lock_guard<std::mutex> g(a.m);
    take_frames(a, f); std::copy(sg.begin(), sg.end(), &a.sigma[0][0]); std::copy(cv.begin(), cv.end(), a.curve); std::copy(cvC.begin(), cvC.end(), a.curveC); a.hasProfile = true; a.profTemporal = kv["profTemporal"] == "1";
    a.used.clear(); for (float v : kv_floats(kv, "used")) a.used.push_back((int)v);
    for (int k = 0; k < 4; ++k) a.spot[k] = (int)sp[k]; a.hasSpot = true; a.hasRoi = false; set_auto_tune(a, kv["neighbours"] == "1", kv["tripod"] == "1");
    const int pw = std::min(512, a.crops[0].w - 2), ph = std::min(512, a.crops[0].h - 2); a.prev[0] = (a.spot[0] + a.spot[2] - pw) / 2; a.prev[1] = (a.spot[1] + a.spot[3] - ph) / 2; a.prev[2] = a.prev[0] + pw; a.prev[3] = a.prev[1] + ph; clamp_preview(a);
    a.resReady = false; a.resW = 0; a.panW = 0; request_preview_locked(a); }
  if (a.texPrev.id) { glDeleteTextures(1, &a.texPrev.id); a.texPrev.id = 0; }   // 이전 프레임의 미리보기를 새 프레임 위에 그리지 않는다
  upload_frame(a); a.fitted = false;
  { char b[320]; const long off = (long)kv_d(kv, "offset", 0); char pos[48] = "the playhead frame"; if (off) std::snprintf(pos, sizeof pos, "%+ld from the playhead", off);
    std::snprintf(b, sizeof b, "Noisiest spot: %s (%s), at (%d, %d). %s frames scanned. %s", kv.count("frames") ? ("frame " + kv["frame"] + " of " + kv["frames"]).c_str() : "near the current frame", pos, (a.spot[0] + a.spot[2]) / 2, (a.spot[1] + a.spot[3]) / 2, kv["scanned"].c_str(),
      a.profTemporal ? "Measured from frame differences (texture-safe)." : "Single-frame measurement."); a.msg = b; if (a.locked) a.msg += " Locked camera: more temporal frames."; }
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: BindProfiler <session dir>\n"); return 2; }
  App app; App& a = app; a.dir = argv[1]; std::string err;
  a.base = read_kv(a.dir + "/settings.txt"); from_kv(a, a.base);
  { Frames f; if (!load_frames(a.dir, f, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; } take_frames(a, f); }

  if (!glfwInit()) return 4;
#ifdef __APPLE__
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2); glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  const char* glsl = "#version 150";
#else
  const char* glsl = "#version 130";
#endif
  glfwWindowHint(GLFW_FLOATING, GLFW_TRUE);   // 플러그인이 이 창이 닫힐 때까지 기다리므로(모달) 항상 위에 둔다
  GLFWwindow* win = glfwCreateWindow(1560, 940, "Bind - Noise Profiler", nullptr, nullptr); if (!win) return 5;
  glfwFocusWindow(win);
  glfwMakeContextCurrent(win); glfwSwapInterval(1);
  IMGUI_CHECKVERSION(); ImGui::CreateContext(); ImGuiIO& io = ImGui::GetIO(); io.IniFilename = nullptr; ImGui::StyleColorsDark();
  float sx = 1, sy = 1;
#ifndef __APPLE__
  glfwGetWindowContentScale(win, &sx, &sy); if (sx > 1.f) { ImGui::GetStyle().ScaleAllSizes(sx); io.FontGlobalScale = sx; }   // Windows/Linux 는 창 좌표가 픽셀이므로 DPI 배율 적용
#endif
  ImGui_ImplGlfw_InitForOpenGL(win, true); ImGui_ImplOpenGL3_Init(glsl);

  upload_frame(a);
  { int pw = std::min(512, a.crops[0].w - 2), ph = std::min(512, a.crops[0].h - 2); a.prev[0] = a.cropX + (a.crops[0].w - pw) / 2; a.prev[1] = a.cropY + (a.crops[0].h - ph) / 2; a.prev[2] = a.prev[0] + pw; a.prev[3] = a.prev[1] + ph; clamp_preview(a); }
  a.worker = std::thread(worker_main, &a); request_preview(a);
  bool applied = false;

  while (!glfwWindowShouldClose(win)) {
    glfwPollEvents(); ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame(); ImGui::NewFrame();
    { std::lock_guard<std::mutex> g(a.m); if (a.resReady && a.resW > 0) { upload(a.texPrev, (a.viewMode == 4 ? a.resRem : a.resDen).data(), a.resW, a.resH, true);
        if (a.panOk) for (int k = 0; k < 3; ++k) upload(a.texPan[k], a.resPan[a.panelSrc][k].data(), a.panW, a.panH, true);
        a.resReady = false; } }
    poll_scan(a, glfwGetTime());
    const ImGuiViewport* vp = ImGui::GetMainViewport(); ImGui::SetNextWindowPos(vp->WorkPos); ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar);
    const float panelW = 400.f * std::max(1.f, sx), footer = 44.f * std::max(1.f, sx); ImVec2 avail = ImGui::GetContentRegionAvail();
    bool changed = false;

    // ---------------- 좌: 뷰어
    ImGui::BeginChild("viewer", ImVec2(avail.x - panelW - 8, avail.y - footer), true, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    { ImVec2 p0 = ImGui::GetCursorScreenPos(), sz = ImGui::GetContentRegionAvail();
      const float gap = 6.f * std::max(1.f, sx), stripH = a.showPanels ? std::floor(sz.y * 0.36f) : 0.f; const ImVec2 full = sz; sz.y -= stripH + (a.showPanels ? gap : 0.f);   // 아래쪽: Y / Cr / Cb 패널
      ImVec2 p1(p0.x + sz.x, p0.y + sz.y);
      ImGui::InvisibleButton("canvas", sz, ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight | ImGuiButtonFlags_MouseButtonMiddle);
      bool hov = ImGui::IsItemHovered(); ImDrawList* dl = ImGui::GetWindowDrawList(); dl->PushClipRect(p0, p1, true);
      if (!a.fitted) { a.zoom = std::min(sz.x / a.center.w, sz.y / a.center.h); a.panX = (sz.x - a.center.w * a.zoom) * 0.5f; a.panY = (sz.y - a.center.h * a.zoom) * 0.5f; a.fitted = true; }
      ImVec2 mp = ImGui::GetMousePos();
      if (hov && io.MouseWheel != 0.f) { float old = a.zoom; a.zoom = std::max(0.02f, std::min(32.f, a.zoom * std::pow(1.15f, io.MouseWheel))); float ix = (mp.x - p0.x - a.panX) / old, iy = (mp.y - p0.y - a.panY) / old; a.panX = mp.x - p0.x - ix * a.zoom; a.panY = mp.y - p0.y - iy * a.zoom; }
      auto toImg = [&](ImVec2 s) { return ImVec2((s.x - p0.x - a.panX) / a.zoom, (s.y - p0.y - a.panY) / a.zoom); };
      auto toScr = [&](float x, float y) { return ImVec2(p0.x + a.panX + x * a.zoom, p0.y + a.panY + y * a.zoom); };
      if (hov && (ImGui::IsMouseDragging(ImGuiMouseButton_Right) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle) || (a.tool == 0 && ImGui::IsMouseDragging(ImGuiMouseButton_Left)))) { a.panX += io.MouseDelta.x; a.panY += io.MouseDelta.y; }
      if (hov && a.tool != 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { ImVec2 q = toImg(mp); if (a.tool == 1) { a.roi[0] = a.roi[2] = (int)q.x; a.roi[1] = a.roi[3] = (int)q.y; a.hasRoi = true; } else { a.prev[0] = (int)q.x; a.prev[1] = (int)q.y; a.prev[2] = a.prev[0] + 64; a.prev[3] = a.prev[1] + 64; } }
      if (a.tool != 0 && ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.f)) { ImVec2 q = toImg(mp);
        int ax = std::max(0, std::min(a.center.w, (int)q.x)), ay = std::max(0, std::min(a.center.h, (int)q.y));
        if (a.tool == 1) { a.roi[2] = ax; a.roi[3] = ay; } else { a.prev[2] = std::max(a.prev[0] + 64, ax); a.prev[3] = std::max(a.prev[1] + 64, ay); } }
      if (a.tool == 1 && ImGui::IsMouseReleased(ImGuiMouseButton_Left) && a.hasRoi) { if (a.roi[2] < a.roi[0]) std::swap(a.roi[0], a.roi[2]); if (a.roi[3] < a.roi[1]) std::swap(a.roi[1], a.roi[3]); }
      if (a.tool == 2 && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) { clamp_preview(a); request_preview(a); }
      dl->AddImage(tid(a.texFrame), toScr(0, 0), toScr((float)a.center.w, (float)a.center.h));
      if (a.showMap) dl->AddImage(tid(a.texHeat), toScr(0, 0), toScr((float)a.ncw * 32, (float)a.nch * 32), ImVec2(0, 0), ImVec2(1, 1), IM_COL32(255, 255, 255, (int)(a.mapAlpha * 255)));
      if (a.showSamples) for (size_t i = 0; i + 1 < a.used.size(); i += 2) dl->AddRect(toScr((float)a.used[i], (float)a.used[i + 1]), toScr((float)a.used[i] + 128, (float)a.used[i + 1] + 128), IM_COL32(60, 255, 90, 220));
      dl->AddRect(toScr((float)a.cropX, (float)a.cropY), toScr((float)(a.cropX + a.crops[0].w), (float)(a.cropY + a.crops[0].h)), IM_COL32(255, 255, 255, 70));
      // 미리보기 영역: 보기 모드에 따라 디노이즈/노이즈 제거분을 덮어 그림
      ImVec2 a0 = toScr((float)a.prev[0], (float)a.prev[1]), a1 = toScr((float)a.prev[2], (float)a.prev[3]);
      if (a.viewMode >= 2 && a.texPrev.id) {
        if (a.viewMode == 3) { float sx2 = a0.x + (a1.x - a0.x) * a.split; dl->AddImage(tid(a.texPrev), ImVec2(sx2, a0.y), a1, ImVec2(a.split, 0), ImVec2(1, 1)); dl->AddLine(ImVec2(sx2, a0.y), ImVec2(sx2, a1.y), IM_COL32(255, 255, 255, 255), 2.f); }
        else dl->AddImage(tid(a.texPrev), a0, a1); }
      dl->AddRect(a0, a1, IM_COL32(255, 210, 60, 255), 0, 0, 2.f);
      if (a.hasRoi) dl->AddRect(toScr((float)std::min(a.roi[0], a.roi[2]), (float)std::min(a.roi[1], a.roi[3])), toScr((float)std::max(a.roi[0], a.roi[2]), (float)std::max(a.roi[1], a.roi[3])), IM_COL32(80, 200, 255, 255), 0, 0, 2.f);   // 미리보기 위에 그려 가려지지 않게
      if (a.hasSpot) { ImVec2 s0 = toScr((float)a.spot[0], (float)a.spot[1]), s1 = toScr((float)a.spot[2], (float)a.spot[3]); dl->AddRect(s0, s1, IM_COL32(255, 60, 60, 255), 0, 0, 3.f);
        const char* st = "Noisiest spot"; ImVec2 ts = ImGui::CalcTextSize(st); ImVec2 tp(std::max(p0.x + 4, std::min(s0.x, p1.x - ts.x - 4)), s0.y - ts.y - 4 < p0.y ? s1.y + 4 : s0.y - ts.y - 4);
        dl->AddRectFilled(ImVec2(tp.x - 3, tp.y - 1), ImVec2(tp.x + ts.x + 3, tp.y + ts.y + 1), IM_COL32(0, 0, 0, 170)); dl->AddText(tp, IM_COL32(255, 110, 110, 255), st); }
      if (a.busy) dl->AddText(ImVec2(a0.x + 6, a0.y + 4), IM_COL32(255, 255, 0, 255), "updating preview...");
      dl->PopClipRect();
      ImVec2 q = toImg(mp); char sb[128]; std::snprintf(sb, sizeof sb, "%d%%   (%d, %d)", (int)(a.zoom * 100), (int)q.x, (int)q.y); dl->AddText(ImVec2(p0.x + 8, p1.y - 22), IM_COL32(255, 255, 255, 230), sb);
      // 히트맵 범례
      if (a.showMap) { char lb[96]; std::snprintf(lb, sizeof lb, "noise map: blue = 0   red = %.2f%%", a.nvmax * 100.f); dl->AddText(ImVec2(p0.x + 8, p0.y + 6), IM_COL32(255, 255, 255, 230), lb); }
      // Y / Cr / Cb 노이즈 패널: 미리보기 영역(노란 상자)을 1:1 에 가깝게, 패널 비율에 맞춰 가운데를 잘라 보여 준다. 분석 영역(파랑)과 프로파일 표본(초록)을 같은 위치에 그린다
      if (a.showPanels) {
        const float pw = std::floor((full.x - 2 * gap) / 3.f), py0 = p1.y + gap; static const char* names[3] = { "Y Enhanced", "Cr Enhanced", "Cb Enhanced" };
        for (int k = 0; k < 3; ++k) {
          ImVec2 q0(p0.x + k * (pw + gap), py0), q1(q0.x + pw, py0 + stripH); dl->AddRectFilled(q0, q1, IM_COL32(20, 20, 20, 255));
          if (a.texPan[k].id && a.panW > 0 && a.panH > 0) {
            float ia = (float)a.panW / a.panH, pa = pw / std::max(1.f, stripH), u0 = 0, v0 = 0, uw = 1, vh = 1;
            if (ia > pa) { uw = pa / ia; u0 = (1 - uw) * 0.5f; } else { vh = ia / pa; v0 = (1 - vh) * 0.5f; }
            dl->PushClipRect(q0, q1, true); dl->AddImage(tid(a.texPan[k]), q0, q1, ImVec2(u0, v0), ImVec2(u0 + uw, v0 + vh));
            auto toPan = [&](float x, float y) { return ImVec2(q0.x + ((x - a.panRect[0]) / a.panW - u0) / uw * pw, q0.y + ((y - a.panRect[1]) / a.panH - v0) / vh * stripH); };
            if (a.showSamples) for (size_t i = 0; i + 1 < a.used.size(); i += 2) dl->AddRect(toPan((float)a.used[i], (float)a.used[i + 1]), toPan((float)a.used[i] + 128, (float)a.used[i + 1] + 128), IM_COL32(60, 255, 90, 200), 0, 0, 2.f);
            if (a.hasRoi) dl->AddRect(toPan((float)std::min(a.roi[0], a.roi[2]), (float)std::min(a.roi[1], a.roi[3])), toPan((float)std::max(a.roi[0], a.roi[2]), (float)std::max(a.roi[1], a.roi[3])), IM_COL32(220, 220, 220, 255), 0, 0, 3.f);
            dl->PopClipRect();
          }
          ImVec2 ts = ImGui::CalcTextSize(names[k]); ImVec2 tp(q1.x - ts.x - 8, q1.y - ts.y - 6);
          dl->AddText(ImVec2(tp.x + 1, tp.y + 1), IM_COL32(0, 0, 0, 255), names[k]); dl->AddText(tp, IM_COL32(255, 255, 255, 255), names[k]);
        }
        char lb[96]; std::snprintf(lb, sizeof lb, "%s - yellow preview area", a.panelSrc == 0 ? "Input" : "Denoised"); dl->AddText(ImVec2(p0.x + 8, py0 + 4), IM_COL32(255, 255, 255, 200), lb);
      } }
    ImGui::EndChild();
    ImGui::SameLine();

    // ---------------- 우: 패널
    ImGui::BeginChild("panel", ImVec2(panelW, avail.y - footer), true);
    if (ImGui::CollapsingHeader("1. Noise Profile", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (a.scanning) {
        char ov[64]; if (a.scanTotal > 0 && a.scanDone < a.scanTotal) std::snprintf(ov, sizeof ov, "Scanning clip: %d / %d", a.scanDone + 1, a.scanTotal); else std::snprintf(ov, sizeof ov, a.scanTotal > 0 ? "Analysing the noisiest spot..." : "Scanning clip...");
        ImGui::ProgressBar(a.scanTotal > 0 ? (float)a.scanDone / a.scanTotal : 0.f, ImVec2(-90 * std::max(1.f, sx), 0), ov); ImGui::SameLine(); if (ImGui::Button("Stop")) { cancel_scan(a); request_preview(a); }   // poll_scan 이 지운 미리보기 요청을 되살린다
      } else {
        if (ImGui::Button("Auto Profile (noisiest spot)")) start_scan(a);
        ImGui::SameLine(); if (ImGui::Button("Selected area")) run_profile(a, true);
      }
      if (a.hasProfile && ImGui::Button("Use generic profile")) { a.hasProfile = false; a.used.clear(); a.hasSpot = false; changed = true; }
      if (a.msg.empty() && !a.hasProfile && !a.scanning) ImGui::TextDisabled("Auto Profile finds the frame and spot with the most noise\nin the clip and measures the noise there.");
      if (!a.msg.empty()) ImGui::TextWrapped("%s", a.msg.c_str());
      ImGui::Separator();
      const char* nm[3] = { "Luma (Y)", "Chroma (Cb)", "Chroma (Cr)" };
      Params P; params_from_settings(to_kv(a, false), P);
      for (int c = 0; c < 3; ++c) { float s = P.sig0[c]; ImGui::Text("%s: %.2f%%   (SNR %.1f dB)", nm[c], s * 100.f, s > 0 ? -20.f * std::log10(s) : 0.f); }
      ImGui::TextDisabled("Whole-frame estimate: %.2f%% (includes texture)", a.frameSigma * 100.f);
      if (!a.hasProfile) { if (ImGui::SliderFloat("Generic noise (%)", &a.ui.genericNoise, 0.2f, 12.f, "%.1f")) changed = true; }
      if (a.hasProfile) { float gw[kBands]; white_band_gain(gw); float r = a.sigma[0][3] / std::max(1e-9f, a.sigma[0][0] * gw[3] / gw[0]);
        if (r > 3.f && !a.profTemporal) ImGui::TextWrapped("The sample area contains structure (folds / texture), so coarse-scale noise is limited automatically to protect detail. For a cleaner profile, select a flatter area.");
      }
      float bars[kBands]; for (int b = 0; b < kBands; ++b) bars[b] = P.sigma[0][b] * 100.f;
      ImGui::Text("Luma noise by detail size (fine -> coarse, %%)"); ImGui::PlotHistogram("##bands", bars, kBands, 0, nullptr, 0.f, FLT_MAX, ImVec2(-1, 64 * std::max(1.f, sx)));
      { // YCbCr(BT.709) 채널별 노이즈 (디테일 크기별). 프로파일의 반대색 채널 노이즈를 Y, Cr, Cb 로 환산한다. 세 채널이 같은 눈금
        float yc[3][kBands], tot[3], mx = 1e-6f; for (int b = 0; b < kBands; ++b) { float o[3] = { P.sigma[0][b], P.sigma[1][b], P.sigma[2][b] }, r[3]; ycrcb_sigma(o, r); for (int k = 0; k < 3; ++k) { yc[k][b] = r[k] * 100.f; mx = std::max(mx, yc[k][b]); } }
        ycrcb_sigma(P.sig0, tot); static const char* nm2[3] = { "Y ", "Cr", "Cb" }; static const ImU32 col[3] = { IM_COL32(210, 210, 210, 255), IM_COL32(235, 110, 120, 255), IM_COL32(130, 140, 240, 255) };
        ImGui::Text("YCbCr noise by detail size (fine -> coarse, %%)");
        for (int k = 0; k < 3; ++k) { char ov[48]; std::snprintf(ov, sizeof ov, "%s total %.2f%%", nm2[k], tot[k] * 100.f); ImGui::PushStyleColor(ImGuiCol_PlotHistogram, col[k]);
          ImGui::PlotHistogram((std::string("##ycc") + nm2[k]).c_str(), yc[k], kBands, 0, ov, 0.f, mx * 1.1f, ImVec2(-1, 34 * std::max(1.f, sx))); ImGui::PopStyleColor(); }
      }
      float cvv[8]; for (int i = 0; i < 8; ++i) cvv[i] = P.curve[i] > 0 ? P.curve[i] : 1.f;
      ImGui::Text("Noise vs brightness (dark -> bright)"); ImGui::PlotLines("##curve", cvv, 8, 0, "Luma", 0.f, 2.5f, ImVec2(-1, 56 * std::max(1.f, sx)));
      float cvc[8]; for (int i = 0; i < 8; ++i) cvc[i] = P.curveC[i] > 0 ? P.curveC[i] : cvv[i];   // 색차 곡선 (없는 예전 프로파일은 루마 곡선과 같음)
      ImGui::PlotLines("##curveC", cvc, 8, 0, "Chroma", 0.f, 2.5f, ImVec2(-1, 56 * std::max(1.f, sx)));
    }
    if (ImGui::CollapsingHeader("2. Noise Reduction", ImGuiTreeNodeFlags_DefaultOpen)) {
      changed |= ImGui::SliderFloat("Luma NR (%)", &a.ui.lumaNR, 0, 100, "%.0f"); changed |= ImGui::SliderFloat("Chroma NR (%)", &a.ui.chromaNR, 0, 100, "%.0f");
      changed |= ImGui::SliderInt("Temporal frames (+/-)", &a.ui.temporal, 0, a.maxT); changed |= ImGui::SliderFloat("Preserve detail (%)", &a.ui.detail, 0, 100, "%.0f"); changed |= ImGui::SliderFloat("Noise level adjust (%)", &a.ui.noiseLevel, -50, 50, "%+.0f");
      changed |= ImGui::SliderFloat("Sharpen (%)", &a.ui.sharpen, 0, 200, "%.0f"); const char* q[] = { "Fast", "Balanced", "High" }; changed |= ImGui::Combo("Quality", &a.ui.quality, q, 3);
      { bool on = a.ui.ai != 0; if (ImGui::Checkbox("AI refinement", &on)) { a.ui.ai = on; changed = true; } }
      if (ImGui::TreeNode("Advanced")) { const char* mo[] = { "Off", "8 px", "16 px", "32 px" }; changed |= ImGui::Combo("Motion range", &a.ui.motion, mo, 4);
        changed |= ImGui::SliderFloat("Coarse noise (%)", &a.ui.coarse, 0, 100, "%.0f"); changed |= ImGui::SliderFloat("Flicker comp. (%)", &a.ui.flicker, 0, 100, "%.0f");
        bool d = a.ui.dust != 0; if (ImGui::Checkbox("Dust and scratches", &d)) { a.ui.dust = d; changed = true; }
        const char* gm[] = { "Gamma / Log", "Linear" }; if (ImGui::Combo("Input gamma", &a.ui.gamma, gm, 2)) changed = true; ImGui::TreePop(); }
      if (a.maxT == 0) ImGui::TextDisabled("No neighbouring frames were exported: preview is spatial only.");
    }
    if (ImGui::CollapsingHeader("3. View", ImGuiTreeNodeFlags_DefaultOpen)) {
      ImGui::Text("Mouse tool:"); ImGui::RadioButton("Pan", &a.tool, 0); ImGui::SameLine(); ImGui::RadioButton("Analysis area", &a.tool, 1); ImGui::SameLine(); ImGui::RadioButton("Preview area", &a.tool, 2);
      int v = a.viewMode == 4 ? 3 : (a.viewMode >= 2 ? a.viewMode - 1 : 0); const char* items[] = { "Original", "Denoised", "Before | After", "Removed noise (x8)" };
      if (ImGui::Combo("Preview", &v, items, 4)) { a.viewMode = v == 0 ? 1 : (v == 3 ? 4 : v + 1); std::lock_guard<std::mutex> g(a.m); if (a.resW > 0) { upload(a.texPrev, (a.viewMode == 4 ? a.resRem : a.resDen).data(), a.resW, a.resH, true); } }
      if (a.viewMode == 3) ImGui::SliderFloat("Split", &a.split, 0.f, 1.f, "%.2f");
      ImGui::Checkbox("Y / Cr / Cb noise panels", &a.showPanels);
      if (a.showPanels) { const char* ps[] = { "Input", "Denoised" };
        if (ImGui::Combo("Panel source", &a.panelSrc, ps, 2)) { std::lock_guard<std::mutex> g(a.m); if (a.panOk) for (int k = 0; k < 3; ++k) upload(a.texPan[k], a.resPan[a.panelSrc][k].data(), a.panW, a.panH, true); }
        if (ImGui::SliderFloat("Panel contrast (%)", &a.panelGain, 25.f, 400.f, "%.0f")) changed = true; }
      ImGui::Checkbox("Noise map", &a.showMap); ImGui::SameLine(); ImGui::Checkbox("Profile samples", &a.showSamples); if (a.showMap) ImGui::SliderFloat("Map opacity", &a.mapAlpha, 0.f, 1.f, "%.2f");
      if (ImGui::Button("Fit")) a.fitted = false; ImGui::SameLine(); if (ImGui::Button("100%")) { a.zoom = 1.f; }
      { std::lock_guard<std::mutex> g(a.m); if (a.nBefore > 0) ImGui::Text("Preview noise: %.2f%% -> %.2f%%  (%.1f dB)", a.nBefore * 100.f, a.nAfter * 100.f, 20.f * std::log10(a.nBefore / std::max(a.nAfter, 1e-6f))); if (!a.resErr.empty()) ImGui::TextWrapped("%s", a.resErr.c_str()); }
      ImGui::TextDisabled("Wheel: zoom   Right/Middle drag: pan\nYellow box = preview (move it with the 'Preview area' tool).\nRed box = noisiest spot found by Auto Profile.\nGreen boxes = areas used for the profile.");
    }
    ImGui::EndChild();
    ImGui::Separator();
    if (ImGui::Button("Apply", ImVec2(180 * std::max(1.f, sx), 0))) { write_kv(a.dir + "/result.txt", to_kv(a, true)); applied = true; glfwSetWindowShouldClose(win, GLFW_TRUE); }
    ImGui::SameLine(); if (ImGui::Button("Cancel", ImVec2(120 * std::max(1.f, sx), 0))) glfwSetWindowShouldClose(win, GLFW_TRUE);
    ImGui::SameLine(); ImGui::TextDisabled("Apply sends the profile and settings to the plugin. Resolve waits while this window is open.");
    ImGui::End();
    if (changed) { clamp_preview(a); request_preview(a); }
    ImGui::Render(); int fw, fh; glfwGetFramebufferSize(win, &fw, &fh); glViewport(0, 0, fw, fh); glClearColor(0.1f, 0.1f, 0.1f, 1.f); glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData()); glfwSwapBuffers(win);
  }
  if (a.scanning) cancel_scan(a);   // 기다리는 플러그인이 훑기를 멈추게 한다
  { std::lock_guard<std::mutex> g(a.m); a.quit = true; a.cv.notify_all(); } a.worker.join();
  ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext(); glfwDestroyWindow(win); glfwTerminate();
  return applied ? 0 : 1;
}
