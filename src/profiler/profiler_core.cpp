#include "profiler_core.h"
#include "../nr_kernels.h"     // CPU 버전 헬퍼(nr_vf, nr_rgb2ycc ...)
#include <thread>
#include <atomic>
#include <algorithm>
namespace nr {

static void luma_plane(const FrameF& f, int gamma, std::vector<float>& Y) {
  Y.resize((size_t)f.w * f.h);
  for (size_t i = 0; i < Y.size(); ++i) { const float* p = &f.rgba[i * 4]; float a, b, c; nr_rgb2ycc(nr_vf(p[0], gamma), nr_vf(p[1], gamma), nr_vf(p[2], gamma), &a, &b, &c); Y[i] = a; }
}
static float cell_sigma(const std::vector<float>& Y, int w, int h, int x1, int y1, int x2, int y2, std::vector<float>& tmp) {
  tmp.clear();
  for (int y = std::max(1, y1); y < std::min(h - 1, y2); ++y) for (int x = std::max(1, x1); x < std::min(w - 1, x2); ++x) {
    const float* r0 = &Y[(size_t)(y - 1) * w + x], *r1 = &Y[(size_t)y * w + x], *r2 = &Y[(size_t)(y + 1) * w + x];
    float v = r0[-1] - 2 * r0[0] + r0[1] - 2 * r1[-1] + 4 * r1[0] - 2 * r1[1] + r2[-1] - 2 * r2[0] + r2[1];
    tmp.push_back(std::fabs(v));
  }
  if (tmp.size() < 16) return 0.f;
  std::nth_element(tmp.begin(), tmp.begin() + tmp.size() / 2, tmp.end());
  return 1.4826f * tmp[tmp.size() / 2] / 6.f;
}
void noise_map(const FrameF& f, int gamma, int cell, std::vector<float>& sigma, int& cw, int& ch) {
  std::vector<float> Y; luma_plane(f, gamma, Y);
  cw = (f.w + cell - 1) / cell; ch = (f.h + cell - 1) / cell; sigma.assign((size_t)cw * ch, 0.f);
  std::atomic<int> next(0);
  auto work = [&]() { std::vector<float> tmp; for (;;) { int cy = next.fetch_add(1); if (cy >= ch) break;
    for (int cx = 0; cx < cw; ++cx) sigma[(size_t)cy * cw + cx] = cell_sigma(Y, f.w, f.h, cx * cell, cy * cell, (cx + 1) * cell, (cy + 1) * cell, tmp); } };
  unsigned nt = std::max(1u, std::thread::hardware_concurrency()); std::vector<std::thread> th; for (unsigned i = 1; i < nt; ++i) th.emplace_back(work); work(); for (auto& t : th) t.join();
}
float noise_sigma_rect(const FrameF& f, int gamma, int x1, int y1, int x2, int y2) {
  FrameF c; c.w = x2 - x1; c.h = y2 - y1; if (c.w < 8 || c.h < 8) return 0.f; c.rgba.resize((size_t)c.w * c.h * 4);
  for (int y = 0; y < c.h; ++y) std::memcpy(&c.rgba[(size_t)y * c.w * 4], &f.rgba[((size_t)(y + y1) * f.w + x1) * 4], (size_t)c.w * 16);
  std::vector<float> Y, tmp; luma_plane(c, gamma, Y); return cell_sigma(Y, c.w, c.h, 0, 0, c.w, c.h, tmp);
}
void to_display(const FrameF& f, int gamma, std::vector<uint8_t>& o) {
  o.resize((size_t)f.w * f.h * 4);
  for (size_t i = 0; i < (size_t)f.w * f.h; ++i) for (int c = 0; c < 4; ++c) {
    float v = f.rgba[i * 4 + c]; if (c < 3) { v = v < 0.f ? 0.f : v; if (gamma == 1) v = std::pow(v, 1.f / 2.2f); }
    o[i * 4 + c] = (uint8_t)(std::min(1.f, std::max(0.f, c == 3 ? 1.f : v)) * 255.f + 0.5f);
  }
}
float heatmap(const std::vector<float>& s, int cw, int ch, float vmax, uint8_t alpha, std::vector<uint8_t>& o) {
  if (vmax <= 0.f) { std::vector<float> t; for (float v : s) if (v > 0) t.push_back(v); if (t.empty()) vmax = 1e-3f; else { size_t k = (size_t)(t.size() * 0.99); if (k >= t.size()) k = t.size() - 1; std::nth_element(t.begin(), t.begin() + k, t.end()); vmax = std::max(t[k], 1e-4f); } }
  o.resize((size_t)cw * ch * 4);
  for (size_t i = 0; i < (size_t)cw * ch; ++i) {
    float t = std::min(1.f, s[i] / vmax), r, g, b;                       // 파랑 -> 청록 -> 초록 -> 노랑 -> 빨강
    if (t < 0.25f) { r = 0; g = t * 4; b = 1; } else if (t < 0.5f) { r = 0; g = 1; b = 1 - (t - 0.25f) * 4; }
    else if (t < 0.75f) { r = (t - 0.5f) * 4; g = 1; b = 0; } else { r = 1; g = 1 - (t - 0.75f) * 4; b = 0; }
    o[i * 4] = (uint8_t)(r * 255); o[i * 4 + 1] = (uint8_t)(g * 255); o[i * 4 + 2] = (uint8_t)(b * 255); o[i * 4 + 3] = s[i] > 0 ? alpha : 0;
  }
  return vmax;
}
bool channel_views(const KV& st, const FrameF& src, int srcX, int srcY, int rx1, int ry1, int rx2, int ry2, std::vector<uint8_t> out[3], std::string& err) {
  rx1 = std::max(rx1, srcX); ry1 = std::max(ry1, srcY); rx2 = std::min(rx2, srcX + src.w); ry2 = std::min(ry2, srcY + src.h);
  if (rx2 - rx1 < 8 || ry2 - ry1 < 8) { err = "channel view area is empty"; return false; }
  auto be = make_cpu_backend(); FrameF o; o.w = rx2 - rx1; o.h = ry2 - ry1;
  for (int k = 0; k < 3; ++k) {
    KV kv = st; kv["view"] = std::to_string(4 + k); kv["nvSrc"] = "0"; kv["nvLabel"] = "0";
    RenderJob J; params_from_settings(kv, J.P); J.nFrames = 1; J.centerIdx = 0; J.frames[0] = ImgRef{ (void*)src.rgba.data(), src.w * 16, srcX, srcY, srcX + src.w, srcY + src.h };
    o.rgba.assign((size_t)o.w * o.h * 4, 0.f); J.dst = ImgRef{ o.rgba.data(), o.w * 16, rx1, ry1, rx2, ry2 }; J.rx1 = rx1; J.ry1 = ry1; J.rx2 = rx2; J.ry2 = ry2; J.tileBytes = (size_t)256 << 20;
    if (!run_pipeline(*be, J, err)) return false;
    to_display(o, J.P.gammaMode, out[k]);
  }
  return true;
}
bool render_preview(const KV& st, const std::vector<FrameF>& crops, int ci, int cropX, int cropY, int rx1, int ry1, int rx2, int ry2, FrameF& out, std::string& err) {
  if (crops.empty() || ci < 0 || ci >= (int)crops.size()) { err = "no frames"; return false; }
  RenderJob J; params_from_settings(st, J.P);
  const int cw = crops[0].w, chh = crops[0].h;
  J.nFrames = std::min((int)crops.size(), kMaxFrames); J.centerIdx = ci;
  int R = std::min(J.P.radius, std::min(ci, (int)crops.size() - 1 - ci));        // 사용 가능한 프레임 수에 맞춰 반경 제한
  for (int i = 0; i < J.nFrames; ++i) { bool use = std::abs(i - ci) <= R;
    J.frames[i] = use ? ImgRef{ (void*)crops[i].rgba.data(), cw * 16, cropX, cropY, cropX + cw, cropY + chh } : ImgRef{}; }
  if (R < J.P.radius) J.P.radius = R;
  out.w = rx2 - rx1; out.h = ry2 - ry1; out.rgba.assign((size_t)out.w * out.h * 4, 0.f);
  J.dst = ImgRef{ out.rgba.data(), out.w * 16, rx1, ry1, rx2, ry2 }; J.rx1 = rx1; J.ry1 = ry1; J.rx2 = rx2; J.ry2 = ry2; J.P.view = 0; J.tileBytes = (size_t)1024 << 20;
  auto be = make_cpu_backend(); return run_pipeline(*be, J, err);
}
}  // namespace nr
