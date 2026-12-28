// 프로파일러 코어 검증: rimg 왕복(음수 rowBytes 포함), 노이즈 맵 정확도, 미리보기 렌더, 설정 매핑
#include "../src/profiler/profiler_core.h"
#include <random>
#include <cstdio>
using namespace nr;
int main() {
  int fails = 0;
  // 1) half 변환 + rimg 왕복 (원점 좌하단, 음수 rowBytes: OFX 호스트가 흔히 쓰는 배치)
  { const int W = 37, H = 21; std::vector<float> img((size_t)W * H * 4); for (size_t i = 0; i < img.size(); ++i) img[i] = (float)((i * 2654435761u) % 1000) / 1000.f;
    const char* base = (const char*)img.data() + (long long)(H - 1) * W * 16; std::string e;
    bool ok = write_rimg("/tmp/t.rimg", base, -W * 16, 0, 0, 5, 3, 30, 18, e); int w, h; std::vector<float> back; ok = ok && read_rimg("/tmp/t.rimg", w, h, back, e);
    // 저장은 위에서 아래: 출력 행 r 은 y = ry2-1-r. y=0 이 data 첫 행(rowBytes<0 이면 메모리 마지막 행)
    double md = 0; for (int r = 0; r < h; ++r) for (int x = 0; x < w; ++x) { int y = 18 - 1 - r; const float* p = (const float*)(base + (long long)y * -W * 16) + 4 * (5 + x);
      for (int c = 0; c < 4; ++c) md = std::max(md, (double)std::fabs(p[c] - back[((size_t)r * w + x) * 4 + c])); }
    printf("rimg roundtrip: ok=%d size=%dx%d max err %.5f (half precision)\n", ok, w, h, md); if (!ok || w != 25 || h != 15 || md > 1e-3) { ++fails; puts("FAIL rimg"); } }
  // 1b) 플러그인의 크롭 내보내기 공식 검증: 이웃 프레임 크롭 == 센터 전체 프레임에서 같은 위치를 잘라낸 것
  { const int W = 300, H = 200, cw = 120, ch = 80, cx0 = (W - cw) / 2, cy0 = (H - ch) / 2; std::vector<float> img((size_t)W * H * 4); for (size_t i = 0; i < img.size(); ++i) img[i] = (float)((i * 40503u) % 1024) / 1024.f;
    for (int layout = 0; layout < 2; ++layout) {   // 0: rowBytes>0 (data=첫 행), 1: rowBytes<0 (data=마지막 행 쪽)
      const char* data = layout == 0 ? (const char*)img.data() : (const char*)img.data() + (long long)(H - 1) * W * 16; int rb = layout == 0 ? W * 16 : -W * 16; std::string e;
      int b0 = 10, b1 = 20, b2 = b0 + W, b3 = b1 + H;                                  // 임의의 원점
      write_rimg("/tmp/c.rimg", data, rb, b0, b1, b0, b1, b2, b3, e);
      int rx1 = b0 + cx0, rx2 = rx1 + cw, ry2 = b3 - cy0, ry1 = ry2 - ch; write_rimg("/tmp/n.rimg", data, rb, b0, b1, rx1, ry1, rx2, ry2, e);
      int w1, h1, w2, h2; std::vector<float> C, N; read_rimg("/tmp/c.rimg", w1, h1, C, e); read_rimg("/tmp/n.rimg", w2, h2, N, e);
      double md = 0; for (int y = 0; y < ch; ++y) for (int x = 0; x < cw; ++x) for (int c = 0; c < 4; ++c) md = std::max(md, (double)std::fabs(N[((size_t)y * cw + x) * 4 + c] - C[((size_t)(y + cy0) * w1 + (x + cx0)) * 4 + c]));
      printf("crop export layout %d: full %dx%d crop %dx%d max diff %.5f\n", layout, w1, h1, w2, h2, md); if (w2 != cw || h2 != ch || md > 1e-6) { ++fails; puts("FAIL crop mapping"); } } }
  // 2) 노이즈 맵: 가우시안 노이즈 sigma=0.03 평탄 영역 + 강한 에지/텍스처 영역
  { FrameF f; f.w = 512; f.h = 256; f.rgba.resize((size_t)f.w * f.h * 4); std::mt19937 g(3); std::normal_distribution<float> n(0.f, 0.03f);
    for (int y = 0; y < f.h; ++y) for (int x = 0; x < f.w; ++x) { float v = x < 256 ? 0.4f : (((x / 4 + y / 4) & 1) ? 0.7f : 0.3f); for (int c = 0; c < 3; ++c) f.rgba[((size_t)y*f.w+x)*4+c] = v + n(g); f.rgba[((size_t)y*f.w+x)*4+3] = 1.f; }
    std::vector<float> s; int cw, ch; noise_map(f, 0, 32, s, cw, ch); double flat = 0; int nf = 0; for (int cy = 0; cy < ch; ++cy) for (int cx = 0; cx < 7; ++cx) { flat += s[cy*cw+cx]; ++nf; }
    float r = noise_sigma_rect(f, 0, 0, 0, 200, 200);
    printf("noise map flat cells: mean sigma %.4f (true 0.0300), rect estimate %.4f\n", flat / nf, r); if (std::fabs(flat / nf - 0.03) > 0.003 || std::fabs(r - 0.03) > 0.003) { ++fails; puts("FAIL noise map"); }
    std::vector<uint8_t> hm; float vmax = heatmap(s, cw, ch, 0.f, 160, hm); printf("heatmap auto vmax %.4f, texels %zu\n", vmax, hm.size() / 4); }
  // 3) 설정 -> 파라미터 매핑, 프리뷰 렌더 (이동 없는 5프레임 노이즈 시퀀스)
  { KV st; st["quality"] = "1"; st["temporal"] = "2"; st["lumaNR"] = "80"; st["detail"] = "40"; st["genericNoise"] = "3"; Params P; params_from_settings(st, P);
    printf("params: nlm=%d nlmH=%.2f radius=%d motionRange=%d sigmaY0=%.4f\n", P.nlm, P.nlmH, P.radius, P.motionRange, P.sig0[0]);
    std::vector<FrameF> fr(5); std::mt19937 g(9); std::normal_distribution<float> n(0.f, 0.03f);
    for (auto& f : fr) { f.w = 256; f.h = 256; f.rgba.resize((size_t)256 * 256 * 4); for (int y = 0; y < 256; ++y) for (int x = 0; x < 256; ++x) { float v = 0.2f + 0.6f * x / 256.f; for (int c = 0; c < 3; ++c) f.rgba[((size_t)y*256+x)*4+c] = v + n(g); f.rgba[((size_t)y*256+x)*4+3] = 1.f; } }
    FrameF out; std::string e; bool ok = render_preview(st, fr, 2, 1000, 500, 1090, 590, 1190, 690, out, e);
    float before = noise_sigma_rect(fr[2], 0, 90, 90, 190, 190), after = noise_sigma_rect(out, 0, 0, 0, 100, 100);
    printf("preview ok=%d  noise before %.4f -> after %.4f (%.1f dB)\n", ok, before, after, 20 * std::log10(before / std::max(after, 1e-6f))); if (!ok || after > before * 0.5f) { ++fails; puts("FAIL preview"); } }
  // 4) 자동 설정: 이웃 프레임이 있으면 앞뒤 1~2장 + AI 보정, 단일 프레임은 둘 다 끔
  for (float s : { 0.001f, 0.01f, 0.05f }) { float sg[3][kBands]; for (auto& c : sg) for (float& v : c) v = s;
    const AutoTune v = auto_tune(sg, true), one = auto_tune(sg, false); printf("auto settings sigma %.3f: temporal %d ai %d, single frame: temporal %d ai %d\n", s, v.temporal, v.ai, one.temporal, one.ai);
    if (v.temporal < 1 || v.temporal > 2 || v.ai != 1 || one.temporal != 0 || one.ai != 0) { ++fails; puts("FAIL auto settings"); } }
  return fails ? 1 : 0;
}
