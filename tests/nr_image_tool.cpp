// 실제 사진 검증 도구: 입력 rimg -> (자동 프로파일) -> 파이프라인 -> 출력 rimg. 사용: nr_image_tool in.rimg out.rimg [key=value ...] [--noprofile]
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include <cstdio>
using namespace nr;
int main(int argc, char** argv) {
  if (argc < 3) return 2; std::string err; int w, h; std::vector<float> img;
  if (!read_rimg(argv[1], w, h, img, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
  KV kv; kv["temporal"] = "0"; bool noprof = false; int roi[4] = {0,0,0,0}; bool hasRoi = false;
  for (int i = 3; i < argc; ++i) { std::string a = argv[i]; if (a == "--noprofile") { noprof = true; continue; } size_t e = a.find('='); if (e == std::string::npos) continue;
    if (a.substr(0, e) == "roi") { std::sscanf(a.c_str() + e + 1, "%d,%d,%d,%d", &roi[0], &roi[1], &roi[2], &roi[3]); hasRoi = true; } else kv[a.substr(0, e)] = a.substr(e + 1); }
  ImgRef src{ img.data(), w * 16, 0, 0, w, h };
  if (!noprof) { float sg[3][kBands], cv[8]; std::vector<int> used;
    if (!analyze_cpu(src, (int)kv_d(kv, "gamma", 0), sg, cv, err, hasRoi ? roi : nullptr, &used)) { std::fprintf(stderr, "analyze: %s\n", err.c_str()); return 4; }
    kv["hasProfile"] = "1"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8);
    { AutoTune at = auto_tune(sg, false); KV d; d["lumaNR"] = std::to_string(at.lumaNR); d["chromaNR"] = std::to_string(at.chromaNR); d["detail"] = std::to_string(at.detail);   // 플러그인 분석 버튼과 같은 자동 설정
      for (auto& p : d) if (!kv.count(p.first)) kv[p.first] = p.second; std::printf("auto: lumaNR %s chromaNR %s detail %s\n", kv["lumaNR"].c_str(), kv["chromaNR"].c_str(), kv["detail"].c_str()); }
    double t = 0; for (int b = 0; b < kBands; ++b) t += sg[0][b] * sg[0][b];
    std::printf("profile: %zu blocks; Y sigma total %.3f%%  bands(%%):", used.size() / 2, std::sqrt(t) * 100); for (int b = 0; b < kBands; ++b) std::printf(" %.3f", sg[0][b] * 100); std::printf("\n  Cb:"); for (int b = 0; b < kBands; ++b) std::printf(" %.3f", sg[1][b] * 100);
    std::printf("\n  curve:"); for (int i = 0; i < 8; ++i) std::printf(" %.2f", cv[i]); std::printf("\n"); }
  RenderJob J; params_from_settings(kv, J.P); J.nFrames = 1; J.centerIdx = 0; J.frames[0] = src; std::vector<float> out((size_t)w * h * 4); J.dst = ImgRef{ out.data(), w * 16, 0, 0, w, h }; J.rx2 = w; J.ry2 = h; J.tileBytes = (size_t)1024 << 20;
  auto be = make_cpu_backend(); if (!run_pipeline(*be, J, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 5; }
  // 출력 rimg (top-down 그대로)
  FILE* f = std::fopen(argv[2], "wb"); RimgHeader hd; std::memcpy(hd.magic, "RIMG", 4); hd.version = 1; hd.w = w; hd.h = h; hd.fmt = 1; hd.flags = 1; std::fwrite(&hd, sizeof hd, 1, f);
  std::vector<uint16_t> row((size_t)w * 4); for (int y = 0; y < h; ++y) { for (size_t i = 0; i < row.size(); ++i) row[i] = f2h(out[(size_t)y * w * 4 + i]); std::fwrite(row.data(), 2, row.size(), f); } std::fclose(f);
  return 0;
}
