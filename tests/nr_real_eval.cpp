// nr_real_eval - 실촬영 노이즈/기준 쌍(tools/fetch_real_noise.py 로 만든 폴더)으로 자동 분석 -> auto_tune -> 렌더 품질을 재는 평가 도구.
//  단일 프레임(정지 이미지) 경로: 플러그인의 Quick Auto Profile 과 같은 흐름(analyze_cpu -> auto_tune -> params_from_settings -> run_pipeline).
//  지표(밝기 Y 기준, 기준 영상은 저ISO 촬영본이라 자체 노이즈가 조금 있다 - 설정끼리 비교하는 용도):
//   gain   : 기준 대비 PSNR 개선(dB). 기준 영상은 노이즈 영상에 맞춰 채널별 1차식(이득+오프셋)으로 보정 후 비교한다.
//   keepN  : 대역 N(1=가는 디테일 ... 3=큰 구조)의 신호 보존율 = <out_N, ref_N> / <in_N, ref_N>. 1.0 = 손상 없음. 서로 독립인 노이즈는 상쇄되므로 노이즈 양과 무관하다.
//   err1   : 대역1 잔류 오차 / 입력 오차 (낮을수록 노이즈가 적게 남음. 신호 손실도 오차로 들어간다)
//   cgain / ckeep : 색차(Cb,Cr)의 같은 지표 (거친 대역 포함: 색 얼룩은 저주파)
//  사용: nr_real_eval DIR [--set tune|val|all] [--cam 이름] [--stride N] [--limit N] [--csv 파일] [--diag] [--oracle] [--quiet]
//                         [--grid key=v1,v2,...]...  [--coef 이름=값]...  [key=value ...(엔진 설정 덮어쓰기)]
//   --oracle: 프로파일 추정 대신 (노이즈-기준) 차이에서 잰 실제 노이즈를 쓴다(추정 오차가 결과에 주는 영향의 상한을 본다).
//   --grid: 값 조합을 전부 돌려 CSV 에 기록(auto_tune 값 대신 사용). --coef: AutoTuneCoef 일부를 바꿔 본다(예: still.luma0=50 still.sRef=0.004 capSigma=0).
//   --set : 장면 이름 해시로 4:1 분할(tune = 튜닝용 3/4, val = 검증용 1/4). 같은 장면의 ISO 들은 항상 같은 쪽에 들어간다.
#include "../src/nr_api.h"
#include "../src/nr_settings.h"
#include "../src/rimg.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
using namespace nr;

struct Img { int w = 0, h = 0; std::vector<float> rgba; };   // RGBA float (A=1), 위->아래
static bool read_nrpf(const std::string& path, Img& im) {
  FILE* f = std::fopen(path.c_str(), "rb"); if (!f) return false; char mg[4]; int wh[2];
  if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "NRPF", 4) != 0 || std::fread(wh, 4, 2, f) != 2) { std::fclose(f); return false; }
  im.w = wh[0]; im.h = wh[1]; std::vector<float> rgb((size_t)im.w * im.h * 3);
  bool ok = std::fread(rgb.data(), 4, rgb.size(), f) == rgb.size(); std::fclose(f); if (!ok) return false;
  im.rgba.assign((size_t)im.w * im.h * 4, 1.f); for (size_t i = 0; i < (size_t)im.w * im.h; ++i) for (int c = 0; c < 3; ++c) im.rgba[i * 4 + c] = rgb[i * 3 + c];
  return true;
}
static std::vector<std::string> split(const std::string& s, char d) { std::vector<std::string> v; std::string t; std::istringstream is(s); while (std::getline(is, t, d)) v.push_back(t); return v; }
static unsigned fnv(const std::string& s) { unsigned h = 2166136261u; for (unsigned char c : s) { h ^= c; h *= 16777619u; } return h; }

// 채널 평면 (Y, Cb=B-Y, Cr=R-Y)
typedef std::vector<float> Plane;
static void planes(const Img& im, Plane P[3]) {
  size_t n = (size_t)im.w * im.h; for (int c = 0; c < 3; ++c) P[c].resize(n);
  for (size_t i = 0; i < n; ++i) { float r = im.rgba[i * 4], g = im.rgba[i * 4 + 1], b = im.rgba[i * 4 + 2], y = 0.2126f * r + 0.7152f * g + 0.0722f * b; P[0][i] = y; P[1][i] = b - y; P[2][i] = r - y; }
}
// à-trous 상세 대역 (대역 j = 간격 2^j 의 블러 차이)
static std::vector<Plane> bands(const Plane& src, int W, int H, int L) {
  Plane cur = src, nx(cur.size()), tmp(cur.size()); std::vector<Plane> out; const float k[5] = { 1, 4, 6, 4, 1 };
  for (int j = 0; j < L; ++j) { int st = 1 << j;
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q + 2] * cur[(size_t)y * W + std::min(W - 1, std::max(0, x + q * st))]; tmp[(size_t)y * W + x] = a / 16.f; }
    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { float a = 0; for (int q = -2; q <= 2; ++q) a += k[q + 2] * tmp[(size_t)std::min(H - 1, std::max(0, y + q * st)) * W + x]; nx[(size_t)y * W + x] = a / 16.f; }
    Plane d(cur.size()); for (size_t i = 0; i < d.size(); ++i) d[i] = cur[i] - nx[i]; out.push_back(d); cur = nx; }
  return out;
}
struct Dot { double oi = 0, ri = 0, rr = 0, eo = 0, ei = 0; };
static Dot dots(const Plane& o, const Plane& in, const Plane& r, int W, int H, int M) {
  Dot d; for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) { size_t i = (size_t)y * W + x; d.oi += (double)o[i] * r[i]; d.ri += (double)in[i] * r[i]; d.rr += (double)r[i] * r[i];
    double a = o[i] - r[i], b = in[i] - r[i]; d.eo += a * a; d.ei += b * b; } return d;
}
// 기준 영상을 노이즈 영상에 맞춘다: 채널마다 in ~ a*ref + b (최소제곱)
static void match_ref(const Img& in, Img& ref) {
  size_t n = (size_t)in.w * in.h;
  for (int c = 0; c < 3; ++c) { double sx = 0, sy = 0, sxx = 0, sxy = 0; for (size_t i = 0; i < n; ++i) { double x = ref.rgba[i * 4 + c], y = in.rgba[i * 4 + c]; sx += x; sy += y; sxx += x * x; sxy += x * y; }
    double mx = sx / n, my = sy / n, vx = sxx / n - mx * mx, a = vx > 1e-9 ? (sxy / n - mx * my) / vx : 1.0, b = my - a * mx;
    for (size_t i = 0; i < n; ++i) ref.rgba[i * 4 + c] = (float)(a * ref.rgba[i * 4 + c] + b); }
}
static double psnr_ch(const Plane& a, const Plane& b, int W, int H, int M) { double e = 0; size_t n = 0; for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) { double d = a[(size_t)y * W + x] - b[(size_t)y * W + x]; e += d * d; ++n; } return 10 * std::log10(1.0 / std::max(1e-12, e / n)); }

struct Metrics { double gain = 0, keep[3] = {0, 0, 0}, err1 = 0, cgain = 0, ckeep = 0, in_db = 0; };
static Metrics measure(const Img& in, const Img& ref, const Img& out, const Plane pin[3], const Plane pref[3], const std::vector<Plane> bin[3], const std::vector<Plane> bref[3], int M, double ckeepDen[2]) {
  Metrics m; Plane po[3]; planes(out, po); const int W = in.w, H = in.h;
  m.in_db = psnr_ch(pin[0], pref[0], W, H, M); m.gain = psnr_ch(po[0], pref[0], W, H, M) - m.in_db;
  std::vector<Plane> bo = bands(po[0], W, H, 3);
  for (int j = 0; j < 3; ++j) { Dot d = dots(bo[j], bin[0][j], bref[0][j], W, H, M); m.keep[j] = d.ri > 1e-12 ? d.oi / d.ri : 1.0; if (j == 0) m.err1 = std::sqrt(d.eo / std::max(1e-30, d.ei)); }
  double ei = 0, eo = 0; for (int c = 1; c < 3; ++c) { for (int y = M; y < H - M; ++y) for (int x = M; x < W - M; ++x) { size_t i = (size_t)y * W + x; double a = pin[c][i] - pref[c][i], b = po[c][i] - pref[c][i]; ei += a * a; eo += b * b; } }
  m.cgain = 10 * std::log10(std::max(1e-30, ei) / std::max(1e-30, eo));
  double num = 0, den = 0;   // 색 디테일 보존: 색차의 대역 2..4 (노이즈가 우세한 대역 1 은 제외)
  for (int c = 1; c < 3; ++c) { std::vector<Plane> bc = bands(po[c], W, H, 4); for (int j = 1; j < 4; ++j) { Dot d = dots(bc[j], bin[c][j], bref[c][j], W, H, M); num += d.oi; den += d.ri; } }
  m.ckeep = den > 1e-12 ? num / den : 1.0; (void)ckeepDen; return m;
}

struct Row { std::string id, scene, cam, iso; int isoVal; std::string noisy, ref; };

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: nr_real_eval DIR [--set tune|val|all] [--cam NAME] [--stride N] [--limit N] [--csv FILE] [--diag] [--quiet] [--grid k=v1,v2..] [--coef name=v] [key=value]\n"); return 2; }
  const std::string dir = argv[1]; std::string set = "all", cam, csvPath; int stride = 1, limit = 0; bool diag = false, quiet = false, oracle = false;
  std::vector<std::pair<std::string, std::vector<double>>> grid; AutoTuneCoef coef; KV user;
  for (int i = 2; i < argc; ++i) { std::string a = argv[i];
    if (a == "--set" && i + 1 < argc) set = argv[++i]; else if (a == "--cam" && i + 1 < argc) cam = argv[++i]; else if (a == "--stride" && i + 1 < argc) stride = std::atoi(argv[++i]);
    else if (a == "--limit" && i + 1 < argc) limit = std::atoi(argv[++i]); else if (a == "--csv" && i + 1 < argc) csvPath = argv[++i]; else if (a == "--diag") diag = true; else if (a == "--oracle") oracle = true; else if (a == "--quiet") quiet = true;
    else if (a == "--grid" && i + 1 < argc) { std::string g = argv[++i]; size_t e = g.find('='); std::vector<double> v; for (auto& s : split(g.substr(e + 1), ',')) v.push_back(std::atof(s.c_str())); grid.push_back({ g.substr(0, e), v }); }
    else if (a == "--coef" && i + 1 < argc) { std::string g = argv[++i]; size_t e = g.find('='); if (e == std::string::npos || !set_auto_tune_coef(coef, g.substr(0, e), std::atof(g.c_str() + e + 1))) { std::fprintf(stderr, "unknown coef %s\n", g.c_str()); return 2; } }
    else { size_t e = a.find('='); if (e != std::string::npos) user[a.substr(0, e)] = a.substr(e + 1); } }
  // manifest
  std::vector<Row> rows; { std::ifstream f(dir + "/manifest.csv"); std::string line; std::getline(f, line);
    while (std::getline(f, line)) { auto c = split(line, ','); if (c.size() < 8) continue; Row r; r.id = c[0]; r.scene = c[1]; r.cam = c[2]; r.iso = c[3]; r.isoVal = std::atoi(c[4].c_str()); r.noisy = c[5]; r.ref = c[6]; rows.push_back(r); } }
  if (rows.empty()) { std::fprintf(stderr, "no manifest in %s\n", dir.c_str()); return 3; }
  std::vector<Row> sel; for (auto& r : rows) { if (!cam.empty() && r.cam != cam) continue; bool val = fnv(r.scene) % 4 == 0; if (set == "tune" && val) continue; if (set == "val" && !val) continue; sel.push_back(r); }
  { std::vector<Row> s2; for (size_t i = 0; i < sel.size(); i += std::max(1, stride)) s2.push_back(sel[i]); sel.swap(s2); }
  if (limit > 0 && (int)sel.size() > limit) sel.resize(limit);
  std::string csvHead = "id,scene,camera,iso,iso_value,sY,t,lumaNR,chromaNR,detail,in_db,gain,keep1,keep2,keep3,err1,cgain,ckeep\n"; std::string csv = csvHead;
  if (!quiet) std::printf("%-44s %-14s %6s | %6s %5s | %4s %4s %4s | %6s %5s %5s %5s %5s | %6s %5s\n", "image", "camera", "iso", "sigmaY", "t", "luma", "chrm", "det", "in dB", "gain", "keep1", "keep2", "keep3", "err1", "cgain");
  struct Acc { int n = 0; Metrics s; double sig = 0, ratio = 0; int nr = 0; };
  std::map<std::string, Acc> byCam, byIso; Acc all; std::map<std::string, Img> refCache; auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<double>> combos(1); for (auto& g : grid) { std::vector<std::vector<double>> nx; for (auto& c : combos) for (double v : g.second) { auto d = c; d.push_back(v); nx.push_back(d); } combos.swap(nx); }
  for (const Row& r : sel) {
    Img in, ref; if (!read_nrpf(dir + "/" + r.noisy, in)) { std::fprintf(stderr, "cannot read %s\n", r.noisy.c_str()); continue; }
    if (!read_nrpf(dir + "/" + r.ref, ref)) { std::fprintf(stderr, "cannot read %s\n", r.ref.c_str()); continue; }
    if (in.w != ref.w || in.h != ref.h) continue;
    const int W = in.w, H = in.h, M = 24; match_ref(in, ref);
    float sg[3][kBands], cv[8]; std::string err; ImgRef src{ in.rgba.data(), W * 16, 0, 0, W, H }; ProfileInfo pinfo;
    if (!analyze_cpu(src, 0, sg, cv, err, nullptr, nullptr, nullptr, 0, &pinfo)) { std::fprintf(stderr, "%s: analyze: %s\n", r.id.c_str(), err.c_str()); continue; }
    auto effY = [&](const float s[3][kBands]) { float e[3][kBands]; for (int c = 0; c < 3; ++c) for (int b = 0; b < kBands; ++b) e[c][b] = s[c][b];
      if (coef.capSigma) cap_coarse_sigma(e); double a = 0; for (int b = 0; b < kBands; ++b) a += (double)e[0][b] * e[0][b]; return std::sqrt(a); };   // auto_tune 이 보는 루마 σ (단일 프레임)
    double sY = effY(sg), s2 = 0, tv = std::min(1.0, std::max(coef.still.tMin, std::log2(std::max(1e-6, sY) / coef.still.sRef) / coef.still.tDiv));
    double ratio = 0; if (diag) {   // 프로파일 추정 대 실제(노이즈 - 기준) 잡음 총량: 1 이면 정확, > 1 은 과대 추정(신호를 노이즈로 오인)
      std::vector<float> nz((size_t)W * H * 4, 1.f); for (size_t i = 0; i < (size_t)W * H; ++i) for (int c = 0; c < 3; ++c) nz[i * 4 + c] = in.rgba[i * 4 + c] - ref.rgba[i * 4 + c];
      float tsg[3][kBands], tcv[8]; ImgRef nr0{ nz.data(), W * 16, 0, 0, W, H }; std::string e2; if (analyze_cpu(nr0, 0, tsg, tcv, e2)) { double t2 = 0; for (int b = 0; b < kBands; ++b) t2 += (double)tsg[0][b] * tsg[0][b]; ratio = sY / std::max(1e-9, std::sqrt(t2));
        if (!quiet) { std::printf("   Y bands(%%) est:"); for (int b = 0; b < kBands; ++b) std::printf(" %6.3f", sg[0][b] * 100); std::printf("   true:"); for (int b = 0; b < kBands; ++b) std::printf(" %6.3f", tsg[0][b] * 100);
          std::printf("   | Cb est:"); for (int b = 0; b < kBands; ++b) std::printf(" %6.3f", sg[1][b] * 100); std::printf("   true:"); for (int b = 0; b < kBands; ++b) std::printf(" %6.3f", tsg[1][b] * 100); std::printf("\n"); } } }
    if (oracle) {   // 상한 측정용: 프로파일을 추정하지 않고 (노이즈 - 기준) 차이 영상에서 잰 "실제" 노이즈 값을 쓴다
      std::vector<float> nz((size_t)W * H * 4, 1.f); for (size_t i = 0; i < (size_t)W * H; ++i) for (int c = 0; c < 3; ++c) nz[i * 4 + c] = in.rgba[i * 4 + c] - ref.rgba[i * 4 + c];
      ImgRef nr0{ nz.data(), W * 16, 0, 0, W, H }; std::string e2; if (analyze_cpu(nr0, 0, sg, cv, e2, nullptr, nullptr, nullptr, 0, &pinfo)) { s2 = 0; for (int b = 0; b < kBands; ++b) s2 += (double)sg[0][b] * sg[0][b]; sY = std::sqrt(s2);   /* 순수 노이즈 영상: 상한 불필요 */ tv = std::min(1.0, std::max(coef.still.tMin, std::log2(std::max(1e-6, sY) / coef.still.sRef) / coef.still.tDiv)); } }
    Plane pin[3], pref[3]; planes(in, pin); planes(ref, pref); std::vector<Plane> bin[3], bref[3];
    bin[0] = bands(pin[0], W, H, 3); bref[0] = bands(pref[0], W, H, 3); for (int c = 1; c < 3; ++c) { bin[c] = bands(pin[c], W, H, 4); bref[c] = bands(pref[c], W, H, 4); }
    AutoTune at = auto_tune(sg, false, coef);
    for (auto& combo : combos) {
      KV kv; kv["temporal"] = "0"; kv["lumaNR"] = std::to_string(at.lumaNR); kv["chromaNR"] = std::to_string(at.chromaNR); kv["detail"] = std::to_string(at.detail);
      kv["hasProfile"] = "1"; kv["sigma"] = floats_to_str(&sg[0][0], 15); kv["curve"] = floats_to_str(cv, 8); kv["curveC"] = floats_to_str(pinfo.curveC, 8);
      for (size_t g = 0; g < grid.size(); ++g) kv[grid[g].first] = std::to_string(combo[g]);
      for (auto& p : user) kv[p.first] = p.second;
      RenderJob J; params_from_settings(kv, J.P); J.nFrames = 1; J.centerIdx = 0; J.frames[0] = src; std::vector<float> o((size_t)W * H * 4, 1.f); J.dst = ImgRef{ o.data(), W * 16, 0, 0, W, H }; J.rx2 = W; J.ry2 = H;
      auto be = make_cpu_backend(); if (!run_pipeline(*be, J, err)) { std::fprintf(stderr, "%s: render: %s\n", r.id.c_str(), err.c_str()); return 1; }
      Img out; out.w = W; out.h = H; out.rgba.swap(o); double dummy[2] = { 0, 0 }; Metrics m = measure(in, ref, out, pin, pref, bin, bref, M, dummy);
      char buf[512]; std::snprintf(buf, sizeof buf, "%s,%s,%s,%s,%d,%.5f,%.3f,%.1f,%.1f,%.1f,%.2f,%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%.4f\n", r.id.c_str(), r.scene.c_str(), r.cam.c_str(), r.iso.c_str(), r.isoVal, sY, tv,
        kv_d(kv, "lumaNR", 0), kv_d(kv, "chromaNR", 0), kv_d(kv, "detail", 0), m.in_db, m.gain, m.keep[0], m.keep[1], m.keep[2], m.err1, m.cgain, m.ckeep); csv += buf;
      if (!quiet && combos.size() == 1) std::printf("%-44s %-14s %6s | %6.3f %5.2f | %4.0f %4.0f %4.0f | %6.2f %+5.2f %5.2f %5.2f %5.2f | %6.2f %+5.1f%s\n", r.id.substr(0, 44).c_str(), r.cam.substr(0, 14).c_str(), r.iso.c_str(), sY * 100, tv, kv_d(kv, "lumaNR", 0), kv_d(kv, "chromaNR", 0), kv_d(kv, "detail", 0),
        m.in_db, m.gain, m.keep[0], m.keep[1], m.keep[2], m.err1, m.cgain, diag ? (" | est/true " + std::to_string(ratio).substr(0, 4)).c_str() : "");
      if (combos.size() == 1) for (Acc* a : { &all, &byCam[r.cam], &byIso[r.isoVal <= 0 ? "H" : (r.isoVal <= 400 ? "<=400" : r.isoVal <= 1600 ? "<=1600" : r.isoVal <= 6400 ? "<=6400" : ">6400")] }) {
        ++a->n; a->s.gain += m.gain; a->s.keep[0] += m.keep[0]; a->s.keep[1] += m.keep[1]; a->s.keep[2] += m.keep[2]; a->s.err1 += m.err1; a->s.cgain += m.cgain; a->s.ckeep += m.ckeep; a->sig += sY; if (ratio > 0) { a->ratio += ratio; ++a->nr; } }
    }
  }
  if (!csvPath.empty()) { std::ofstream(csvPath) << csv; }
  if (combos.size() == 1) {
    auto pr = [&](const std::string& name, const Acc& a) { if (!a.n) return; double n = a.n;
      std::printf("%-16s n=%3d  sigmaY %6.3f%% | gain %+5.2f | keep %5.3f %5.3f %5.3f | err1 %5.2f | cgain %+5.2f ckeep %5.3f%s\n", name.c_str(), a.n, a.sig / n * 100, a.s.gain / n, a.s.keep[0] / n, a.s.keep[1] / n, a.s.keep[2] / n, a.s.err1 / n, a.s.cgain / n, a.s.ckeep / n,
        a.nr ? (" | est/true " + std::to_string(a.ratio / a.nr).substr(0, 4)).c_str() : ""); };
    std::printf("---- by camera\n"); for (auto& p : byCam) pr(p.first, p.second); std::printf("---- by ISO\n"); for (auto& p : byIso) pr(p.first, p.second); std::printf("----\n"); pr("ALL", all);
  }
  std::printf("(%zu images, %.1f s)\n", sel.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}
