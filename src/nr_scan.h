// nr_scan.h - 클립 전체를 훑어 노이즈가 가장 많은 프레임과 지점을 찾는다 + 플러그인 <-> 프로파일러 창의 요청 파일 이름
// 프레임은 호스트(플러그인)만 읽을 수 있으므로 창이 요청 파일을 쓰면, 창이 닫히기를 기다리던 플러그인이 훑고 결과를 파일로 돌려준다.
#pragma once
#include "nr_api.h"
#include "rimg.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <set>
namespace nr {
constexpr const char* kScanReq = "/scan_req.txt", * kScanCancel = "/scan_cancel.txt", * kScanProg = "/scan_prog.txt", * kScanRes = "/scan_res.txt";
// 쓰는 중인 파일을 읽지 않도록 맨 끝에 표시를 둔다 (KV 는 키 순서로 저장되고 '~' 는 마지막)
inline bool write_msg(const std::string& path, KV kv) { kv["~end"] = "1"; return write_kv(path, kv); }
inline bool read_msg(const std::string& path, KV& kv) { kv = read_kv(path); return kv.count("~end") && kv["~end"] == "1"; }

struct ScanHost {
  std::function<bool(double t, ImgRef& img, void*& h)> get;   // 프레임 읽기 (실패하면 false)
  std::function<void(void* h)> release;
  std::function<bool(int done, int total)> progress;          // false 를 돌려주면 취소
};
// 읽은 프레임을 범위를 벗어날 때 돌려준다 (분석 중 예외가 나도 호스트 이미지가 새지 않는다)
struct HeldFrame {
  const ScanHost& host; void* h = nullptr; ImgRef img;
  explicit HeldFrame(const ScanHost& o) : host(o) {}
  HeldFrame(const HeldFrame&) = delete; HeldFrame& operator=(const HeldFrame&) = delete;
  ~HeldFrame() { if (h) host.release(h); }
  bool get(double t) { return host.get(t, img, h); }
};
struct ScanResult { double time = 0; NoiseSpot spot; int scanned = 0; bool cancelled = false; };
constexpr int kScanFrames = 16, kScanRefine = 4;   // 고르게 훑는 프레임 수 / 가장 노이즈가 많은 프레임 주변을 더 보는 프레임 수

// [first, last] 를 고르게 (현재 프레임 cur 포함) 훑고, 가장 노이즈가 많았던 프레임과 그 옆 표본 사이를 한 번 더 본다.
// 이웃 프레임으로 확인된 지점을 확인되지 않은 지점보다 우선한다 (단일 프레임 값은 고정된 질감일 수 있다).
inline bool scan_noisiest(double first, double last, double cur, int gammaMode, const ScanHost& host, ScanResult& out) {
  out = ScanResult(); bool have = false; std::set<double> seen;
  const double span = std::max(0.0, std::floor(last - first)); const int n = (int)std::min((double)kScanFrames, span + 1);
  std::vector<double> times; for (int i = 0; i < n; ++i) times.push_back(first + (n > 1 ? std::round(i * span / (n - 1)) : 0.0));
  if (cur >= first && cur <= last) times.push_back(cur);
  std::sort(times.begin(), times.end()); times.erase(std::unique(times.begin(), times.end()), times.end());
  const double gap = n > 1 ? span / (n - 1) : 0.0; int total = (int)times.size() + (gap >= 2.0 ? kScanRefine : 0), done = 0;
  auto visit = [&](double t) {
    if (!seen.insert(t).second) return;
    HeldFrame fa(host); if (!fa.get(t)) return; const ImgRef& a = fa.img;
    NoiseSpot sp; bool ok = false;
    for (double d : { 1.0, -1.0 }) {   // 다음 프레임이 복제 프레임이면(차이 0) 이전 프레임으로 확인한다
      if (t + d < first || t + d > last) continue;
      HeldFrame fb(host); if (!fb.get(t + d)) continue; const ImgRef& b = fb.img;
      const bool same = b.x2 - b.x1 == a.x2 - a.x1 && b.y2 - b.y1 == a.y2 - a.y1;
      if (same) ok = find_noisiest_cpu(a, gammaMode, &b, sp);
      if (ok && sp.temporal) break;
    }
    if (!ok) ok = find_noisiest_cpu(a, gammaMode, nullptr, sp);
    if (!ok) return;
    ++out.scanned; auto rank = [](const NoiseSpot& s) { return (s.temporal ? 2 : 0) + (s.clean ? 1 : 0); };
    if (!have || rank(sp) > rank(out.spot) || (rank(sp) == rank(out.spot) && sp.sigma > out.spot.sigma)) { have = true; out.spot = sp; out.time = t; }
  };
  auto run = [&](const std::vector<double>& ts) { for (double t : ts) { if (!host.progress(done, total)) { out.cancelled = true; return false; } visit(t); ++done; } return true; };
  if (!run(times)) return false;
  if (have && gap >= 2.0) { std::vector<double> r; for (double f : { -2.0 / 3, -1.0 / 3, 1.0 / 3, 2.0 / 3 }) { const double t = out.time + std::round(f * gap); if (t >= first && t <= last) r.push_back(t); }
    total = done + (int)r.size(); if (!run(r)) return false; }
  host.progress(total, total); return have;
}
}  // namespace nr
