// nr_scan.h - 클립 전체를 훑어 노이즈가 가장 많은 프레임과 지점을 찾는다 + 플러그인 <-> 프로파일러 창의 요청 파일 이름
// 프레임은 호스트(플러그인)만 읽을 수 있으므로 창이 요청 파일을 쓰면, 창이 닫히기를 기다리던 플러그인이 훑고 결과를 파일로 돌려준다.
#pragma once
#include "nr_api.h"
#include "rimg.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <future>
#include <memory>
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
  ~HeldFrame() { reset(); }
  bool get(double t) { reset(); return host.get(t, img, h); }
  void reset() { if (h) { void* p = h; h = nullptr; host.release(p); } }
};
struct ScanResult { double time = 0; NoiseSpot spot; int scanned = 0; bool cancelled = false; int camStill = 0, camMoved = 0; float drift[2] = { 0, 0 };   // 카메라가 멈춘 / 움직인 프레임 수 (판단하지 못한 프레임은 빼고), 멈춘 프레임들의 이동 합 (프레임당 px)
  bool tripod(bool here) const { const int n = camStill + camMoved; return n >= 4 ? camStill * 3 >= n * 2 && std::hypot(drift[0], drift[1]) < 0.12f * camStill : here; } };   // 자동 설정은 클립 전체에 쓰이므로 훑은 프레임의 2/3 이상이 멈춰 있어야 고정 촬영. 삼각대의 떨림은 방향이 섞여 평균이 0 에 가깝고, 천천히 흐르는 카메라는 한 방향으로 쌓인다. 표본이 적으면 분석한 프레임의 판정(here)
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
  // 한 프레임을 분석하는 동안 다음 프레임을 읽어 둔다. 호스트 함수(get, release)는 항상 이 함수를 부른 스레드에서만 부르고, 분석만 다른 스레드에서 한다.
  struct Job { double t; HeldFrame a, b; double nbAt = 0; float floor = 0; NoiseSpot sp; float moved = -1, drift[2] = { 0, 0 }; bool still = false; std::future<bool> work; explicit Job(const ScanHost& h) : a(h), b(h) {} };   // work 가 먼저 사라져야(= 끝나기를 기다려야) 프레임을 돌려줄 수 있다
  auto neighbour = [&](Job& j, double d) { return j.t + d >= first && j.t + d <= last && j.b.get(j.t + d) && j.b.img.x2 - j.b.img.x1 == j.a.img.x2 - j.a.img.x1 && j.b.img.y2 - j.b.img.y1 == j.a.img.y2 - j.a.img.y1; };
  auto start = [&](double t) {
    std::unique_ptr<Job> j; if (!seen.insert(t).second) return j;
    j.reset(new Job(host)); j->t = t; if (!j->a.get(t)) { j.reset(); return j; }
    for (double d : { 1.0, -1.0 }) if (neighbour(*j, d)) { j->nbAt = d; break; }
    // 확인된 지점이 이미 있으면 그보다 노이즈가 많은 곳만 찾는다 (결과는 같고, 나머지 영역을 재지 않아 빠르다)
    if (have && out.spot.clean && out.spot.temporal) j->floor = out.spot.sigma;
    Job* q = j.get(); if (q->nbAt != 0) q->work = std::async(std::launch::async, [q, gammaMode] { q->still = tripod_cpu(q->a.img, gammaMode, &q->b.img, 1, &q->moved, nullptr, q->drift); return find_noisiest_cpu(q->a.img, gammaMode, &q->b.img, q->sp, q->floor); });
    return j;
  };
  auto finish = [&](std::unique_ptr<Job> j) {
    if (!j) return;
    bool ok = j->work.valid() && j->work.get(); NoiseSpot& sp = j->sp;
    if (j->nbAt == 1.0 && !sp.temporal && neighbour(*j, -1.0)) ok = find_noisiest_cpu(j->a.img, gammaMode, &j->b.img, sp, j->floor);   // 다음 프레임이 복제 프레임이면(차이 0) 이전 프레임으로 확인한다
    if (!ok && j->floor <= 0.f) ok = find_noisiest_cpu(j->a.img, gammaMode, nullptr, sp);
    if (j->moved > 0.f) { ++(j->still ? out.camStill : out.camMoved); if (j->still) for (int k = 0; k < 2; ++k) out.drift[k] += j->drift[k] * (float)j->nbAt; }   // 0 = 복제 프레임
    ++out.scanned; if (!ok) return;
    auto rank = [](const NoiseSpot& s) { return (s.temporal ? 2 : 0) + (s.clean ? 1 : 0); };
    if (!have || rank(sp) > rank(out.spot) || (rank(sp) == rank(out.spot) && sp.sigma > out.spot.sigma)) { have = true; out.spot = sp; out.time = j->t; }
  };
  auto run = [&](const std::vector<double>& ts) {
    std::unique_ptr<Job> prev;
    for (double t : ts) { if (!host.progress(done, total)) { out.cancelled = true; return false; } std::unique_ptr<Job> next = start(t); finish(std::move(prev)); prev = std::move(next); ++done; }
    finish(std::move(prev)); return true;
  };
  if (!run(times)) return false;
  if (have && gap >= 2.0) { std::vector<double> r; for (double f : { -2.0 / 3, -1.0 / 3, 1.0 / 3, 2.0 / 3 }) { const double t = out.time + std::round(f * gap); if (t >= first && t <= last) r.push_back(t); }
    total = done + (int)r.size(); if (!run(r)) return false; }
  host.progress(total, total); return have;
}
}  // namespace nr
