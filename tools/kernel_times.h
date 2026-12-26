// kernel_times.h - bind_cli 의 단계별 시간 측정: 환경변수 BIND_KERNEL_TIMES=1 이면 커널 하나를 실행할 때마다 끝나기를 기다려 시간을 잰다.
// 어느 백엔드에나 씌울 수 있다. 매번 기다리므로 합계는 실제 렌더 시간(TIME 줄)보다 길고, 어느 커널이 오래 걸리는지 비중을 보는 용도다.
#pragma once
#include "../src/nr_api.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <utility>
namespace nr {
inline bool kernel_times_on() { const char* e = std::getenv("BIND_KERNEL_TIMES"); return e && *e && *e != '0'; }
class TimedBackend : public Backend {
public:
  TimedBackend(std::unique_ptr<Backend> b, std::function<void()> s) : be(std::move(b)), sync(std::move(s)) {}
  const char* name() const override { return be->name(); }
  void* alloc(size_t n) override { return be->alloc(n); }
  void release(void* p) override { be->release(p); }
  void upload(void* b, size_t o, const float* s, size_t n) override { be->upload(b, o, s, n); }
  bool finish(std::string& err) override { return be->finish(err); }
  size_t maxAllocBytes() const override { return be->maxAllocBytes(); }
  void trim() override { be->trim(); }
  void launch(int k, int w, int h, KArgs& a, void* ar, void* c, void* f, void* d) override {
    sync(); auto t0 = std::chrono::steady_clock::now(); be->launch(k, w, h, a, ar, c, f, d); sync();
    ms[k] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++cnt[k]; mpx[k] += (double)w * h * 1e-6;
  }
  void reset() { for (int k = 0; k < K_COUNT; ++k) { ms[k] = mpx[k] = 0; cnt[k] = 0; } }   // 워밍업 실행 뒤에 부른다
  void print() const {   // KTIME 이름 시간 비중 실행횟수 처리한 격자(백만 칸)
    static const char* const nm[K_COUNT] = { "load", "stats", "statfin", "dust", "ds", "mec", "mef", "temporal", "blur", "sub", "shrink", "struct", "nlm", "finish", "wien2", "mvpred", "dctw", "dbstat", "dbfin", "deblock", "ai", "light", "flow", "dense" };
    double s = 0; for (double v : ms) s += v; std::printf("KTIME backend=%s total_ms=%.2f\n", be->name(), s);
    bool used[K_COUNT] = {}; for (int q = 0; q < K_COUNT; ++q) { int b = -1; for (int k = 0; k < K_COUNT; ++k) if (!used[k] && cnt[k] && (b < 0 || ms[k] > ms[b])) b = k; if (b < 0) break; used[b] = true;
      std::printf("KTIME %-9s %9.2f ms %5.1f%% launches=%d mpix=%.1f\n", nm[b], ms[b], 100.0 * ms[b] / (s > 0 ? s : 1), cnt[b], mpx[b]); }
  }
private:
  std::unique_ptr<Backend> be; std::function<void()> sync; double ms[K_COUNT] = {}, mpx[K_COUNT] = {}; int cnt[K_COUNT] = {};
};
}  // namespace nr
