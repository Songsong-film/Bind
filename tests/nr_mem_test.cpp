// nr_mem_test - 작업 버퍼 캐시와 타일 계획 검사 (CPU, 몇 초)
//  1) FreeList 정책: 크기가 맞는 것만 재사용, 개수/총량 상한, 가장 최근 것 유지
//  2) 타일 계획(TilePlanInfo): 예산 안에 들어가고 출력 영역을 빠짐없이 덮는다
//  3) (Linux) Temporal Frames 를 2->6 으로 올려 가며 렌더해도 호스트 메모리가 단계마다 쌓이지 않는다
//     (예전에는 크기가 다른 arena 가 최대 4개까지 캐시에 남아 8K 에서 GB 단위로 늘어났다)
#include "../src/nr_api.h"
#include "../src/nr_bufcache.h"
#include "../src/nr_settings.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
using namespace nr;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static void test_freelist() {
  FreeList<int> fl; int out = 0; int freed = 0, last = -1; auto del = [&](int h) { ++freed; last = h; };
  CHECK(!fl.take(100, out), "빈 캐시");
  fl.put(1, 100, del); fl.put(2, 120, del); fl.put(3, 200, del);
  CHECK(fl.take(100, out) && out == 1, "가장 작은 적합 블록(100) 을 써야 함: %d", out);
  CHECK(fl.take(110, out) && out == 2, "120 은 110 의 25%% 이내라 재사용: %d", out);
  CHECK(!fl.take(150, out), "200 은 150 의 25%% 를 넘으므로 재사용하지 않음");
  CHECK(fl.take(200, out) && out == 3, "정확히 맞는 블록");
  CHECK(fl.count() == 0, "남은 개수 %zu", fl.count());
  // 개수 상한: 5개를 넣으면 가장 오래된 것부터 돌려준다
  freed = 0; for (int i = 0; i < 5; ++i) fl.put(10 + i, 1000, del);
  CHECK(fl.count() == kCacheMaxBlocks && freed == 1 && last == 10, "개수 상한: count=%zu freed=%d last=%d", fl.count(), freed, last);
  // 총량 상한: 큰 블록이 들어오면 오래된 것부터 돌려주되 가장 최근 것은 남긴다
  fl.clear(del); freed = 0; fl.put(20, (size_t)2 << 30, del); fl.put(21, (size_t)2 << 30, del);
  CHECK(fl.count() == 1 && last == 20, "총량 상한: count=%zu last=%d", fl.count(), last);
  fl.clear(del); fl.put(30, (size_t)5 << 30, del);
  CHECK(fl.count() == 1, "상한보다 큰 블록 하나는 유지");
  freed = 0; fl.clear(del); CHECK(freed == 1 && fl.count() == 0, "clear");
}

static long rss_mb() {
  std::ifstream f("/proc/self/status"); std::string l;
  while (std::getline(f, l)) if (l.rfind("VmRSS:", 0) == 0) return std::atol(l.c_str() + 6) / 1024;
  return -1;
}

static void test_render_memory(int W, int H) {
  const int kMaxT = 6; std::vector<std::vector<float>> fr(2 * kMaxT + 1, std::vector<float>((size_t)W * H * 4)); std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 0.02f);
  for (auto& f : fr) for (size_t i = 0; i < f.size(); ++i) f[i] = 0.4f + (float)((i / 4) % W) * 1e-4f + nd(rng);
  std::vector<float> out((size_t)W * H * 4); auto be = make_cpu_backend();
  const long rss0 = rss_mb(); long maxArenaMB = 0, rssLast = rss0;
  for (int t : { 2, 3, 4, 5, 6 }) {
    KV kv; kv["quality"] = "1"; kv["lumaNR"] = "50"; kv["chromaNR"] = "50"; kv["temporal"] = std::to_string(t); kv["motion"] = "0"; kv["hasProfile"] = "1";
    float sg[15]; for (float& v : sg) v = 0.01f; kv["sigma"] = floats_to_str(sg, 15);
    RenderJob J; params_from_settings(kv, J.P); J.tileBytes = (size_t)4096 << 20; J.nFrames = 2 * t + 1; J.centerIdx = t; TilePlanInfo plan; J.planOut = &plan;
    for (int i = 0; i < J.nFrames; ++i) J.frames[i] = ImgRef{ fr[i].data(), W * 16, 0, 0, W, H };
    J.rx1 = 0; J.ry1 = 0; J.rx2 = W; J.ry2 = H; J.dst = ImgRef{ out.data(), W * 16, 0, 0, W, H };
    std::string err; bool ok = run_pipeline(*be, J, err); CHECK(ok, "render t=%d: %s", t, err.c_str());
    // 타일 계획 검사
    CHECK(plan.nFrames == 2 * t + 1 && plan.planes == 4 * (2 * t + 1) + 22, "planes=%d frames=%d", plan.planes, plan.nFrames);
    CHECK(plan.coreW * plan.tilesX >= W && plan.coreH * plan.tilesY >= H, "타일이 출력을 덮어야 함 %dx%d x %dx%d", plan.coreW, plan.coreH, plan.tilesX, plan.tilesY);
    CHECK(plan.arenaBytes <= J.tileBytes && plan.allocAttempts == 1 && plan.overlap >= 1.0, "arena=%zu attempts=%d overlap=%.2f", plan.arenaBytes, plan.allocAttempts, plan.overlap);
    maxArenaMB = std::max<long>(maxArenaMB, (long)(plan.arenaBytes >> 20)); rssLast = rss_mb();
    std::printf("temporal=%d arena=%zu MB tiles=%dx%d rss=%ld MB\n", t, plan.arenaBytes >> 20, plan.tilesX, plan.tilesY, rssLast);
  }
  if (rss0 < 0) { std::printf("SKIP memory-growth check (no /proc)\n"); return; }
  // 마지막 렌더 직후: 현재 arena(최대 크기) 하나와 캐시에 남은 최근 블록 정도만 있어야 한다. 예전 구현은 이전 단계 arena 들이 합쳐져 약 2.5배였다.
  const long grown = rssLast - rss0;
  std::printf("RSS growth over frames: %ld MB (largest arena %ld MB)\n", grown, maxArenaMB);
  CHECK(grown <= maxArenaMB * 3 / 2 + 80, "메모리가 단계마다 쌓임: growth=%ld MB, arena=%ld MB", grown, maxArenaMB);
}

int main(int argc, char** argv) {
  int W = argc > 2 ? std::atoi(argv[1]) : 640, H = argc > 2 ? std::atoi(argv[2]) : 360;
  test_freelist(); test_render_memory(W, H);
  std::printf(fails ? "nr_mem_test: %d FAILED\n" : "nr_mem_test: all passed\n", fails); return fails ? 1 : 0;
}
