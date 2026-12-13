// nr_bufcache.h - 백엔드 공용: 사용이 끝난 큰 작업 버퍼(arena)를 다음 프레임에 재사용하기 위한 캐시 정책 (장치 API 없는 순수 로직)
//  - 크기가 맞는 버퍼(요청 이상, 25% 이내)만 재사용한다.
//  - 맞는 버퍼가 없으면(설정이 바뀌어 arena 크기가 달라짐) 남은 캐시를 모두 돌려준 뒤 새로 할당한다.
//    예전에는 다른 크기의 버퍼가 최대 4개까지 계속 남아, Temporal Frames 같은 값을 바꿀 때마다 메모리가 늘어났다
//    (1080p 에서 temporal 2->6 을 차례로 렌더하면 호스트 메모리가 0.8 GB -> 2.5 GB, 8K 에서는 GB 단위로 더 큼).
//  - 캐시에 남는 총량은 kCacheMaxBytes, 개수는 kCacheMaxBlocks 이하. 넘치면 오래된 것부터 돌려준다 (가장 최근 것은 항상 유지).
#pragma once
#include <cstddef>
#include <vector>
namespace nr {
constexpr size_t kCacheMaxBlocks = 4;
constexpr size_t kCacheMaxBytes = (size_t)3 << 30;
template <class H> class FreeList {
public:
  bool take(size_t bytes, H& out) {
    int best = -1;
    for (size_t i = 0; i < v_.size(); ++i)
      if (v_[i].bytes >= bytes && v_[i].bytes <= bytes + bytes / 4 && (best < 0 || v_[i].bytes < v_[(size_t)best].bytes)) best = (int)i;
    if (best < 0) return false;
    out = v_[(size_t)best].h; v_.erase(v_.begin() + best); return true;
  }
  template <class Del> void put(H h, size_t bytes, Del del) {
    v_.push_back({ h, bytes });
    size_t total = 0; for (auto& e : v_) total += e.bytes;
    while (v_.size() > 1 && (v_.size() > kCacheMaxBlocks || total > kCacheMaxBytes)) { total -= v_.front().bytes; del(v_.front().h); v_.erase(v_.begin()); }
  }
  template <class Del> void clear(Del del) { for (auto& e : v_) del(e.h); v_.clear(); }
  size_t count() const { return v_.size(); }
  size_t bytes() const { size_t t = 0; for (auto& e : v_) t += e.bytes; return t; }
private:
  struct E { H h; size_t bytes; };
  std::vector<E> v_;
};
}  // namespace nr
