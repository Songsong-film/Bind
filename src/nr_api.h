// nr_api.h - 플러그인 <-> 엔진 경계, 백엔드 인터페이스
#pragma once
#include "nr_types.h"
#include "nr_kargs.h"
#include <string>
#include <memory>
#include <vector>
namespace nr {
struct RenderJob {
  ImgRef frames[kMaxFrames];   // data==nullptr 이면 해당 프레임 없음
  int nFrames = 0, centerIdx = 0;
  ImgRef dst;
  int rx1 = 0, ry1 = 0, rx2 = 0, ry2 = 0;   // 렌더 윈도우 (이미지 좌표)
  Params P;
  size_t tileBytes = (size_t)1536 << 20;     // 타일당 작업 메모리 상한
};

// 연산 백엔드. 모든 백엔드가 nr_kernels.h 의 동일한 커널을 실행한다.
class Backend {
public:
  virtual ~Backend() {}
  virtual const char* name() const = 0;
  virtual void* alloc(size_t floats) = 0;            // 디바이스(또는 호스트) 작업 버퍼. 실패 시 nullptr
  virtual void release(void* p) = 0;                 // 큐에 남은 작업이 끝난 뒤 재사용되도록 백엔드가 순서를 보장한다
  virtual void launch(int kernelId, int w, int h, KArgs& a, void* arena, void* srcC, void* srcF, void* dst) = 0;
  // 제출한 작업을 마무리한다. 실행/제출 오류가 있었으면 false 와 메시지를 돌려준다.
  // (호스트가 CUDA 스트림을 넘겨준 경우 OFX 규약대로 기다리지 않고 제출 오류만 검사한다)
  virtual bool finish(std::string& err) = 0;
  virtual size_t maxAllocBytes() const { return (size_t)6 << 30; }
  virtual void trim() {}                             // 캐시된 작업 버퍼 반환 (할당 실패 후 재시도 전에 호출)
};

// 반환값이 false 이고 outOfMemory 가 true 면 작업 메모리 부족 (호스트에 GPU OOM 으로 알려 재시도/폴백하게 한다)
bool run_pipeline(Backend& be, const RenderJob& j, std::string& err, bool* outOfMemory = nullptr);

// 백엔드 팩토리
std::unique_ptr<Backend> make_cpu_backend();
#ifdef NR_HAVE_CUDA
std::unique_ptr<Backend> make_cuda_backend(void* cudaStream, std::string& err);
#endif
#ifdef NR_HAVE_OPENCL
std::unique_ptr<Backend> make_opencl_backend(void* clCommandQueue, std::string& err);
#endif
#ifdef NR_HAVE_METAL
std::unique_ptr<Backend> make_metal_backend(void* mtlCommandQueue, std::string& err);
#endif

// Auto Profile: 평탄 영역 자동 탐색 + 밴드별 노이즈 측정. 호스트 메모리 이미지 전용(CPU에서 1회 실행되는 분석).
// roi: nullptr이면 전체 프레임, 아니면 {x1,y1,x2,y2} (이미지 좌표, 최소 128x128). curveOut: 밝기(루마 0..1, 8점)별 노이즈 배율(중앙값=1)
// usedBlocks: 프로파일에 쓰인 128x128 블록 좌상단 (x,y) 쌍들.
// neighbors: 이웃 프레임(같은 크기, 호스트 메모리)을 주면 프레임 간 차이로 노이즈를 측정한다(질감/구조에 오염되지 않음. 권장).
struct ProfileInfo { bool temporal = false; int blocks = 0; float spatialTotal = 0, temporalTotal = 0; };
bool analyze_cpu(const ImgRef& hostImg, int gammaMode, float sigmaOut[3][kBands], float curveOut[8], std::string& err, const int* roi = nullptr, std::vector<int>* usedBlocks = nullptr,
                 const ImgRef* neighbors = nullptr, int nNeighbors = 0, ProfileInfo* info = nullptr);
}
