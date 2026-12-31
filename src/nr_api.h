// nr_api.h - 플러그인 <-> 엔진 경계, 백엔드 인터페이스
#pragma once
#include "nr_types.h"
#include "nr_kargs.h"
#include <string>
#include <memory>
#include <vector>
namespace nr {
// run_pipeline 이 실제로 쓴 작업 메모리 계획 (측정·로그용. RenderJob::planOut 을 지정하면 채워진다)
struct TilePlanInfo {
  int nFrames = 0;             // 입력 프레임 수 (센터 포함)
  int planes = 0;              // 타일 픽셀당 float 평면 수 (프레임 3장/개 + 작업 평면)
  int halo = 0;                // 타일 가장자리 여유(px)
  int coreW = 0, coreH = 0;    // 타일이 출력하는 영역(px)
  int tilesX = 0, tilesY = 0;  // 타일 개수
  size_t arenaBytes = 0;       // 작업 버퍼(arena) 크기 = 장치에 추가로 필요한 메모리 (입력/출력 이미지는 별도)
  size_t budgetBytes = 0;      // 적용된 타일 메모리 예산 (할당에 실패하면 줄어든다)
  int allocAttempts = 0;       // 작업 버퍼 할당 시도 횟수 (1 = 한 번에 성공)
  double overlap = 1.0;        // 헤일로까지 포함해 처리한 픽셀 수 / 출력 픽셀 수 (1.0 이 이상적, 클수록 중복 계산)
};

struct RenderJob {
  ImgRef frames[kMaxFrames];   // data==nullptr 이면 해당 프레임 없음
  int nFrames = 0, centerIdx = 0;
  ImgRef dst;
  int rx1 = 0, ry1 = 0, rx2 = 0, ry2 = 0;   // 렌더 윈도우 (이미지 좌표)
  Params P;
  size_t tileBytes = (size_t)1536 << 20;     // 타일당 작업 메모리 상한
  bool fullTile = false;                     // 검사용: 단계마다 필요한 범위만 계산하지 않고 타일 전체를 계산한다 (결과는 같아야 한다: tests/nr_region_test.cpp)
  TilePlanInfo* planOut = nullptr;           // 지정하면 렌더가 쓴 타일 계획을 돌려준다
};

// 연산 백엔드. 모든 백엔드가 nr_kernels.h 의 동일한 커널을 실행한다.
class Backend {
public:
  virtual ~Backend() {}
  virtual const char* name() const = 0;
  virtual void* alloc(size_t floats) = 0;            // 디바이스(또는 호스트) 작업 버퍼. 실패 시 nullptr
  virtual void release(void* p) = 0;                 // 큐에 남은 작업이 끝난 뒤 재사용되도록 백엔드가 순서를 보장한다
  virtual void upload(void* buf, size_t offset, const float* src, size_t floats) = 0;   // 호스트 -> 작업 버퍼 복사, launch 와 같은 순서로 실행. src 는 finish 뒤까지 살아 있어야 한다(상수 표)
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
struct ProfileInfo { bool temporal = false, tripod = false; float moved = -1, still = 0; int blocks = 0; float spatialTotal = 0, temporalTotal = 0; float curveC[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }; };   // curveC: 색차 노이즈의 밝기 곡선 (0 = 없음), tripod, moved, still: tripod_cpu 의 결과
bool analyze_cpu(const ImgRef& hostImg, int gammaMode, float sigmaOut[3][kBands], float curveOut[8], std::string& err, const int* roi = nullptr, std::vector<int>* usedBlocks = nullptr,
                 const ImgRef* neighbors = nullptr, int nNeighbors = 0, ProfileInfo* info = nullptr);
// 고정 촬영인지: 무늬가 있는 블록 대부분이 이웃 프레임(가까운 순, 최대 4장)에서 거의 0 화소 이동했는가. 판단할 무늬가 모자라거나 같은 프레임의 복사본이면 false.
// moved: 이동량의 중앙값(px, -1 = 판단 못 함), still: 멈춘 블록의 비율, drift: 첫 이웃까지의 이동 (x, y). 이웃 프레임이 일부 영역만 담고 있으면 그 영역만 본다
bool tripod_cpu(const ImgRef& hostImg, int gammaMode, const ImgRef* neighbors, int nNeighbors, float* moved = nullptr, float* still = nullptr, float* drift = nullptr);
// 노이즈가 가장 많은 지점: 질감이 섞이지 않은 영역 중 루마 + 색차 노이즈 총량(sigma)이 가장 큰 곳 (이미지 좌표). nb: 이웃 프레임 1장(같은 크기)을 주면 질감이 아닌지 확인한다.
struct NoiseSpot { int x1 = 0, y1 = 0, x2 = 0, y2 = 0; float sigma = 0; bool clean = false, temporal = false; };   // clean: 질감이 섞이지 않은 영역, temporal: 이웃 프레임과의 차이로 잰 값
// floor > 0 (nb 필요): 질감이 섞이지 않고 이 값보다 큰 지점만 찾는다. 없으면 false 이고, out.temporal 은 이웃 프레임으로 확인을 마쳤는지(복제 프레임이 아닌지)를 알려 준다.
bool find_noisiest_cpu(const ImgRef& hostImg, int gammaMode, const ImgRef* nb, NoiseSpot& out, float floor = 0.f);
// 그 지점의 노이즈로 프로파일을 만든다. 다른 밝기의 노이즈 양은 프레임 전체에서 잰 값을 유지한다.
bool analyze_spot_cpu(const ImgRef& hostImg, int gammaMode, const NoiseSpot& spot, float sigmaOut[3][kBands], float curveOut[8], std::string& err, std::vector<int>* usedBlocks = nullptr,
                      const ImgRef* neighbors = nullptr, int nNeighbors = 0, ProfileInfo* info = nullptr);
}
