// profiler_core.h - GUI 비의존 로직: 노이즈 맵, 표시용 변환, 미리보기 렌더 (CPU 엔진 사용)
#pragma once
#include "../nr_api.h"
#include "../nr_settings.h"
#include <cstdint>
namespace nr {
struct FrameF { int w = 0, h = 0; std::vector<float> rgba; };            // 위에서 아래로, RGBA float

// 셀(cell x cell)별 루마 노이즈 표준편차(처리 도메인, 0..1 풀스케일 비율). Immerkaer 라플라시안 + MAD 로 에지에 둔감.
void noise_map(const FrameF& f, int gamma, int cell, std::vector<float>& sigma, int& cw, int& ch);
// 사각형 영역 하나의 루마 노이즈 표준편차 (전/후 비교용)
float noise_sigma_rect(const FrameF& f, int gamma, int x1, int y1, int x2, int y2);
// 표시용 RGBA8 (리니어면 sRGB 근사 인코딩)
void to_display(const FrameF& f, int gamma, std::vector<uint8_t>& rgba8);
// 노이즈 맵 -> 히트맵 RGBA8 (cw x ch). vmax 가 0 이면 99퍼센타일로 자동
float heatmap(const std::vector<float>& sigma, int cw, int ch, float vmax, uint8_t alpha, std::vector<uint8_t>& rgba8);
// 미리보기: 센터 크롭 + 이웃 크롭들(시간 순, centerIdx 가 센터)로 rect 영역을 디노이즈. 좌표는 크롭 좌상단 (cropX,cropY) 기준 전역 좌표.
// 채널 노이즈 보기 (플러그인 View 의 Y / Cr / Cb Noise 와 같은 커널): src 의 rect 영역을 Y, Cr, Cb 강조 이미지(표시용 RGBA8, 글자 없음) 3장으로.
// src 좌상단의 전역 좌표가 (srcX, srcY). gain = 대비 배율(1 = 기본). 노이즈 처리 단계는 돌리지 않는다(입력 그대로를 보여 준다).
bool channel_views(const KV& settings, const FrameF& src, int srcX, int srcY, int rx1, int ry1, int rx2, int ry2, std::vector<uint8_t> out[3], std::string& err);
bool render_preview(const KV& settings, const std::vector<FrameF>& crops, int centerIdx, int cropX, int cropY,
                    int rx1, int ry1, int rx2, int ry2, FrameF& out, std::string& err);
}
