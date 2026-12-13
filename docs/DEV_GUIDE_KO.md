# Bind 개발·평가 가이드 (모든 카메라 대응이 목표)

핵심 아이디어: **카메라마다 노이즈가 다르므로, 카메라별 실측 데이터로 같은 절차를 반복해 측정하고 개선**한다.
Resolve를 거치지 않는 독립 도구(`bind_cli`)로 빠르게 반복하고, Resolve는 마지막 통합 확인에만 쓴다.

```
[촬영: 정답 있는 데이터]  →  evaluate.py  →  수치(ΔPSNR, 디테일 보존율, 노이즈 잔류) + 비교 이미지
                              ↑                                      ↓
                  bind_cli (CPU / CUDA / OpenCL)           Claude에게 결과 전달 → 알고리즘 수정 → 새 빌드
                              └────────────── GitHub Actions 가 자동 빌드 ───────────┘
```

## 0. 준비물 받기
1. `bind_cli` 는 Actions 결과물로 올리지 않는다(CI 는 컴파일 확인만). 직접 빌드: `cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release --target bind_cli` → `build/Release/bind_cli.exe`(Windows) 또는 `build/bind_cli`(macOS/Linux). 평가 스크립트는 저장소의 `tools/*.py`.
2. Python 3.9+ 와 `pip install numpy opencv-python` (EXR까지 쓰려면 opencv-python, 아니면 pillow/imageio도 가능)
3. 설치 프로그램(`Bind-Setup-*.exe`)으로 플러그인을 설치 (Resolve 통합 확인용)

**동작 확인(촬영 전 dry-run)**
```
python make_synthetic_dataset.py ds --size 1920x1080 --frames 30
python evaluate.py --dataset ds --cli bind_cli.exe --backend cuda quality=1
```
`ΔPSNR`이 +5 dB 이상 나오고 오류가 없으면 도구가 정상이다.

## 1. GPU가 CPU와 같은 결과를 내는지 / 얼마나 빠른지 (가장 먼저, 5분)
CUDA·OpenCL 코드는 아직 실제 GPU에서 검증되지 않았다. 이 단계가 첫 관문이다.
```
python convert.py to-rimg frame0.png f0.rimg      (연속 프레임 5장을 같은 방식으로 f1..f4)
bind_cli.exe --frames f0.rimg,f1.rimg,f2.rimg,f3.rimg,f4.rimg --center-index 2 --out out.rimg ^
                --backend cuda --compare cpu --iters 5 --profile auto quality=1
```
출력 예와 읽는 법
- `COMPARE cuda vs cpu: max_abs_diff=0.0000xx ... OK` → GPU 결과가 CPU와 같다. `MISMATCH`면 **GPU 커널 버그**이니 이 출력 전체를 보내달라.
- `TIME ... avg_ms=... mpix_per_s=...` → 프레임당 시간. 4K(8.3 Mpix)·8K(33 Mpix) 파일로 각각 재서 비교한다.
- OpenCL: `--backend opencl` (여러 GPU면 환경변수 `BIND_CL_INDEX=1` 로 장치 선택).
- Metal (macOS): `--backend metal` (여러 GPU면 `BIND_MTL_INDEX=1`). 예: `./bind_cli ... --backend metal --compare cpu --iters 5`
- 오류가 나면 메시지(예: `OpenCL build failed: ...` 컴파일러 로그)를 그대로 전달.

**8K 성능·메모리 측정**: 위 `TIME` 줄 외에 `PLAN`(타일 계획, 장치 메모리 추정), `MEM`/`CUDA_MEM`/`METAL_MEM`(메모리 사용량) 줄이 나오고, `tileMB=1024` 처럼 플러그인의 Tile Memory 를 지정할 수 있다. 8K 측정 절차와 CPU 기준값은 [PERF_8K_KO.md](PERF_8K_KO.md) 참고.
`COMPARE` 판정: 모든 값의 차이가 2e-3 미만이면 OK. 큰 이미지에서는 부동소수 반올림으로 고립된 픽셀 몇 개가 어긋날 수 있어서, 2e-3 이상인 값이 전체의 0.001% 이하이고 최대 0.05 미만이면 OK 로 본다(`outliers=` 출력).

### CI 자동 검증과 CUDA 수동 검증
- **OpenCL**: GitHub Actions 의 `opencl-parity` 잡이 pocl(CPU 기반 OpenCL 구현)로 `bind_cli --backend opencl --compare cpu` 를 매번 실행한다(영상 5프레임 + 정지 1프레임). 커널 로직 오류는 여기서 잡힌다. 실제 GPU 드라이버 차이(부동소수 정밀도 등)는 위 방법으로 사용자 PC 에서 따로 확인해야 한다. GPU 가 없는 PC 에서 CPU 구현으로 돌리려면 `BIND_CL_TYPE=cpu`(또는 `all`).
- **CUDA**: CI 에 NVIDIA GPU 가 없어 자동 검증이 불가능하다. NVIDIA GPU PC 에서 다음을 한 번 실행해 결과(`COMPARE`, `TIME` 줄)를 보내 달라.
  1. `python tools/make_parity_frames.py frames --size 1920x1080` (numpy 필요, 합성 프레임 5장 생성) 또는 위의 실제 프레임 사용
  2. `bind_cli.exe --frames frames/f0.rimg,frames/f1.rimg,frames/f2.rimg,frames/f3.rimg,frames/f4.rimg --center-index 2 --out out.rimg --backend cuda --compare cpu --iters 5 --profile auto quality=1`
  3. `COMPARE cuda vs cpu: ... OK` 이면 통과. CUDA 는 `--use_fast_math` 로 빌드되어 OpenCL 보다 오차가 클 수 있으며, `MISMATCH`(최대 오차 2e-3 이상)면 출력 전체를 전달.

## 2. 정답 있는 데이터 촬영 (카메라별, 화질 개선의 핵심)
정지 장면을 연속 촬영해 평균내면 노이즈가 거의 없는 **정답**이 된다 (프레임 M장이면 노이즈 1/√M).

**촬영 규칙**
- 삼각대 고정, 정지 장면(사람/움직이는 물체 없음, 깜빡이는 조명 없음 — LED 플리커 주의).
- 노출·초점·화이트밸런스 **수동 고정**, 같은 설정으로 **영상 클립 2~3초(60장 이상)** 촬영.
- 장면 구성: 어두운 영역(무대 커튼처럼 저대비 주름), 중간 톤 질감(옷감·나뭇잎·피부 대신 인형/종이), 평탄한 면(벽·하늘), 선명한 에지(문자·격자)가 한 화면에 모두 있게.
- **같은 장면을 ISO 사다리로**: 기본 ISO, 중간, 고감도(그 카메라가 실제로 쓰는 범위), 가능하면 저조도 한 장면 추가.
- **카메라 설정 조합별로**: RAW/ProRes/H.264·H.265, Log(S-Log3, C-Log, V-Log, LogC 등) vs Rec.709. 코덱 압축이 노이즈 모양을 바꾸므로 사용하는 코덱을 그대로 쓴다.

**Resolve에서 프레임 추출 (노이즈 제거·그레이딩 없이)**
- 클립을 타임라인에 올리고 모든 노드/효과/NR을 끈다 → Deliver 페이지 → 포맷 **TIFF 또는 PNG, 16-bit**, 해상도는 소스 그대로, 시퀀스로 출력.
- 색 공간은 소스 그대로 유지(Log 클립은 변환하지 않음). 리니어로 처리하려면 `gamma=1` 로 평가.

**폴더 구조** (장면 하나 = 폴더 하나, 이름에 조건을 넣는다)
```
dataset/
  sonyA7S3_ISO12800_slog3_hevc/   frame_0000.tif ... frame_0059.tif
  canonR5_ISO6400_craw_rec709/    ...
```

## 3. 평가 실행과 튜닝
```
python evaluate.py --dataset dataset --cli bind_cli.exe --backend cuda --out results quality=1 lumaNR=80 chromaNR=100 detail=50
```
- 앞 5장이 테스트 프레임(가운데가 센터), 나머지 평균이 정답. 4K 이상이면 `--crop 1000,500,1920,1080` 으로 일부만 평가하면 빠르다.
- **읽는 법**: `ΔPSNR`↑ 노이즈가 지워짐 / `keep`(1.0=디테일 손상 없음) 낮을수록 뭉개짐 / `err`(낮을수록 노이즈 잔류 적음). `--`는 그 대역에 정답 신호가 거의 없어 판단 불가.
- `results/<장면>_strip.png`: 노이즈 | 결과 | 정답을 100%로 나란히 본다. **수치보다 이 이미지를 꼭 확인** (뭉개짐은 눈으로 가장 잘 보인다).
- 설정을 바꿔 가며(`detail`, `lumaNR`, `noiseLevel`, `quality`) 비교. 카메라마다 최적값이 다르면 그것이 알고리즘 개선 대상이다.
- **핸드헬드·움직이는 장면(정답 없음)**: `--no-reference` — 입력 대비 대역별 에너지 비율만 낸다. 노이즈 대역(b1~b2)은 줄고 큰 구조(b3~)는 1에 가까워야 한다. 움직이는 장면은 strip 이미지로 고스트·뭉개짐을 확인.
- `--profile none|FILE` 로 자동 프로파일 대신 고정 프로파일을 쓸 수 있다 (`--save-profile p.txt` 로 저장).

## 4. Claude에게 무엇을 보내면 되나
- `results/results.csv` 와 `*_strip.png` (몇 장), 그리고 사용한 명령줄
- 어느 카메라/ISO/코덱에서 문제가 나는지(예: "S-Log3 ISO 12800 어두운 배경에서 주름이 지워짐")
- GPU 오류 출력 전체, `bind.log` (아래 5번)
- 프라이버시: 크롭한 이미지만 보내도 충분하다.
→ Claude가 원인(프로파일 오염, 상관된 노이즈, 코덱 아티팩트 등)을 분석해 알고리즘을 고치고, push하면 Actions가 새 도구/설치 프로그램을 만든다.

## 5. Resolve 통합 확인 (마지막 단계)
1. 설치 프로그램으로 플러그인 설치 → Resolve 재시작 (**플러그인은 시작 시에만 로드**).
2. Color 페이지 → OpenFX → Denoise → Bind. Resolve의 GPU 처리 모드(Preferences > Memory and GPU)에 따라 CUDA/OpenCL 사용.
3. **로그 확인**: `C:\Users\Public\Bind\bind.log` — `backend: CUDA` 한 줄과 렌더 시간이 기록된다(30프레임마다 + 오류 시). `backend: CPU` 가 찍히면 GPU 모드로 호출되지 않은 것이다.
4. 프로파일러 창: *Open Noise Profiler...* → 조정 → *Apply* (플러그인에 자동 적용).

**Claude Code + Resolve 스크립팅 MCP로 자동화(선택)**
- Claude Code를 내 PC에서 실행하고, 커뮤니티 MCP(`davinci-resolve-mcp` 등)를 등록하면 렌더/스틸 내보내기까지 자동화할 수 있다. **Resolve Studio 필요**.
- 루프 예: 빌드 → 설치 → Resolve 재시작 → 테스트 클립 렌더 → 결과 PNG 분석 → 수정. OFX 노드 추가·파라미터 설정은 스크립팅 API로 제한적이라, 플러그인을 적용해 둔 프로젝트/DRX를 미리 만들어 두고 쓴다.
- 커뮤니티 서버는 코드를 확인하고 테스트 프로젝트에서 먼저 쓴다.

## 6. '모든 카메라 대응'을 위한 진행 순서
1. (1단계) GPU 일치/속도 확인 → 문제 있으면 고친다.
2. 카메라 한 대부터 2번~3번을 한 바퀴 돈다(ISO 사다리 + 코덱 조합). 결과를 보내 알고리즘을 개선한다.
3. 다른 카메라/코덱으로 확장하며 회귀 확인: 한 카메라를 개선하다가 다른 카메라가 나빠지지 않는지 같은 명령으로 전체 데이터셋을 재평가한다.
4. 카메라마다 노이즈 특성이 크게 다르면(예: 강한 색 노이즈, H.264 블록 노이즈) 해당 유형을 알고리즘에 반영.
5. 안정되면 프리셋(카메라/ISO별 설정)과 프로파일 저장·불러오기를 추가.
