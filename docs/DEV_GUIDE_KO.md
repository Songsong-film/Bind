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

## 7. 공개 실촬영 데이터셋으로 auto_tune 점검 (내 촬영본이 없을 때)
촬영본이 준비되기 전에도 여러 카메라·ISO 에서 `auto_tune` 이 합당한지 볼 수 있도록, 공개 데이터셋 **NIND**(Natural Image Noise Dataset, Brummer & De Vleeschouwer, CVPRW 2019; Wikimedia Commons, 파일별 CC0 / CC BY 4.0 / 공개 도메인)의 (고ISO 노이즈, 저ISO 기준) 쌍으로 평가하는 도구를 두었다.
Fujifilm X-T1, Canon 500D/6D/7D/D60, Nikon Z6/D40, Panasonic GH1 의 680쌍(ISO 사다리, 정적 장면). 대용량 데이터는 저장소에 넣지 않고 스크립트로 받는다.
```
pip install numpy pyarrow opencv-python-headless
python tools/fetch_real_noise.py --out realset            # 약 470 MB 내려받아 realset/ 에 .nrpf 와 manifest.csv, ATTRIBUTION.csv 생성
g++ -O2 -std=c++17 -pthread -Isrc -o nr_real_eval tests/nr_real_eval.cpp src/nr_cpu.cpp src/nr_pipeline.cpp
./nr_real_eval realset --set val --diag --quiet           # 카메라별 / ISO별 요약. --set tune|val|all, --cam, --stride, --csv, --grid, --coef, --oracle
```
- 단일 프레임(정지 이미지) 경로만 평가한다: `analyze_cpu` → `auto_tune` → `params_from_settings` → `run_pipeline`. NIND 에는 같은 ISO 연속 프레임이 거의 없어 시간 필터(동영상 경로)는 평가할 수 없고, `auto_tune(…, hasNeighbours=true)` 계수는 합성 벤치(`nr_bench`)로만 검증한다 → 실제 연속 프레임은 위 2~4장 방법으로 촬영해 평가한다.
- 지표: `gain`(기준 대비 PSNR 개선, dB), `keep1/2/3`(대역별 신호 보존 = `<out,ref>/<in,ref>`, 1.0 = 손상 없음), `err1`, `cgain/ckeep`(색차), `est/true`(`--diag`: 자동 프로파일 σ / 실제 노이즈 σ, 1.0 = 정확). 기준 영상은 저ISO 촬영본이라 자체 노이즈가 조금 있어 절대값보다 설정끼리의 비교에 쓴다.
- 장면 이름 해시로 tune(3/4) / val(1/4) 로 나눠 같은 장면의 ISO 들이 한쪽에만 들어간다. 계수는 tune 으로 고르고 val 로 확인한다. `nr_bench` 는 `at.still.tDiv=5` 처럼 `at.` 접두로 같은 계수를 바꿔 볼 수 있다.

**2026-12 점검 결과 (val 142장, quality=1)** — `auto_tune` 변경 전 → 후
| 구분 | gain(dB) | keep1 | keep2 | keep3 | ckeep | est/true |
|---|---|---|---|---|---|---|
| 전체 | +3.25 → +2.89 | 0.804 → 0.844 | 0.889 → 0.908 | 0.944 → 0.952 | 0.729 → 0.761 | 2.03 → 1.15 |
| ISO ≤ 400 | +0.79 → +0.86 | 0.899 → 0.929 | 0.961 → 0.972 | 0.985 → 0.989 | 0.877 → 0.901 | 3.21 → 1.31 |
| ISO 401–1600 | +2.50 → +2.16 | 0.827 → 0.872 | 0.914 → 0.934 | 0.956 → 0.965 | 0.804 → 0.840 | 2.34 → 1.17 |
| ISO 1601–6400 | +3.62 → +3.11 | 0.803 → 0.848 | 0.899 → 0.921 | 0.954 → 0.963 | 0.701 → 0.737 | 1.80 → 1.13 |
| ISOH(확장) | +5.09 → +4.63 | 0.705 → 0.741 | 0.787 → 0.809 | 0.886 → 0.895 | 0.579 → 0.607 | 1.31 → 1.04 |
- 발견 1: 단일 프레임 자동 프로파일의 거친 대역 σ 가 질감에 오염되어 `auto_tune` 이 노이즈 총량을 평균 2배(저ISO 3배 이상) 크게 봤다. 렌더는 이미 `cap_coarse_sigma` 로 이 값을 제한해 쓰므로, `auto_tune` 도 같은 상한을 적용한 σ 로 판단하도록 맞췄다(동영상 경로는 프레임 간 차이 프로파일이라 그대로).
- 발견 2: 노이즈 정도 t 가 σ 2.4% 에서 포화해 ISO 800 이상이 모두 최대 강도(85/100)로 처리됐다. 실촬영 σ 는 0.5~15% 에 걸쳐 있어 단일 프레임의 t 척도를 넓혔다(`tDiv` 3 → 5: 9.6% 에서 포화). 디테일 보호는 55-15t → 70-10t.
- 효과는 "디테일 우선"쪽 이동이다: 평균 −0.2~−0.4 dB 로 노이즈 제거는 약간 줄고 keep1 +0.04. 저ISO 는 둘 다 좋아졌다. 평가 지표 `gain + 20·평균(keep1..3)` 기준으로 계수 조합들의 차이는 0.2 이내의 평탄한 구간이라(`lumaNR` 최대/최소, 색차 계수, `noiseLevel` 도 마찬가지) 그 밖의 계수는 바꾸지 않았다.
- 한계: NIND 는 정적 장면 단일 프레임이고 이미지 가운데 384x384 크롭(9블록)에서 프로파일을 추정했다. 전체 프레임·동영상·로그 촬영본은 별도 확인이 필요하다. 합성 주름 장면(`single/dark-folds`)이 낮은 σ 구간의 제거량 하한(lumaNR ≥ 43, 색차 ≥ 68)을 정하므로, 이 구간을 더 약하게 하려면 벤치 기준(평균 +9.0 dB)과 함께 다시 정해야 한다.

## 8. 실촬영 동영상으로 시간 필터 평가 (정답 프레임이 없을 때)
삼각대 정지 장면이 아니면 프레임 평균으로 정답을 만들 수 없다(움직임·밝기 변화가 평균 오차로 섞인다). 대신 두 가지 도구로 **방법끼리의 순위**를 본다. 영상·크롭은 저장소에 넣지 않는다.
```
python tools/extract_video_crops.py clip.mov --out /tmp/clip --crop face=x,y,w,h --start 0 --count 114   # ffmpeg → rimg 크롭 + frames.csv(복제 프레임 표시)
python tools/video_eval.py --dir /tmp/clip --crop face --centers 30,60,90 --cli ./bind_cli [key=value ...] # 홀드아웃(Noise2Noise)
python tools/make_clip_scene.py ...                                                                     # 광류 정렬 평균 → nr_bench 용 의사 정답 장면(rimg)
NR_BENCH_IMAGE=scene.rimg NR_BENCH_SIGMA="<bind_cli --profile auto-t 의 SIGMA15 15개>" NR_BENCH_PAN=2.6,0.7 ./nr_bench   # 클립 노이즈 합성 벤치. NR_BENCH_BOX=1 박스적분 이동, NR_BENCH_DUMP=prefix 로 결과 f32 저장
```
- `video_eval.py` 는 처리에 쓰지 않은 인접 프레임(홀드아웃)을 광류로 센터에 맞춰 출력과 비교한다. `mse_out` 의 절대 dB 는 홀드아웃 노이즈·정렬 오차가 바닥이라 작게 나오며, 설정끼리 비교에만 쓴다. `keepN`/`ratio` 는 디테일 보존/잔류 노이즈 지표다.
- `bind_cli` 는 `temporal` 을 주지 않으면 `min(ci, n-1-ci)` 를 쓰므로 센터가 마지막 프레임이면 시간 필터가 꺼진다. `video_eval.py` 는 `temporal=` 을 명시해 넘긴다. `--profile auto-t` 는 플러그인 Quick Auto Profile 과 같은 이웃 프레임 차이 프로파일, `--auto-tune` 은 `auto_tune()` 값을 적용한다.
- 24p 소스를 29.97 로 내보낸 영상은 5프레임마다 비트 동일한 복제 프레임이 있다(`frames.csv`). 복제 프레임이 평균 이득을 줄이는 영향은 홀드아웃 지표에서 작았다.
- 화소별 오프셋 탐색(`tSearch`, 기본 0): 노이즈 낀 패치 거리의 최소값으로 오프셋을 고르면 센터와 노이즈가 닮은 이웃 표본이 뽑히는 선택 편향으로 노이즈 평균이 덜 된다(정수 이동 장면에서 정지 대비 이득 -2.1 dB → -1.3 dB). 움직임은 블록 모션 벡터 후보로 따라간다. 이전 동작은 `tSearch=1|2`. 서브픽셀 보상은 실촬영·합성 모두에서 이득이 없어 넣지 않았다.
- **삼각대 고정 촬영본(정답 평가)**: `tools/static_eval.py` — 안정 구간 프레임의 이동 보정 평균(센터 창 + 여유 프레임 제외)을 정답으로 삼아 mse/dB, 대역별 오차 이득(`b1..b3dB`), 합산 keep 을 낸다. `--pan vx,vy` 는 정답을 프레임마다 움직인 장면 + 원본의 실제 노이즈(센서 고정)를 합성해 움직임 처리를 실제 노이즈로 평가한다. 평탄한 크롭의 대역별 keep 은 분모가 작아 불안정하므로 합산 keep 이나 `bNdB` 를 본다. 화면이 변하는 영역(태블릿 등)은 제외한다.
- **가이드 매칭(`tGuide`, 기본 1)**: 프레임마다 가볍게 흐린 루마(가이드, 프레임당 평면 1장)로 모션 후보/오프셋을 고르고 거리 가중치(`tgW/tgOfs/tgNW/tgBias/tgSkip`)를 더한다. 노이즈 낀 패치로 고를 때의 선택 편향과 오정렬을 줄인다. 실제 노이즈 정답(ISO 6400, 시간 필터 이웃 4장)에서 `tGuide=0` 대비 정지 +4.07 → +4.97 dB, 이동(3,1) +3.53 → +4.20 dB. 합성 클립 벤치(가우시안 대역 노이즈)에서는 평균 −0.15 dB, `nr_bench` 는 +9.46 → +9.61 dB.
- **정지 장면 격차 줄이기(1.1.0)**: 삼각대 실촬영(F-log2 ISO 6400, 센터 ±4, 크롭 5종 x 센터 4)에서 `tools/static_eval.py --ideal`(이동 보정 평균 = 이론상 한계)과 시간 필터 격차를 분석했다. 시간 필터 단독으로 모션 탐색을 끄면 +7.9 dB(이상 +8.3)인데 기본 설정은 +4.6 dB 였다. 원인 두 가지:
  1. **정지 영역의 가짜 모션 벡터**: 블록 SAD 의 노이즈가 벡터를 고르는 데 쓰여 정지 장면에서도 (화소, 이웃) 쌍의 16~21% 가 0 이 아닌 오프셋을 썼고, 센터와 노이즈가 닮은 표본이 뽑혀 평균이 덜 됐다. 0 이 아닌 벡터에 추가 비용(`meZC`/`meZF`, 단위 sig0, 기본 0.5)을 둔다. 1 로 올리면 정지는 더 좋아지지만 합성 이동(`pan/textured/white`)이 -1 dB 라 0.5 로 절충했다.
  2. **패치 거리가 노이즈 모델보다 크다**: Quick Auto Profile 의 시간 노이즈 추정이 이 영상에서 루마 약 70%, 색차 약 44% 로 낮아(평탄 셀 하위 백분위 + 합성 보정) 패치 거리가 모델의 1.3~5배로 나오고 가중치가 과하게 깎였다. 프레임 쌍마다 센터와의 3x3 패치 거리(원본/가이드) 25% 분위수를 모델값과 비교해 배율을 재고(`k_stats` 히스토그램 → `k_statfin`, info 테이블 stride 8), 시간 필터의 거리를 그 배율로 나눈다(`tScale` = 배율 상한, 기본 3, 0 = 끔). 모델이 맞는 합성 데이터에서는 배율이 1 근처다. 25% 분위수는 평탄한 화소가 정하지만 장면 전체가 움직이면 부풀 수 있어 상한을 둔다.
  - `mvSkip`(기본 1): 블록 벡터가 0 이 아닌 곳은 원본 패치 거리가 노이즈 수준이어도 오프셋 탐색을 한다. 완만한 그라디언트가 움직이면 원본 패치로는 안 보이지만 가이드로는 보인다.
  - 결과(같은 크롭·센터, 전체 파이프라인): 정지 +5.16 → +7.26 dB(이상 +8.27), 이동(3,1) +4.22 → +5.61 dB. 진짜 벡터를 넣은 오라클은 이동도 +8.2 dB 라 이동의 남은 격차는 벡터 선택(평탄 영역/큰 이동)이다. RED 이동 클립 홀드아웃 mse_out 914.6 → 866.4(-5%). 합성 벤치 평균 +9.61 유지(정지/카메라 노이즈 +0.4, 이동 흰 노이즈 -0.7). 시도했으나 효과 없던 것: 정밀 모션 탐색을 가이드(흐린 루마)에서 하기(이동 ±0.0).
  - 회귀 테스트: `tests/nr_test.cpp` 의 "static scene" 줄(모션 탐색이 정지 장면 이득을 0.3 dB 넘게 깎으면 실패).
- **자동 프로파일의 노이즈 과소 추정 고치기(로그 촬영)**: 위 결과는 크롭마다 프로파일을 잰 값이다. 플러그인처럼 **전체 프레임**에서 Quick Auto Profile 을 재면 같은 삼각대 영상(F-log2 ISO 6400)의 루마 b1 σ 가 0.37% 로, 실제(정답과의 차이) 0.73% 의 절반이었다(색차는 1/3). 원인 두 가지:
  1. 밝기별 곡선이 `σ² = a + b·L (b ≥ 0)` 선형 모델이라, 밝을수록 코드값 노이즈가 **줄어드는** 로그 영상(밝기 0.05~0.3: 0.72%, 0.5~0.6: 0.38%, 0.8 이상: 0.11%)을 그리지 못하고 평평해졌다 → 밝은 영역(태블릿 화면, 조명 받은 벽)의 작은 노이즈가 모든 셀을 모은 하위 20% 백분위를 끌어내렸다. 곡선을 8점 각각의 가까운 밝기 블록 노이즈 **가중 중앙값**(삼각 창)으로 바꿔 감소도 그리게 했다(하한 0.15).
  2. 시간 추정(이웃 프레임 차이)을 공간 추정 x1.25 로 상한을 뒀는데, 공간 추정이 같은 이유로 낮아 상한이 시간 추정을 깎았다. 시간 추정은 장면 질감이 상쇄되므로 하위 백분위 대신 **블록마다 셀 중앙값 → 블록들의 중앙값**(합성 보정 포함)을 쓰고 상한은 없앴다. 소수 블록의 움직임 잔차·저노이즈 영역은 블록 간 중앙값이 견딘다.
  - 추정 정확도: F-log2 루마 b1 0.37% → 0.69%(실제 0.73%), 색차 C1 0.036% → 0.100%(실제 0.10~0.12%). 합성 벤치의 추정은 거의 같다(움직이는 장면의 b5 만 +20~40%). 정지 이미지 경로(NIND val 142장)는 결과가 같다.
  - 자동 설정(동영상)도 조금 강하게: 루마 제거량 `40+35t`(상한 75, 이전 35+35t / 70), 시간 프레임 반경 `1+5t`(상한 4, 이전 1+3t). 전체 프레임 프로파일 기준 이 영상은 lumaNR 44 / temporal 2 → 59 / 4.
  - 결과(플러그인 흐름 = 전체 프레임 프로파일 + 자동 설정, 크롭 wall/dark/glass/cable/lamp x 센터 64/76/90/102, `static_eval.py`): 정지 +5.55 → +9.58 dB, 이동(3,1) +4.52 → +7.10 dB, 색차 +4.50 → +7.37 dB, 저주파(3단계 아래) +4.36 → +8.19 dB, 합산 keep1 0.992 → 0.990(이동 0.959 → 0.951). RED 이동 클립 홀드아웃 mse_out 1198.7 → 1188.8, 잔류 고주파 비 0.216 → 0.183. `nr_bench` +9.61 → +9.68.
  - `static_eval.py` 에 `lowdB`(3단계 아래 저주파 오차 이득)와 `cdB`(색차 오차 이득)를 추가했다. 질감·가장자리 크롭(glass/cable)의 색차와 cable 의 루마는 정답 정렬(서브픽셀) 오차가 커서 이상치(정렬 평균)도 낮게 나온다 → 평탄 크롭 위주로 본다.
