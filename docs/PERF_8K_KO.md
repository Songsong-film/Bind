# 8K 성능과 메모리 (측정 결과 + GPU PC 에서 재는 법)

고정 요구사항: **8K(7680×4320) 처리**, CUDA / OpenCL / Metal / CPU. 이 문서는 (1) 개발 환경에서 잴 수 있는 것(CPU, pocl OpenCL)을 8K 로 측정한 결과,
(2) 거기서 계산한 GPU 메모리 사용량, (3) 사용자 GPU PC 에서 같은 측정을 하는 절차를 담는다. **GPU 속도는 아직 실측하지 못했다** (개발 환경에 GPU 가 없음).

## 1. 메모리가 어떻게 쓰이는가

렌더 한 번에 장치(또는 CPU 경로의 호스트)에 올라가는 것은 세 가지다.

| 항목 | 크기 | 누가 잡나 |
|---|---|---|
| 입력 프레임 | 프레임 수 × W×H×16 B (float RGBA) | 호스트(Resolve) |
| 출력 프레임 | W×H×16 B | 호스트(Resolve) |
| 작업 버퍼(arena) | 타일 픽셀 × planes × 4 B, 상한 = **Tile Memory(tileMB)** | 플러그인 |

- 프레임 수 = 2×Temporal+1 (Temporal 0 이면 1장). **8K 한 프레임이 506 MiB** 라서 Temporal 을 올리면 입력 프레임이 메모리를 지배한다. Tile Memory 를 줄여도 이 부분은 줄지 않는다.
- planes = 4×프레임 수 + 22 (프레임 평면 3 + 시간 필터 가이드 1 = 프레임당 4장, 작업 평면 19, 2단계 위너 3). `tGuide=0` 이면 3×프레임 수 + 22. 타일 픽셀 = (코어 폭 + 2·halo + 32) × (코어 높이 + 2·halo + 32).
- halo 는 설정에 따라 105~165 px (Quality 1, Temporal 2, Motion 16 이면 130). 타일 가장자리를 이만큼 더 계산하므로 8K 에서도 **중복 계산이 16~40%** 있다(아래 overlap).
- (2026-12-26 정정) 아래 문장은 당시 엔진의 측정이다. 지금은 움직임 찾기가 타일 단위 정보(지배 모션, 블록 벡터 모으기)를 써서 Tile Memory 를 바꾸면 결과가 조금 달라진다(움직이는 4K 영상에서 1536 대 3072 MB 의 차이 PSNR 50.5 dB. 이번 속도 개선 전에도 같다).
- 타일을 어떻게 나누든 **출력은 비트 단위로 같다**(8K 에서 tileMB 512 / 1536 / 4096 의 결과 파일이 동일함을 확인). 그래서 Tile Memory 는 속도와 VRAM 의 교환일 뿐 화질에 영향이 없다.

### 8K 장치 메모리 추정 (Quality 1, Motion 16, tileMB 1536)

| Temporal | 프레임 수 | 입력+출력 | 작업 버퍼 | 합계(대략) |
|---|---|---|---|---|
| 0 (정지 이미지) | 1 | 1.0 GB | 1.0 GB | **2.0 GB** |
| 1 | 3 | 2.0 GB | 1.3 GB | **3.4 GB** |
| 2 | 5 | 3.0 GB | 1.5 GB | **4.6 GB** (CPU 실측: 호스트 피크 4.4 GB) |
| 3 | 7 | 4.0 GB | 1.5 GB | 5.6 GB |
| 4 | 9 | 4.9 GB | 1.5 GB | **6.6 GB** (CPU 실측 6.4 GB) |
| 6 | 13 | 6.9 GB | 1.5 GB | 8.6 GB |

Resolve 자신이 쓰는 메모리(타임라인 캐시, 다른 노드, 같은 프레임의 변환 사본)는 포함하지 않았다. **VRAM 8 GB 급 GPU 에서 8K 는 Temporal 2 이하가 안전선**으로 보인다 (실측 필요: 아래 4장).
자동 설정(Quick Auto Profile)은 Temporal 을 최대 4 까지 고르므로, 8K 에서 VRAM 이 빠듯하면 직접 낮추는 편이 좋다.

작업 버퍼가 부족하면 플러그인은 렌더를 실패시키지 않고 타일 예산을 절반씩 줄여 최대 8번 다시 시도하며(느려질 뿐), 그래도 안 되면 호스트에 GPU OOM 으로 알린다.

## 2. 8K CPU 측정 결과

환경: 4 vCPU Xeon 2.1 GHz, RAM 16 GB, `bind_cli --backend cpu`, 합성 프레임(`tools/make_parity_frames.py`, 정지 장면 + 독립 노이즈), `--profile auto`.
정지 장면이라 모션 탐색 비용이 작아서, **움직임이 많은 실제 영상은 더 느릴 수 있다.**

| 설정 | 프레임 | 시간 | 처리량 | 타일 (코어 폭×높이, 개수) | overlap | 작업 버퍼 | 호스트 피크 |
|---|---|---|---|---|---|---|---|
| Quality 0 (Fast), Temporal 2 | 5 | 21.3 s | 1.6 Mpix/s | 2048×4320, 4×1 | 1.20 | 1.5 GB | 4.4 GB |
| **Quality 1 (Balanced), Temporal 2** (기본) | 5 | **49.1 s** | 0.7 Mpix/s | 2048×4320, 4×1 | 1.20 | 1.5 GB | 4.4 GB |
| Quality 2 (High), Temporal 2 | 5 | 97.8 s | 0.3 Mpix/s | 2048×4246, 4×2 | 1.31 | 1.5 GB | 4.4 GB |
| Quality 1, Temporal 4 | 9 | 63.0 s | 0.5 Mpix/s | 2048×3219, 4×2 | 1.27 | 1.5 GB | 6.4 GB |
| Quality 1, 정지 이미지(Temporal 0) | 1 | 35.1 s | 0.9 Mpix/s | 2048×4320, 4×1 | 1.16 | 1.0 GB | 1.9 GB |
| Quality 1, Temporal 2, tileMB **512** | 5 | 58.7 s | 0.6 Mpix/s | 2048×1258, 4×4 | 1.41 | 0.5 GB | 3.5 GB |
| Quality 1, Temporal 2, tileMB **4096** | 5 | 46.8 s | 0.7 Mpix/s | 2048×4320, 4×1 | 1.20 | 1.5 GB | 4.4 GB |

- 비교용 1280×720 (같은 설정) 은 약 2 s. 화소 수가 36배인데 시간은 약 25배: 작은 이미지는 halo 중복(overlap 1.64)이 커서 화소당 비용이 더 크다.
- **Tile Memory 를 512 MB 로 줄이면 시간이 약 20% 늘고**(overlap 1.20 → 1.41), 4096 MB 로 늘려도 이득이 없다(타일이 이미 4×1). 기본값 1536 MB 가 8K 에서 합리적이다.
- Quality 0:1:2 의 시간 비는 약 1 : 2.3 : 4.6.
- 호스트 피크 = 입력 프레임 + 출력 + 작업 버퍼 (표의 합계 공식과 일치).

### 커널별 비중 (CPU, 1280×720, Temporal 2)

| 커널 | Quality 1 | Quality 2 |
|---|---|---|
| NLM (공간 비국소 평균) | **51%** | **68%** |
| 시간 필터 | 15.5% | 12% |
| 모션 탐색(정밀+거친) | 11% | 6% |
| 웨이블릿 수축 + 2단계 위너 | 13.5% | 9.5% |
| 블러/구조/로드/기타 | 9% | 5% |

NLM 이 절반 이상을 차지한다. GPU 에서도 가장 큰 비중일 가능성이 높으니, GPU 시간을 더 줄이려면 NLM 커널(공유 메모리 타일링, 탐색 창 재사용)이 첫 번째 대상이다 — 이번 작업 범위에서는 건드리지 않았다.

### OpenCL (pocl, CPU 구현) 8K

8K 에서도 OpenCL 경로가 끝까지 동작한다(Quality 1, 57 s). CPU 결과와의 차이: 평균 2e-8, 최대 0.0095 이고, **3300만 픽셀 중 9개**만 2e-3 을 넘는다(임계값 근처의 부동소수 반올림으로 분기가 갈리는 고립된 픽셀).
이 차이는 이번 변경 전(main)에도 똑같이 나온다. 그래서 `bind_cli --compare` 의 판정을 바꿨다: 2e-3 이상인 값이 전체의 0.001% 이하이고 최대 0.05 미만이면 OK, 그 이상이면 MISMATCH(타일 이음매나 커널 오류는 훨씬 많은 픽셀을 어긋나게 하므로 여전히 잡힌다). `outliers=` 개수도 출력한다.

## 3. 이번에 고친 것: 작업 버퍼 캐시가 크기별로 쌓이던 문제

백엔드(CPU / OpenCL / Metal)는 다음 프레임에서 재사용하려고 다 쓴 작업 버퍼를 최대 4개까지 보관했는데, **크기가 다른 버퍼도 그대로 남아** 있었다.
Temporal Frames, Quality, 해상도, Tile Memory 를 바꾸면 작업 버퍼 크기가 달라지므로(예: Temporal 슬라이더를 2→3→4 로 조절) 이전 크기의 버퍼가 계속 쌓였다.
측정(CPU, 1080p, 같은 프로세스에서 Temporal 2→3→4→5→6 순서로 렌더): 호스트 메모리 **0.8 GB → 2.5 GB**. 8K 에서는 버퍼 하나가 1.5 GB 이니 GB 단위로 더 커진다 (OpenCL/Metal 은 VRAM).

수정(`src/nr_bufcache.h`, 세 백엔드 공용):
- 크기가 맞는 버퍼가 없으면, 남은 캐시를 모두 돌려준 뒤 새로 할당한다 (피크가 "사용 중인 버퍼 하나"로 유지됨).
- 캐시에 남기는 양은 최대 4개·3 GB, 넘치면 오래된 것부터 돌려준다 (예전에는 작은 것부터 버렸다).
- 같은 크기로 반복 렌더하는 일반적인 경우(재생, 렌더)는 이전과 똑같이 버퍼를 재사용한다.
- 같은 시퀀스에서 호스트 메모리: 0.8 GB → 1.07 GB (이전 2.5 GB). 출력 화질은 비트 단위로 동일.
- CUDA 는 스트림 순서 메모리 풀(해제 임계값 3 GB)을 쓰고 풀이 크기 조각을 스스로 관리하므로 바꾸지 않았다.
- `tests/nr_mem_test.cpp` 가 이 정책(FreeList 단위 검사)과 "Temporal 을 올려도 메모리가 쌓이지 않음"을 CI 에서 검사한다.

## 4. 사용자 GPU PC 에서 8K 를 재는 법

`bind_cli` 에 다음이 추가되었다.
- `tileMB=N` : 플러그인의 Tile Memory 와 같은 값 (기본 1536).
- `PLAN` 줄: 실제로 쓴 타일 계획 (타일 개수, halo, planes, overlap, 작업 버퍼 MB, 입력+출력 MB, `est_device_mb` = 장치 메모리 추정).
- `MEM` 줄: 이 프로세스의 호스트 최대 메모리.
- `CUDA_MEM` / `METAL_MEM` 줄: GPU 에서 실제로 쓴 메모리 (CUDA: 실행 전후 빈 메모리 차이, Metal: 프로세스가 할당한 총량). OpenCL 은 `OPENCL memory:` 줄에 장치 전체 메모리와 한 번에 잡을 수 있는 최대 크기를 출력하고, 사용량은 작업 관리자(성능 → GPU 전용 메모리) 또는 `nvidia-smi` 로 본다.

**준비** (Python 3.9+, numpy; 프레임 생성에 RAM 2.5 GB 정도 필요)
```
python tools/make_parity_frames.py frames8k --size 7680x4320
```
파일 5개(각 253 MiB)가 생긴다. 실제 8K 프레임(`tools/convert.py to-rimg`)을 쓰면 더 정확하다.

**1) 기본 설정: 속도 + 메모리 + CPU 와 일치 여부** (Windows 예. 다른 프로그램, 특히 Resolve 는 끄고 실행)
```
bind_cli.exe --frames frames8k/f0.rimg,frames8k/f1.rimg,frames8k/f2.rimg,frames8k/f3.rimg,frames8k/f4.rimg --center-index 2 --out out8k.rimg ^
             --backend cuda --compare cpu --iters 3 --profile auto quality=1
```
`--compare cpu` 는 CPU 로 한 번 더 계산하므로 1~2분 더 걸린다 (처음 확인할 때만).
확인할 줄: `TIME`(avg_ms, 5프레임 8K 1장 시간), `PLAN`(est_device_mb 와 `CUDA_MEM used_by_run_mb` 가 비슷해야 함), `COMPARE ... OK`.

**2) Tile Memory 에 따른 속도/VRAM** (PowerShell)
```
foreach ($t in 256,512,1024,1536,3072) { bind_cli.exe --frames ... --center-index 2 --out out8k.rimg --backend cuda --iters 3 --profile auto quality=1 "tileMB=$t" | Select-String "TIME|PLAN|CUDA_MEM" }
```

**3) Temporal / Quality 에 따른 VRAM**: 프레임 목록을 9장으로 늘려(`f0,f1,f2,f3,f4,f0,f1,f2,f3`) `--center-index 4` 로 Temporal 4 를 재고, `quality=0|1|2` 도 바꿔 본다. `GPU out of memory` 가 나오는 가장 작은 조합이 그 GPU 의 8K 한계다.

**보내줄 것**: GPU 이름과 VRAM, 위 명령의 출력 전체(`OPENCL/CUDA device`, `PLAN`, `TIME`, `*_MEM`, `COMPARE` 줄). OpenCL 은 `--backend opencl`(여러 GPU 면 `BIND_CL_INDEX`), Metal 은 `--backend metal` 로 같은 절차를 쓴다.

해석 기준:
- `COMPARE` 가 `MISMATCH` 면 GPU 커널 문제일 수 있으니 출력 전체를 보내달라. `outliers` 가 1~수십 개이고 OK 면 정상 범위의 반올림 차이다.
- `alloc_attempts` 가 1보다 크면 VRAM 이 부족해 타일 예산을 줄여 가며 재시도했다는 뜻이다(느려지지만 결과는 같다).
- CPU 와의 속도 비교 기준: 이 문서 2장의 CPU 표 (49 s / 8K 5프레임, Quality 1).

## 5. 검토했지만 바꾸지 않은 것 (근거)

- **타일을 균등 분할**하도록 배치 규칙을 바꾸는 안 (타일 계획 공식으로 계산한 값): 8K 기본 설정에서 처리 화소가 1.23배 → 1.22배로 사실상 같고, 예산이 아주 작거나 Temporal·Motion 이 클 때만 2~10% 줄어든다. 작업 버퍼가 커지는 경우도 있어(계산상 4K 는 0.8 GB → 1.4 GB) 이득이 위험을 넘지 않는다고 보았다.
- **코어 폭 상한 2048**: 예산이 커도 폭이 2048 로 제한되지만, 계산상 8K 에서 예산을 3 GB 로 늘려도 중복이 약 5% 줄어드는 정도(대신 작업 버퍼가 2.7 GB)라 의미가 작다.
- **이미지 밖 halo 계산**: 가장자리 타일은 이미지 밖 halo(경계 복제 영역)까지 계산한다. 8K 에서 약 10%, 720p 에서는 64%. 없애면 경계 근처(약 130 px)의 결과가 달라지므로 화질 회귀 검증 없이 바꾸지 않았다. 후속 후보.
- **halo 자체**(105~165 px)를 줄이는 것은 알고리즘(시간 필터 + NLM + 5레벨 웨이블릿 + 2단계 위너의 의존 범위 합)을 바꿔야 해서 범위 밖이다.
