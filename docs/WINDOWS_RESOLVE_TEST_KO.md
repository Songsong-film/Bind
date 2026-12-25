# Bind 다빈치 리졸브(Windows) 실사용 확인 절차

목적: 설치 → 플러그인 적용 → 분석 → 프로파일러 Apply 자동 적용 → Cancel 동작까지, 한 번도 실행된 적 없는 흐름을 확인한다.
소요 시간 약 15분. 각 단계의 "확인"에 적힌 대로 되면 통과, 아니면 마지막의 **보낼 항목**을 보내 달라.

## 0. 준비
- GitHub Actions 최신 실행의 `Bind-windows` 아티팩트(zip)를 받아 `Bind-Setup-2.0.0.exe` 를 꺼낸다.
- 테스트 클립: 노이즈가 눈에 띄는 영상 5초 이상(고 ISO 촬영분 권장). 프레임이 앞뒤로 있어야 시간 필터가 동작한다.
- 이전 로그를 지워 두면 읽기 쉽다: `C:\Users\Public\Bind\bind.log` 삭제(없으면 무시).
- 다빈치 리졸브는 **종료**해 둔다.

## 1. 설치
1. `Bind-Setup-2.0.0.exe` 실행(관리자 권한). SmartScreen 경고가 뜨면 "추가 정보 → 실행"(서명되지 않은 빌드).
2. 다음 파일이 있는지 확인:
   - `C:\Program Files\Common Files\OFX\Plugins\Bind.ofx.bundle\Contents\Win64\Bind.ofx`
   - 같은 폴더의 `BindProfiler.exe`
- 확인: 두 파일이 모두 있다.

## 2. 플러그인 로드
1. 리졸브 실행 → 프로젝트 열기 → 클립을 타임라인에 올리고 Color 페이지로 이동.
2. 우측 아래 **Effects → OpenFX → Denoise → Bind** 를 노드에 적용.
- 확인: 목록에 Bind 가 보이고 노드에 적용된다. 파라미터 맨 위에 `Open Noise Profiler...`, `Quick Auto Profile`, `Reset Profile` 버튼이 보인다.
- 처음 적용 직후 영상은 **원본과 똑같아야** 한다(초기값이 모두 0).
- `C:\Users\Public\Bind\bind.log` 에 `load: com.example.bind host=... built-backends: cuda opencl cpu` 줄이 생긴다.
- 안 보이면: 리졸브 재시작, 설치 경로 재확인. 그래도 안 보이면 로그가 없는 것이므로 "플러그인이 목록에 없음"이라고 알려 달라.

## 3. GPU 백엔드 확인
1. 리졸브 → Preferences → System → Memory and GPU → **GPU processing mode** 를 Auto 로 둔다. 재생 헤드를 움직여 영상을 몇 프레임 렌더한다.
2. bind.log 에서 `backend: CUDA (host GPU mode: cuda=1 ...)` 같은 줄을 찾는다.
- 확인: NVIDIA 면 CUDA, 그 외는 OpenCL 이 뜬다. `render ... ok` 줄이 보인다.
3. (선택) GPU processing mode 를 OpenCL 로 바꿔 같은 확인을 한다. 두 모드의 화면이 눈에 띄게 다르지 않아야 한다.
- 실패 시 `error:` 줄(예: `CUDA ...`, `OpenCL build failed ...`)이 로그에 남는다.

## 4. 분석 → 자동 설정
1. 재생 헤드를 노이즈가 보이는 장면(앞뒤에 다른 프레임이 있는 곳)에 둔다.
2. `Quick Auto Profile (current frame)` 클릭.
- 확인: Luma/Chroma NR, Temporal Frames, Preserve Detail 값이 자동으로 채워지고 화면의 노이즈가 줄어든다. 로그에 `auto settings: luma NN% ...`, `quick profile: temporal, blocks=N` 이 남는다.
- 단일 프레임 클립이면 `spatial (single frame)` 로 나온다(정상).
3. `Reset Profile (use generic)` 클릭 → 값이 0 으로 돌아가는지 확인 후, 다시 Quick Auto Profile.

## 5. 프로파일러 → Apply 자동 적용
1. `Open Noise Profiler...` 클릭.
- 확인: **Bind - Noise Profiler** 창이 리졸브 위에 뜬다(항상 위). 이때 리졸브 창이 "응답 없음"으로 바뀌는지 기록해 달라(정상은 바뀌지 않음; 바뀌어도 프로파일러를 닫으면 돌아오는 것이 기대 동작).
- 창이 안 뜨면 로그의 `profiler:` 줄(종료 코드 3/4/5 의미가 같이 적힘)을 확인.
2. **Auto Profile (noisiest spot)** 클릭.
- 확인: `Scanning clip: N / M` 진행 막대가 움직이고, 끝나면 노이즈가 가장 많은 프레임으로 화면이 바뀌면서 빨간 `Noisiest spot` 상자가 보인다. 로그의 `scan: range A..B, ... ok time=T spot=[...]` 줄에서 A..B 가 클립 길이와 맞는지 확인한다(`no usable clip range` 가 있으면 현재 프레임 앞뒤 48프레임만 훑은 것).
- 훑는 동안 **Stop** 을 누르면 멈추고 아무 값도 바뀌지 않는다.
3. 프로파일러에서 값을 눈에 띄게 바꾼다(예: Luma NR 를 80 으로).
4. **Apply** 클릭 → 창이 닫힌다.
- 확인: 닫힌 직후 리졸브의 Luma NR 등 파라미터가 방금 바꾼 값으로 **자동으로** 바뀌고 화면에 반영된다(Import 버튼 없이). 로그에 `profiler: closed after ... exit code 0 ... applied=1`, `profiler: applied`, `profile imported: ...` 가 남는다.

## 6. Cancel 확인
1. 현재 값을 메모(또는 스크린샷)한다.
2. `Open Noise Profiler...` → 프로파일러에서 값을 바꾼 뒤 **Cancel**(또는 창 닫기 X).
- 확인: 리졸브 파라미터가 **하나도 바뀌지 않는다.** 로그에 `profiler: cancelled (no changes)`.

## 7. 마무리 확인
- 타임라인을 몇 초 재생·스크럽하며 멈춤/깜빡임/오류 팝업이 없는지 본다.
- (가능하면) 8K 또는 4K 클립에서 Quick Auto Profile 과 재생 속도를 확인하고, 로그의 `render WxH ... ms` 줄을 함께 보낸다.
- 리졸브를 종료한다(종료 시 크래시 여부 기록).

## 보낼 항목 (실패/이상 시, 또는 통과 보고 시)
1. 어느 단계(번호)에서 무엇이 기대와 달랐는지 한두 줄.
2. `C:\Users\Public\Bind\bind.log` 전체(텍스트 파일).
3. 리졸브 버전, GPU 모델/드라이버 버전, GPU processing mode 설정.
4. 오류 팝업이 떴다면 스크린샷.
5. 프로파일러 문제면 `C:\Users\Public\Bind\session\` 폴더의 `settings.txt`, `session.txt`, `result.txt`(있다면). `.rimg` 영상 파일은 보내지 않아도 된다.
