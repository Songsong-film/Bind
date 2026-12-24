# 배포(릴리스) 가이드

이 문서는 설치 프로그램을 만들고, 코드 서명/공증을 켜고, 새 버전을 내는 방법입니다. 시크릿이 하나도 없어도 CI 는 **서명 없이** 정상 빌드됩니다 (워크플로 요약에 `signing: skipped` 로 표시).

## 1. 한 곳에서 관리하는 값

| 값 | 위치 | 비고 |
|---|---|---|
| 버전 | 저장소 루트 `VERSION` 파일 (예: `2.0.0`) | CMake, Inno Setup, .pkg, .deb, Info.plist 에 모두 이 값이 들어감. OFX 내부 버전(OfxPlugin)은 여기서 계산: major 는 1 고정, minor = 주 버전 x 100 + 부 버전 (2.0.0 이면 1.200) |
| 플러그인 ID | `CMakeLists.txt` 의 `BIND_PLUGIN_ID` (기본 `com.bindofx.bind`) | OFX 플러그인 ID, macOS 번들 ID(`CFBundleIdentifier`), .pkg 식별자(`<ID>.pkg`)가 여기서 파생 |
| OpenFX SDK 버전 | `.github/workflows/build.yml` 의 `OPENFX_REF` (현재 태그 `OFX_Release_1.5.1`) | 올릴 때는 이 값만 바꾸고 CI 가 통과하는지 확인 |

> **OFX 내부 major 버전(`CMakeLists.txt` 의 `BIND_OFX_MAJOR`)은 1 로 둡니다.** OFX 규격은 저장된 프로젝트를 같은 major 버전의 플러그인으로 열도록 권하므로, 이 값을 올리면 이전 버전으로 저장한 프로젝트가 Bind 를 찾지 못할 수 있습니다.
>
> **플러그인 ID 는 한 번 배포한 뒤에는 바꾸지 마세요.** Resolve 는 ID 로 플러그인을 구분하므로, 바뀌면 기존 프로젝트/클립에 적용된 Bind 가 "다른 플러그인"이 되어 다시 적용해야 합니다. (v1.0.0 이 아직 외부에 배포되지 않았다면 지금이 바꿀 마지막 기회입니다.)

## 2. 새 버전 내기

1. `VERSION` 을 올리고(예: `1.2.1`) 커밋·push 합니다.
2. 같은 커밋에 태그를 붙여 push 합니다: `git tag v1.2.1 && git push origin v1.2.1`
3. CI 의 `version` 단계가 **태그와 `VERSION` 이 같은지** 검사합니다(다르면 실패). 통과하면 Windows/macOS/Linux 설치 프로그램이 만들어져 GitHub Release 에 첨부됩니다.

## 3. 코드 서명 켜기 (선택)

GitHub 저장소 → Settings → Secrets and variables → Actions → *New repository secret* 로 등록합니다. 등록하지 않은 플랫폼은 서명만 건너뜁니다.

### Windows

서명하지 않으면 설치 시 Windows SmartScreen 경고("알 수 없는 게시자")가 뜹니다.

1. 코드 서명 인증서(`.pfx`)를 구매/발급받습니다 (OV 또는 EV). 최근에는 개인 `.pfx` 를 내려받는 방식이 줄고 있어 발급처의 안내(하드웨어 토큰/클라우드 서명)를 확인해야 합니다. 클라우드 서명 서비스를 쓰면 현재 워크플로(`signtool` + `.pfx`) 대신 해당 서비스의 GitHub Action 으로 바꿔야 합니다.
2. `.pfx` 를 base64 로 변환합니다 (PowerShell): `[Convert]::ToBase64String([IO.File]::ReadAllBytes("cert.pfx")) | Set-Clipboard`
3. 시크릿 등록: `WIN_CERT_PFX_BASE64` (위 base64 문자열), `WIN_CERT_PASSWORD` (`.pfx` 암호)

CI 는 `Bind.ofx`, `BindProfiler.exe`, 설치 프로그램 `.exe` 에 서명하고 설치 프로그램은 `signtool verify` 로 확인합니다.

### macOS (서명 + 공증)

서명/공증하지 않으면 Gatekeeper 가 설치 프로그램을 막습니다. **유료 Apple Developer Program 가입이 필요합니다.**

1. [developer.apple.com](https://developer.apple.com) 에서 Apple Developer Program 에 가입합니다.
2. Certificates 에서 **Developer ID Application** 과 **Developer ID Installer** 인증서를 만들어 키체인에 설치합니다.
3. 키체인 접근에서 각 인증서를 개인 키와 함께 `.p12` 로 내보내고(암호 설정) base64 로 변환합니다: `base64 -i app.p12 | pbcopy`
4. 앱별 암호를 만듭니다: [appleid.apple.com](https://appleid.apple.com) → 로그인 및 보안 → 앱 암호.
5. Team ID 는 developer.apple.com → Membership details 에 있습니다. 인증서 이름(identity)은 `security find-identity -v -p codesigning` 으로 확인합니다.
6. 시크릿 등록:

| 시크릿 | 값 |
|---|---|
| `MACOS_APP_CERT_P12_BASE64` | Developer ID Application `.p12` 의 base64 |
| `MACOS_INSTALLER_CERT_P12_BASE64` | Developer ID Installer `.p12` 의 base64 |
| `MACOS_CERT_PASSWORD` | 두 `.p12` 의 암호 (같은 암호로 내보낸 경우) |
| `MACOS_APP_IDENTITY` | 예: `Developer ID Application: 이름 (TEAMID)` |
| `MACOS_INSTALLER_IDENTITY` | 예: `Developer ID Installer: 이름 (TEAMID)` |
| `APPLE_ID` | Apple 계정 이메일 |
| `APPLE_TEAM_ID` | Team ID (10자리) |
| `APPLE_APP_PASSWORD` | 앱별 암호 |

공증은 `APPLE_*` 세 개와 Installer 인증서가 모두 있을 때만 수행하며, 결과가 `Accepted` 가 아니면 빌드가 실패합니다.

## 4. 동작 확인

- 시크릿 없이 push → 모든 작업이 성공하고 Actions 실행 요약에 `skipped (no secrets)` 가 보입니다.
- 시크릿 등록 후 태그 릴리스 → macOS 작업 로그에 `[sign] ...`, `pkgutil --check-signature`, `status: Accepted` 가 나와야 합니다.
- 설치 후 Resolve 에서 플러그인 ID 확인: Resolve 로그 또는 `Bind.ofx.bundle/Contents/Info.plist`(macOS)의 `CFBundleIdentifier`.
