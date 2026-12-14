; Bind OFX plugin installer (Inno Setup 6). 빌드: ISCC /DAppVersion=<VERSION 파일 값> installer\windows\Bind.iss
#ifndef AppVersion
  #error AppVersion 이 필요합니다. 버전은 저장소 루트의 VERSION 파일 한 곳에서 관리합니다: ISCC /DAppVersion=1.1.0 ...
#endif

[Setup]
AppId={{7D3E5A52-9B1C-4E6B-8C2F-5A1D0E3F7A11}
AppName=Bind
AppVersion={#AppVersion}
AppPublisher=Bind
DefaultDirName={commoncf64}\OFX\Plugins\Bind.ofx.bundle
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\..\dist
OutputBaseFilename=Bind-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
UninstallDisplayName=Bind (OpenFX plugin for DaVinci Resolve)
WizardStyle=modern

[Files]
Source: "..\..\build\Bind.ofx.bundle\*"; DestDir: "{commoncf64}\OFX\Plugins\Bind.ofx.bundle"; Flags: recursesubdirs createallsubdirs ignoreversion

[Messages]
FinishedLabel=Bind has been installed.%nRestart DaVinci Resolve, then find it under OpenFX > Denoise > Bind.
