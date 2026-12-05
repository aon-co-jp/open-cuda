; opencuda-diag Windows installer (Inno Setup, per user, no administrator rights).
; Keep AppId unchanged: installing a newer version then replaces the older one in place.
; Build: put the built files in a folder and run  ISCC /DMyAppVersion=1.2.3 /DSrcDir=<folder> this.iss
#define MyAppName "opencuda-diag"
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#ifndef SrcDir
  #define SrcDir "..\..\target\release"
#endif

[Setup]
#ifdef IsArm64
ArchitecturesAllowed=arm64
#endif
AppId={{3D7A77D7-DB9B-5E2B-B0A5-3569146CB34E}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=aon-co-jp
AppPublisherURL=https://github.com/aon-co-jp/open-cuda
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
Compression=lzma2
SolidCompression=yes
OutputDir=dist
OutputBaseFilename={#MyAppName}-setup
UninstallDisplayIcon={app}\opencuda-vulkan-info.exe

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
Source: "{#SrcDir}\opencuda-vulkan-info.exe"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName} folder"; Filename: "{app}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
