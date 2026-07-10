; Inno Setup script — wraps the PyInstaller one-folder build into a Windows installer.
; Build first:  pyinstaller packaging\phloemetry.spec
; Then compile:  iscc packaging\windows\installer.iss
; Output: Output\PhloemetrySetup.exe

#define MyAppName "Phloemetry"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Phloemetry contributors"
#define MyAppExeName "Phloemetry.exe"

[Setup]
AppId={{B2E9F4A1-8C3D-4A2E-9F17-PHLOEMETRY01}}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputBaseFilename=PhloemetrySetup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
; The PyInstaller one-folder output (dist\Phloemetry\*) goes here.
Source: "..\..\dist\Phloemetry\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
