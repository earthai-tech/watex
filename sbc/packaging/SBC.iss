; The installer of SBC for Windows, for Inno Setup 6.7 or later.
; Build the program first (SBC.spec), then:
;   iscc /DVersion=0.3.0 sbc\packaging\SBC.iss
#ifndef Version
  #define Version "0.0.0"
#endif
#ifndef Program
  #define Program "..\..\dist\SBC"
#endif
#define Site "https://github.com/earthai-tech/watex"

[Setup]
AppId={{6F0C5B0E-6C1B-4C0B-9E52-5BC0C0E1E5B1}
AppName=SBC
AppVersion={#Version}
AppVerName=SBC {#Version}
AppPublisher=earthai-tech
AppPublisherURL={#Site}
AppSupportURL={#Site}/issues
AppComments=SBC, Geophysical Imaging
VersionInfoVersion={#Version}
; For the person who installs, so no administrator is needed.
PrivilegesRequired=lowest
DefaultDirName={autopf}\SBC
DisableProgramGroupPage=yes
DisableDirPage=no
DirExistsWarning=no
DisableWelcomePage=no
LicenseFile=..\LICENSE
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
WizardImageFile=setup\side.png
WizardSmallImageFile=setup\small.png
SetupIconFile=setup\sbc.ico
UninstallDisplayIcon={app}\SBC.exe
UninstallDisplayName=SBC {#Version}
ChangesAssociations=yes
Compression=lzma2
SolidCompression=yes
OutputDir=..\..\dist
OutputBaseFilename=SBC-{#Version}-setup

[Messages]
WelcomeLabel1=Welcome to SBC
WelcomeLabel2=SBC, Geophysical Imaging, is a program for resistivity and induced polarization surveys: soundings, profiles, ERT, IP, SIP and SSIP.%n%nThis will install [name/ver] on your computer.
FinishedHeadingLabel=SBC is ready
FinishedLabel=SBC is installed on your computer. Open it from the Start menu.

[Tasks]
Name: desktop; Description: "Put an icon of SBC on the desktop"
Name: projects; Description: "Open the projects of SBC (.sbc) with a double click"

[InstallDelete]
; The libraries of an older version must not stay.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "setup\splash.png"; Flags: dontcopy
Source: "{#Program}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "..\..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE-watex.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\SBC"; Filename: "{app}\SBC.exe"
Name: "{autodesktop}\SBC"; Filename: "{app}\SBC.exe"; Tasks: desktop

[Registry]
Root: HKA; Subkey: "Software\Classes\.sbc"; ValueType: string; ValueData: "SBC.Project"; Flags: uninsdeletevalue; Tasks: projects
Root: HKA; Subkey: "Software\Classes\SBC.Project"; ValueType: string; ValueData: "Project of SBC"; Flags: uninsdeletekey; Tasks: projects
Root: HKA; Subkey: "Software\Classes\SBC.Project\DefaultIcon"; ValueType: string; ValueData: "{app}\SBC.exe,0"; Tasks: projects
Root: HKA; Subkey: "Software\Classes\SBC.Project\shell\open\command"; ValueType: string; ValueData: """{app}\SBC.exe"" ""%1"""; Tasks: projects

[Run]
; After an update that SBC started, SBC opens again.
Filename: "{app}\SBC.exe"; Flags: nowait; Check: MustReopen
Filename: "{app}\SBC.exe"; Description: "Open SBC now"; Flags: nowait postinstall skipifsilent

[Code]
const
  { The name in sbc/updates.py. }
  Running = 'SBC-earthai-tech-running';

var
  Journal: TNewMemo;
  LastLine: String;

{ The picture before the first page. }
procedure ShowSplash;
var
  Form: TForm;
  Picture: TBitmapImage;
  Bar: TPanel;
  I, Whole: Integer;
begin
  ExtractTemporaryFile('splash.png');
  Form := TForm.CreateNew(nil, 0);
  try
    Form.BorderStyle := bsNone;
    Form.Position := poScreenCenter;
    Form.ClientWidth := ScaleX(720);
    Form.ClientHeight := ScaleY(405);
    Picture := TBitmapImage.Create(Form);
    Picture.Parent := Form;
    Picture.SetBounds(0, 0, Form.ClientWidth, Form.ClientHeight);
    Picture.Stretch := True;
    Picture.PngImage.LoadFromFile(ExpandConstant('{tmp}\splash.png'));
    Bar := TPanel.Create(Form);
    Bar.Parent := Form;
    Bar.BevelOuter := bvNone;
    Bar.ParentBackground := False;
    Bar.Color := $2B74D9;
    Whole := ScaleX(640);
    Bar.SetBounds(ScaleX(40), ScaleY(375), 0, ScaleY(3));
    Form.Show;
    for I := 1 to 60 do
    begin
      Bar.Width := Whole * I div 60;
      Form.Update;
      Sleep(30);
    end;
  finally
    Form.Free;
  end;
end;

function MustReopen: Boolean;
begin
  Result := ExpandConstant('{param:REOPEN|0}') = '1';
end;

{ An open program keeps its files. SBC closes by itself before an
  update, but another window of SBC can still be there. }
function SBCIsClosed: Boolean;
var
  Waited: Integer;
begin
  Waited := 0;
  while MustReopen and CheckForMutexes(Running) and (Waited < 20000) do
  begin
    Sleep(250);
    Waited := Waited + 250;
  end;
  Result := True;
  while Result and CheckForMutexes(Running) do
    Result := SuppressibleMsgBox('SBC is still open. Save your work ' +
      'and close all its windows, then press OK.',
      mbInformation, MB_OKCANCEL, IDCANCEL) = IDOK;
  if Waited > 0 then
    { Windows frees the files a moment after the program. }
    Sleep(1000);
end;

function InitializeSetup: Boolean;
begin
  Result := SBCIsClosed;
  if not Result then
    Exit;
  if not WizardSilent then
    try
      ShowSplash;
    except
      { The picture is not needed to install. }
      Log(GetExceptionMessage);
    end;
end;

procedure InitializeWizard;
begin
  Journal := TNewMemo.Create(WizardForm);
  Journal.Parent := WizardForm.InstallingPage;
  Journal.Left := WizardForm.ProgressGauge.Left;
  Journal.Width := WizardForm.ProgressGauge.Width;
  Journal.Top := WizardForm.ProgressGauge.Top +
    WizardForm.ProgressGauge.Height + ScaleY(12);
  Journal.Height := WizardForm.InstallingPage.ClientHeight -
    Journal.Top - ScaleY(4);
  Journal.Anchors := [akLeft, akTop, akRight, akBottom];
  Journal.ReadOnly := True;
  Journal.WordWrap := False;
  Journal.ScrollBars := ssVertical;
  Journal.TabStop := False;
end;

{ One line for each file, as it is written. }
procedure CurInstallProgressChanged(CurProgress, MaxProgress: Integer);
var
  Line: String;
begin
  Line := WizardForm.FilenameLabel.Caption;
  if (Line <> '') and (Line <> LastLine) then
  begin
    LastLine := Line;
    StringChangeEx(Line, ExpandConstant('{app}\'), '', True);
    Journal.Lines.Add(Line);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
    Journal.Lines.Add('Installing SBC {#Version} in ' +
      ExpandConstant('{app}'))
  else if CurStep = ssPostInstall then
    Journal.Lines.Add('Done');
end;
