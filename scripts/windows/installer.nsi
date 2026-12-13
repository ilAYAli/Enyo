; The Windows installer, around the universal package (see release.yml):
;   makensis -DVERSION=1.0 -DPACKAGE=<unzipped package> -DOUTPUT=<installer.exe> installer.nsi
Unicode true
SetCompressor /SOLID lzma
!include MUI2.nsh
!include x64.nsh
!include FileFunc.nsh

!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Enyo"

Name "Enyo ${VERSION}"
OutFile "${OUTPUT}"
; For this user only: that needs no administrator rights.
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\Enyo"
InstallDirRegKey HKCU "${UNINSTALL_KEY}" "InstallLocation"
BrandingText "Enyo ${VERSION}"

!define MUI_ABORTWARNING
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
; Enyo has no window: without the path the user cannot find it from a GUI.
!define MUI_FINISHPAGE_TITLE "Enyo ${VERSION} is installed"
!define MUI_FINISHPAGE_TEXT "Enyo is an engine for chess GUIs such as Cute Chess, En Croissant or Arena. In your GUI, add a new UCI engine with this path:$\r$\n$\r$\n$INSTDIR\enyo.exe"
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Copy the path to the clipboard"
!define MUI_FINISHPAGE_RUN_FUNCTION CopyPath
!define MUI_FINISHPAGE_SHOWREADME
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Open the folder"
!define MUI_FINISHPAGE_SHOWREADME_FUNCTION OpenFolder
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "Enyo needs 64-bit Windows." /SD IDOK
    Abort
  ${EndIf}
FunctionEnd

Function CopyPath
  StrCpy $0 "$INSTDIR\enyo.exe"
  StrLen $1 $0
  IntOp $1 $1 + 1
  IntOp $1 $1 * 2
  System::Call 'user32::OpenClipboard(p $HWNDPARENT) i .r2'
  ${If} $2 <> 0
    System::Call 'user32::EmptyClipboard()'
    ; 2 is GMEM_MOVEABLE, 13 CF_UNICODETEXT; the clipboard then owns the memory.
    System::Call 'kernel32::GlobalAlloc(i 2, p r1) p .r3'
    System::Call 'kernel32::GlobalLock(p r3) p .r4'
    System::Call 'kernel32::lstrcpyW(p r4, w r0)'
    System::Call 'kernel32::GlobalUnlock(p r3)'
    System::Call 'user32::SetClipboardData(i 13, p r3)'
    System::Call 'user32::CloseClipboard()'
  ${EndIf}
FunctionEnd

Function OpenFolder
  ExecShell "open" "$INSTDIR"
FunctionEnd

Section
  SetOutPath "$INSTDIR"
  File "${PACKAGE}/*"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "Enyo"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "Petter Wahlman"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "URLInfoAbout" "https://github.com/ilAYAli/Enyo"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "EstimatedSize" $0
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
SectionEnd

; Only what the installer wrote: the folder may hold the user's settings.json,
; or be one the user picked that holds other files.
Section "Uninstall"
  Delete "$INSTDIR\enyo.exe"
  Delete "$INSTDIR\enyo-x86-64-v2.dll"
  Delete "$INSTDIR\enyo-avx2.dll"
  Delete "$INSTDIR\enyo-avx2-vnni.dll"
  Delete "$INSTDIR\enyo-avx512.dll"
  Delete "$INSTDIR\enyo-avx512-vnni.dll"
  Delete "$INSTDIR\enyo.nn"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd
