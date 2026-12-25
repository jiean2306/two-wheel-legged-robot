param(
    [string]$InstallApk = "",
    [switch]$Launch,
    [int]$Port = 5000
)

$ErrorActionPreference = "Stop"

Write-Host "=== Windows ADB Test Helper (Honor 8X) ===" -ForegroundColor Cyan

$adb = Get-Command adb -ErrorAction SilentlyContinue
if (-not $adb) {
    throw "adb.exe not found in PATH. Install Android Platform Tools first."
}

Write-Host "[1/5] Checking connected devices..."
adb devices -l

$state = (adb get-state 2>$null)
if ($LASTEXITCODE -ne 0 -or $state.Trim() -ne "device") {
    Write-Host "No authorized Android device detected. Enable USB Debugging + 'Allow ADB in charge only mode' and accept the RSA prompt." -ForegroundColor Yellow
    exit 1
}

Write-Host "[2/5] Device properties:"
$model = (adb shell getprop ro.product.model).Trim()
$ver = (adb shell getprop ro.build.version.release).Trim()
$abi = (adb shell getprop ro.product.cpu.abi).Trim()
$airplane = (adb shell settings get global airplane_mode_on).Trim()
Write-Host "  Model: $model | Android: $ver | ABI: $abi | Airplane Mode: $airplane"

Write-Host "[3/5] Battery & temperature:"
adb shell dumpsys battery | Select-String -Pattern "level:|temperature:|powered:"

if ($InstallApk -ne "") {
    if (-not (Test-Path $InstallApk)) {
        throw "APK not found: $InstallApk"
    }
    Write-Host "[4/5] Installing APK: $InstallApk"
    adb install -r $InstallApk
} else {
    Write-Host "[4/5] Skipping APK install (pass -InstallApk <path> to install)."
}

if ($Launch) {
    Write-Host "Launching com.robotvision.honor8x/.MainActivity..."
    adb shell am start -n com.robotvision.honor8x/.MainActivity
}

Write-Host "[5/5] Setting up USB forward tcp:$Port -> localabstract:robot_vision"
adb forward "tcp:$Port" localabstract:robot_vision
Write-Host "Ready! Run: python pi-vision\main.py --no-adb --port $Port" -ForegroundColor Green
