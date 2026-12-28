param(
    [Parameter(Mandatory=$true)][string]$QtDir,
    [string]$Build="build/Release",
    [string]$Output="deploy",
    [string]$OrtRoot="ort"
)
$ErrorActionPreference="Stop"
$cfg=Get-Content -Raw config/detector.json | ConvertFrom-Json
$assets=@("assets/dino.onnx")
foreach ($view in $cfg.limits.PSObject.Properties.Name) {
    if ($view -notmatch '^[a-zA-Z0-9_]+$') { throw "Invalid view ID: $view" }
    foreach ($part in "med","m","t") { $assets+="assets/${view}_$part.png" }
}
$files=@("VitAlgo.dll","vit_cli.exe","vit_gui.exe","onnxruntime.dll","onnxruntime_providers_shared.dll") |
    ForEach-Object { Join-Path $Build $_ }
$opencv=Get-ChildItem "$Build/opencv_world*.dll" -File
if (!$opencv) { throw "OpenCV runtime missing from $Build" }
foreach($path in ($assets+$files+@("$QtDir/bin/windeployqt.exe","$OrtRoot/LICENSE","$OrtRoot/ThirdPartyNotices.txt"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}
New-Item -ItemType Directory -Force $Output,"$Output/assets","$Output/config" | Out-Null
Copy-Item -LiteralPath $files -Destination $Output -Force
Copy-Item -LiteralPath $opencv.FullName -Destination $Output -Force
Copy-Item -LiteralPath $assets -Destination "$Output/assets" -Force
Copy-Item config/detector.json "$Output/config" -Force
Copy-Item "$OrtRoot/LICENSE" "$Output/ONNXRuntime-LICENSE.txt" -Force
Copy-Item "$OrtRoot/ThirdPartyNotices.txt" $Output -Force
$previous=$env:Path
try {
    $env:Path="$QtDir/bin;$previous"
    & "$QtDir/bin/windeployqt.exe" --release --no-translations --no-compiler-runtime --no-opengl-sw "$Output/vit_gui.exe"
    if ($LASTEXITCODE) {throw "Qt deployment failed"}
    Copy-Item "$QtDir/bin/Qt5Concurrent.dll" $Output -Force
} finally { $env:Path=$previous }
