param(
    [Parameter(Mandatory=$true)][string]$Images,
    [string]$Reference="benchmarks/local/comparison.csv",
    [string]$Executable="deploy/vit_cli.exe"
)
$ErrorActionPreference="Stop"
$cases=@(Import-Csv -LiteralPath $Reference)
if (!$cases.Count) {throw "Empty reference CSV"}
$failed=0
foreach ($group in ($cases | Group-Object view)) {
    $paths=@($group.Group | ForEach-Object {Join-Path $Images ($_.id+".png")})
    $lines=@(& $Executable --view $group.Name @paths)
    if ($LASTEXITCODE -or $lines.Count -ne $paths.Count) {
        throw "Incomplete batch for view $($group.Name)"
    }
    for ($i=0;$i -lt $paths.Count;$i++) {
        $expected=$group.Group[$i]
        $actual=$lines[$i] | ConvertFrom-Json
        if ($actual.decision -ne $expected.after) {
            $failed++
            Write-Warning "$($expected.id) expected $($expected.after), got $($actual.decision)"
        }
    }
}
Write-Output "$($cases.Count - $failed)/$($cases.Count) decisions match"
if ($failed) {exit 1}
