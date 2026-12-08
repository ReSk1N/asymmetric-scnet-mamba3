<#
.SYNOPSIS
    Batch-transpose MuseScore (.mscz) tracks across 12 chromatic keys (-6 to +5 semitones)
    and export full scores and individual instrument stems in the directory layout of
    `alone-again-naturally-gilbert-osullivan`.

.DESCRIPTION
    For each .mscz file in the target directories (default: move\vocal and move\novocal),
    this script creates `<track_name>\<shift>\` for each of the 12 shifts:
        0  : Original key (0 semitones)
        m1 : -1 semitone  (Minor 2nd down)
        m2 : -2 semitones (Major 2nd down)
        m3 : -3 semitones (Minor 3rd down)
        m4 : -4 semitones (Major 3rd down)
        m5 : -5 semitones (Perfect 4th down)
        m6 : -6 semitones (Augmented 4th down)
        p1 : +1 semitone  (Minor 2nd up)
        p2 : +2 semitones (Major 2nd up)
        p3 : +3 semitones (Minor 3rd up)
        p4 : +4 semitones (Major 3rd up)
        p5 : +5 semitones (Perfect 4th up)

    Inside each `<shift>` directory, it outputs:
        <prefix><track>.{mscz, mid, musicxml, wav}
        <prefix><track>-<Part>.{mid, musicxml, wav}   (for every part in the score)
    where <prefix> is "" for shift `0` and "<shift>_" otherwise.

.EXAMPLE
    .\transpose_tracks.ps1
    Processes all .mscz files in move\vocal and move\novocal, skipping files that already exist.

.EXAMPLE
    .\transpose_tracks.ps1 -Tracks "concerto-rv-93(2-stem)" -Shifts 0,m1,p1 -Overwrite
    Processes only one track for shifts 0, m1, and p1, overwriting existing outputs.

.EXAMPLE
    .\transpose_tracks.ps1 -DryRun
    Previews all tracks, shifts, and target output paths without invoking MuseScore.
#>

[CmdletBinding()]
param(
    [string[]]$TargetDirs = @("move\vocal", "move\novocal"),
    [string]$MuseScorePath = "C:\Program Files\MuseScore 4\bin\MuseScore4.exe",
    [string[]]$Tracks = @(),
    [string[]]$Shifts = @("0", "m1", "m2", "m3", "m4", "m5", "m6", "p1", "p2", "p3", "p4", "p5"),
    [string]$OutputRoot = "",
    [switch]$Overwrite,
    [switch]$SkipWav,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Mapping from shift folder name to MuseScore 4 `--transpose` options.
# Verified against reference `alone-again-naturally-gilbert-osullivan`:
# MuseScore internal transposeInterval indices: 1=m2, 4=M2, 7=m3, 8=M3, 11=P4, 12=A4.
$ShiftSpecs = [ordered]@{
    "0"  = @{ Prefix = "";    Direction = $null;  Interval = 0  }
    "m1" = @{ Prefix = "m1_"; Direction = "down"; Interval = 1  }
    "m2" = @{ Prefix = "m2_"; Direction = "down"; Interval = 4  }
    "m3" = @{ Prefix = "m3_"; Direction = "down"; Interval = 7  }
    "m4" = @{ Prefix = "m4_"; Direction = "down"; Interval = 8  }
    "m5" = @{ Prefix = "m5_"; Direction = "down"; Interval = 11 }
    "m6" = @{ Prefix = "m6_"; Direction = "down"; Interval = 12 }
    "p1" = @{ Prefix = "p1_"; Direction = "up";   Interval = 1  }
    "p2" = @{ Prefix = "p2_"; Direction = "up";   Interval = 4  }
    "p3" = @{ Prefix = "p3_"; Direction = "up";   Interval = 7  }
    "p4" = @{ Prefix = "p4_"; Direction = "up";   Interval = 8  }
    "p5" = @{ Prefix = "p5_"; Direction = "up";   Interval = 11 }
}

function Resolve-TargetPath {
    param([string]$PathValue)
    if ([System.IO.Path]::IsPathRooted($PathValue)) {
        return $PathValue
    }
    $baseDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
    return [System.IO.Path]::GetFullPath((Join-Path $baseDir $PathValue))
}

function Sanitize-PartName {
    param([string]$Name)
    $clean = $Name.Trim() -replace '\s+', '_'
    $clean = $clean -replace '[\\/:*?"<>|]', '_'
    if ([string]::IsNullOrWhiteSpace($clean)) {
        return "Part"
    }
    return $clean
}

function Test-NonEmptyFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }
    return ((Get-Item -LiteralPath $Path).Length -gt 0)
}

function Invoke-MuseScore {
    param(
        [string]$Arguments,
        [string]$StdoutPath = "",
        [string]$StderrPath = ""
    )
    $psiParams = @{
        FilePath     = $MuseScorePath
        ArgumentList = $Arguments
        NoNewWindow  = $true
        Wait         = $true
        PassThru     = $true
    }
    if ($StdoutPath) { $psiParams["RedirectStandardOutput"] = $StdoutPath }
    if ($StderrPath) { $psiParams["RedirectStandardError"] = $StderrPath }

    $proc = Start-Process @psiParams
    if ($proc.ExitCode -ne 0) {
        $errDetail = ""
        if ($StderrPath -and (Test-Path -LiteralPath $StderrPath)) {
            $errDetail = (Get-Content -LiteralPath $StderrPath -Raw -Encoding UTF8)
        }
        throw "MuseScore exited with code $($proc.ExitCode) for args: $Arguments`n$errDetail"
    }
}

function Get-ScoreParts {
    param(
        [string]$MsczPath,
        [string]$WorkDir
    )
    $stdoutFile = Join-Path $WorkDir "parts.json"
    $stderrFile = Join-Path $WorkDir "parts_err.txt"
    Invoke-MuseScore -Arguments "--score-parts `"$MsczPath`"" -StdoutPath $stdoutFile -StderrPath $stderrFile

    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $jsonText = [System.IO.File]::ReadAllText($stdoutFile, $utf8)
    if ([string]::IsNullOrWhiteSpace($jsonText)) {
        throw "MuseScore --score-parts returned empty output for: $MsczPath"
    }
    $parsed = $jsonText | ConvertFrom-Json

    $usedNames = @{}
    $results = @()
    for ($i = 0; $i -lt $parsed.parts.Count; $i++) {
        $rawName = [string]$parsed.parts[$i]
        $basePartName = Sanitize-PartName -Name $rawName
        $partName = $basePartName
        $suffix = 2
        while ($usedNames.ContainsKey($partName)) {
            $partName = "${basePartName}_${suffix}"
            $suffix++
        }
        $usedNames[$partName] = $true

        $partMscz = Join-Path $WorkDir ("part_{0}_{1}.mscz" -f $i, $partName)
        $bytes = [Convert]::FromBase64String([string]$parsed.partsBin[$i])
        [System.IO.File]::WriteAllBytes($partMscz, $bytes)

        $results += [PSCustomObject]@{
            RawName  = $rawName
            SafeName = $partName
            MsczPath = $partMscz
        }
    }
    return $results
}

function Invoke-ShiftForTrack {
    param(
        [System.IO.FileInfo]$SourceFile,
        [string]$TrackOutRoot,
        [string]$ShiftName,
        [hashtable]$Spec
    )
    $trackStem = [System.IO.Path]::GetFileNameWithoutExtension($SourceFile.Name)
    $shiftDir = Join-Path $TrackOutRoot $ShiftName
    $prefix = $Spec.Prefix
    $baseOutName = "${prefix}${trackStem}"
    $targetMscz = Join-Path $shiftDir "${baseOutName}.mscz"

    if ($DryRun) {
        Write-Host "  [DRY-RUN] $ShiftName -> $shiftDir ($baseOutName.*)"
        return
    }

    New-Item -ItemType Directory -Force -Path $shiftDir | Out-Null

    $tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("ms_shift_" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tempDir | Out-Null

    try {
        # 1. Create or copy the shifted .mscz score.
        if ($Overwrite -or -not (Test-NonEmptyFile -Path $targetMscz)) {
            if ($null -eq $Spec.Direction) {
                Copy-Item -LiteralPath $SourceFile.FullName -Destination $targetMscz -Force
            } else {
                $transposeObj = @{
                    mode                   = "by_interval"
                    direction              = $Spec.Direction
                    transposeInterval      = $Spec.Interval
                    transposeKeySignatures = $true
                    transposeChordNames    = $true
                }
                $transposeJson = ($transposeObj | ConvertTo-Json -Compress).Replace('"', '\"')
                $args = "--transpose `"$transposeJson`" -o `"$targetMscz`" `"$($SourceFile.FullName)`""
                Invoke-MuseScore -Arguments $args -StderrPath (Join-Path $tempDir "transpose_err.txt")
            }
        }

        # 2. Extract standalone .mscz files for each part via --score-parts.
        $parts = Get-ScoreParts -MsczPath $targetMscz -WorkDir $tempDir

        # 3. Build a single MuseScore batch job for all missing .mid and .musicxml exports.
        # Note: .wav is exported separately with `-o` because mixing MIDI/XML and WAV
        # inside one `-j` job causes MuseScore 4 to crash on some part scores.
        $jobEntries = [System.Collections.Generic.List[object]]::new()
        $wavTasks = [System.Collections.Generic.List[object]]::new()

        $scoreOutputs = [System.Collections.Generic.List[string]]::new()
        foreach ($ext in @(".mid", ".musicxml")) {
            $outPath = Join-Path $shiftDir "${baseOutName}${ext}"
            if ($Overwrite -or -not (Test-NonEmptyFile -Path $outPath)) {
                $scoreOutputs.Add($outPath)
            }
        }
        if ($scoreOutputs.Count -gt 0) {
            $jobEntries.Add(@{ in = $targetMscz; out = @($scoreOutputs.ToArray()) })
        }

        if (-not $SkipWav) {
            $fullWav = Join-Path $shiftDir "${baseOutName}.wav"
            if ($Overwrite -or -not (Test-NonEmptyFile -Path $fullWav)) {
                $wavTasks.Add(@{ In = $targetMscz; Out = $fullWav })
            }
        }

        foreach ($part in $parts) {
            $partBase = "${baseOutName}-$($part.SafeName)"
            $partOutputs = [System.Collections.Generic.List[string]]::new()
            foreach ($ext in @(".mid", ".musicxml")) {
                $outPath = Join-Path $shiftDir "${partBase}${ext}"
                if ($Overwrite -or -not (Test-NonEmptyFile -Path $outPath)) {
                    $partOutputs.Add($outPath)
                }
            }
            if ($partOutputs.Count -gt 0) {
                $jobEntries.Add(@{ in = $part.MsczPath; out = @($partOutputs.ToArray()) })
            }

            if (-not $SkipWav) {
                $partWav = Join-Path $shiftDir "${partBase}.wav"
                if ($Overwrite -or -not (Test-NonEmptyFile -Path $partWav)) {
                    $wavTasks.Add(@{ In = $part.MsczPath; Out = $partWav })
                }
            }
        }

        if ($jobEntries.Count -gt 0) {
            $jobPath = Join-Path $tempDir "job.json"
            $jobJson = ConvertTo-Json -InputObject @($jobEntries.ToArray()) -Depth 5
            $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
            [System.IO.File]::WriteAllText($jobPath, $jobJson, $utf8NoBom)
            Invoke-MuseScore -Arguments "-j `"$jobPath`"" -StderrPath (Join-Path $tempDir "job_err.txt")
        }

        # 4. Export audio (.wav) for full score and each part.
        foreach ($wav in $wavTasks) {
            Invoke-MuseScore -Arguments "-o `"$($wav.Out)`" `"$($wav.In)`"" -StderrPath (Join-Path $tempDir "wav_err.txt")
        }
    }
    finally {
        if (Test-Path -LiteralPath $tempDir) {
            Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

# --- Main ---

function Split-CliList {
    param([string[]]$Values)
    $out = [System.Collections.Generic.List[string]]::new()
    foreach ($v in $Values) {
        foreach ($part in ($v -split ',')) {
            $trimmed = $part.Trim()
            if ($trimmed) { $out.Add($trimmed) }
        }
    }
    return @($out.ToArray())
}

$TargetDirs = Split-CliList -Values $TargetDirs
$Tracks = Split-CliList -Values $Tracks
$Shifts = Split-CliList -Values $Shifts

if (-not (Test-Path -LiteralPath $MuseScorePath -PathType Leaf)) {
    throw "MuseScore executable not found at: $MuseScorePath"
}

foreach ($s in $Shifts) {
    if (-not $ShiftSpecs.Contains($s)) {
        throw "Unknown shift '$s'. Valid values: $($ShiftSpecs.Keys -join ', ')"
    }
}

$resolvedOutRoot = if ($OutputRoot) { Resolve-TargetPath -PathValue $OutputRoot } else { "" }

$allTrackFiles = [System.Collections.Generic.List[object]]::new()
foreach ($dirSpec in $TargetDirs) {
    $resolvedDir = Resolve-TargetPath -PathValue $dirSpec
    if (-not (Test-Path -LiteralPath $resolvedDir -PathType Container)) {
        Write-Warning "Directory not found, skipping: $resolvedDir"
        continue
    }

    $dirLabel = Split-Path -Leaf $resolvedDir
    $files = Get-ChildItem -LiteralPath $resolvedDir -Filter "*.mscz" -File | Sort-Object Name
    foreach ($file in $files) {
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($file.Name)
        if ($Tracks.Count -gt 0 -and ($Tracks -notcontains $stem) -and ($Tracks -notcontains $file.Name)) {
            continue
        }
        $trackOutRoot = if ($resolvedOutRoot) {
            Join-Path (Join-Path $resolvedOutRoot $dirLabel) $stem
        } else {
            Join-Path $resolvedDir $stem
        }
        $allTrackFiles.Add([PSCustomObject]@{
            DirLabel     = $dirLabel
            File         = $file
            TrackStem    = $stem
            TrackOutRoot = $trackOutRoot
        })
    }
}

if ($allTrackFiles.Count -eq 0) {
    Write-Warning "No matching .mscz files found to process."
    return
}

Write-Host "Found $($allTrackFiles.Count) track(s) across target directories. Shifts: $($Shifts -join ', ')"

$trackIdx = 0
foreach ($item in $allTrackFiles) {
    $trackIdx++
    Write-Host ("[{0}/{1}] {2}/{3}" -f $trackIdx, $allTrackFiles.Count, $item.DirLabel, $item.File.Name)

    foreach ($shiftName in $Shifts) {
        Write-Host ("  -> Shift {0}..." -f $shiftName)
        Invoke-ShiftForTrack `
            -SourceFile $item.File `
            -TrackOutRoot $item.TrackOutRoot `
            -ShiftName $shiftName `
            -Spec $ShiftSpecs[$shiftName]
    }
}

Write-Host "Done."
