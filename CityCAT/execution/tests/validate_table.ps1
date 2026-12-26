#Requires -Version 5.1
<#
.SYNOPSIS
    Test helper: runs the runner's compiled row validator (CityCatTableValidator.cs)
    on files listed in a JSON spec and prints one JSON result list.

.DESCRIPTION
    Spec (JSON):
      { "grid": {"ncols": 20, "nrows": 20, "xllcorner": 0, "yllcorner": 0,
                 "cellsize": 5, "tolerance": 0.001} | null,
        "negative_depth_tolerance": 0,
        "files": [ {"path": "...", "max_depth": false}, ... ] }

    Used by the unit tests and for measuring validation throughput on a
    target machine (e.g. BLADES):
      powershell.exe -NoProfile -File tests\validate_table.ps1 -Spec spec.json
#>
param([Parameter(Mandatory = $true)][string]$Spec)
Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$src = [System.IO.Path]::Combine([System.IO.Path]::GetDirectoryName($PSScriptRoot), 'CityCatTableValidator.cs')
$compile = [System.Diagnostics.Stopwatch]::StartNew()
if (-not ('CityCatRunner.TableValidator' -as [type])) {
    Add-Type -TypeDefinition ([System.IO.File]::ReadAllText($src)) -Language CSharp
}
$compile.Stop()
$s = [System.IO.File]::ReadAllText($Spec) | ConvertFrom-Json
$grid = $null
$bits = $null
if ($null -ne $s.grid) {
    $grid = New-Object CityCatRunner.GridSpec
    $grid.NCols = [int]$s.grid.ncols; $grid.NRows = [int]$s.grid.nrows
    $grid.XllCorner = [double]$s.grid.xllcorner; $grid.YllCorner = [double]$s.grid.yllcorner
    $grid.CellSize = [double]$s.grid.cellsize; $grid.CentreTolerance = [double]$s.grid.tolerance
    $bits = $grid.NewBitArray()
}
$results = @()
$refBits = $null
foreach ($f in $s.files) {
    $c = [CityCatRunner.TableValidator]::Validate([string]$f.path, [bool]$f.max_depth, $grid, [double]$s.negative_depth_tolerance, $bits)
    $same = $null
    if ($null -ne $bits) {
        if ($null -eq $refBits) { $refBits = $bits.Clone() } else { $same = [CityCatRunner.TableValidator]::SameCells($bits, $refBits) }
    }
    $results += [ordered]@{
        path = $c.Path; header = $c.Header; bytes = $c.Bytes; seconds = $c.Seconds; mb_per_s = $c.MegabytesPerSecond
        data_rows = $c.DataRows; blank_lines = $c.BlankLines; malformed_rows = $c.MalformedRows; nonfinite_rows = $c.NonfiniteRows
        negative_depth_rows = $c.NegativeDepthRows; outside_extent_rows = $c.OutsideExtentRows; off_grid_rows = $c.OffGridRows
        duplicate_rows = $c.DuplicateRows; first_malformed_line = $c.FirstMalformedLine; first_nonfinite_line = $c.FirstNonfiniteLine
        first_negative_depth_line = $c.FirstNegativeDepthLine; first_outside_extent_line = $c.FirstOutsideExtentLine
        first_off_grid_line = $c.FirstOffGridLine; first_duplicate_line = $c.FirstDuplicateLine; first_problem_line = $c.FirstProblemLine
        coordinate_sha256 = $c.CoordinateSha256; same_cells_as_first = $same; error = $c.Error
    }
}
$proc = [System.Diagnostics.Process]::GetCurrentProcess()
$proc.Refresh()
$out = [ordered]@{ compile_s = $compile.Elapsed.TotalSeconds; peak_working_set_bytes = $proc.PeakWorkingSet64
    powershell = $PSVersionTable.PSVersion.ToString(); results = $results }
$out | ConvertTo-Json -Depth 5
