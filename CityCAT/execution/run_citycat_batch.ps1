#Requires -Version 5.1
<#
.SYNOPSIS
    Sequential CityCAT batch runner with process-level performance monitoring.

.DESCRIPTION
    Reads a JSON run manifest, verifies every input, then runs CityCAT once per
    manifest entry, one process at a time, in a locked working directory.
    For every run it records:

      * the real process exit code,
      * wall-clock time from a monotonic System.Diagnostics.Stopwatch,
      * CPU time, working set, peak working set and private memory of the
        launched process only (by process handle, never by name),
      * system free RAM,
      * the CityCAT log, stdout and stderr of that run,
      * an inventory of the output files with original filesystem timestamps,
      * validation of every expected RSL file (header, timestamp, rows,
        non-finite values).

    Execution success (exit code), output completeness and hydrodynamic QC are
    reported as separate fields. A run is only "completed_validated" when all
    three pass.

    Windows PowerShell 5.1 is the target. The script avoids PowerShell 7-only
    syntax. See README.md for which parts have been tested where.

.PARAMETER Manifest
    Path to the JSON run manifest (see run_manifest.example.json).

.PARAMETER ValidateOnly
    Run all pre-flight checks and print the planned commands without starting
    CityCAT. Writes a preflight_report.json.

.PARAMETER RunIds
    Optional subset of manifest run_id values to execute.

.EXAMPLE
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File run_citycat_batch.ps1 -Manifest run_manifest.json -ValidateOnly

.NOTES
    Exit codes: 0 all requested runs validated, or skipped because the run
                  registry shows the same outputs were already validated;
                1 at least one run failed, was incomplete, was not run or was
                  blocked by existing unverified outputs (with -ValidateOnly:
                  pre-flight passed but at least one run would be blocked);
                2 manifest, pre-flight or lock error (nothing launched), or an
                  unexpected runner error (session status runner_error);
                3 interrupted;
                4 runner error and the CityCAT child process could not be
                  confirmed as exited: the working-directory lock is kept
                  (child PID recorded in the lock file and session metadata).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Manifest,
    [switch]$ValidateOnly,
    [string[]]$RunIds
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:RunnerVersion = '1.0.0'
$script:Inv = [System.Globalization.CultureInfo]::InvariantCulture
$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$script:IsWin = ($PSVersionTable.PSEdition -ne 'Core')
if (-not $script:IsWin) {
    $v = Get-Variable -Name IsWindows -ErrorAction SilentlyContinue
    if ($null -ne $v -and $v.Value) { $script:IsWin = $true }
}
$script:EventLog = $null
$script:LockStream = $null
$script:Interrupted = $false
$script:ActiveChild = $null      # launched CityCAT process until its exit is confirmed
$script:ExecPlan = $null         # execution_plan.json content (EX-CR04)
$script:ExecPlanPath = $null
# Test hook (fault injection for the test suite only; ignored unless set):
#   exception_after_launch          throw inside the monitoring loop
#   exception_after_launch_no_kill  same, and do not kill the child
$script:TestFault = [string][System.Environment]::GetEnvironmentVariable('CITYCAT_RUNNER_TEST_FAULT')
#   CITYCAT_RUNNER_TEST_HOST_SAMPLES=<json file>: synthetic host-load samples
#   (system_cpu_pct, pages_input_per_s, other_citycat_processes,
#   system_free_ram_bytes), used in turn instead of the real readings.
$script:TestHostSamples = $null
$thsPath = [string][System.Environment]::GetEnvironmentVariable('CITYCAT_RUNNER_TEST_HOST_SAMPLES')
if ($thsPath -and (Test-Path -LiteralPath $thsPath -PathType Leaf)) { $script:TestHostSamples = @([System.IO.File]::ReadAllText($thsPath) | ConvertFrom-Json) }

# ---------------------------------------------------------------------------
# CSV schemas (fixed column order; every row has every column)
# ---------------------------------------------------------------------------
$script:SummaryColumns = @(
    'session_id', 'experiment_id', 'run_id', 'rainfall_id', 'config_id', 'mesh_mode',
    'command_line', 'run_status', 'execution_status', 'output_status', 'hydro_qc_status',
    'exit_code', 'exit_code_source',
    'launch_local', 'launch_utc', 'end_local', 'end_utc',
    'wall_clock_s', 'wall_clock_source',
    'launch_delay_s', 'launch_delay_source', 'process_runtime_s', 'process_runtime_source',
    'qc_duration_s', 'mesh_bookkeeping_s', 'backup_duration_s',
    'cpu_total_s', 'cpu_user_s', 'cpu_kernel_s', 'cpu_time_source',
    'mean_cpu_cores_used',
    'peak_working_set_bytes', 'peak_working_set_source',
    'peak_private_bytes', 'peak_private_source',
    'max_sampled_working_set_bytes', 'max_sampled_private_bytes',
    'min_system_free_ram_bytes', 'n_resource_samples', 'n_failed_samples', 'monitor_interval_s',
    'mean_system_cpu_pct_excl_citycat', 'system_cpu_source', 'max_other_citycat_processes', 'other_citycat_processes_at_launch',
    'max_pages_input_per_s', 'paging_source', 'page_fault_count', 'page_fault_source',
    'io_read_bytes', 'io_write_bytes', 'io_counters_source', 'priority_class', 'processor_affinity',
    'mean_sample_cost_ms', 'contention_flag', 'contention_reasons',
    'simulation_runtime_s', 'output_frequency_s', 'expected_outputs', 'found_outputs', 'valid_outputs',
    'missing_output_indices', 'invalid_output_indices', 'nonfinite_output_indices',
    'negative_depth_output_indices', 'max_depth_status',
    'output_layout', 'output_directory', 'total_output_bytes', 'rsl_data_rows', 'validation_level', 'validation_mb_per_s',
    'citycat_log_status', 'mesh_status', 'workdir_changes', 'message'
)
$script:ResourceColumns = @(
    'session_id', 'run_id', 'sample_index', 'sample_utc', 'elapsed_s', 'sample_status',
    'cpu_total_s', 'cpu_user_s', 'cpu_kernel_s',
    'working_set_bytes', 'peak_working_set_bytes', 'private_bytes',
    'thread_count', 'handle_count', 'system_free_ram_bytes', 'free_ram_source',
    'system_cpu_pct', 'system_cpu_source', 'system_cpu_pct_excl_citycat', 'pages_input_per_s', 'paging_source',
    'other_citycat_processes', 'top_other_processes', 'sample_cost_ms', 'note'
)
$script:InventoryColumns = @(
    'session_id', 'run_id', 'file_name', 'relative_path', 'kind', 'output_index', 'sim_time_s',
    'size_bytes', 'last_write_utc', 'last_write_local', 'creation_utc', 'origin'
)
$script:ValidationColumns = @(
    'session_id', 'run_id', 'output_index', 'expected_time_s', 'file_name', 'present',
    'size_bytes', 'header_ok', 'header_time_s', 'time_ok', 'name_minutes_ok',
    'first_row_ok', 'last_row_ok', 'data_rows', 'rows_consistent', 'nonfinite_found',
    'malformed_rows', 'nonfinite_rows', 'negative_depth_rows', 'outside_extent_rows', 'off_grid_rows',
    'duplicate_coordinate_rows', 'first_problem_line', 'coordinate_sha256', 'coordinates_match_reference',
    'active_cells_ok', 'validation_s', 'validation_level', 'valid', 'errors'
)
$script:ObservationEventColumns = @(
    'session_id', 'run_id', 'event', 'file_name', 'utc', 'elapsed_s', 'size_bytes', 'poll_interval_s'
)
$script:ObservationColumns = @(
    'session_id', 'run_id', 'file_name', 'first_seen_utc', 'first_seen_elapsed_s',
    'last_size_change_utc', 'last_size_change_elapsed_s', 'last_seen_size_bytes',
    'poll_interval_s', 'provenance'
)
$script:RegistryColumns = @(
    'recorded_utc', 'session_id', 'experiment_id', 'run_id', 'rainfall_id', 'config_id',
    'run_status', 'output_directory',
    'executable_sha256', 'config_sha256', 'rainfall_sha256', 'inputs_sha256',
    'validation_level', 'hydro_qc_status', 'output_file_count', 'output_fingerprint'
)

# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
function Get-Prop {
    param($Object, [string]$Name, $Default = $null)
    if ($null -eq $Object) { return $Default }
    if ($Object -is [System.Collections.IDictionary]) {
        if ($Object.Contains($Name)) { return $Object[$Name] }
        return $Default
    }
    $p = $Object.PSObject.Properties[$Name]
    if ($null -eq $p) { return $Default }
    return $p.Value
}

function Format-Value {
    param($Value)
    if ($null -eq $Value) { return '' }
    if ($Value -is [double] -or $Value -is [single] -or $Value -is [decimal]) {
        if ([double]::IsNaN([double]$Value)) { return '' }
        return ([double]$Value).ToString('0.######', $script:Inv)
    }
    if ($Value -is [datetime]) { return $Value.ToString('o', $script:Inv) }
    if ($Value -is [bool]) { if ($Value) { return 'true' } else { return 'false' } }
    if ($Value -is [System.Array]) { return (($Value | ForEach-Object { Format-Value $_ }) -join ';') }
    return [System.Convert]::ToString($Value, $script:Inv)
}

function ConvertTo-CsvField {
    param([string]$Text)
    if ($null -eq $Text) { return '' }
    if ($Text.IndexOfAny([char[]]@(',', '"', "`r", "`n")) -ge 0) {
        return '"' + $Text.Replace('"', '""') + '"'
    }
    return $Text
}

function Add-CsvRow {
    <# Appends one row; writes the header if the file is new and refuses to
       append to a file whose header differs (schema consistency). #>
    param([string]$Path, [string[]]$Columns, $Row)
    $header = ($Columns | ForEach-Object { ConvertTo-CsvField $_ }) -join ','
    if (Test-Path -LiteralPath $Path) {
        $sr = New-Object System.IO.StreamReader($Path)
        try { $existing = $sr.ReadLine() } finally { $sr.Dispose() }
        if ($existing -ne $header) { throw "CSV schema mismatch in $Path" }
    } else {
        [System.IO.File]::AppendAllText($Path, $header + "`r`n", $script:Utf8NoBom)
    }
    $cells = foreach ($c in $Columns) { ConvertTo-CsvField (Format-Value (Get-Prop $Row $c)) }
    [System.IO.File]::AppendAllText($Path, ($cells -join ',') + "`r`n", $script:Utf8NoBom)
}

function ConvertTo-JsonReady {
    <# Deep copy for ConvertTo-Json: every DateTime becomes an ISO 8601
       round-trip string (Windows PowerShell 5.1 would write \/Date(...)\/),
       NaN and infinities become null. #>
    param($Value, [int]$Depth = 0)
    if ($null -eq $Value) { return $null }
    if ($Value -is [datetime]) { return $Value.ToString('o', $script:Inv) }
    if ($Value -is [System.DateTimeOffset]) { return $Value.ToString('o', $script:Inv) }
    if ($Value -is [double] -or $Value -is [single]) {
        if ([double]::IsNaN([double]$Value) -or [double]::IsInfinity([double]$Value)) { return $null }
        return $Value
    }
    if ($Value -is [string] -or $Value -is [System.ValueType]) { return $Value }
    if ($Depth -ge 16) { return [string]$Value }
    if ($Value -is [System.Collections.IDictionary]) {
        $o = [ordered]@{}
        foreach ($k in @($Value.Keys)) { $o[[string]$k] = ConvertTo-JsonReady $Value[$k] ($Depth + 1) }
        return $o
    }
    if ($Value -is [System.Management.Automation.PSCustomObject]) {
        $o = [ordered]@{}
        foreach ($pr in $Value.PSObject.Properties) { $o[$pr.Name] = ConvertTo-JsonReady $pr.Value ($Depth + 1) }
        return $o
    }
    if ($Value -is [System.Collections.IEnumerable]) {
        $list = New-Object System.Collections.ArrayList
        foreach ($item in $Value) { [void]$list.Add((ConvertTo-JsonReady $item ($Depth + 1))) }
        return , $list.ToArray()
    }
    return [string]$Value
}

function Write-JsonFile {
    <# Atomic: written to a temporary file, then swapped in with
       File.Replace (ReplaceFile on NTFS), so a reader or a crash never sees
       a half-written file. #>
    param([string]$Path, $Object)
    $json = ConvertTo-Json -InputObject (ConvertTo-JsonReady $Object) -Depth 16
    $tmp = $Path + '.tmp'
    [System.IO.File]::WriteAllText($tmp, $json, $script:Utf8NoBom)
    # A reader holding the file open (e.g. a monitoring script) can make the
    # replace fail on Windows: retry briefly before falling back.
    for ($i = 0; $i -lt 40; $i++) {
        try {
            if ([System.IO.File]::Exists($Path)) { [System.IO.File]::Replace($tmp, $Path, [NullString]::Value) }
            else { [System.IO.File]::Move($tmp, $Path) }
            return
        } catch [System.IO.IOException] {
            Start-Sleep -Milliseconds 50
        } catch [System.UnauthorizedAccessException] {
            Start-Sleep -Milliseconds 50
        }
    }
    Move-Item -LiteralPath $tmp -Destination $Path -Force
}

function Set-PlanRunStatus {
    <# Records a status transition of one run in execution_plan.json
       (pending -> launching -> running -> final status). #>
    param([string]$RunId, [string]$Status, [string]$Message = '', $Extra = $null)
    if ($null -eq $script:ExecPlan) { return }
    foreach ($r in $script:ExecPlan.runs) {
        if ($r.run_id -ne $RunId) { continue }
        $r.status = $Status
        $r.status_history += [ordered]@{ status = $Status; utc = (Get-Date).ToUniversalTime().ToString('o') }
        if ($Message) { $r.message = $Message }
        if ($Extra) { foreach ($k in $Extra.Keys) { $r[$k] = $Extra[$k] } }
    }
    $script:ExecPlan.updated_utc = (Get-Date).ToUniversalTime().ToString('o')
    Write-JsonFile $script:ExecPlanPath $script:ExecPlan
}

function Write-RunnerEvent {
    param([string]$Message, [string]$Level = 'INFO')
    $line = '{0} [{1}] {2}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss', $script:Inv), $Level, $Message
    Write-Host $line
    if ($script:EventLog) { [System.IO.File]::AppendAllText($script:EventLog, $line + "`r`n", $script:Utf8NoBom) }
}

function Get-Sha256 {
    param([string]$Path)
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

function Resolve-FullPath {
    param([string]$Path, [string]$Base)
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath([System.IO.Path]::Combine($Base, $Path))
}

function Get-UtcOffsetMinutes {
    param([datetime]$Local)
    return [int][System.TimeZoneInfo]::Local.GetUtcOffset($Local).TotalMinutes
}

function Join-ProcessArguments {
    param([string[]]$Items)
    $quoted = foreach ($i in $Items) {
        if ($i -match '[\s"]') { '"' + ($i -replace '"', '\"') + '"' } else { $i }
    }
    return ($quoted -join ' ')
}

function ConvertTo-Double {
    param([string]$Text)
    $d = 0.0
    $ok = [double]::TryParse($Text, [System.Globalization.NumberStyles]::Float, $script:Inv, [ref]$d)
    if ($ok) { return $d }
    return $null
}

# ---------------------------------------------------------------------------
# Host information and system memory
# ---------------------------------------------------------------------------
function Get-HostInfo {
    $info = [ordered]@{
        hostname                     = [System.Environment]::MachineName
        user                         = [System.Environment]::UserName
        logical_processors_env       = [System.Environment]::ProcessorCount
        logical_processors_cim       = $null
        physical_cores               = $null
        processor_names              = @()
        processor_max_clock_mhz      = $null
        total_physical_memory_bytes  = $null
        total_memory_source          = 'unavailable'
        os                           = [System.Environment]::OSVersion.VersionString
        os_caption                   = $null
        manufacturer_model           = $null
        powershell_version           = $PSVersionTable.PSVersion.ToString()
        powershell_edition           = [string](Get-Prop $PSVersionTable 'PSEdition' 'Desktop')
        clr_version                  = [System.Environment]::Version.ToString()
        is_64bit_process             = [System.Environment]::Is64BitProcess
        timezone_id                  = [System.TimeZoneInfo]::Local.Id
        utc_offset_minutes_at_start  = Get-UtcOffsetMinutes (Get-Date)
        notes                        = @()
    }
    if ($script:IsWin) {
        try {
            $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
            $info.total_physical_memory_bytes = [int64]$cs.TotalPhysicalMemory
            $info.total_memory_source = 'Win32_ComputerSystem.TotalPhysicalMemory'
            $info.logical_processors_cim = [int]$cs.NumberOfLogicalProcessors
            $info.manufacturer_model = ('{0} {1}' -f $cs.Manufacturer, $cs.Model)
        } catch { $info.notes += "Win32_ComputerSystem unavailable: $($_.Exception.Message)" }
        try {
            $cpus = @(Get-CimInstance -ClassName Win32_Processor -ErrorAction Stop)
            $info.processor_names = @($cpus | ForEach-Object { ([string]$_.Name).Trim() })
            $info.physical_cores = [int](($cpus | Measure-Object -Property NumberOfCores -Sum).Sum)
            $info.processor_max_clock_mhz = [int](($cpus | Measure-Object -Property MaxClockSpeed -Maximum).Maximum)
        } catch { $info.notes += "Win32_Processor unavailable: $($_.Exception.Message)" }
        try {
            $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
            $info.os_caption = ('{0} {1} build {2}' -f $os.Caption, $os.Version, $os.BuildNumber)
        } catch { $info.notes += "Win32_OperatingSystem unavailable: $($_.Exception.Message)" }
    } else {
        $info.notes += 'Non-Windows host: CIM queries skipped (test environment).'
        if (Test-Path -LiteralPath '/proc/meminfo') {
            $m = Select-String -LiteralPath '/proc/meminfo' -Pattern '^MemTotal:\s+(\d+)\s+kB' | Select-Object -First 1
            if ($m) {
                $info.total_physical_memory_bytes = [int64]$m.Matches[0].Groups[1].Value * 1024
                $info.total_memory_source = '/proc/meminfo MemTotal'
            }
        }
        if (Test-Path -LiteralPath '/proc/cpuinfo') {
            $n = Select-String -LiteralPath '/proc/cpuinfo' -Pattern '^model name\s*:\s*(.+)$' | Select-Object -First 1
            if ($n) { $info.processor_names = @($n.Matches[0].Groups[1].Value.Trim()) }
        }
    }
    return $info
}

function Get-SystemFreeRam {
    <# Returns @(bytes, source). bytes is $null when unavailable. #>
    if ($script:IsWin) {
        try {
            $os = Get-CimInstance -ClassName Win32_OperatingSystem -Property FreePhysicalMemory -ErrorAction Stop
            return @(([int64]$os.FreePhysicalMemory * 1024), 'Win32_OperatingSystem.FreePhysicalMemory')
        } catch {
            return @($null, "unavailable: $($_.Exception.Message)")
        }
    }
    if (Test-Path -LiteralPath '/proc/meminfo') {
        $m = Select-String -LiteralPath '/proc/meminfo' -Pattern '^MemAvailable:\s+(\d+)\s+kB' | Select-Object -First 1
        if ($m) { return @(([int64]$m.Matches[0].Groups[1].Value * 1024), '/proc/meminfo MemAvailable') }
    }
    return @($null, 'unavailable')
}

$script:PsapiLoaded = $null
function Get-ExitedProcessMemory {
    <# Peak working set and peak commit (private) of a process handle, read
       through psapi GetProcessMemoryInfo. Works after exit while the handle is
       open. Windows only; returns $null elsewhere or on failure. #>
    param($Process)
    if (-not $script:IsWin) { return $null }
    if ($null -eq $script:PsapiLoaded) {
        try {
            $sig = @'
[StructLayout(LayoutKind.Sequential)]
public struct PROCESS_MEMORY_COUNTERS {
    public uint cb; public uint PageFaultCount;
    public UIntPtr PeakWorkingSetSize; public UIntPtr WorkingSetSize;
    public UIntPtr QuotaPeakPagedPoolUsage; public UIntPtr QuotaPagedPoolUsage;
    public UIntPtr QuotaPeakNonPagedPoolUsage; public UIntPtr QuotaNonPagedPoolUsage;
    public UIntPtr PagefileUsage; public UIntPtr PeakPagefileUsage;
}
[DllImport("psapi.dll", SetLastError = true)]
public static extern bool GetProcessMemoryInfo(IntPtr hProcess, out PROCESS_MEMORY_COUNTERS counters, uint size);
[StructLayout(LayoutKind.Sequential)]
public struct IO_COUNTERS {
    public ulong ReadOperationCount; public ulong WriteOperationCount; public ulong OtherOperationCount;
    public ulong ReadTransferCount; public ulong WriteTransferCount; public ulong OtherTransferCount;
}
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool GetProcessIoCounters(IntPtr hProcess, out IO_COUNTERS counters);
'@
            Add-Type -Namespace CityCatRunner -Name Psapi -MemberDefinition $sig -ErrorAction Stop
            $script:PsapiLoaded = $true
        } catch { $script:PsapiLoaded = $false }
    }
    if (-not $script:PsapiLoaded) { return $null }
    try {
        $pmc = New-Object CityCatRunner.Psapi+PROCESS_MEMORY_COUNTERS
        $pmc.cb = [uint32][System.Runtime.InteropServices.Marshal]::SizeOf($pmc)
        $ok = [CityCatRunner.Psapi]::GetProcessMemoryInfo($Process.Handle, [ref]$pmc, $pmc.cb)
        if (-not $ok) { return $null }
        $res = @{ peak_ws = [int64]$pmc.PeakWorkingSetSize.ToUInt64(); peak_private = [int64]$pmc.PeakPagefileUsage.ToUInt64()
            page_faults = [int64]$pmc.PageFaultCount; io_read = $null; io_write = $null; io_error = '' }
        try {
            $io = New-Object CityCatRunner.Psapi+IO_COUNTERS
            if ([CityCatRunner.Psapi]::GetProcessIoCounters($Process.Handle, [ref]$io)) {
                $res.io_read = [int64]$io.ReadTransferCount; $res.io_write = [int64]$io.WriteTransferCount
            } else { $res.io_error = 'GetProcessIoCounters returned false' }
        } catch { $res.io_error = $_.Exception.Message }
        return $res
    } catch { return $null }
}

$script:CimPerfState = @{ cpu = $null; paging = $null }
function Get-HostLoadSample {
    <# System-wide load around the launched process: system CPU %, hard-paging
       rate (pages input/s), other CityCAT processes (same executable name,
       any path) and the top 3 other processes by CPU seconds since the
       previous sample (name and PID only: no command lines, no user names).
       $State keeps the previous CPU times between calls. #>
    param($Ctx, $Child, $State)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $h = [ordered]@{ system_cpu_pct = $null; system_cpu_source = ''; pages_input_per_s = $null; paging_source = ''
        other_citycat_processes = $null; top_other_processes = ''; system_cpu_pct_excl_citycat = $null; sample_cost_ms = $null; synthetic_free_ram = $null }
    if ($script:IsWin) {
        if ($script:CimPerfState.cpu -ne 'failed') {
            try {
                $c = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'" -Property PercentProcessorTime -ErrorAction Stop
                $h.system_cpu_pct = [double]$c.PercentProcessorTime; $h.system_cpu_source = 'Win32_PerfFormattedData_PerfOS_Processor(_Total).PercentProcessorTime'
            } catch { $script:CimPerfState.cpu = 'failed'; $h.system_cpu_source = "unavailable: $($_.Exception.Message)" }
        } else { $h.system_cpu_source = 'unavailable (first query failed)' }
        if ($script:CimPerfState.paging -ne 'failed') {
            try {
                $mm = Get-CimInstance -ClassName Win32_PerfFormattedData_PerfOS_Memory -Property PagesInputPersec -ErrorAction Stop
                $h.pages_input_per_s = [double]$mm.PagesInputPersec; $h.paging_source = 'Win32_PerfFormattedData_PerfOS_Memory.PagesInputPersec'
            } catch { $script:CimPerfState.paging = 'failed'; $h.paging_source = "unavailable: $($_.Exception.Message)" }
        } else { $h.paging_source = 'unavailable (first query failed)' }
    } else {
        $h.system_cpu_source = 'unavailable: non-Windows host (Windows performance counters)'
        $h.paging_source = 'unavailable: non-Windows host (Windows performance counters)'
    }
    $childId = -1
    if ($Child) { try { $childId = $Child.Id } catch { } }
    $names = @(@([System.IO.Path]::GetFileNameWithoutExtension($Ctx.ExePath), 'CityCat') | Select-Object -Unique)
    $others = 0
    $now = @{}
    $deltas = @()
    $elapsedS = $null
    $t = [System.Diagnostics.Stopwatch]::GetTimestamp()
    if ($null -ne $State.prev_ts) { $elapsedS = ($t - $State.prev_ts) / [double][System.Diagnostics.Stopwatch]::Frequency }
    foreach ($p in [System.Diagnostics.Process]::GetProcesses()) {
        try {
            if ($p.Id -eq $PID -or $p.Id -eq $childId -or $p.Id -eq 0) { continue }
            # Executable name only: on Linux .NET may report the command line
            # as ProcessName, and command lines must never be recorded.
            $pn = [System.IO.Path]::GetFileName(([string]$p.ProcessName).Split([char[]]@(' ', "`t"))[0])
            if ($pn.Length -gt 40) { $pn = $pn.Substring(0, 40) }
            $pn = $pn -replace '[;=()|]', '_'
            if ($names -contains $pn) { $others++ }
            $cpu = $null
            try { $cpu = $p.TotalProcessorTime.TotalSeconds } catch { }
            if ($null -eq $cpu) { continue }
            $key = '{0}|{1}' -f $p.Id, $pn
            $now[$key] = $cpu
            if ($State.prev_cpu.ContainsKey($key)) {
                $d = $cpu - [double]$State.prev_cpu[$key]
                if ($d -gt 0) { $deltas += [pscustomobject]@{ name = $pn; id = $p.Id; d = $d } }
            }
        } catch { } finally { $p.Dispose() }
    }
    $first = ($null -eq $State.prev_ts)
    $State.prev_cpu = $now; $State.prev_ts = $t
    $h.other_citycat_processes = $others
    if ($first) {
        # No previous sample (at launch): cumulative CPU seconds instead of a delta.
        $cum = @($now.Keys | ForEach-Object { $kp = $_.Split('|', 2); [pscustomobject]@{ name = $kp[1]; id = $kp[0]; d = [double]$now[$_] } })
        $h.top_other_processes = 'cumulative:' + ((@($cum | Sort-Object -Property d -Descending | Select-Object -First 3) | ForEach-Object { '{0}({1})={2}s' -f $_.name, $_.id, $_.d.ToString('0.###', $script:Inv) }) -join ';')
    } else {
        $h.top_other_processes = ((@($deltas | Sort-Object -Property d -Descending | Select-Object -First 3) | ForEach-Object { '{0}({1})={2}s' -f $_.name, $_.id, $_.d.ToString('0.###', $script:Inv) }) -join ';')
    }
    # Synthetic host samples (test hook) replace the system readings.
    if ($script:TestHostSamples) {
        $ix = [int]$State.n % $script:TestHostSamples.Count
        $ts = $script:TestHostSamples[$ix]
        $h.system_cpu_pct = Get-Prop $ts 'system_cpu_pct'; $h.system_cpu_source = 'test_hook_synthetic'
        $h.pages_input_per_s = Get-Prop $ts 'pages_input_per_s'; $h.paging_source = 'test_hook_synthetic'
        if ($null -ne (Get-Prop $ts 'other_citycat_processes')) { $h.other_citycat_processes = [int](Get-Prop $ts 'other_citycat_processes') }
        $h.synthetic_free_ram = Get-Prop $ts 'system_free_ram_bytes'
    }
    $State.n = [int]$State.n + 1
    # This process's share of the whole machine, to estimate the load of everything else.
    if ($null -ne $h.system_cpu_pct -and $null -ne $elapsedS -and $elapsedS -gt 0 -and $Child) {
        $cc = $null
        try { $Child.Refresh(); $cc = $Child.TotalProcessorTime.TotalSeconds } catch { }
        if ($null -ne $cc -and $null -ne $State.prev_child_cpu) {
            $own = 100.0 * ($cc - [double]$State.prev_child_cpu) / ($elapsedS * [System.Environment]::ProcessorCount)
            $h.system_cpu_pct_excl_citycat = [math]::Max(0.0, [double]$h.system_cpu_pct - $own)
        }
        $State.prev_child_cpu = $cc
    } elseif ($Child) {
        try { $State.prev_child_cpu = $Child.TotalProcessorTime.TotalSeconds } catch { }
    }
    $sw.Stop()
    $h.sample_cost_ms = $sw.Elapsed.TotalMilliseconds
    return $h
}

function Get-ContentionFlag {
    <# contended | not_detected | not_detected_partial (some indicators
       unavailable) | unavailable, with the reasons. Thresholds from the
       manifest 'contention' block. #>
    param($Ctx, $Agg, $MinFreeRam)
    $c = $Ctx.Contention
    $reasons = @(); $missing = @()
    if ($null -ne $Agg.max_other -and $Agg.max_other -gt $c.max_other_citycat_processes) { $reasons += "other CityCAT process(es) running: up to $($Agg.max_other)" }
    if ($null -eq $Agg.max_other) { $missing += 'other_citycat_processes' }
    if ($Agg.n_excl -gt 0) {
        $mean = $Agg.sum_excl / $Agg.n_excl
        if ($mean -gt $c.max_system_cpu_pct_excl_citycat) { $reasons += ('system CPU excluding CityCAT {0:0.#}% > {1}%' -f $mean, $c.max_system_cpu_pct_excl_citycat) }
    } else { $missing += 'system_cpu' }
    if ($null -ne $MinFreeRam -and $null -ne $Ctx.TotalMemoryBytes -and $Ctx.TotalMemoryBytes -gt 0) {
        $frac = [double]$MinFreeRam / [double]$Ctx.TotalMemoryBytes
        if ($frac -lt $c.min_free_ram_fraction) { $reasons += ('minimum free RAM {0:0.###}% of physical memory < {1}%' -f (100 * $frac), (100 * $c.min_free_ram_fraction)) }
    } else { $missing += 'free_ram' }
    if ($Agg.paging_available) {
        if ($Agg.max_consecutive_paging -ge $c.hard_paging_min_consecutive_samples) {
            $reasons += "sustained hard paging: $($Agg.max_consecutive_paging) consecutive samples >= $($c.hard_paging_pages_per_s) pages input/s"
        }
    } else { $missing += 'paging' }
    if ($reasons.Count -gt 0) { return @('contended', ($reasons -join '; ')) }
    $avail = 4 - $missing.Count
    if ($avail -le 0) { return @('unavailable', 'no contention indicator available') }
    if ($missing.Count -gt 0) { return @('not_detected_partial', ('not available: ' + ($missing -join ', '))) }
    return @('not_detected', '')
}

function Get-ProcessSample {
    param($Process)
    $s = [ordered]@{
        sample_status = 'ok'; cpu_total_s = $null; cpu_user_s = $null; cpu_kernel_s = $null
        working_set_bytes = $null; peak_working_set_bytes = $null; private_bytes = $null
        thread_count = $null; handle_count = $null; note = ''
    }
    $errs = @()
    try { $Process.Refresh() } catch { $errs += 'refresh' }
    try { $s.cpu_total_s = $Process.TotalProcessorTime.TotalSeconds } catch { $errs += 'cpu_total' }
    try { $s.cpu_user_s = $Process.UserProcessorTime.TotalSeconds } catch { $errs += 'cpu_user' }
    try { $s.cpu_kernel_s = $Process.PrivilegedProcessorTime.TotalSeconds } catch { $errs += 'cpu_kernel' }
    try { $s.working_set_bytes = $Process.WorkingSet64 } catch { $errs += 'working_set' }
    try { $s.peak_working_set_bytes = $Process.PeakWorkingSet64 } catch { $errs += 'peak_working_set' }
    try { $s.private_bytes = $Process.PrivateMemorySize64 } catch { $errs += 'private' }
    try { $s.thread_count = $Process.Threads.Count } catch { $errs += 'threads' }
    try { $s.handle_count = $Process.HandleCount } catch { $errs += 'handles' }
    if ($errs.Count -gt 0) {
        $s.note = 'unavailable: ' + ($errs -join ';')
        if ($null -eq $s.working_set_bytes -and $null -eq $s.cpu_total_s) { $s.sample_status = 'failed' } else { $s.sample_status = 'partial' }
    }
    return $s
}

# ---------------------------------------------------------------------------
# Input parsing and checks
# ---------------------------------------------------------------------------
function Read-AsciiGridHeader {
    param([string]$Path)
    $hdr = @{}
    $sr = New-Object System.IO.StreamReader($Path)
    try {
        for ($i = 0; $i -lt 6; $i++) {
            $line = $sr.ReadLine()
            if ($null -eq $line) { break }
            $parts = $line.Trim() -split '\s+'
            if ($parts.Count -lt 2) { break }
            $key = $parts[0].ToLowerInvariant()
            if ($key -notin @('ncols', 'nrows', 'xllcorner', 'yllcorner', 'xllcenter', 'yllcenter', 'cellsize', 'nodata_value')) { break }
            $hdr[$key] = ConvertTo-Double $parts[1]
        }
    } finally { $sr.Dispose() }
    foreach ($k in @('ncols', 'nrows', 'cellsize')) {
        if (-not $hdr.ContainsKey($k) -or $null -eq $hdr[$k]) { return $null }
    }
    return $hdr
}

function Read-CityCatConfig {
    param([string]$Path)
    $res = [ordered]@{ ok = $false; errors = @(); warnings = @(); runtime_s = $null; frequency_s = $null
        buildings_algorithm = $null; rainfall_spatial = $null; init_wl_spatial = $null; create_max_depth = $null; element_values = @{} }
    try {
        [xml]$x = [System.IO.File]::ReadAllText($Path)
    } catch {
        $res.errors += "config is not valid XML: $($_.Exception.Message)"
        return $res
    }
    $root = $x.DocumentElement
    if ($root.LocalName -ne 'CityCatConfiguration') { $res.errors += "unexpected root element '$($root.LocalName)'" }
    foreach ($pair in @(@('SimulationRunTime', 'runtime_s'), @('OutputFrequency', 'frequency_s'))) {
        $node = $root.SelectSingleNode($pair[0])
        if ($null -eq $node) { $res.errors += "missing <$($pair[0])>"; continue }
        $units = $node.GetAttribute('units')
        if ($units -and $units -ne 'secs') { $res.errors += "<$($pair[0])> units '$units' (expected secs)" }
        $val = ConvertTo-Double $node.InnerText.Trim()
        if ($null -eq $val -or $val -le 0) { $res.errors += "<$($pair[0])> is not a positive number" } else { $res[$pair[1]] = $val }
    }
    $ba = $root.SelectSingleNode('BuildingsAlgorithm'); if ($ba) { $res.buildings_algorithm = $ba.InnerText.Trim() }
    $rd = $root.SelectSingleNode('RainfallData'); if ($rd) { $res.rainfall_spatial = $rd.GetAttribute('spatial') }
    $iw = $root.SelectSingleNode('InitSurfaceWaterElevation'); if ($iw) { $res.init_wl_spatial = $iw.GetAttribute('spatial') }
    $md = $root.SelectSingleNode('CreateMaxDepthFile'); if ($md) { $res.create_max_depth = ($md.InnerText.Trim() -eq 'True') }
    foreach ($child in $root.ChildNodes) {
        if ($child.NodeType -eq [System.Xml.XmlNodeType]::Element) { $res.element_values[$child.LocalName] = $child.OuterXml }
    }
    if ($null -ne $res.runtime_s -and $null -ne $res.frequency_s) {
        $ratio = $res.runtime_s / $res.frequency_s
        if ([math]::Abs($ratio - [math]::Round($ratio)) -gt 1e-9) {
            $res.warnings += 'SimulationRunTime is not a multiple of OutputFrequency; the final partial interval is not expected to produce an output.'
        }
    }
    $res.ok = ($res.errors.Count -eq 0)
    return $res
}

function Test-RainfallFile {
    <# Single-zone format observed in all project files:
       '* * *' comment lines, a record count, then 'time_s value' pairs. #>
    param([string]$Path, $RuntimeS)
    $res = [ordered]@{ ok = $false; errors = @(); warnings = @(); records = $null; last_time_s = $null }
    $fi = Get-Item -LiteralPath $Path
    if ($fi.Length -eq 0) { $res.errors += 'rainfall file is empty'; return $res }
    $lines = @(Get-Content -LiteralPath $Path | Where-Object { $_.Trim() -ne '' -and -not $_.TrimStart().StartsWith('*') })
    if ($lines.Count -lt 1) { $res.errors += 'no data lines'; return $res }
    $n = 0
    if (-not [int]::TryParse($lines[0].Trim(), [ref]$n)) { $res.errors += "first data line '$($lines[0])' is not a record count"; return $res }
    $pairs = @($lines | Select-Object -Skip 1)
    if ($pairs.Count -ne $n) { $res.errors += "record count $n does not match $($pairs.Count) data pairs" }
    $prev = $null
    foreach ($p in $pairs) {
        $tok = $p.Trim() -split '\s+'
        if ($tok.Count -lt 2) { $res.errors += "malformed line '$p'"; continue }
        $t = ConvertTo-Double $tok[0]; $v = ConvertTo-Double $tok[1]
        if ($null -eq $t -or $null -eq $v) { $res.errors += "non-numeric line '$p'"; continue }
        if ($v -lt 0) { $res.errors += "negative rainfall at t=$t" }
        if ($null -ne $prev -and $t -le $prev) { $res.errors += "times not strictly increasing at t=$t" }
        $prev = $t
    }
    $res.records = $pairs.Count
    $res.last_time_s = $prev
    if ($null -ne $prev -and $null -ne $RuntimeS -and $prev -lt $RuntimeS) {
        $res.warnings += "rainfall series ends at $prev s, before SimulationRunTime $RuntimeS s"
    }
    $res.ok = ($res.errors.Count -eq 0)
    return $res
}

function Get-ExpectedOutputs {
    param([double]$RuntimeS, [double]$FrequencyS)
    $n = [int][math]::Floor($RuntimeS / $FrequencyS + 1e-9)
    $list = New-Object System.Collections.ArrayList
    for ($k = 0; $k -le $n; $k++) { [void]$list.Add([pscustomobject]@{ index = $k; time_s = $k * $FrequencyS }) }
    return , $list
}

function Get-RslFiles {
    <# Returns RSL files of one run in a directory keyed by output index. #>
    param([string]$Directory, [int]$R, [int]$C)
    $map = @{}
    if (-not (Test-Path -LiteralPath $Directory -PathType Container)) { return $map }
    $rx = '^R' + $R + '_C' + $C + '_T(\d+)_(.+)min\.rsl$'
    foreach ($f in [System.IO.Directory]::GetFiles($Directory, ('R{0}_C{1}_T*.rsl' -f $R, $C))) {
        $name = [System.IO.Path]::GetFileName($f)
        $m = [regex]::Match($name, $rx)
        if (-not $m.Success) { continue }
        $k = [int]$m.Groups[1].Value
        if ($map.ContainsKey($k)) { $map[$k].duplicates += $name; continue }
        $map[$k] = [pscustomobject]@{ path = $f; name = $name; minutes_label = $m.Groups[2].Value; duplicates = @() }
    }
    return $map
}

function Get-OutputDirectories {
    param($Ctx, [int]$R, [int]$C)
    return [ordered]@{
        legacy = [System.IO.Path]::Combine($Ctx.WorkDir, ('R{0}C{1}_SurfaceMaps' -f $R, $C))
        flat   = $Ctx.FlatDir
    }
}

function Test-RowText {
    param([string]$Line, [int]$ExpectedFields, [string]$Separator)
    $r = @{ ok = $false; nonfinite = $false }
    if ([string]::IsNullOrWhiteSpace($Line)) { return $r }
    if ($Separator -eq ',') { $tok = $Line.Trim().Split(',') } else { $tok = $Line.Trim() -split '\s+' }
    if ($tok.Count -ne $ExpectedFields) { return $r }
    foreach ($t in $tok) {
        if ($t -match '(?i)nan|inf') { $r.nonfinite = $true; continue }
        if ($null -eq (ConvertTo-Double $t)) { return $r }
    }
    $r.ok = $true
    return $r
}

function Get-FileTailLine {
    param([System.IO.FileStream]$Stream)
    $len = $Stream.Length
    $take = [int][math]::Min($len, 65536)
    [void]$Stream.Seek($len - $take, [System.IO.SeekOrigin]::Begin)
    $buf = New-Object byte[] $take
    $read = 0
    while ($read -lt $take) {
        $n = $Stream.Read($buf, $read, $take - $read)
        if ($n -le 0) { break }
        $read += $n
    }
    $text = [System.Text.Encoding]::ASCII.GetString($buf, 0, $read).TrimEnd("`r", "`n", ' ')
    $idx = $text.LastIndexOf("`n")
    if ($idx -ge 0) { return $text.Substring($idx + 1).Trim() }
    return $text.Trim()
}

$script:ValidatorLoaded = $null
$script:ValidatorLoadError = ''
function Initialize-TableValidator {
    <# Compiles CityCatTableValidator.cs (C# 5, .NET Framework 4.x) once per
       session. Full validation parses every row in compiled code: no
       per-token PowerShell loops. #>
    if ($null -ne $script:ValidatorLoaded) { return $script:ValidatorLoaded }
    if ('CityCatRunner.TableValidator' -as [type]) { $script:ValidatorLoaded = $true; return $true }
    $src = [System.IO.Path]::Combine($PSScriptRoot, 'CityCatTableValidator.cs')
    try {
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "not found: $src" }
        Add-Type -TypeDefinition ([System.IO.File]::ReadAllText($src)) -Language CSharp -ErrorAction Stop
        $script:ValidatorLoaded = $true
    } catch {
        $script:ValidatorLoadError = $_.Exception.Message
        $script:ValidatorLoaded = $false
    }
    return $script:ValidatorLoaded
}

function New-GridSpec {
    <# DEM grid for coordinate checks: lower-left corner from xllcorner, or
       xllcenter minus half a cell. #>
    param($DemHeader, [double]$CentreTolerance)
    if ($null -eq $DemHeader) { return $null }
    $cs = [double]$DemHeader['cellsize']
    $g = New-Object CityCatRunner.GridSpec
    $g.NCols = [int]$DemHeader['ncols']; $g.NRows = [int]$DemHeader['nrows']; $g.CellSize = $cs
    if ($DemHeader.ContainsKey('xllcorner') -and $null -ne $DemHeader['xllcorner']) { $g.XllCorner = [double]$DemHeader['xllcorner'] }
    elseif ($DemHeader.ContainsKey('xllcenter') -and $null -ne $DemHeader['xllcenter']) { $g.XllCorner = [double]$DemHeader['xllcenter'] - $cs / 2 }
    else { return $null }
    if ($DemHeader.ContainsKey('yllcorner') -and $null -ne $DemHeader['yllcorner']) { $g.YllCorner = [double]$DemHeader['yllcorner'] }
    elseif ($DemHeader.ContainsKey('yllcenter') -and $null -ne $DemHeader['yllcenter']) { $g.YllCorner = [double]$DemHeader['yllcenter'] - $cs / 2 }
    else { return $null }
    $g.CentreTolerance = $CentreTolerance
    return $g
}

function Add-TableCheckResult {
    <# Copies a CityCatRunner.TableCheck into a validation result and adds
       one error per problem class with the first offending line. #>
    param($R, $C, [string]$What)
    $R.data_rows = $C.DataRows
    $R.malformed_rows = $C.MalformedRows; $R.nonfinite_rows = $C.NonfiniteRows; $R.negative_depth_rows = $C.NegativeDepthRows
    $R.outside_extent_rows = $C.OutsideExtentRows; $R.off_grid_rows = $C.OffGridRows; $R.duplicate_coordinate_rows = $C.DuplicateRows
    $R.first_problem_line = $(if ($C.FirstProblemLine -gt 0) { $C.FirstProblemLine } else { $null })
    $R.coordinate_sha256 = $C.CoordinateSha256; $R.validation_s = $C.Seconds; $R.bytes_read = $C.Bytes
    if ($C.Error) { $R.errors += "read error: $($C.Error)"; $R.rows_ok = $false; return }
    if ($C.MalformedRows -gt 0) { $R.errors += ("{0}: {1} malformed row(s), first at line {2}: '{3}'" -f $What, $C.MalformedRows, $C.FirstMalformedLine, $C.FirstMalformedText) }
    if ($C.OutsideExtentRows -gt 0) { $R.errors += ('{0}: {1} row(s) outside the DEM extent, first at line {2}' -f $What, $C.OutsideExtentRows, $C.FirstOutsideExtentLine) }
    if ($C.OffGridRows -gt 0) { $R.errors += ('{0}: {1} row(s) not on a DEM cell centre, first at line {2}' -f $What, $C.OffGridRows, $C.FirstOffGridLine) }
    if ($C.DuplicateRows -gt 0) { $R.errors += ('{0}: {1} duplicate coordinate row(s), first at line {2}' -f $What, $C.DuplicateRows, $C.FirstDuplicateLine) }
    if ($C.NonfiniteRows -gt 0) { $R.nonfinite_found = $true; $R.errors += ('{0}: {1} row(s) with non-finite values (NaN, Inf or overflow), first at line {2}' -f $What, $C.NonfiniteRows, $C.FirstNonfiniteLine) }
    if ($C.NegativeDepthRows -gt 0) { $R.negative_depth_found = $true; $R.errors += ('{0}: {1} row(s) with depth below -tolerance, first at line {2}' -f $What, $C.NegativeDepthRows, $C.FirstNegativeDepthLine) }
    if ($C.DataRows -lt 1) { $R.errors += "${What}: no data rows" }
    $R.rows_ok = ($C.MalformedRows -eq 0 -and $C.OutsideExtentRows -eq 0 -and $C.OffGridRows -eq 0 -and $C.DuplicateRows -eq 0 -and $C.DataRows -ge 1)
}

function Test-RslFile {
    <# quick: header, file-name minutes, first and last data row.
       full: additionally every data row through the compiled validator
       ($Full = @{ grid; bits; neg_tol }). #>
    param([string]$Path, [double]$ExpectedTimeS, [string]$MinutesLabel, [string]$Level, $Full = $null)
    $r = [ordered]@{ size_bytes = $null; header_ok = $false; header_time_s = $null; time_ok = $false
        name_minutes_ok = $null; first_row_ok = $false; last_row_ok = $false; data_rows = $null
        nonfinite_found = $false; negative_depth_found = $false; rows_ok = $null
        malformed_rows = $null; nonfinite_rows = $null; negative_depth_rows = $null; outside_extent_rows = $null
        off_grid_rows = $null; duplicate_coordinate_rows = $null; first_problem_line = $null; coordinate_sha256 = $null
        validation_s = $null; bytes_read = $null; check = $null; errors = @() }
    $fs = $null
    try {
        $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        $r.size_bytes = $fs.Length
        if ($fs.Length -eq 0) { $r.errors += 'empty file'; return $r }
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::ASCII, $false, 65536, $true)
        $header = $sr.ReadLine()
        $first = $sr.ReadLine()
        $sr.Dispose()
        $m = [regex]::Match([string]$header, '^\s*XCen\s+YCen\s+Depth\s+Vx\s+Vy\s+T_([-+0-9.eE]+)_sec\s*$')
        if ($m.Success) {
            $r.header_ok = $true
            $r.header_time_s = ConvertTo-Double $m.Groups[1].Value
            if ($null -ne $r.header_time_s -and [math]::Abs($r.header_time_s - $ExpectedTimeS) -le 1e-3) { $r.time_ok = $true }
            else { $r.errors += "header time $($r.header_time_s) s does not match expected $ExpectedTimeS s" }
        } else { $r.errors += "unexpected header '$header'" }
        $mins = ConvertTo-Double $MinutesLabel
        if ($null -ne $mins) {
            $r.name_minutes_ok = ([math]::Abs($mins * 60.0 - $ExpectedTimeS) -le 1e-3)
            if (-not $r.name_minutes_ok) { $r.errors += "file name minutes '$MinutesLabel' do not match expected $ExpectedTimeS s" }
        }
        $fr = Test-RowText $first 5 ' '
        $r.first_row_ok = $fr.ok
        if (-not $fr.ok) { $r.errors += 'first data row missing or malformed' }
        $lastLine = Get-FileTailLine $fs
        $lr = Test-RowText $lastLine 5 ' '
        $r.last_row_ok = $lr.ok
        if (-not $lr.ok) { $r.errors += 'last data row malformed (truncated file?)' }
        $r.nonfinite_found = ($fr.nonfinite -or $lr.nonfinite)
        $fs.Dispose(); $fs = $null
        if ($Level -eq 'full') {
            $c = [CityCatRunner.TableValidator]::Validate($Path, $false, $Full.grid, [double]$Full.neg_tol, $Full.bits)
            $r.check = $c
            Add-TableCheckResult $r $c 'rows'
        }
    } catch {
        $r.errors += "read error: $($_.Exception.Message)"
        $r.rows_ok = $false
    } finally {
        if ($fs) { $fs.Dispose() }
    }
    return $r
}

function Test-MaxDepthFile {
    <# Header and first row (quick); every row through the compiled
       validator (full, $Full = @{ grid; bits; neg_tol }). #>
    param([string]$Path, [string]$Level, $Full = $null)
    $r = [ordered]@{ present = $false; header_ok = $false; data_rows = $null; nonfinite_found = $false; negative_depth_found = $false
        rows_ok = $null; malformed_rows = $null; nonfinite_rows = $null; negative_depth_rows = $null; outside_extent_rows = $null
        off_grid_rows = $null; duplicate_coordinate_rows = $null; first_problem_line = $null; coordinate_sha256 = $null
        validation_s = $null; bytes_read = $null; check = $null; errors = @() }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $r }
    $r.present = $true
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::ASCII, $false, 65536, $true)
        $h = $sr.ReadLine(); $first = $sr.ReadLine(); $sr.Dispose()
        $r.header_ok = ($h -match '^\s*XCen,YCen,Depth\s*$')
        if (-not $r.header_ok) { $r.errors += "unexpected max-depth header '$h'" }
        $fr = Test-RowText $first 3 ','
        if (-not $fr.ok) { $r.errors += 'max-depth first row missing or malformed' }
    } finally { $fs.Dispose() }
    if ($Level -eq 'full') {
        $c = [CityCatRunner.TableValidator]::Validate($Path, $true, $Full.grid, [double]$Full.neg_tol, $Full.bits)
        $r.check = $c
        Add-TableCheckResult $r $c 'max-depth'
    }
    return $r
}

# ---------------------------------------------------------------------------
# Working-directory snapshots and mesh records
# ---------------------------------------------------------------------------
function Get-DirSnapshot {
    param([string]$Directory)
    $snap = @{}
    foreach ($f in [System.IO.Directory]::GetFiles($Directory)) {
        $fi = New-Object System.IO.FileInfo($f)
        $snap[$fi.Name] = @{ size = $fi.Length; mtime = $fi.LastWriteTimeUtc.Ticks }
    }
    return $snap
}

function Compare-DirSnapshot {
    param($Before, $After, $Ctx)
    $changes = New-Object System.Collections.ArrayList
    foreach ($name in $After.Keys) {
        if ($name -match '^R\d+_C\d+_' -or $name -like '*.rsl') { continue }
        if ($name -eq $Ctx.LogFileName -or $name -eq $Ctx.LockName) { continue }
        if (-not $Before.ContainsKey($name)) { [void]$changes.Add(@{ name = $name; change = 'created' }); continue }
        $b = $Before[$name]; $a = $After[$name]
        if ($b.size -ne $a.size -or $b.mtime -ne $a.mtime) { [void]$changes.Add(@{ name = $name; change = 'modified' }) }
    }
    foreach ($name in $Before.Keys) {
        if ($name -eq $Ctx.LogFileName -or $name -eq $Ctx.LockName) { continue }
        if (-not $After.ContainsKey($name)) { [void]$changes.Add(@{ name = $name; change = 'deleted' }) }
    }
    return , $changes
}

function Get-MeshInputState {
    <# Current state of every mesh-relevant input: 'sha256:<hex>' when the
       file exists, 'absent' otherwise, so that adding or removing an
       optional input changes the fingerprint as well as modifying one.
       Hashes are recomputed; only pre-flight passes $Cache (path -> SHA-256
       computed moments earlier for the same files). #>
    param($Ctx, $Cache = $null)
    $state = [ordered]@{}
    foreach ($in in $Ctx.MeshInputSpecs) {
        if ($in.declared_null) { $state[$in.key] = 'declared_null'; continue }
        if (Test-Path -LiteralPath $in.path -PathType Leaf) {
            if ($Cache -and $Cache.ContainsKey($in.path)) { $state[$in.key] = 'sha256:' + $Cache[$in.path] }
            else { $state[$in.key] = 'sha256:' + (Get-Sha256 $in.path) }
        }
        else { $state[$in.key] = 'absent' }
    }
    return $state
}

function Get-MeshConfigElements {
    <# Every top-level config element except the run-specific ones
       (SimulationRunTime, OutputFrequency, RainfallData) and any listed in
       mesh.ignore_config_elements (recorded in session metadata). #>
    param($Ctx, $Config)
    $cfg = [ordered]@{}
    foreach ($k in @($Config.element_values.Keys | Sort-Object)) {
        if ($Ctx.MeshIgnoredConfigElements -contains $k) { continue }
        $cfg[$k] = [string]$Config.element_values[$k]
    }
    return $cfg
}

function Get-MeshFingerprint {
    param($Ctx, $Config, $InputState)
    if ($null -eq $InputState) { $InputState = $Ctx.MeshInputState }
    return [ordered]@{
        executable_sha256        = $Ctx.ExeSha
        inputs                   = $InputState
        config_elements          = Get-MeshConfigElements $Ctx $Config
        ignored_config_elements  = $Ctx.MeshIgnoredConfigElements
    }
}

function Compare-MeshState {
    <# Reasons why two key -> value maps differ, naming added, removed and
       modified keys. #>
    param($Want, $Have, [string]$What, [string]$Since, [string[]]$Ignore = @())
    $reasons = @()
    $keys = @(@($Want.Keys) + @(Get-PropNames $Have) | Select-Object -Unique)
    foreach ($k in $keys) {
        if ($Ignore -contains $k) { continue }
        $w = Get-Prop $Want $k; $h = Get-Prop $Have $k
        if ($w -eq $h) { continue }
        if ($null -eq $h -or $h -eq 'absent') { $reasons += "$What '$k' added (or not recorded) $Since" }
        elseif ($null -eq $w -or $w -eq 'absent') { $reasons += "$What '$k' removed $Since" }
        else { $reasons += "$What '$k' differs from the one used to create the mesh ($Since)" }
    }
    return $reasons
}

function Get-PropNames {
    param($Object)
    if ($null -eq $Object) { return @() }
    if ($Object -is [System.Collections.IDictionary]) { return @($Object.Keys) }
    return @($Object.PSObject.Properties | ForEach-Object { $_.Name })
}

function Get-MeshFileState {
    <# size, last-write ticks and SHA-256 of mesh files in the working directory. #>
    param($Ctx, [string[]]$Names, [switch]$NoHash)
    $list = @()
    foreach ($n in $Names) {
        $path = [System.IO.Path]::Combine($Ctx.WorkDir, $n)
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { $list += [ordered]@{ name = $n; exists = $false }; continue }
        $len = (New-Object System.IO.FileInfo($path)).Length
        $ticks = [System.IO.File]::GetLastWriteTimeUtc($path).Ticks
        $sha = $null
        if (-not $NoHash) { $sha = Get-Sha256 $path }
        $list += [ordered]@{ name = $n; exists = $true; size_bytes = $len; mtime_ticks = $ticks
            last_write_utc = (New-Object System.DateTime($ticks, [System.DateTimeKind]::Utc)).ToString('o'); sha256 = $sha }
    }
    return $list
}

function Set-MeshRecordStatus {
    <# Marks a mesh record (runner or explicit-files record) e.g. invalidated;
       an archived copy keeps the history. #>
    param($Ctx, [string]$Path, [string]$Status, [string]$Reason, [string]$RunId)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
    $rec = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    $rec.status = $Status
    $rec | Add-Member -NotePropertyName status_changed_utc -NotePropertyValue ((Get-Date).ToUniversalTime().ToString('o')) -Force
    $rec | Add-Member -NotePropertyName status_reason -NotePropertyValue $Reason -Force
    $rec | Add-Member -NotePropertyName status_changed_by -NotePropertyValue ("{0}/{1}" -f $Ctx.SessionId, $RunId) -Force
    Write-JsonFile $Path $rec
    Copy-Item -LiteralPath $Path -Destination ([System.IO.Path]::Combine($Ctx.MeshDir, ('{0}_{1}_{2}_{3}' -f $Status, $Ctx.SessionId, $RunId, [System.IO.Path]::GetFileName($Path)))) -Force
    Write-RunnerEvent "${RunId}: mesh record $([System.IO.Path]::GetFileName($Path)) set to '$Status': $Reason" 'WARN'
}

function Get-ActiveMeshRecord {
    <# The record whose mesh files a run may touch: the runner record or the
       explicit-files record, whichever applies. Returns @{ path; record } or $null. #>
    param($Ctx)
    $path = $Ctx.MeshRecordPath
    if ($Ctx.MeshSource -eq 'explicit_files') { $path = $Ctx.ExplicitMeshRecordPath }
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return $null }
    $rec = Get-Content -LiteralPath $path -Raw | ConvertFrom-Json
    return @{ path = $path; record = $rec }
}

function Test-AsciiHeaderMatch {
    <# For mesh files that start with an ESRI ASCII header (the legacy
       Domain_DEM.ASC.mod does), compare the grid definition with the DEM. #>
    param([string]$MeshPath, $DemHeader)
    $h = Read-AsciiGridHeader $MeshPath
    if ($null -eq $h) { return $null }
    foreach ($k in @('ncols', 'nrows', 'cellsize', 'xllcorner', 'yllcorner')) {
        if ($h.ContainsKey($k) -and $DemHeader.ContainsKey($k)) {
            if ([math]::Abs([double]$h[$k] - [double]$DemHeader[$k]) -gt 1e-6) { return "grid $k differs from DEM ($($h[$k]) vs $($DemHeader[$k]))" }
        }
    }
    return ''
}

function Test-MeshReuse {
    <# Conservative -rmesh gate. Re-hashes every mesh-relevant input
       immediately before the launch and blocks if anything changed since
       pre-flight or since mesh creation (inputs added, removed or modified,
       config elements, executable, mesh files). #>
    param($Ctx, $Config)
    $res = [ordered]@{ ok = $false; status = ''; source = $Ctx.MeshSource; reasons = @(); files = @(); record = $null; first_use = $false; input_state = $null }
    $validated = @($Ctx.ReuseValidatedHashes) -contains $Ctx.ExeSha
    if (-not $validated -and -not $Ctx.AllowUnvalidatedReuse) {
        $res.status = 'blocked_reuse_not_validated'
        $res.reasons += 'mesh reuse has not been validated for this executable SHA-256; add it to mesh.reuse_validated_for_executable_sha256 after the reuse-equivalence test, or set mesh.allow_unvalidated_reuse for that test only'
        return $res
    }
    $now = Get-MeshInputState $Ctx
    $res.input_state = $now
    $res.reasons += Compare-MeshState $now $Ctx.MeshInputState 'input' 'since pre-flight'
    $want = Get-MeshFingerprint $Ctx $Config $now
    $names = @()
    $recFiles = @{}
    if ($Ctx.MeshSource -eq 'explicit_files') {
        # Experimental only: hashed at first use, verified at every later use and after each run.
        if (@($Ctx.ExplicitMeshFiles).Count -eq 0) { $res.status = 'blocked_mesh_unavailable'; $res.reasons += 'mesh.source is explicit_files but mesh.explicit_mesh_files is empty'; return $res }
        $names = @($Ctx.ExplicitMeshFiles)
        $res.record = $Ctx.ExplicitMeshRecordPath
        $rec = $null
        if (Test-Path -LiteralPath $Ctx.ExplicitMeshRecordPath -PathType Leaf) { $rec = Get-Content -LiteralPath $Ctx.ExplicitMeshRecordPath -Raw | ConvertFrom-Json }
        $sameList = $false
        if ($rec) { $sameList = ((@(@($rec.mesh_files) | ForEach-Object { $_.name }) | Sort-Object) -join '|') -eq ((@($names) | Sort-Object) -join '|') }
        if (-not $rec -or -not $sameList) {
            $res.first_use = $true
        } else {
            if ((Get-Prop $rec 'status') -ne 'valid') { $res.status = 'blocked_mesh_unavailable'; $res.reasons += "explicit mesh record status is '$(Get-Prop $rec 'status')' ($(Get-Prop $rec 'status_reason'))"; return $res }
            foreach ($f in @($rec.mesh_files)) { $recFiles[$f.name] = $f }
            $have = Get-Prop $rec 'fingerprint'
            if ((Get-Prop $have 'executable_sha256') -ne $want.executable_sha256) { $res.reasons += 'explicit mesh files were first used with a different executable' }
            $res.reasons += Compare-MeshState $want.inputs (Get-Prop $have 'inputs') 'input' 'since the explicit mesh files were first used'
            $res.reasons += Compare-MeshState $want.config_elements (Get-Prop $have 'config_elements') 'config element' 'since the explicit mesh files were first used' $Ctx.MeshIgnoredConfigElements
        }
    } else {
        if (-not (Test-Path -LiteralPath $Ctx.MeshRecordPath)) {
            $res.status = 'blocked_mesh_unavailable'
            $res.reasons += "no mesh record at $($Ctx.MeshRecordPath); run a mesh_mode=create run first"
            return $res
        }
        $rec = Get-Content -LiteralPath $Ctx.MeshRecordPath -Raw | ConvertFrom-Json
        $res.record = $Ctx.MeshRecordPath
        if ((Get-Prop $rec 'status') -ne 'valid') { $res.status = 'blocked_mesh_unavailable'; $res.reasons += "mesh record status is '$(Get-Prop $rec 'status')' $(Get-Prop $rec 'status_reason' '')".Trim(); return $res }
        foreach ($f in @(Get-Prop $rec 'mesh_files' @())) { $names += $f.name; $recFiles[$f.name] = $f }
        if ($names.Count -eq 0) { $res.status = 'blocked_mesh_unavailable'; $res.reasons += 'mesh record lists no files'; return $res }
        $have = Get-Prop $rec 'fingerprint'
        if ((Get-Prop $have 'executable_sha256') -ne $want.executable_sha256) { $res.reasons += 'mesh was created by a different executable' }
        $res.reasons += Compare-MeshState $want.inputs (Get-Prop $have 'inputs') 'input' 'since mesh creation'
        $res.reasons += Compare-MeshState $want.config_elements (Get-Prop $have 'config_elements') 'config element' 'since mesh creation' $Ctx.MeshIgnoredConfigElements
    }
    $inputTimes = @()
    foreach ($in in $Ctx.MeshInputSpecs) { if (-not $in.declared_null -and (Test-Path -LiteralPath $in.path -PathType Leaf)) { $inputTimes += [System.IO.File]::GetLastWriteTimeUtc($in.path) } }
    foreach ($f in (Get-MeshFileState $Ctx $names)) {
        if (-not $f.exists) { $res.reasons += "mesh file missing: $($f.name)"; continue }
        if ($f.size_bytes -eq 0) { $res.reasons += "mesh file empty: $($f.name)" }
        if ($recFiles.ContainsKey($f.name)) {
            $rf = $recFiles[$f.name]
            if ($null -ne (Get-Prop $rf 'size_bytes') -and $f.size_bytes -ne [int64]$rf.size_bytes) { $res.reasons += "mesh file size changed: $($f.name)" }
            if ((Get-Prop $rf 'sha256') -and $f.sha256 -ne $rf.sha256) { $res.reasons += "mesh file content changed: $($f.name)" }
        }
        foreach ($t in $inputTimes) { if ($t.Ticks -gt $f.mtime_ticks) { $res.reasons += "an input file is newer than mesh file $($f.name)"; break } }
        $hm = Test-AsciiHeaderMatch ([System.IO.Path]::Combine($Ctx.WorkDir, $f.name)) $Ctx.DemHeader
        if ($hm) { $res.reasons += "$($f.name): $hm" }
        $res.files += $f
    }
    if ($res.reasons.Count -gt 0) { $res.status = 'blocked_mesh_incompatible'; return $res }
    if ($res.first_use) {
        Write-JsonFile $Ctx.ExplicitMeshRecordPath ([ordered]@{
            status = 'valid'; source = 'explicit_files_first_use'; created_utc = (Get-Date).ToUniversalTime().ToString('o')
            session_id = $Ctx.SessionId; detection = 'listed in mesh.explicit_mesh_files; hashed at first use (experimental testing only)'
            mesh_files = $res.files; fingerprint = $want })
    }
    $res.ok = $true
    if ($Ctx.MeshSource -eq 'explicit_files') { $res.status = 'reuse_explicit_files_checked' } else { $res.status = 'reuse_verified' }
    if (-not $validated) { $res.status += '_unvalidated_executable' }
    return $res
}

function Save-MeshRecord {
    <# Mesh files are what the create run wrote (new or modified top-level
       files), never a fixed list. Status 'valid' only for a create run that
       reached completed_validated (full validation) with its inputs unchanged
       during the run; otherwise 'create_unvalidated', which blocks reuse. #>
    param($Ctx, $Run, $Config, $Changes, [string[]]$ExcludeNames, [string]$RunStatus)
    $names = @()
    foreach ($c in $Changes) {
        if ($c.change -eq 'deleted') { continue }
        if ($Ctx.InputNames -contains $c.name -or $ExcludeNames -contains $c.name) { continue }
        $names += $c.name
    }
    $files = @(Get-MeshFileState $Ctx $names)
    foreach ($f in $files) {
        $fn = $f.name
        $f.change = @($Changes | Where-Object { $_.name -eq $fn })[0].change
    }
    $now = Get-MeshInputState $Ctx
    $changedDuring = @(Compare-MeshState $now $Ctx.MeshInputState 'input' 'during the create run')
    $status = 'valid'; $reason = ''
    if ($files.Count -eq 0) { $status = 'no_mesh_files_detected'; $reason = 'the create run wrote no new or modified top-level file' }
    elseif ($RunStatus -ne 'completed_validated') { $status = 'create_unvalidated'; $reason = "create run status is $RunStatus (only completed_validated with full validation gives a valid mesh)" }
    elseif ($changedDuring.Count -gt 0) { $status = 'create_unvalidated'; $reason = ($changedDuring -join '; ') }
    $rec = [ordered]@{
        status            = $status
        status_reason     = $reason
        created_utc       = (Get-Date).ToUniversalTime().ToString('o')
        session_id        = $Ctx.SessionId
        run_id            = $Run.run_id
        create_run_status = $RunStatus
        validation_level  = $Ctx.ValidationLevel
        detection         = 'new or modified top-level files in the working directory during the -cmesh run, excluding outputs, the CityCAT log, the lock file and inputs'
        mesh_files        = $files
        fingerprint       = Get-MeshFingerprint $Ctx $Config $now
    }
    Write-JsonFile $Ctx.MeshRecordPath $rec
    Copy-Item -LiteralPath $Ctx.MeshRecordPath -Destination ([System.IO.Path]::Combine($Ctx.MeshDir, ('mesh_record_{0}_{1}.json' -f $Ctx.SessionId, $Run.run_id)))
    return $rec
}

function Suspend-MeshRecord {
    <# A create run is about to overwrite the mesh: archive the current record
       so it cannot be used if the create run fails. #>
    param($Ctx, [string]$RunId)
    if (Test-Path -LiteralPath $Ctx.MeshRecordPath) {
        $dest = [System.IO.Path]::Combine($Ctx.MeshDir, ('superseded_{0}_{1}_current_mesh.json' -f $Ctx.SessionId, $RunId))
        Move-Item -LiteralPath $Ctx.MeshRecordPath -Destination $dest
    }
}

# ---------------------------------------------------------------------------
# Locking
# ---------------------------------------------------------------------------
function Enter-DirectoryLock {
    param($Ctx)
    $path = [System.IO.Path]::Combine($Ctx.WorkDir, $Ctx.LockName)
    $previous = $null
    try {
        $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
    } catch {
        throw "Working directory is locked by another runner ($path): $($_.Exception.Message)"
    }
    if ($fs.Length -gt 0) {
        $sr = New-Object System.IO.StreamReader($fs, $script:Utf8NoBom, $false, 4096, $true)
        $previous = $sr.ReadToEnd(); $sr.Dispose()
        $alive = Test-RecordedChildAlive $previous
        if ($null -ne $alive) {
            $fs.Dispose()
            throw "Working directory is locked: CityCAT process PID $alive started by an earlier runner session is still running (${path}: $($previous -replace "`r`n", ' ')). Wait for it to finish or stop it, then retry."
        }
    }
    $fs.SetLength(0)
    $text = "session_id=$($Ctx.SessionId)`r`nhost=$([System.Environment]::MachineName)`r`npid=$PID`r`nstarted_utc=$((Get-Date).ToUniversalTime().ToString('o'))`r`n"
    $bytes = $script:Utf8NoBom.GetBytes($text)
    $fs.Write($bytes, 0, $bytes.Length); $fs.Flush()
    $script:LockStream = $fs
    return $previous
}

function Update-LockChild {
    <# Adds the running child to the lock file, so that a later runner can
       tell whether a CityCAT process of this session is still alive. #>
    param($Ctx, $Process, [string]$RunId)
    if (-not $script:LockStream) { return }
    $st = ''
    try { $st = $Process.StartTime.ToUniversalTime().ToString('o') } catch { }
    $text = "session_id=$($Ctx.SessionId)`r`nhost=$([System.Environment]::MachineName)`r`npid=$PID`r`nchild_pid=$($Process.Id)`r`nchild_start_utc=$st`r`nchild_run_id=$RunId`r`n"
    $bytes = $script:Utf8NoBom.GetBytes($text)
    $script:LockStream.SetLength(0)
    $script:LockStream.Write($bytes, 0, $bytes.Length); $script:LockStream.Flush()
}

function Test-RecordedChildAlive {
    <# Lock-file text -> PID of a recorded CityCAT child that is still
       running (same PID and start time), else $null. #>
    param([string]$Text)
    if (-not $Text) { return $null }
    $m = [regex]::Match($Text, 'child_pid=(\d+)')
    if (-not $m.Success) { return $null }
    $cpid = [int]$m.Groups[1].Value
    $p = Get-Process -Id $cpid -ErrorAction SilentlyContinue
    if ($null -eq $p) { return $null }
    $ms = [regex]::Match($Text, 'child_start_utc=(\S+)')
    if ($ms.Success) {
        $rec = [datetime]::MinValue
        if ([datetime]::TryParse($ms.Groups[1].Value, $script:Inv, [System.Globalization.DateTimeStyles]::RoundtripKind, [ref]$rec)) {
            try { if ([math]::Abs(($p.StartTime.ToUniversalTime() - $rec.ToUniversalTime()).TotalSeconds) -gt 2) { return $null } } catch { }
        }
    }
    return $cpid
}

function Exit-DirectoryLock {
    param($Ctx)
    if ($script:LockStream) {
        $script:LockStream.Dispose()
        $script:LockStream = $null
        try { Remove-Item -LiteralPath ([System.IO.Path]::Combine($Ctx.WorkDir, $Ctx.LockName)) -Force } catch { }
    }
}

# ---------------------------------------------------------------------------
# Output observation during the run (estimates, labelled as such)
# ---------------------------------------------------------------------------
function Update-OutputObservations {
    <# Polls the output folders. Every first sighting and size change is
       appended at once to output_observation_events.csv, so the observations
       survive a hard kill of the runner; output_observations.csv (one row
       per file) is written after the run. #>
    param($Obs, $Dirs, [int]$R, [int]$C, [double]$Elapsed, $Ctx = $null, [string]$RunId = '')
    $nowUtc = (Get-Date).ToUniversalTime()
    foreach ($d in $Dirs) {
        if (-not (Test-Path -LiteralPath $d -PathType Container)) { continue }
        foreach ($f in [System.IO.Directory]::GetFiles($d, ('R{0}_C{1}_*' -f $R, $C))) {
            $name = [System.IO.Path]::GetFileName($f)
            $size = (New-Object System.IO.FileInfo($f)).Length
            $ev = $null
            if (-not $Obs.ContainsKey($name)) {
                $Obs[$name] = @{ first_seen_utc = $nowUtc; first_seen_elapsed_s = $Elapsed; last_size_change_utc = $nowUtc; last_size_change_elapsed_s = $Elapsed; size = $size }
                $ev = 'first_seen'
            } elseif ($Obs[$name].size -ne $size) {
                $Obs[$name].size = $size; $Obs[$name].last_size_change_utc = $nowUtc; $Obs[$name].last_size_change_elapsed_s = $Elapsed
                $ev = 'size_changed'
            }
            if ($ev -and $Ctx) {
                Add-CsvRow $Ctx.ObservationEventCsv $script:ObservationEventColumns ([ordered]@{
                    session_id = $Ctx.SessionId; run_id = $RunId; event = $ev; file_name = $name; utc = $nowUtc.ToString('o')
                    elapsed_s = $Elapsed; size_bytes = $size; poll_interval_s = $Ctx.PollInterval })
            }
        }
    }
}

# ---------------------------------------------------------------------------
# Manifest loading and validation
# ---------------------------------------------------------------------------
function Get-DiskEstimate {
    <# Space needed by the requested runs: per run (expected outputs + 1 if
       CreateMaxDepthFile) x cells x bytes per row. Cells: expected_active_cells,
       else DEM ncols x nrows (upper bound). Bytes per row: manifest
       disk_estimate.bytes_per_row, else the latest validated run in this
       log root, else 41 (400-cell test box). Runs that will be skipped or
       blocked by existing outputs write nothing. #>
    param($Ctx, $M, $Runs, $Plans)
    $res = [ordered]@{ status = 'not_estimated'; estimate_bytes = $null; free_bytes = $null; free_source = ''; bytes_per_row = $null
        bytes_per_row_source = ''; runs = @(); message = '' }
    $bpr = ConvertTo-Double ([string](Get-Prop (Get-Prop $M 'disk_estimate') 'bytes_per_row' ''))
    if ($null -ne $bpr -and $bpr -gt 0) { $res.bytes_per_row = $bpr; $res.bytes_per_row_source = 'manifest disk_estimate.bytes_per_row' }
    else {
        $best = $null
        $sroot = [System.IO.Path]::Combine($Ctx.LogRoot, 'sessions')
        if (Test-Path -LiteralPath $sroot -PathType Container) {
            foreach ($f in @(Get-ChildItem -LiteralPath $sroot -Filter 'simulation_summary.csv' -Recurse -File | Sort-Object LastWriteTimeUtc -Descending)) {
                foreach ($r in @(Import-Csv -LiteralPath $f.FullName)) {
                    $rows = [int64]0; $bytes = [int64]0; $nout = 0
                    if ($r.run_status -ne 'completed_validated') { continue }
                    if (-not [int64]::TryParse([string]$r.rsl_data_rows, [ref]$rows) -or -not [int64]::TryParse([string]$r.total_output_bytes, [ref]$bytes) -or -not [int]::TryParse([string]$r.found_outputs, [ref]$nout)) { continue }
                    $files = $nout + $(if ((Get-Prop $r 'max_depth_status') -eq 'valid') { 1 } else { 0 })
                    if ($rows -gt 0 -and $files -gt 0) { $best = @{ bpr = $bytes / [double]($files * $rows); src = "previous run $($r.run_id) in session $($r.session_id)" }; break }
                }
                if ($best) { break }
            }
        }
        if ($best) { $res.bytes_per_row = $best.bpr; $res.bytes_per_row_source = $best.src }
        else { $res.bytes_per_row = 41.0; $res.bytes_per_row_source = 'default: 41 bytes per row measured on the 400-cell test box' }
    }
    $demCells = $null
    if ($Ctx.DemHeader) { $demCells = [int64]$Ctx.DemHeader['ncols'] * [int64]$Ctx.DemHeader['nrows'] }
    $total = 0.0
    foreach ($r in $Runs) {
        $pl = $Plans[$r.run_id]
        $st = Get-Prop (Get-Prop $pl 'existing_outputs') 'state' 'none'
        if ($st -in @('previously_validated', 'unverified')) { continue }
        $cells = $null; $csrc = ''
        if ($null -ne $r.expected_active_cells) { $cells = [int64]$r.expected_active_cells; $csrc = 'expected_active_cells' }
        elseif ($null -ne $demCells) { $cells = $demCells; $csrc = 'DEM ncols x nrows (upper bound)' }
        if ($null -eq $cells) { $res.runs += [ordered]@{ run_id = $r.run_id; bytes = $null; cells_source = 'unknown' }; continue }
        $files = @($pl.expected).Count + $(if ($pl.create_max_depth) { 1 } else { 0 })
        $b = $files * $cells * $res.bytes_per_row
        $total += $b
        $res.runs += [ordered]@{ run_id = $r.run_id; files = $files; cells = $cells; cells_source = $csrc; bytes = [int64]$b }
    }
    $res.estimate_bytes = [int64]$total
    try {
        $outRoot = $Ctx.WorkDir
        if ($Ctx.OutputLayout -eq 'flat') { $outRoot = $Ctx.FlatDir }
        $di = New-Object System.IO.DriveInfo([System.IO.Path]::GetPathRoot($outRoot))
        $res.free_bytes = $di.AvailableFreeSpace; $res.free_source = "DriveInfo($($di.Name)).AvailableFreeSpace"
    } catch { $res.free_source = "unavailable: $($_.Exception.Message)"; return $res }
    $gb = [math]::Round($total / 1GB, 2); $fgb = [math]::Round($res.free_bytes / 1GB, 2)
    if ($res.free_bytes -lt $total) { $res.status = 'insufficient'; $res.message = "estimated output size $gb GiB exceeds free disk space $fgb GiB ($($res.bytes_per_row_source)); free space or reduce the runs" }
    elseif ($res.free_bytes -lt 1.5 * $total) { $res.status = 'low'; $res.message = "free disk space $fgb GiB is less than 1.5 x the estimated output size $gb GiB" }
    else { $res.status = 'ok' }
    return $res
}

function Get-RunSpecs {
    param($M)
    $errors = @()
    $specs = New-Object System.Collections.ArrayList
    $runs = @(Get-Prop $M 'runs' @())
    if ($runs.Count -eq 0) { $errors += 'manifest has no runs' }
    $ids = @{}; $pairs = @{}
    $i = 0
    foreach ($r in $runs) {
        $i++
        $rid = Get-Prop $r 'rainfall_id'; $cid = Get-Prop $r 'config_id'
        $ri = 0; $ci = 0
        if (-not [int]::TryParse([string]$rid, [ref]$ri) -or $ri -lt 0) { $errors += "run #${i}: rainfall_id '$rid' is not a non-negative integer"; continue }
        if (-not [int]::TryParse([string]$cid, [ref]$ci) -or $ci -lt 0) { $errors += "run #${i}: config_id '$cid' is not a non-negative integer"; continue }
        $runId = [string](Get-Prop $r 'run_id' ('R{0}C{1}' -f $ri, $ci))
        if ($runId -notmatch '^[A-Za-z0-9_.-]+$') { $errors += "run #${i}: run_id '$runId' must match [A-Za-z0-9_.-]+" }
        $mode = [string](Get-Prop $r 'mesh_mode' '')
        if ($mode -notin @('create', 'reuse', 'none')) { $errors += "run '$runId': mesh_mode must be create, reuse or none" }
        if ($ids.ContainsKey($runId)) { $errors += "duplicate run_id '$runId'" } else { $ids[$runId] = $true }
        $pk = "$ri/$ci"
        $eac = Get-Prop $r 'expected_active_cells' (Get-Prop (Get-Prop $M 'validation') 'expected_active_cells')
        $eacI = [int64]0
        if ($null -ne $eac -and (-not [int64]::TryParse([string]$eac, [ref]$eacI) -or $eacI -lt 1)) { $errors += "run '$runId': expected_active_cells must be a positive integer" }
        if ($pairs.ContainsKey($pk)) { $errors += "rainfall_id $ri with config_id $ci appears more than once (runs would share one output set)" } else { $pairs[$pk] = $true }
        [void]$specs.Add([pscustomobject]@{
            run_id = $runId; rainfall_id = $ri; config_id = $ci; mesh_mode = $mode
            max_runtime_s = Get-Prop $r 'max_runtime_seconds' (Get-Prop $M 'max_runtime_seconds')
            expected_active_cells = Get-Prop $r 'expected_active_cells' (Get-Prop (Get-Prop $M 'validation') 'expected_active_cells')
            notes = [string](Get-Prop $r 'notes' '')
        })
    }
    return @{ specs = $specs; errors = $errors }
}

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------
function New-SummaryRow {
    param($Ctx, $Run)
    $row = [ordered]@{}
    foreach ($c in $script:SummaryColumns) { $row[$c] = $null }
    $row.session_id = $Ctx.SessionId; $row.experiment_id = $Ctx.ExperimentId
    $row.run_id = $Run.run_id; $row.rainfall_id = $Run.rainfall_id; $row.config_id = $Run.config_id
    $row.mesh_mode = $Run.mesh_mode; $row.monitor_interval_s = $Ctx.MonitorInterval
    $row.validation_level = $Ctx.ValidationLevel
    $row.exit_code_source = 'not_launched'; $row.wall_clock_source = 'not_launched'
    $row.launch_delay_source = 'not_launched'; $row.process_runtime_source = 'not_launched'
    $row.cpu_time_source = 'not_launched'; $row.peak_working_set_source = 'not_launched'; $row.peak_private_source = 'not_launched'
    $row.execution_status = 'not_launched'; $row.output_status = 'not_checked'; $row.hydro_qc_status = 'not_evaluated'
    $row.citycat_log_status = 'not_applicable'; $row.mesh_status = 'not_applicable'
    return $row
}

function Complete-Run {
    <# Order: metadata (final status) -> timed per-run backup -> summary row
       (with backup_duration_s) -> metadata again -> registry. The per-run
       backup therefore holds this run's metadata but not yet its summary
       row; the session-end backups copy the complete CSV files. #>
    param($Ctx, $Run, $Row, $Meta, $Plan)
    if ($Meta) {
        $Meta.summary = $Row
        $Meta.metadata_written_utc = (Get-Date).ToUniversalTime().ToString('o')
        Write-JsonFile $Meta.metadata_path $Meta
    }
    if ($Ctx.BackupEnabled) {
        $bsw = [System.Diagnostics.Stopwatch]::StartNew()
        Invoke-Backup $Ctx
        $bsw.Stop()
        $Row.backup_duration_s = $bsw.Elapsed.TotalSeconds
    }
    Add-CsvRow $Ctx.SummaryCsv $script:SummaryColumns $Row
    if ($Meta) {
        $Meta.summary = $Row
        Write-JsonFile $Meta.metadata_path $Meta
    }
    if ($Row.execution_status -ne 'not_launched' -or $Row.run_status -like 'skipped*') {
        $files = Get-RunOutputFiles $Ctx $Run.rainfall_id $Run.config_id
        Add-CsvRow $Ctx.RegistryCsv $script:RegistryColumns ([ordered]@{
            recorded_utc = (Get-Date).ToUniversalTime().ToString('o'); session_id = $Ctx.SessionId
            experiment_id = $Ctx.ExperimentId; run_id = $Run.run_id; rainfall_id = $Run.rainfall_id
            config_id = $Run.config_id; run_status = $Row.run_status; output_directory = $Row.output_directory
            executable_sha256 = $Ctx.ExeSha; config_sha256 = (Get-Prop $Plan 'config_sha256'); rainfall_sha256 = (Get-Prop $Plan 'rainfall_sha256')
            inputs_sha256 = $Ctx.InputSetSha; validation_level = $Ctx.ValidationLevel; hydro_qc_status = $Row.hydro_qc_status
            output_file_count = $files.Count; output_fingerprint = (Get-OutputFingerprint $files) })
    }
    Set-PlanRunStatus $Run.run_id $Row.run_status ([string]$Row.message)
    Write-RunnerEvent ("{0}: {1} (exit={2}, wall={3}s, outputs {4}/{5})" -f $Run.run_id, $Row.run_status, (Format-Value $Row.exit_code), (Format-Value $Row.wall_clock_s), (Format-Value $Row.valid_outputs), (Format-Value $Row.expected_outputs))
}

function Get-RunOutputFiles {
    <# Every existing output file of one run in both layouts: all files in
       R{r}C{c}_SurfaceMaps and every R{r}_C{c}_* file (RSL, max-depth or
       other) in the flat output directory. #>
    param($Ctx, [int]$R, [int]$C)
    $dirs = Get-OutputDirectories $Ctx $R $C
    $list = New-Object System.Collections.ArrayList
    $specs = @(
        @{ dir = $dirs.legacy; pattern = '*'; prefix = ([System.IO.Path]::GetFileName($dirs.legacy) + '/') },
        @{ dir = $dirs.flat; pattern = ('R{0}_C{1}_*' -f $R, $C); prefix = '' }
    )
    foreach ($sp in $specs) {
        if (-not (Test-Path -LiteralPath $sp.dir -PathType Container)) { continue }
        foreach ($f in [System.IO.Directory]::GetFiles($sp.dir, $sp.pattern)) {
            $fi = New-Object System.IO.FileInfo($f)
            # GetFiles patterns also match 8.3 short names on Windows: re-check the long name.
            if ($sp.prefix -eq '' -and -not $fi.Name.StartsWith(('R{0}_C{1}_' -f $R, $C), [System.StringComparison]::OrdinalIgnoreCase)) { continue }
            [void]$list.Add([pscustomobject]@{ path = $fi.FullName; rel = $sp.prefix + $fi.Name; name = $fi.Name
                size = $fi.Length; mtime_ticks = $fi.LastWriteTimeUtc.Ticks })
        }
    }
    return , $list
}

function Get-OutputFingerprint {
    <# SHA-256 over 'relative path|size|last-write ticks (UTC)' of every
       output file, ordinal-sorted. Detects added, removed, resized or
       rewritten files without reading their contents. #>
    param($Files)
    $lines = [string[]]@($Files | ForEach-Object { '{0}|{1}|{2}' -f $_.rel, $_.size.ToString($script:Inv), $_.mtime_ticks.ToString($script:Inv) })
    [System.Array]::Sort($lines, [System.StringComparer]::Ordinal)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes(($lines -join "`n"))
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { return (-join ($sha.ComputeHash($bytes) | ForEach-Object { $_.ToString('x2') })) } finally { $sha.Dispose() }
}

function Find-ValidatedRegistryEntry {
    <# A registry entry qualifies only if it is completed_validated for the
       same rainfall/config with the same executable, config, rainfall and
       combined input-set SHA-256, was validated at level full with
       hydro_qc_status pass, and the output files are unchanged since it was
       recorded. Without a combined input SHA-256 nothing qualifies. #>
    param($Ctx, $Run, $Plan, $Files)
    $res = @{ match = $null; reason = 'run_registry.csv does not exist' }
    if (-not $Ctx.InputSetSha) { $res.reason = "combined input SHA-256 unavailable ($($Ctx.InputSetUnavailable)); previous validation cannot be matched to the current inputs"; return $res }
    if (-not (Test-Path -LiteralPath $Ctx.RegistryCsv -PathType Leaf)) { return $res }
    $fp = Get-OutputFingerprint $Files
    $cands = @(Import-Csv -LiteralPath $Ctx.RegistryCsv | Where-Object {
            $_.rainfall_id -eq [string]$Run.rainfall_id -and $_.config_id -eq [string]$Run.config_id -and $_.run_status -eq 'completed_validated' })
    if ($cands.Count -eq 0) { $res.reason = "no completed_validated entry for rainfall $($Run.rainfall_id) / config $($Run.config_id) in run_registry.csv"; return $res }
    $why = @()
    for ($i = $cands.Count - 1; $i -ge 0; $i--) {
        $e = $cands[$i]
        $m = @()
        if ($e.executable_sha256 -ne $Ctx.ExeSha) { $m += 'executable SHA-256 differs' }
        if ($e.config_sha256 -ne (Get-Prop $Plan 'config_sha256')) { $m += 'config SHA-256 differs' }
        if ($e.rainfall_sha256 -ne (Get-Prop $Plan 'rainfall_sha256')) { $m += 'rainfall SHA-256 differs' }
        if ($e.inputs_sha256 -ne $Ctx.InputSetSha) { $m += 'combined input SHA-256 differs (DEM, buildings, green areas, optional or spatial rainfall inputs changed, or the declared input set differs)' }
        if ($e.validation_level -ne 'full') { $m += "validated at level '$($e.validation_level)', only full qualifies" }
        if ($e.hydro_qc_status -ne 'pass') { $m += "hydro_qc_status '$($e.hydro_qc_status)', only pass qualifies" }
        if ($e.output_fingerprint -ne $fp -or $e.output_file_count -ne [string]$Files.Count) { $m += 'output files changed since validation (names, sizes or last-write times differ)' }
        if ($m.Count -eq 0) { $res.match = $e; $res.reason = "validated in session $($e.session_id) at $($e.recorded_utc)"; return $res }
        $why += "session $($e.session_id): $($m -join ', ')"
    }
    $res.reason = 'completed_validated registry entries do not match: ' + ($why -join '; ')
    return $res
}

function Get-ExistingOutputState {
    <# state: none | previously_validated | unverified. Existing outputs are
       never overwritten, deleted or moved. #>
    param($Ctx, $Run, $Plan)
    $files = Get-RunOutputFiles $Ctx $Run.rainfall_id $Run.config_id
    $st = [ordered]@{ state = 'none'; file_count = $files.Count; rsl_files = 0; max_depth_files = 0
        files = @($files | Select-Object -First 20 | ForEach-Object { $_.rel }); output_directory = ''; detail = '' }
    if ($files.Count -eq 0) { return $st }
    $st.rsl_files = @($files | Where-Object { $_.name -like '*.rsl' }).Count
    $st.max_depth_files = @($files | Where-Object { $_.name -like '*_max_depth.csv' }).Count
    $dirs = @($files | ForEach-Object { [System.IO.Path]::GetDirectoryName($_.path) } | Select-Object -Unique)
    $st.output_directory = ($dirs -join ';')
    $desc = '{0} existing output file(s) ({1} RSL, {2} max-depth) in {3}' -f $files.Count, $st.rsl_files, $st.max_depth_files, $st.output_directory
    $reg = Find-ValidatedRegistryEntry $Ctx $Run $Plan $files
    if ($null -ne $reg.match) {
        $st.state = 'previously_validated'
        $st.detail = "$desc; $($reg.reason)"
    } else {
        $st.state = 'unverified'
        $st.detail = "$desc; not proven complete: $($reg.reason)"
    }
    return $st
}

function Invoke-OutputValidation {
    <# PreLaunch: output files present immediately before launch, keyed by
       full path (size, last-write ticks). A file whose entry is unchanged
       after the run is pre-existing, not produced by this run.
       Level: 'full', 'quick' or 'interrupted_quick_only' (Ctrl+C or runner
       error: never reported as validated). #>
    param($Ctx, $Run, $Row, $Plan, $PreLaunch = @{}, [string]$Level = '')
    if (-not $Level) { $Level = $Ctx.ValidationLevel }
    $full = ($Level -eq 'full')
    $Row.validation_level = $Level
    $dirs = Get-OutputDirectories $Ctx $Run.rainfall_id $Run.config_id
    $legacyMap = Get-RslFiles $dirs.legacy $Run.rainfall_id $Run.config_id
    $flatMap = Get-RslFiles $dirs.flat $Run.rainfall_id $Run.config_id
    $layout = $Ctx.OutputLayout
    $notes = @()
    if ($layout -eq 'auto') {
        if ($legacyMap.Count -gt 0) { $layout = 'legacy'; if ($flatMap.Count -gt 0) { $notes += 'RSL files found in both legacy and flat locations; legacy used' } }
        elseif ($flatMap.Count -gt 0) { $layout = 'flat' }
        else { $layout = 'none_found' }
    }
    if ($layout -eq 'flat') { $map = $flatMap; $outDir = $dirs.flat } elseif ($layout -eq 'legacy') { $map = $legacyMap; $outDir = $dirs.legacy } else { $map = @{}; $outDir = '' }
    $Row.output_layout = $layout; $Row.output_directory = $outDir

    # Inventory: every file of this run with original timestamps.
    $totalBytes = [int64]0
    if ($outDir -and (Test-Path -LiteralPath $outDir -PathType Container)) {
        if ($layout -eq 'legacy') { $pattern = '*' } else { $pattern = ('R{0}_C{1}_*' -f $Run.rainfall_id, $Run.config_id) }
        foreach ($f in [System.IO.Directory]::GetFiles($outDir, $pattern)) {
            $fi = New-Object System.IO.FileInfo($f)
            $kind = 'other'; $idx = $null; $t = $null
            $m = [regex]::Match($fi.Name, '_T(\d+)_.+min\.rsl$')
            if ($m.Success) { $kind = 'rsl'; $idx = [int]$m.Groups[1].Value; $t = $idx * $Plan.frequency_s }
            elseif ($fi.Name -like '*_max_depth.csv') { $kind = 'max_depth' }
            $totalBytes += $fi.Length
            if ($layout -eq 'legacy') { $rel = [System.IO.Path]::GetFileName($outDir) + '/' + $fi.Name } else { $rel = $fi.Name }
            $origin = 'created_during_run'
            if ($PreLaunch.ContainsKey($fi.FullName)) {
                $pre = $PreLaunch[$fi.FullName]
                if ($pre.size -eq $fi.Length -and $pre.mtime_ticks -eq $fi.LastWriteTimeUtc.Ticks) { $origin = 'pre_existing_unchanged' } else { $origin = 'pre_existing_modified' }
            }
            Add-CsvRow $Ctx.InventoryCsv $script:InventoryColumns ([ordered]@{
                session_id = $Ctx.SessionId; run_id = $Run.run_id; file_name = $fi.Name; relative_path = $rel; kind = $kind
                output_index = $idx; sim_time_s = $t; size_bytes = $fi.Length
                last_write_utc = $fi.LastWriteTimeUtc.ToString('o'); last_write_local = $fi.LastWriteTime.ToString('o')
                creation_utc = $fi.CreationTimeUtc.ToString('o'); origin = $origin })
        }
    }
    $Row.total_output_bytes = $totalBytes

    # Full validation: one cell bit array per run (one bit per DEM cell) for
    # duplicate detection, plus a copy of the reference output's cells.
    $fullCtx = $null
    if ($full) {
        $grid = New-GridSpec $Ctx.DemHeader $Ctx.CentreTolerance
        $bits = $null
        if ($grid) { $bits = $grid.NewBitArray() }
        $fullCtx = @{ grid = $grid; bits = $bits; neg_tol = $Ctx.NegativeDepthTolerance }
    }
    $expectedCells = $Plan.expected_active_cells
    $refLabel = $null; $refHash = $null; $refBits = $null
    $bytesRead = [int64]0; $secondsRead = 0.0

    $missing = @(); $invalid = @(); $nonfinite = @(); $negative = @(); $valid = 0
    $results = @()
    $preUnchanged = @{}
    $structBad = @{}
    foreach ($e in $Plan.expected) {
        $v = [ordered]@{ session_id = $Ctx.SessionId; run_id = $Run.run_id; output_index = $e.index; expected_time_s = $e.time_s
            file_name = ''; present = $false; validation_level = $Level; valid = $false; errors = '' }
        if ($map.ContainsKey($e.index)) {
            $f = $map[$e.index]
            $t = Test-RslFile $f.path $e.time_s $f.minutes_label $Level $fullCtx
            $v.file_name = $f.name; $v.present = $true
            foreach ($k in @('size_bytes', 'header_ok', 'header_time_s', 'time_ok', 'name_minutes_ok', 'first_row_ok', 'last_row_ok', 'data_rows', 'nonfinite_found',
                    'malformed_rows', 'nonfinite_rows', 'negative_depth_rows', 'outside_extent_rows', 'off_grid_rows', 'duplicate_coordinate_rows',
                    'first_problem_line', 'coordinate_sha256', 'validation_s')) { $v[$k] = $t[$k] }
            $errs = @($t.errors)
            if ($null -ne $t.bytes_read) { $bytesRead += $t.bytes_read; $secondsRead += [double]$t.validation_s }
            if ($f.duplicates.Count -gt 0) { $errs += "duplicate output index: also $($f.duplicates -join ', ')"; $structBad[$e.index] = $true }
            if ($full) {
                if ($t.rows_ok -ne $true) { $structBad[$e.index] = $true }
                # Coordinate consistency: same ordered cell stream as the reference output (T0 when present).
                if ($null -ne $t.check -and -not $t.check.Error) {
                    if ($null -eq $refHash) {
                        $refHash = $t.coordinate_sha256; $refLabel = 'T' + $e.index
                        if ($fullCtx.bits) { $refBits = $fullCtx.bits.Clone() }
                        $v.coordinates_match_reference = $true
                    } else {
                        $v.coordinates_match_reference = ($t.coordinate_sha256 -eq $refHash)
                        if (-not $v.coordinates_match_reference) { $errs += "coordinate stream (cells and their order) differs from $refLabel"; $structBad[$e.index] = $true }
                    }
                }
                if ($null -ne $expectedCells -and $null -ne $t.data_rows) {
                    $v.active_cells_ok = ([int64]$t.data_rows -eq [int64]$expectedCells)
                    if (-not $v.active_cells_ok) { $errs += "data rows $($t.data_rows) differ from expected_active_cells $expectedCells"; $structBad[$e.index] = $true }
                }
                if ($t.negative_depth_found) { $negative += $e.index }
            }
            $v.errors = ($errs -join '; ')
            if ($PreLaunch.ContainsKey($f.path)) {
                $pre = $PreLaunch[$f.path]; $fi = New-Object System.IO.FileInfo($f.path)
                if ($pre.size -eq $fi.Length -and $pre.mtime_ticks -eq $fi.LastWriteTimeUtc.Ticks) {
                    $v.errors = (@($v.errors, 'pre-existing file unchanged by this run (not produced by it)') | Where-Object { $_ }) -join '; '
                    $preUnchanged[$e.index] = $true
                }
            }
            if ($t.nonfinite_found) { $nonfinite += $e.index }
        } else {
            $missing += $e.index
            $v.errors = 'missing'
        }
        $results += $v
    }
    # Row-count consistency across all timesteps (same mesh -> same cells).
    $rows = @($results | Where-Object { $null -ne $_['data_rows'] } | ForEach-Object { [int64]$_['data_rows'] } | Sort-Object -Unique)
    $refRows = $null
    $t0 = @($results | Where-Object { $_.output_index -eq 0 -and $null -ne $_['data_rows'] })
    if ($t0.Count -gt 0) { $refRows = [int64]$t0[0]['data_rows'] } elseif ($rows.Count -gt 0) { $refRows = $rows[0] }
    foreach ($v in $results) {
        if (-not $v.present) { $v.valid = $false; continue }
        $consistent = $null
        if ($null -ne $v['data_rows'] -and $null -ne $refRows) {
            $consistent = ([int64]$v['data_rows'] -eq $refRows)
            if (-not $consistent) { $v.errors = (@($v.errors, "data rows $($v['data_rows']) differ from T0 ($refRows)") | Where-Object { $_ }) -join '; ' }
        }
        $v.rows_consistent = $consistent
        $structOk = $v.header_ok -and $v.time_ok -and $v.first_row_ok -and $v.last_row_ok -and ($v.name_minutes_ok -ne $false) -and ($consistent -ne $false)
        if ($full -and ($null -eq $v['data_rows'] -or [int64]$v['data_rows'] -lt 1)) { $structOk = $false }
        if ($structBad.ContainsKey($v.output_index)) { $structOk = $false }
        if ($preUnchanged.ContainsKey($v.output_index)) { $structOk = $false }
        $v.valid = [bool]$structOk
        if ($structOk) { $valid++ } else { $invalid += $v.output_index }
    }
    foreach ($v in $results) { Add-CsvRow $Ctx.ValidationCsv $script:ValidationColumns $v }
    # Unexpected output indices (beyond the configured run time) make the output set invalid.
    $extra = @($map.Keys | Where-Object { $_ -gt ($Plan.expected.Count - 1) } | Sort-Object)
    if ($extra.Count -gt 0) { $notes += "unexpected output indices: $($extra -join ',')" }
    $dupIdx = @($map.Keys | Where-Object { $map[$_].duplicates.Count -gt 0 } | Sort-Object)
    if ($dupIdx.Count -gt 0) { $notes += "duplicate output indices: $($dupIdx -join ',')" }

    $Row.expected_outputs = $Plan.expected.Count
    $Row.found_outputs = $map.Count
    $Row.valid_outputs = $valid
    $Row.missing_output_indices = ($missing -join ';')
    if ($rows.Count -eq 1) { $Row.rsl_data_rows = $rows[0] } elseif ($rows.Count -gt 1) { $Row.rsl_data_rows = 'inconsistent' }

    # Max-depth file: required when CreateMaxDepthFile is True; missing,
    # malformed or inconsistent makes the output set invalid.
    $md = $null
    $mdBad = $false
    if ($Plan.create_max_depth) {
        if ($outDir) {
            $md = Test-MaxDepthFile ([System.IO.Path]::Combine($outDir, ('R{0}_C{1}_max_depth.csv' -f $Run.rainfall_id, $Run.config_id))) $Level $fullCtx
        } else {
            $md = @{ present = $false; errors = @(); nonfinite_found = $false; negative_depth_found = $false }
        }
        if (-not $md.present) { $md.errors += 'max-depth file missing'; $mdBad = $true }
        else {
            if (-not $md.header_ok) { $mdBad = $true }
            if ($null -ne $md.bytes_read) { $bytesRead += $md.bytes_read; $secondsRead += [double]$md.validation_s }
            if ($full) {
                if ($md.rows_ok -ne $true) { $mdBad = $true }
                if ($null -ne $md.data_rows -and $null -ne $refRows -and [int64]$md.data_rows -ne $refRows) { $md.errors += "max-depth rows $($md.data_rows) differ from RSL rows $refRows"; $mdBad = $true }
                if ($null -ne $md.data_rows -and $null -ne $expectedCells -and [int64]$md.data_rows -ne [int64]$expectedCells) { $md.errors += "max-depth rows $($md.data_rows) differ from expected_active_cells $expectedCells"; $mdBad = $true }
                if ($null -ne $refBits -and $null -ne $fullCtx.bits -and $md.rows_ok) {
                    if (-not [CityCatRunner.TableValidator]::SameCells($fullCtx.bits, $refBits)) {
                        $extraCells = [CityCatRunner.TableValidator]::CellsNotIn($fullCtx.bits, $refBits)
                        $lackCells = [CityCatRunner.TableValidator]::CellsNotIn($refBits, $fullCtx.bits)
                        $md.errors += "max-depth cell set differs from $refLabel ($extraCells cell(s) not in $refLabel, $lackCells cell(s) of $refLabel missing)"
                        $mdBad = $true
                    }
                } elseif ($null -ne $refHash -and $null -eq $fullCtx.grid -and $md.coordinate_sha256 -ne $refHash) {
                    $md.errors += "max-depth coordinate stream differs from $refLabel (no DEM grid: compared in order)"; $mdBad = $true
                }
                if ($md.negative_depth_found) { $negative += 'max_depth' }
            } else {
                $fr = @($md.errors | Where-Object { $_ -like 'max-depth first row*' })
                if ($fr.Count -gt 0) { $mdBad = $true }
            }
            if ($md.nonfinite_found) { $nonfinite += 'max_depth' }
        }
        if ($mdBad) { $invalid += 'max_depth'; $notes += ('max-depth: ' + ($md.errors -join '; ')) }
        $Row.max_depth_status = $(if (-not $md.present) { 'missing' } elseif ($mdBad) { 'invalid' } elseif ($full) { 'valid' } else { 'checked_quick' })
    } else {
        $Row.max_depth_status = 'not_requested'
    }
    $Row.invalid_output_indices = ($invalid -join ';')
    $Row.nonfinite_output_indices = ($nonfinite -join ';')
    $Row.negative_depth_output_indices = ($negative -join ';')
    if ($secondsRead -gt 0) { $Row.validation_mb_per_s = $bytesRead / 1MB / $secondsRead }

    if ($map.Count -eq 0) { $Row.output_status = 'none_found' }
    elseif ($missing.Count -gt 0) { $Row.output_status = 'incomplete' }
    elseif ($invalid.Count -gt 0 -or $extra.Count -gt 0) { $Row.output_status = 'invalid' }
    else { $Row.output_status = 'complete' }

    # quick never yields 'pass'; an interrupted run is never validated.
    if ($map.Count -eq 0) { $Row.hydro_qc_status = 'not_evaluated' }
    elseif ($Level -eq 'interrupted_quick_only') { $Row.hydro_qc_status = 'interrupted_quick_only' }
    elseif ($nonfinite.Count -gt 0) { $Row.hydro_qc_status = 'fail_nonfinite_values' }
    elseif ($negative.Count -gt 0) { $Row.hydro_qc_status = 'fail_negative_depth' }
    elseif ($full) { $Row.hydro_qc_status = 'pass' }
    else { $Row.hydro_qc_status = 'pass_sampled_rows_only' }
    if ($md -and $md.Contains('check')) { $md.Remove('check') }
    return @{ notes = $notes; max_depth = $md }
}

function Invoke-CityCatRun {
    param($Ctx, $Run, $Plan)
    $row = New-SummaryRow $Ctx $Run
    $row.simulation_runtime_s = $Plan.runtime_s; $row.output_frequency_s = $Plan.frequency_s
    $row.expected_outputs = $Plan.expected.Count

    # An existing output file is not proof of a completed simulation.
    $existing = Get-ExistingOutputState $Ctx $Run $Plan
    if ($existing.state -ne 'none') {
        $row.output_directory = $existing.output_directory
        if ($existing.state -eq 'previously_validated') {
            $row.run_status = 'skipped_previously_validated'
            $row.message = 'not run, outputs previously validated and unchanged (never overwritten): ' + $existing.detail
        } else {
            $row.run_status = 'blocked_existing_unverified_outputs'
            $row.message = 'not run, existing outputs are not verified as a completed run; they were left untouched (move them aside to rerun): ' + $existing.detail
        }
        Complete-Run $Ctx $Run $row $null $Plan
        return $row
    }

    $runDir = [System.IO.Path]::Combine($Ctx.RunsDir, $Run.run_id)
    if (Test-Path -LiteralPath $runDir) { throw "run directory already exists: $runDir" }
    [void](New-Item -ItemType Directory -Path $runDir)
    $meta = [ordered]@{
        metadata_path = [System.IO.Path]::Combine($runDir, 'run_metadata.json')
        runner_version = $script:RunnerVersion; session_id = $Ctx.SessionId; experiment_id = $Ctx.ExperimentId
        run_id = $Run.run_id; rainfall_id = $Run.rainfall_id; config_id = $Run.config_id; mesh_mode = $Run.mesh_mode
        status = 'preparing'; working_directory = $Ctx.WorkDir; executable = $Ctx.ExePath; executable_sha256 = $Ctx.ExeSha
        launcher = $Ctx.Launcher; config_file = $Plan.config_path; config_sha256 = $Plan.config_sha256
        rainfall_file = $Plan.rainfall_path; rainfall_sha256 = $Plan.rainfall_sha256
        simulation_runtime_s = $Plan.runtime_s; output_frequency_s = $Plan.frequency_s
        expected_outputs = @($Plan.expected | ForEach-Object { [ordered]@{ index = $_.index; time_s = $_.time_s } })
        monitor_interval_s = $Ctx.MonitorInterval; output_poll_interval_s = $Ctx.PollInterval
        preflight_warnings = $Plan.warnings
    }

    # Mesh checks before anything is changed. Runner overhead is timed
    # separately from the CityCAT process (wall_clock_s).
    $meshSw = New-Object System.Diagnostics.Stopwatch
    $meshCheck = $null
    if ($Run.mesh_mode -eq 'reuse') {
        $meshSw.Start()
        $meshCheck = Test-MeshReuse $Ctx $Plan.config
        $meshSw.Stop()
        $row.mesh_bookkeeping_s = $meshSw.Elapsed.TotalSeconds
        $meta.mesh_check = $meshCheck
        $row.mesh_status = $meshCheck.status
        if (-not $meshCheck.ok) {
            $row.run_status = $meshCheck.status
            $row.message = ($meshCheck.reasons -join '; ')
            $meta.status = $row.run_status
            Complete-Run $Ctx $Run $row $meta $Plan
            return $row
        }
    } elseif ($Run.mesh_mode -eq 'create') {
        $meshSw.Start()
        Suspend-MeshRecord $Ctx $Run.run_id
        $meshSw.Stop()
        $row.mesh_bookkeeping_s = $meshSw.Elapsed.TotalSeconds
        $row.mesh_status = 'create_pending'
    }
    # Recorded mesh files are watched during runs that must not change them
    # (reuse and no-flag runs): size and last-write time before and after.
    $watchedMesh = $null
    if ($Run.mesh_mode -ne 'create') {
        $active = Get-ActiveMeshRecord $Ctx
        if ($active -and (Get-Prop $active.record 'status') -eq 'valid') {
            $wn = @(@(Get-Prop $active.record 'mesh_files' @()) | ForEach-Object { $_.name })
            $watchedMesh = @{ path = $active.path; names = $wn; before = @(Get-MeshFileState $Ctx $wn -NoHash) }
        }
    }

    # Quarantine a CityCAT log that predates this run.
    $logPath = [System.IO.Path]::Combine($Ctx.WorkDir, $Ctx.LogFileName)
    if (Test-Path -LiteralPath $logPath) {
        $q = [System.IO.Path]::Combine($Ctx.StaleDir, ('{0}_{1}_preexisting_{2}' -f $Ctx.SessionId, $Run.run_id, $Ctx.LogFileName))
        Move-Item -LiteralPath $logPath -Destination $q
        $meta.preexisting_log_quarantined_to = $q
        Write-RunnerEvent "$($Run.run_id): pre-existing $($Ctx.LogFileName) moved to $q so it cannot be attributed to this run" 'WARN'
    }

    $citycatArgs = @('-r', [string]$Run.rainfall_id, '-c', [string]$Run.config_id)
    if ($Run.mesh_mode -eq 'create') { $citycatArgs += '-cmesh' } elseif ($Run.mesh_mode -eq 'reuse') { $citycatArgs += '-rmesh' }
    $row.command_line = ([System.IO.Path]::GetFileName($Ctx.ExePath) + ' ' + ($citycatArgs -join ' '))
    if ($Ctx.Launcher) {
        $filePath = $Ctx.Launcher
        $allArgs = @($Ctx.LauncherArgs) + @($Ctx.ExePath) + $citycatArgs
    } else {
        $filePath = $Ctx.ExePath
        $allArgs = $citycatArgs
    }
    $argString = Join-ProcessArguments $allArgs
    $meta.command_line = $row.command_line
    $meta.process_file = $filePath; $meta.process_arguments = $argString

    # Snapshot of every output file of this run immediately before launch.
    # Normally empty (existing outputs skip or block the run above); files
    # that appeared since that check block the launch, and any file still
    # unchanged after the run would be reported as pre-existing.
    $preLaunch = @{}
    foreach ($f in (Get-RunOutputFiles $Ctx $Run.rainfall_id $Run.config_id)) { $preLaunch[$f.path] = $f }
    $meta.pre_launch_output_files = @($preLaunch.Values | ForEach-Object { [ordered]@{ path = $_.path; size_bytes = $_.size; last_write_ticks_utc = $_.mtime_ticks } })
    if ($preLaunch.Count -gt 0) {
        $row.run_status = 'blocked_existing_unverified_outputs'
        $row.message = "not run, $($preLaunch.Count) output file(s) of this run appeared after the existence check; left untouched"
        $meta.status = $row.run_status
        Complete-Run $Ctx $Run $row $meta $Plan
        return $row
    }

    $stdoutPath = [System.IO.Path]::Combine($runDir, 'stdout.txt')
    $stderrPath = [System.IO.Path]::Combine($runDir, 'stderr.txt')
    $before = Get-DirSnapshot $Ctx.WorkDir
    $obs = @{}
    $obsDirs = @()
    $od = Get-OutputDirectories $Ctx $Run.rainfall_id $Run.config_id
    if ($Ctx.OutputLayout -ne 'flat') { $obsDirs += $od.legacy }
    if ($Ctx.OutputLayout -ne 'legacy') { $obsDirs += $od.flat }

    $proc = $null
    $sw = New-Object System.Diagnostics.Stopwatch
    $sampleIdx = 0
    $maxWs = $null; $maxPriv = $null; $minFree = $null; $nFailed = 0
    $lastCpu = $null
    $hostState = @{ prev_cpu = @{}; prev_ts = $null; prev_child_cpu = $null; n = 0 }
    $agg = @{ sum_excl = 0.0; n_excl = 0; max_other = $null; max_pages = $null; paging_available = $false; consecutive = 0
        max_consecutive_paging = 0; sum_cost = 0.0; n_cost = 0; sys_source = ''; paging_source = '' }
    $normalEnd = $false; $timedOut = $false; $launchFailed = $false; $launchError = ''; $runnerError = ''
    $launchUtc = $null; $launchLocal = $null; $endUtc = $null; $endLocal = $null

    $recordSample = {
        param([string]$Note)
        $s = Get-ProcessSample $proc
        $fr = Get-SystemFreeRam
        $hl = Get-HostLoadSample $Ctx $proc $hostState
        if ($null -ne $hl.synthetic_free_ram) { $fr = @([int64]$hl.synthetic_free_ram, 'test_hook_synthetic') }
        $script:sampleRow = [ordered]@{
            session_id = $Ctx.SessionId; run_id = $Run.run_id; sample_index = $sampleIdx
            sample_utc = (Get-Date).ToUniversalTime().ToString('o'); elapsed_s = $sw.Elapsed.TotalSeconds
            sample_status = $s.sample_status; cpu_total_s = $s.cpu_total_s; cpu_user_s = $s.cpu_user_s; cpu_kernel_s = $s.cpu_kernel_s
            working_set_bytes = $s.working_set_bytes; peak_working_set_bytes = $s.peak_working_set_bytes; private_bytes = $s.private_bytes
            thread_count = $s.thread_count; handle_count = $s.handle_count
            system_free_ram_bytes = $fr[0]; free_ram_source = $fr[1]
            system_cpu_pct = $hl.system_cpu_pct; system_cpu_source = $hl.system_cpu_source; system_cpu_pct_excl_citycat = $hl.system_cpu_pct_excl_citycat
            pages_input_per_s = $hl.pages_input_per_s; paging_source = $hl.paging_source
            other_citycat_processes = $hl.other_citycat_processes; top_other_processes = $hl.top_other_processes; sample_cost_ms = $hl.sample_cost_ms
            note = (@($Note, $s.note) | Where-Object { $_ }) -join '; '
        }
        Add-CsvRow $Ctx.ResourceCsv $script:ResourceColumns $script:sampleRow
        return $s, $fr, $hl
    }

    try {
        $meta.status = 'launching'
        Write-JsonFile $meta.metadata_path $meta
        Set-PlanRunStatus $Run.run_id 'launching'
        Write-RunnerEvent "$($Run.run_id): launching $($row.command_line)"
        # Host load at launch (other CityCAT processes, top CPU consumers).
        $launchHost = Get-HostLoadSample $Ctx $null $hostState
        $row.other_citycat_processes_at_launch = $launchHost.other_citycat_processes
        $meta.host_load_at_launch = $launchHost
        $launchLocal = Get-Date
        $launchUtc = $launchLocal.ToUniversalTime()
        $sw.Start()
        try {
            $sp = @{ FilePath = $filePath; ArgumentList = $argString; WorkingDirectory = $Ctx.WorkDir; PassThru = $true }
            if ($Ctx.ConsoleMode -eq 'redirect') {
                $sp.NoNewWindow = $true; $sp.RedirectStandardOutput = $stdoutPath; $sp.RedirectStandardError = $stderrPath
                $meta.stdout_stderr = 'captured to stdout.txt / stderr.txt'
            } else {
                $meta.stdout_stderr = 'not captured (console_mode new_window, as in the legacy start /wait batch files)'
            }
            $proc = Start-Process @sp
            $null = $proc.Handle   # caches the handle so ExitCode is available (Windows PowerShell 5.1)
            $script:ActiveChild = $proc
        } catch {
            $launchFailed = $true
            $launchError = $_.Exception.Message
        }
        if (-not $launchFailed) {
            $meta.status = 'running'
            $meta.child_pid = $proc.Id
            $meta.launch_local = $launchLocal.ToString('o'); $meta.launch_utc = $launchUtc.ToString('o')
            $meta.utc_offset_minutes_at_launch = Get-UtcOffsetMinutes $launchLocal
            try { $meta.process_start_time_local = $proc.StartTime.ToString('o') } catch { $meta.process_start_time_local = $null }
            Write-JsonFile $meta.metadata_path $meta
            Set-PlanRunStatus $Run.run_id 'running' '' @{ child_pid = $proc.Id }
            try { $row.priority_class = $proc.PriorityClass.ToString() } catch { $row.priority_class = "unavailable: $($_.Exception.Message)" }
            try { $row.processor_affinity = '0x{0:X}' -f [int64]$proc.ProcessorAffinity } catch { $row.processor_affinity = "unavailable: $($_.Exception.Message)" }
            Update-LockChild $Ctx $proc $Run.run_id

            $nextSample = 0.0; $nextPoll = 0.0
            $maxRt = $null
            if ($null -ne $Run.max_runtime_s) { $maxRt = [double]$Run.max_runtime_s }
            while ($true) {
                $el = $sw.Elapsed.TotalSeconds
                if ($el -ge $nextPoll) { Update-OutputObservations $obs $obsDirs $Run.rainfall_id $Run.config_id $el $Ctx $Run.run_id; $nextPoll += $Ctx.PollInterval }
                if ($el -ge $nextSample -and -not $proc.HasExited) {
                    $res = & $recordSample ''
                    $s = $res[0]; $fr = $res[1]; $hl = $res[2]
                    if ($null -ne $hl.system_cpu_pct_excl_citycat) { $agg.sum_excl += [double]$hl.system_cpu_pct_excl_citycat; $agg.n_excl++ }
                    if ($null -ne $hl.other_citycat_processes -and ($null -eq $agg.max_other -or $hl.other_citycat_processes -gt $agg.max_other)) { $agg.max_other = [int]$hl.other_citycat_processes }
                    if ($null -ne $hl.pages_input_per_s) {
                        $agg.paging_available = $true
                        if ($null -eq $agg.max_pages -or $hl.pages_input_per_s -gt $agg.max_pages) { $agg.max_pages = [double]$hl.pages_input_per_s }
                        if ([double]$hl.pages_input_per_s -ge $Ctx.Contention.hard_paging_pages_per_s) { $agg.consecutive++ } else { $agg.consecutive = 0 }
                        if ($agg.consecutive -gt $agg.max_consecutive_paging) { $agg.max_consecutive_paging = $agg.consecutive }
                    }
                    $agg.sum_cost += [double]$hl.sample_cost_ms; $agg.n_cost++
                    $agg.sys_source = $hl.system_cpu_source; $agg.paging_source = $hl.paging_source
                    $sampleIdx++
                    if ($s.sample_status -eq 'failed') { $nFailed++ }
                    if ($null -ne $s.working_set_bytes -and ($null -eq $maxWs -or $s.working_set_bytes -gt $maxWs)) { $maxWs = $s.working_set_bytes }
                    if ($null -ne $s.private_bytes -and ($null -eq $maxPriv -or $s.private_bytes -gt $maxPriv)) { $maxPriv = $s.private_bytes }
                    if ($null -ne $s.peak_working_set_bytes) { $meta.last_sampled_peak_working_set_bytes = $s.peak_working_set_bytes }
                    if ($null -ne $s.cpu_total_s) { $lastCpu = $s }
                    if ($null -ne $fr[0] -and ($null -eq $minFree -or $fr[0] -lt $minFree)) { $minFree = $fr[0] }
                    while ($nextSample -le $el) { $nextSample += $Ctx.MonitorInterval }
                }
                if ($proc.HasExited) { break }
                if ($script:TestFault -like 'exception_after_launch*' -and $el -ge 0.5) { throw "injected test fault ($($script:TestFault))" }
                if ($null -ne $maxRt -and $el -ge $maxRt) {
                    Write-RunnerEvent "$($Run.run_id): max_runtime_seconds $maxRt reached, terminating PID $($proc.Id)" 'WARN'
                    $timedOut = $true
                    try { $proc.Kill() } catch { }
                    break
                }
                $waitMs = [int][math]::Max(50, [math]::Min(1000, 1000 * ([math]::Min($nextSample, $nextPoll) - $sw.Elapsed.TotalSeconds)))
                [void]$proc.WaitForExit($waitMs)
            }
            $proc.WaitForExit()
            if ($proc.HasExited) { $script:ActiveChild = $null }
        }
        $sw.Stop()
        $endLocal = Get-Date; $endUtc = $endLocal.ToUniversalTime()
        $normalEnd = $true
    } catch {
        $runnerError = $_.Exception.Message
        throw
    } finally {
        if (-not $normalEnd) {
            if ($sw.IsRunning) { $sw.Stop() }
            $endLocal = Get-Date; $endUtc = $endLocal.ToUniversalTime()
            if ($proc -and -not $proc.HasExited) {
                if ($script:TestFault -eq 'exception_after_launch_no_kill') {
                    Write-RunnerEvent "$($Run.run_id): test fault: child PID $($proc.Id) deliberately not terminated" 'WARN'
                } else {
                    Write-RunnerEvent "$($Run.run_id): runner stopped before CityCAT exited, terminating PID $($proc.Id)" 'WARN'
                    try { $proc.Kill(); [void]$proc.WaitForExit(10000) } catch { }
                }
            }
            if ($proc) { try { if ($proc.HasExited) { $script:ActiveChild = $null } } catch { } }
            if (-not $runnerError) { $script:Interrupted = $true }
        }
        $row.launch_local = $launchLocal; $row.launch_utc = $launchUtc; $row.end_local = $endLocal; $row.end_utc = $endUtc
        if ($null -ne $launchUtc) {
            $row.wall_clock_s = $sw.Elapsed.TotalSeconds
            $row.wall_clock_source = 'System.Diagnostics.Stopwatch (launch to process exit)'
            if (-not $normalEnd) { $row.wall_clock_source = 'System.Diagnostics.Stopwatch (launch to interruption)' }
        }
        # Launch delay and CityCAT process runtime from the OS process times,
        # so that Start-Process overhead is not counted as CityCAT runtime.
        if ($proc) {
            $pst = $null
            try { $pst = $proc.StartTime } catch { $row.launch_delay_source = "unavailable: $($_.Exception.Message)"; $row.process_runtime_source = 'unavailable: no process start time' }
            if ($null -ne $pst) {
                $row.launch_delay_s = ($pst - $launchLocal).TotalSeconds
                $row.launch_delay_source = 'Process.StartTime (OS) minus runner clock immediately before Start-Process'
                if ($row.launch_delay_s -lt 0) { $row.launch_delay_source += ' (negative: OS start time and runner clock disagree)' }
                try {
                    if ($proc.HasExited) {
                        $row.process_runtime_s = ($proc.ExitTime - $pst).TotalSeconds
                        $row.process_runtime_source = $(if ($script:IsWin) { 'Process.ExitTime - Process.StartTime (OS process times)' } else { 'Process.ExitTime (exit observed by .NET) - Process.StartTime (/proc)' })
                    } else { $row.process_runtime_source = 'unavailable: process did not exit' }
                } catch { $row.process_runtime_source = "unavailable: $($_.Exception.Message)" }
            }
        } else {
            $row.launch_delay_source = 'not_launched'; $row.process_runtime_source = 'not_launched'
        }
        $meta.end_local = Format-Value $endLocal; $meta.end_utc = Format-Value $endUtc
        if ($null -ne $endLocal) { $meta.utc_offset_minutes_at_end = Get-UtcOffsetMinutes $endLocal }

        if ($launchFailed) {
            $row.execution_status = 'launch_failed'; $row.run_status = 'launch_failed'
            $row.message = "process could not be started: $launchError"
        } elseif ($proc) {
            # Exit code
            if ($proc.HasExited) {
                try { $row.exit_code = $proc.ExitCode; $row.exit_code_source = 'Process.ExitCode' } catch { $row.exit_code_source = "unavailable: $($_.Exception.Message)" }
            } else { $row.exit_code_source = 'unavailable: process did not exit' }
            # CPU (final value after exit if available, else last sample)
            $cpuOk = $false
            try {
                $row.cpu_total_s = $proc.TotalProcessorTime.TotalSeconds
                $row.cpu_user_s = $proc.UserProcessorTime.TotalSeconds
                $row.cpu_kernel_s = $proc.PrivilegedProcessorTime.TotalSeconds
                $row.cpu_time_source = 'Process times read after exit'
                $cpuOk = $true
            } catch { }
            if (-not $cpuOk) {
                if ($lastCpu) {
                    $row.cpu_total_s = $lastCpu.cpu_total_s; $row.cpu_user_s = $lastCpu.cpu_user_s; $row.cpu_kernel_s = $lastCpu.cpu_kernel_s
                    $row.cpu_time_source = 'last monitoring sample (lower bound)'
                } else { $row.cpu_time_source = 'unavailable' }
            }
            if ($null -ne $row.cpu_total_s -and $null -ne $row.wall_clock_s -and $row.wall_clock_s -gt 0) {
                $row.mean_cpu_cores_used = $row.cpu_total_s / $row.wall_clock_s
            }
            # Peak memory
            $pm = Get-ExitedProcessMemory $proc
            if ($pm) {
                $row.peak_working_set_bytes = $pm.peak_ws; $row.peak_working_set_source = 'GetProcessMemoryInfo.PeakWorkingSetSize after exit'
                $row.peak_private_bytes = $pm.peak_private; $row.peak_private_source = 'GetProcessMemoryInfo.PeakPagefileUsage (peak commit) after exit'
            } else {
                $lp = Get-Prop $meta 'last_sampled_peak_working_set_bytes'
                if ($null -ne $lp) { $row.peak_working_set_bytes = $lp; $row.peak_working_set_source = 'Process.PeakWorkingSet64 at last sample (may miss a peak in the final interval)' }
                else { $row.peak_working_set_source = 'unavailable' }
                if ($null -ne $maxPriv) { $row.peak_private_bytes = $maxPriv; $row.peak_private_source = 'max sampled Process.PrivateMemorySize64 (sampled, lower bound)' }
                else { $row.peak_private_source = 'unavailable' }
            }
            if ($pm) {
                $row.page_fault_count = $pm.page_faults; $row.page_fault_source = 'GetProcessMemoryInfo.PageFaultCount after exit (soft and hard faults)'
                if ($null -ne $pm.io_read) { $row.io_read_bytes = $pm.io_read; $row.io_write_bytes = $pm.io_write; $row.io_counters_source = 'GetProcessIoCounters ReadTransferCount/WriteTransferCount after exit' }
                else { $row.io_counters_source = "unavailable: $($pm.io_error)" }
            } elseif (-not $script:IsWin) {
                $row.page_fault_source = 'unavailable: non-Windows host (GetProcessMemoryInfo is a Windows API)'
                $row.io_counters_source = 'unavailable: non-Windows host (GetProcessIoCounters is a Windows API)'
            } else {
                $row.page_fault_source = 'unavailable: GetProcessMemoryInfo failed'; $row.io_counters_source = 'unavailable: GetProcessMemoryInfo failed'
            }
            if ($agg.n_excl -gt 0) { $row.mean_system_cpu_pct_excl_citycat = $agg.sum_excl / $agg.n_excl }
            $row.system_cpu_source = $(if ($agg.n_excl -gt 0) { $agg.sys_source + ' minus CityCAT CPU share (estimate)' } elseif ($agg.sys_source) { $agg.sys_source } else { 'no sample' })
            $row.max_other_citycat_processes = $agg.max_other
            $row.max_pages_input_per_s = $agg.max_pages
            $row.paging_source = $(if ($agg.paging_source) { $agg.paging_source } else { 'no sample' })
            if ($agg.n_cost -gt 0) { $row.mean_sample_cost_ms = $agg.sum_cost / $agg.n_cost }
            $cf = Get-ContentionFlag $Ctx $agg $minFree
            $row.contention_flag = $cf[0]; $row.contention_reasons = $cf[1]
            $row.max_sampled_working_set_bytes = $maxWs; $row.max_sampled_private_bytes = $maxPriv
            $row.min_system_free_ram_bytes = $minFree
            $row.n_resource_samples = $sampleIdx; $row.n_failed_samples = $nFailed
            # Final CPU-only sample after exit for completeness.
            $fr = Get-SystemFreeRam
            Add-CsvRow $Ctx.ResourceCsv $script:ResourceColumns ([ordered]@{
                session_id = $Ctx.SessionId; run_id = $Run.run_id; sample_index = $sampleIdx
                sample_utc = (Get-Date).ToUniversalTime().ToString('o'); elapsed_s = $sw.Elapsed.TotalSeconds
                sample_status = 'final_after_exit'; cpu_total_s = $row.cpu_total_s; cpu_user_s = $row.cpu_user_s; cpu_kernel_s = $row.cpu_kernel_s
                peak_working_set_bytes = $row.peak_working_set_bytes; system_free_ram_bytes = $fr[0]; free_ram_source = $fr[1]
                note = 'memory of an exited process is not sampled; peak from ' + $row.peak_working_set_source })

            if ($runnerError) { $row.execution_status = 'runner_error' }
            elseif (-not $normalEnd) { $row.execution_status = 'interrupted' }
            elseif ($timedOut) { $row.execution_status = 'timeout_killed' }
            elseif ($row.exit_code -eq 0 -and $row.exit_code_source -eq 'Process.ExitCode') { $row.execution_status = 'success' }
            else { $row.execution_status = 'failed_exit_code' }
        }

        if (-not $launchFailed) {
            # Poll once more so files finished at exit are observed.
            Update-OutputObservations $obs $obsDirs $Run.rainfall_id $Run.config_id $sw.Elapsed.TotalSeconds $Ctx $Run.run_id
            foreach ($name in ($obs.Keys | Sort-Object)) {
                $o = $obs[$name]
                Add-CsvRow $Ctx.ObservationCsv $script:ObservationColumns ([ordered]@{
                    session_id = $Ctx.SessionId; run_id = $Run.run_id; file_name = $name
                    first_seen_utc = $o.first_seen_utc.ToString('o'); first_seen_elapsed_s = $o.first_seen_elapsed_s
                    last_size_change_utc = $o.last_size_change_utc.ToString('o'); last_size_change_elapsed_s = $o.last_size_change_elapsed_s
                    last_seen_size_bytes = $o.size; poll_interval_s = $Ctx.PollInterval
                    provenance = 'estimate: runner directory polling; true events lie within one poll interval before these times' })
            }

            # CityCAT log: move into the run folder, then check it belongs to this run.
            if (Test-Path -LiteralPath $logPath) {
                # Read the timestamp BEFORE the move: FileInfo properties load
                # lazily, and under Windows PowerShell 5.1 a FileInfo first read
                # after Move-Item returns 1601-01-01 (file no longer at the path).
                $logMtimeUtc = [System.IO.File]::GetLastWriteTimeUtc($logPath)
                $dest = [System.IO.Path]::Combine($runDir, $Ctx.LogFileName)
                Move-Item -LiteralPath $logPath -Destination $dest
                $meta.citycat_log = $dest
                $meta.citycat_log_last_write_utc = $logMtimeUtc.ToString('o')
                $logStatus = 'captured'
                if ($null -ne $launchUtc -and $logMtimeUtc -lt $launchUtc.AddSeconds(-2)) { $logStatus = 'stale_suspected_mtime_before_launch' }
                else {
                    $txt = [System.IO.File]::ReadAllText($dest)
                    $names = [regex]::Matches($txt, 'Started writing file (R(\d+)_C(\d+)_T\d+_[^ ]+\.rsl)')
                    $wrong = @($names | Where-Object { [int]$_.Groups[2].Value -ne $Run.rainfall_id -or [int]$_.Groups[3].Value -ne $Run.config_id })
                    if ($wrong.Count -gt 0) { $logStatus = 'mismatch_other_run_files' }
                    elseif ($names.Count -eq 0) { $logStatus = 'captured_no_output_entries' }
                    else { $logStatus = 'captured_verified' }
                }
                $row.citycat_log_status = $logStatus
            } else {
                $row.citycat_log_status = 'missing'
            }

            $after = Get-DirSnapshot $Ctx.WorkDir
            $changes = Compare-DirSnapshot $before $after $Ctx
            $meta.workdir_changes = @($changes)
            $row.workdir_changes = (@($changes | ForEach-Object { "$($_.change):$($_.name)" }) -join ';')
            $touchedInputs = @($changes | Where-Object { $Ctx.InputNames -contains $_.name -or $_.name -eq [System.IO.Path]::GetFileName($Plan.config_path) -or $_.name -eq [System.IO.Path]::GetFileName($Plan.rainfall_path) })
            if ($touchedInputs.Count -gt 0) { Write-RunnerEvent "$($Run.run_id): input file(s) changed during the run: $(($touchedInputs | ForEach-Object { $_.name }) -join ', ')" 'WARN' }

            # QC time is measured separately from the CityCAT process. After Ctrl+C or
            # a runner error only the quick checks run, and the run is never validated.
            $valLevel = $Ctx.ValidationLevel
            if (-not $normalEnd -or $runnerError) { $valLevel = 'interrupted_quick_only' }
            $qcSw = [System.Diagnostics.Stopwatch]::StartNew()
            $val = Invoke-OutputValidation $Ctx $Run $row $Plan $preLaunch $valLevel
            $qcSw.Stop()
            $row.qc_duration_s = $qcSw.Elapsed.TotalSeconds
            $meta.validation_notes = $val.notes
            $meta.max_depth_check = $val.max_depth

            $msgs = @()
            if ($runnerError) { $msgs += "runner error: $runnerError" }
            if ($val.notes.Count -gt 0) { $msgs += $val.notes }
            if ($row.execution_status -eq 'success') {
                if ($row.output_status -eq 'complete' -and $row.hydro_qc_status -eq 'pass') { $row.run_status = 'completed_validated' }
                elseif ($row.output_status -eq 'complete' -and $row.hydro_qc_status -eq 'pass_sampled_rows_only') { $row.run_status = 'completed_quick_validated' }
                elseif ($row.output_status -eq 'none_found' -or $row.output_status -eq 'incomplete') { $row.run_status = 'completed_outputs_incomplete' }
                elseif ($row.output_status -eq 'invalid') { $row.run_status = 'completed_outputs_invalid' }
                else { $row.run_status = 'completed_qc_failed' }
                if ($row.citycat_log_status -ne 'captured_verified') { $msgs += "CityCAT log status: $($row.citycat_log_status)" }
            } else {
                $row.run_status = $row.execution_status
            }

            # Mesh bookkeeping (after the run status is known: only a
            # completed_validated create run gives a valid mesh record).
            $meshSw.Start()
            if ($Run.mesh_mode -eq 'create') {
                $rec = Save-MeshRecord $Ctx $Run $Plan.config $changes @([System.IO.Path]::GetFileName($Plan.config_path), [System.IO.Path]::GetFileName($Plan.rainfall_path)) $row.run_status
                if ($rec.status -eq 'create_unvalidated') { $row.mesh_status = 'create_unvalidated' } else { $row.mesh_status = 'created_' + $rec.status }
                if ($rec.status_reason) { $msgs += "mesh record $($rec.status): $($rec.status_reason)" }
                $meta.mesh_record = $rec
            } elseif ($watchedMesh) {
                $after = @(Get-MeshFileState $Ctx $watchedMesh.names -NoHash)
                $modified = @()
                for ($i = 0; $i -lt $watchedMesh.before.Count; $i++) {
                    $b = $watchedMesh.before[$i]; $a = $after[$i]
                    if ($b.exists -and -not $a.exists) { $modified += "$($b.name) deleted" }
                    elseif ($b.exists -and ($a.size_bytes -ne $b.size_bytes -or $a.mtime_ticks -ne $b.mtime_ticks)) { $modified += "$($b.name) rewritten" }
                }
                if ($modified.Count -gt 0) {
                    $why = "mesh file(s) modified during $($Run.mesh_mode) run $($Run.run_id): $($modified -join ', ')"
                    Set-MeshRecordStatus $Ctx $watchedMesh.path 'invalidated' $why $Run.run_id
                    $prefix = $(if ($Run.mesh_mode -eq 'reuse' -and $meshCheck) { $meshCheck.status + ';' } else { '' })
                    $row.mesh_status = $prefix + 'mesh_modified_during_run_record_invalidated'
                    $msgs += "$why; mesh record invalidated, reuse blocked until a new create run"
                } elseif ($Run.mesh_mode -eq 'none') { $row.mesh_status = 'recorded_mesh_unchanged' }
            }
            $meshSw.Stop()
            if ($Run.mesh_mode -ne 'none' -or $watchedMesh) { $row.mesh_bookkeeping_s = $meshSw.Elapsed.TotalSeconds }

            if ($Plan.warnings.Count -gt 0) { $msgs += $Plan.warnings }
            $row.message = ($msgs -join ' | ')
            $meta.status = $row.run_status
        }
        Complete-Run $Ctx $Run $row $meta $Plan
    }
    return $row
}

# ---------------------------------------------------------------------------
# Backup and optional analysis
# ---------------------------------------------------------------------------
function Invoke-Backup {
    param($Ctx)
    if (-not $Ctx.BackupEnabled) { return }
    try {
        if (-not (Test-Path -LiteralPath $Ctx.BackupRoot -PathType Container)) {
            $Ctx.BackupStatus = "destination_unavailable: $($Ctx.BackupRoot)"
            return
        }
        $dest = [System.IO.Path]::Combine($Ctx.BackupRoot, $Ctx.ExperimentId, $Ctx.SessionId)
        if (-not (Test-Path -LiteralPath $dest)) { [void](New-Item -ItemType Directory -Path $dest -Force) }
        $copied = 0; $skipped = @()
        $base = $Ctx.SessionDir.TrimEnd('\', '/')
        foreach ($f in Get-ChildItem -LiteralPath $Ctx.SessionDir -Recurse -File) {
            if ($f.Extension -eq '.rsl' -or $f.Length -gt $Ctx.BackupMaxBytes) { $skipped += $f.Name; continue }
            $rel = $f.FullName.Substring($base.Length).TrimStart('\', '/')
            $target = [System.IO.Path]::Combine($dest, $rel)
            $tdir = [System.IO.Path]::GetDirectoryName($target)
            if (-not (Test-Path -LiteralPath $tdir)) { [void](New-Item -ItemType Directory -Path $tdir -Force) }
            Copy-Item -LiteralPath $f.FullName -Destination $target -Force
            if ((Get-Item -LiteralPath $target).Length -ne $f.Length) { throw "size mismatch after copying $rel" }
            $copied++
        }
        $Ctx.BackupStatus = "ok: $copied file(s) copied to $dest"
        if ($skipped.Count -gt 0) { $Ctx.BackupStatus += "; skipped (rsl or larger than limit): $($skipped -join ',')" }
    } catch {
        $Ctx.BackupStatus = "failed: $($_.Exception.Message)"
        Write-RunnerEvent "backup failed: $($_.Exception.Message)" 'WARN'
    }
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
function Invoke-Main {
    $manifestPath = [System.IO.Path]::GetFullPath($Manifest)
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw "manifest not found: $manifestPath" }
    $manifestText = [System.IO.File]::ReadAllText($manifestPath)
    try { $M = $manifestText | ConvertFrom-Json } catch { throw "manifest is not valid JSON: $($_.Exception.Message)" }
    $manifestDir = [System.IO.Path]::GetDirectoryName($manifestPath)

    $errors = @()
    $schema = [string](Get-Prop $M 'schema_version' '')
    if ($schema -ne '1.0') { $errors += "schema_version must be '1.0' (got '$schema')" }
    $expId = [string](Get-Prop $M 'experiment_id' '')
    if ($expId -notmatch '^[A-Za-z0-9_.-]+$') { $errors += 'experiment_id is required and must match [A-Za-z0-9_.-]+' }
    $wdRaw = [string](Get-Prop $M 'working_directory' '')
    if (-not $wdRaw) { $errors += 'working_directory is required' }
    $workDir = $null
    if ($wdRaw) {
        $workDir = Resolve-FullPath $wdRaw $manifestDir
        if ($workDir.Length -gt ([System.IO.Path]::GetPathRoot($workDir)).Length) { $workDir = $workDir.TrimEnd('\', '/') }
        if (-not (Test-Path -LiteralPath $workDir -PathType Container)) { $errors += "working_directory does not exist: $workDir" }
    }
    $monitor = [double](Get-Prop $M 'monitor_interval_seconds' 10)
    if ($monitor -lt 0.2) { $errors += 'monitor_interval_seconds must be >= 0.2' }
    $poll = [double](Get-Prop $M 'output_poll_seconds' 2)
    if ($poll -lt 0.1) { $errors += 'output_poll_seconds must be >= 0.1' }
    $layout = [string](Get-Prop $M 'output_layout' 'auto')
    if ($layout -notin @('auto', 'legacy', 'flat')) { $errors += 'output_layout must be auto, legacy or flat' }
    $level = [string](Get-Prop $M 'rsl_validation_level' 'full')
    if ($level -notin @('quick', 'full')) { $errors += 'rsl_validation_level must be quick or full' }
    $valCfg = Get-Prop $M 'validation'
    $negTol = ConvertTo-Double ([string](Get-Prop $valCfg 'negative_depth_tolerance_m' 0))
    if ($null -eq $negTol -or [double]::IsInfinity($negTol) -or $negTol -lt 0) { $errors += 'validation.negative_depth_tolerance_m must be a finite number >= 0' }
    $centreTol = ConvertTo-Double ([string](Get-Prop $valCfg 'cell_centre_tolerance_m' 0.001))
    if ($null -eq $centreTol -or [double]::IsInfinity($centreTol) -or $centreTol -le 0) { $errors += 'validation.cell_centre_tolerance_m must be a finite number > 0' }
    $ctCfg = Get-Prop $M 'contention'
    $contention = @{
        max_other_citycat_processes = [double](Get-Prop $ctCfg 'max_other_citycat_processes' 0)
        max_system_cpu_pct_excl_citycat = [double](Get-Prop $ctCfg 'max_system_cpu_pct_excl_citycat' 25)
        min_free_ram_fraction = [double](Get-Prop $ctCfg 'min_free_ram_fraction' 0.05)
        hard_paging_pages_per_s = [double](Get-Prop $ctCfg 'hard_paging_pages_per_s' 100)
        hard_paging_min_consecutive_samples = [double](Get-Prop $ctCfg 'hard_paging_min_consecutive_samples' 3)
    }
    foreach ($ck in @($contention.Keys)) { if ([double]::IsNaN($contention[$ck]) -or $contention[$ck] -lt 0) { $errors += "contention.$ck must be >= 0" } }
    $onFailure = [string](Get-Prop $M 'on_failure' 'stop')
    if ($onFailure -notin @('stop', 'continue')) { $errors += 'on_failure must be stop or continue' }
    $consoleMode = [string](Get-Prop $M 'console_mode' 'redirect')
    if ($consoleMode -notin @('redirect', 'new_window')) { $errors += 'console_mode must be redirect or new_window' }
    if ($consoleMode -eq 'new_window' -and -not $script:IsWin) { $errors += 'console_mode new_window is only supported on Windows' }
    $spec = Get-RunSpecs $M
    $errors += $spec.errors
    $meshCfg = Get-Prop $M 'mesh'
    $meshSource = [string](Get-Prop $meshCfg 'source' 'runner_record')
    if ($meshSource -notin @('runner_record', 'explicit_files')) { $errors += 'mesh.source must be runner_record or explicit_files' }
    if ($meshSource -eq 'explicit_files' -and -not [bool](Get-Prop $meshCfg 'allow_unvalidated_reuse' $false)) {
        $errors += 'mesh.source explicit_files is for experimental testing only and requires mesh.allow_unvalidated_reuse = true'
    }
    $ignoredCfg = @(@(Get-Prop $meshCfg 'ignore_config_elements' @()) | ForEach-Object { [string]$_ })
    foreach ($el in $ignoredCfg) { if ($el -notmatch '^[A-Za-z_][A-Za-z0-9_.-]*$') { $errors += "mesh.ignore_config_elements: '$el' is not an XML element name" } }
    if ($errors.Count -gt 0) { throw ("manifest invalid:`n  - " + ($errors -join "`n  - ")) }

    $runs = @($spec.specs)
    if ($RunIds) {
        $unknown = @($RunIds | Where-Object { $_ -notin @($runs | ForEach-Object { $_.run_id }) })
        if ($unknown.Count -gt 0) { throw "unknown run_id(s) requested: $($unknown -join ', ')" }
        $runs = @($runs | Where-Object { $_.run_id -in $RunIds })
    }

    # Session and logging directory, created and verified before anything runs.
    $startLocal = Get-Date
    $rand = -join ((48..57) + (97..102) | Get-Random -Count 4 | ForEach-Object { [char]$_ })
    $sessionId = '{0}_{1}_{2}_{3}' -f $startLocal.ToString('yyyyMMddTHHmmss', $script:Inv), ([System.Environment]::MachineName -replace '[^A-Za-z0-9-]', ''), $PID, $rand
    $logRoot = Resolve-FullPath ([string](Get-Prop $M 'log_root' 'citycat_runner_logs')) $workDir
    $sessionDir = [System.IO.Path]::Combine($logRoot, 'sessions', $sessionId)
    if ($ValidateOnly) { $sessionDir += '_validate' }
    foreach ($d in @($logRoot, $sessionDir, [System.IO.Path]::Combine($sessionDir, 'runs'), [System.IO.Path]::Combine($logRoot, 'mesh'), [System.IO.Path]::Combine($logRoot, 'stale_logs'))) {
        if (-not (Test-Path -LiteralPath $d)) { [void](New-Item -ItemType Directory -Path $d) }
    }
    $probe = [System.IO.Path]::Combine($sessionDir, '.write_probe')
    [System.IO.File]::WriteAllText($probe, 'ok'); [System.IO.File]::Delete($probe)
    $script:EventLog = [System.IO.Path]::Combine($sessionDir, 'events.log')
    Write-RunnerEvent "session $sessionId started (runner $($script:RunnerVersion), PowerShell $($PSVersionTable.PSVersion))"

    $exeRaw = [string](Get-Prop $M 'executable' 'CityCat.exe')
    $launcherRaw = [string](Get-Prop $M 'launcher' '')
    $backupCfg = Get-Prop $M 'backup'
    $ctx = [pscustomobject]@{
        SessionId = $sessionId; ExperimentId = $expId; WorkDir = $workDir; LogRoot = $logRoot; SessionDir = $sessionDir
        RunsDir = [System.IO.Path]::Combine($sessionDir, 'runs'); MeshDir = [System.IO.Path]::Combine($logRoot, 'mesh')
        StaleDir = [System.IO.Path]::Combine($logRoot, 'stale_logs')
        MeshRecordPath = [System.IO.Path]::Combine($logRoot, 'mesh', 'current_mesh.json')
        SummaryCsv = [System.IO.Path]::Combine($sessionDir, 'simulation_summary.csv')
        ResourceCsv = [System.IO.Path]::Combine($sessionDir, 'resource_monitoring.csv')
        InventoryCsv = [System.IO.Path]::Combine($sessionDir, 'output_inventory.csv')
        ValidationCsv = [System.IO.Path]::Combine($sessionDir, 'rsl_validation.csv')
        ObservationCsv = [System.IO.Path]::Combine($sessionDir, 'output_observations.csv')
        ObservationEventCsv = [System.IO.Path]::Combine($sessionDir, 'output_observation_events.csv')
        ExecutionPlanPath = [System.IO.Path]::Combine($sessionDir, 'execution_plan.json')
        ChildExitWaitSeconds = [double](Get-Prop $M 'child_exit_wait_seconds' 30)
        Contention = $contention; TotalMemoryBytes = $null
        RegistryCsv = [System.IO.Path]::Combine($logRoot, 'run_registry.csv')
        ExePath = Resolve-FullPath $exeRaw $workDir; ExeSha = $null
        Launcher = $null; LauncherArgs = @(@(Get-Prop $M 'launcher_args' @()) | ForEach-Object { [string]$_ })
        MonitorInterval = $monitor; PollInterval = $poll; OutputLayout = $layout; ValidationLevel = $level
        NegativeDepthTolerance = $negTol; CentreTolerance = $centreTol
        FlatDir = Resolve-FullPath ([string](Get-Prop $M 'flat_output_directory' '.')) $workDir
        LogFileName = [string](Get-Prop $M 'citycat_log_name' 'CityCat_Log.txt'); LockName = '.citycat_runner.lock'
        ConsoleMode = $consoleMode
        MeshSource = $meshSource
        ExplicitMeshFiles = @(@(Get-Prop $meshCfg 'explicit_mesh_files' @()) | ForEach-Object { [string]$_ })
        MeshIgnoredConfigElements = @(@('SimulationRunTime', 'OutputFrequency', 'RainfallData') + @(@(Get-Prop $meshCfg 'ignore_config_elements' @()) | ForEach-Object { [string]$_ }) | Select-Object -Unique)
        MeshInputSpecs = @(); MeshInputState = [ordered]@{}
        ExplicitMeshRecordPath = [System.IO.Path]::Combine($logRoot, 'mesh', 'explicit_mesh_record.json')
        ReuseValidatedHashes = @(@(Get-Prop $meshCfg 'reuse_validated_for_executable_sha256' @()) | ForEach-Object { ([string]$_).ToLowerInvariant() })
        AllowUnvalidatedReuse = [bool](Get-Prop $meshCfg 'allow_unvalidated_reuse' $false)
        InputSetSha = ''; InputSetUnavailable = 'not computed'
        MeshInputHashes = [ordered]@{}; MeshInputPaths = @(); InputNames = @(); DemHeader = $null
        BackupEnabled = [bool](Get-Prop $backupCfg 'enabled' $false)
        BackupRoot = [string](Get-Prop $backupCfg 'destination' '')
        BackupMaxBytes = [int64]([double](Get-Prop $backupCfg 'max_file_mb' 512) * 1MB)
        BackupStatus = 'disabled'
    }
    if ($ctx.BackupEnabled -and -not $ctx.BackupRoot) { throw 'backup.enabled is true but backup.destination is empty' }
    if ($launcherRaw) {
        $cmd = Get-Command $launcherRaw -ErrorAction SilentlyContinue
        if ($null -eq $cmd) { throw "launcher not found: $launcherRaw" }
        $ctx.Launcher = $cmd.Source
        Write-RunnerEvent "launcher '$($ctx.Launcher)' in use: this is a TEST configuration, not a production CityCAT run" 'WARN'
    }

    $session = [ordered]@{
        runner_version = $script:RunnerVersion; session_id = $sessionId; mode = $(if ($ValidateOnly) { 'validate_only' } else { 'execute' })
        status = 'preflight'; experiment_id = $expId; description = [string](Get-Prop $M 'description' '')
        manifest_path = $manifestPath; manifest_sha256 = (Get-Sha256 $manifestPath)
        started_local = $startLocal.ToString('o'); started_utc = $startLocal.ToUniversalTime().ToString('o')
        working_directory = $workDir; log_root = $logRoot; requested_run_ids = @($runs | ForEach-Object { $_.run_id })
        host = Get-HostInfo; executable = $null; launcher = $ctx.Launcher; inputs = [ordered]@{}
        settings = [ordered]@{ monitor_interval_s = $monitor; output_poll_s = $poll; output_layout = $layout; rsl_validation_level = $level
            negative_depth_tolerance_m = $negTol; cell_centre_tolerance_m = $centreTol
            on_failure = $onFailure; console_mode = $consoleMode; mesh_source = $meshSource
            mesh_ignored_config_elements = $ctx.MeshIgnoredConfigElements
            mesh_ignore_config_elements_from_manifest = @(@(Get-Prop $meshCfg 'ignore_config_elements' @()) | ForEach-Object { [string]$_ })
            allow_unvalidated_reuse = $ctx.AllowUnvalidatedReuse }
        preflight = [ordered]@{ errors = @(); warnings = @(); runs = @() }
    }
    $ctx.TotalMemoryBytes = $session.host.total_physical_memory_bytes
    $session.settings.contention_thresholds = $contention
    $sessionMetaPath = [System.IO.Path]::Combine($sessionDir, 'session_metadata.json')
    Copy-Item -LiteralPath $manifestPath -Destination ([System.IO.Path]::Combine($sessionDir, 'manifest_used.json'))
    Write-JsonFile $sessionMetaPath $session

    $lockHeld = $false
    $exitCode = 0
    try {
        if (-not $ValidateOnly) {
            $prev = Enter-DirectoryLock $ctx
            $lockHeld = $true
            if ($prev) { $session.preflight.warnings += "stale lock file found and recovered (previous holder no longer running): $($prev -replace "`r`n", ' ')" }
        }

        # ---------------- global pre-flight ----------------
        $pfErr = @(); $pfWarn = @()
        if (-not (Test-Path -LiteralPath $ctx.ExePath -PathType Leaf)) { $pfErr += "executable not found: $($ctx.ExePath)" }
        else {
            $ctx.ExeSha = Get-Sha256 $ctx.ExePath
            $ei = Get-Item -LiteralPath $ctx.ExePath
            $ver = $null; try { $ver = $ei.VersionInfo.FileVersion } catch { }
            $session.executable = [ordered]@{ path = $ctx.ExePath; sha256 = $ctx.ExeSha; size_bytes = $ei.Length; last_write_utc = $ei.LastWriteTimeUtc.ToString('o'); file_version = $ver }
            $expSha = [string](Get-Prop $M 'expected_executable_sha256' '')
            if ($expSha -and $expSha.ToLowerInvariant() -ne $ctx.ExeSha) { $pfErr += "executable SHA-256 $($ctx.ExeSha) does not match expected_executable_sha256 $expSha" }
            if (-not $expSha) { $pfWarn += 'expected_executable_sha256 not set; the executable identity is recorded but not enforced' }
        }
        $inputsCfg = Get-Prop $M 'inputs'
        $hashInputs = [bool](Get-Prop $M 'hash_inputs' $true)
        $needMeshHashes = (@($runs | Where-Object { $_.mesh_mode -ne 'none' }).Count -gt 0)
        $declared = [ordered]@{
            dem = [string](Get-Prop $inputsCfg 'dem' 'Domain_DEM.asc')
            buildings = Get-Prop $inputsCfg 'buildings' 'Buildings.txt'
            green_areas = Get-Prop $inputsCfg 'green_areas' 'GreenAreas.txt'
        }
        $optional = @(Get-Prop $inputsCfg 'optional' @())
        $meshRelevantOptional = @(@(Get-Prop $inputsCfg 'mesh_relevant_optional' @()) | ForEach-Object { [string]$_ })
        $inputList = @()
        # Lines of the combined input-set SHA-256 (registry inputs_sha256):
        # one per declared input, absent (declared null) inputs included.
        # v2 (Round 2.1): also every mesh-relevant / auto-detected input (present
        # with its SHA-256 or absent), so v1 registry entries no longer match.
        $inputSetLines = @('input-set-v2')
        $inputSetUnavailable = @()
        if (-not $hashInputs) { $inputSetUnavailable += 'hash_inputs is false' }
        foreach ($k in $declared.Keys) {
            if ($null -eq $declared[$k] -or [string]$declared[$k] -eq '') { $pfWarn += "input '$k' declared null: not checked"; $inputSetLines += ('{0}|<declared_null>' -f $k); continue }
            $inputList += @{ key = $k; name = [string]$declared[$k]; mesh = $true }
        }
        foreach ($o in $optional) { $inputList += @{ key = 'optional:' + [string]$o; name = [string]$o; mesh = ($meshRelevantOptional -contains [string]$o) } }
        foreach ($s in @(Get-Prop $inputsCfg 'spatial_rainfall_files' @())) { $inputList += @{ key = 'spatial_rainfall:' + [string]$s; name = [string]$s; mesh = $false } }
        foreach ($in in $inputList) {
            $p = Resolve-FullPath $in.name $workDir
            $entry = [ordered]@{ path = $p; exists = $false; size_bytes = $null; sha256 = $null; last_write_utc = $null }
            if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $pfErr += "input '$($in.key)' not found: $p" }
            else {
                $fi = Get-Item -LiteralPath $p
                $entry.exists = $true; $entry.size_bytes = $fi.Length; $entry.last_write_utc = $fi.LastWriteTimeUtc.ToString('o')
                if ($fi.Length -eq 0) { $pfErr += "input '$($in.key)' is empty: $p" }
                if ($hashInputs -or ($in.mesh -and $needMeshHashes)) {
                    $entry.sha256 = Get-Sha256 $p
                }
                if ($in.mesh) {
                    $ctx.MeshInputHashes[$in.key] = $entry.sha256
                    $ctx.MeshInputPaths += $p
                }
                if ([System.IO.Path]::GetDirectoryName($p) -eq $workDir) { $ctx.InputNames += $fi.Name }
                if ($in.key -eq 'dem') {
                    $ctx.DemHeader = Read-AsciiGridHeader $p
                    if ($null -eq $ctx.DemHeader) { $pfErr += 'DEM does not start with a valid ESRI ASCII header' }
                    else { $entry.grid = $ctx.DemHeader }
                }
                if ($in.key -in @('buildings', 'green_areas')) {
                    $first = (Get-Content -LiteralPath $p -TotalCount 1)
                    $nPoly = 0
                    if (-not [int]::TryParse(([string]$first).Trim(), [ref]$nPoly)) { $pfErr += "input '$($in.key)' first line is not a polygon count" } else { $entry.polygon_count = $nPoly }
                }
            }
            $session.inputs[$in.key] = $entry
            if (-not $entry.exists) { $inputSetLines += ('{0}|{1}|<missing>' -f $in.key, $in.name); $inputSetUnavailable += "input '$($in.key)' missing" }
            elseif ($null -eq $entry.sha256) { $inputSetLines += ('{0}|{1}|<not_hashed>' -f $in.key, $in.name); $inputSetUnavailable += "input '$($in.key)' not hashed" }
            else { $inputSetLines += ('{0}|{1}|{2}' -f $in.key, $in.name, $entry.sha256) }
        }

        # Mesh-relevant inputs: DEM, buildings, green areas, FrictionCoeffs.txt,
        # Spatial_GreenAreas.txt (auto-detected by name), spatial rainfall and
        # spatial initial water-level files, and manifest additions. Presence
        # and absence are both part of the fingerprint.
        $specs = @()
        foreach ($k in $declared.Keys) {
            if ($null -eq $declared[$k] -or [string]$declared[$k] -eq '') { $specs += @{ key = $k; name = ''; path = ''; declared_null = $true }; continue }
            $specs += @{ key = $k; name = [string]$declared[$k]; path = (Resolve-FullPath ([string]$declared[$k]) $workDir); declared_null = $false }
        }
        foreach ($pair in @(@('friction_coeffs', 'FrictionCoeffs.txt'), @('spatial_green_areas', 'Spatial_GreenAreas.txt'))) {
            $specs += @{ key = $pair[0]; name = $pair[1]; path = (Resolve-FullPath $pair[1] $workDir); declared_null = $false }
        }
        foreach ($o in @(Get-Prop $inputsCfg 'spatial_rainfall_files' @())) { $specs += @{ key = 'spatial_rainfall:' + [string]$o; name = [string]$o; path = (Resolve-FullPath ([string]$o) $workDir); declared_null = $false } }
        foreach ($o in @(Get-Prop $inputsCfg 'spatial_initial_water_level_files' @())) { $specs += @{ key = 'spatial_initial_water_level:' + [string]$o; name = [string]$o; path = (Resolve-FullPath ([string]$o) $workDir); declared_null = $false } }
        foreach ($o in (@($meshRelevantOptional) + @(@(Get-Prop $meshCfg 'additional_inputs' @()) | ForEach-Object { [string]$_ }) | Select-Object -Unique)) {
            $specs += @{ key = 'additional:' + [string]$o; name = [string]$o; path = (Resolve-FullPath ([string]$o) $workDir); declared_null = $false }
        }
        $ctx.MeshInputSpecs = $specs
        foreach ($sp in $specs) {
            if (-not $sp.declared_null -and [System.IO.Path]::GetDirectoryName($sp.path) -eq $workDir -and (Test-Path -LiteralPath $sp.path -PathType Leaf)) {
                $nm = [System.IO.Path]::GetFileName($sp.path)
                if ($ctx.InputNames -notcontains $nm) { $ctx.InputNames += $nm }
            }
        }
        # Their state (present with SHA-256, absent or declared null) is computed
        # for every run, whatever its mesh_mode: it enters the combined input
        # SHA-256 of the run registry as well as the mesh fingerprint.
        if ($needMeshHashes -or $hashInputs) {
            $hashCache = @{}
            foreach ($ik in $session.inputs.Keys) { $ie = $session.inputs[$ik]; if ($ie.sha256) { $hashCache[$ie.path] = $ie.sha256 } }
            $ctx.MeshInputState = Get-MeshInputState $ctx $hashCache
            $session.mesh_inputs = $ctx.MeshInputState
            foreach ($mk in $ctx.MeshInputState.Keys) { $inputSetLines += ('detected:{0}|{1}' -f $mk, $ctx.MeshInputState[$mk]) }
        }
        if ($inputSetUnavailable.Count -eq 0) {
            $isl = [string[]]$inputSetLines
            [System.Array]::Sort($isl, [System.StringComparer]::Ordinal)
            $sha = [System.Security.Cryptography.SHA256]::Create()
            try { $ctx.InputSetSha = -join ($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes(($isl -join "`n"))) | ForEach-Object { $_.ToString('x2') }) } finally { $sha.Dispose() }
            $ctx.InputSetUnavailable = ''
        } else {
            $ctx.InputSetSha = ''
            $ctx.InputSetUnavailable = ($inputSetUnavailable | Select-Object -Unique) -join ', '
            $pfWarn += "combined input SHA-256 unavailable ($($ctx.InputSetUnavailable)): existing outputs can never be skipped as previously validated"
        }
        $session.inputs_sha256 = $ctx.InputSetSha

        if ($null -ne (Get-Prop $meshCfg 'compatibility_config_elements')) {
            $pfWarn += 'mesh.compatibility_config_elements is obsolete and ignored: all config elements except SimulationRunTime, OutputFrequency and RainfallData are compared (relax only with mesh.ignore_config_elements)'
        }
        if ($level -eq 'full') {
            if (-not (Initialize-TableValidator)) { $pfErr += "full validation needs the compiled row validator (CityCatTableValidator.cs next to the runner): $($script:ValidatorLoadError)" }
            elseif ($null -eq (New-GridSpec $ctx.DemHeader $centreTol)) { $pfErr += 'full validation needs the DEM header (inputs.dem) for the extent, cell-centre and duplicate-coordinate checks' }
        }
        if ($layout -eq 'flat' -and -not (Test-Path -LiteralPath $ctx.FlatDir -PathType Container)) { $pfErr += "flat_output_directory does not exist: $($ctx.FlatDir)" }
        if (Test-Path -LiteralPath $ctx.RegistryCsv -PathType Leaf) {
            $sr = New-Object System.IO.StreamReader($ctx.RegistryCsv)
            try { $regHeader = $sr.ReadLine() } finally { $sr.Dispose() }
            if ($regHeader -ne ($script:RegistryColumns -join ',')) {
                $pfErr += "run_registry.csv has a different column layout (older runner version): $($ctx.RegistryCsv). Move it aside to start a new registry; its entries cannot be used to skip runs."
            }
        }
        try {
            $root = [System.IO.Path]::GetPathRoot($workDir)
            $di = New-Object System.IO.DriveInfo($root)
            $session.disk = [ordered]@{ root = $root; free_bytes = $di.AvailableFreeSpace; total_bytes = $di.TotalSize }
            $minFreeGb = Get-Prop $M 'min_free_disk_gb'
            if ($null -ne $minFreeGb -and $di.AvailableFreeSpace -lt [double]$minFreeGb * 1GB) { $pfErr += "free disk space $([math]::Round($di.AvailableFreeSpace / 1GB, 2)) GiB is below min_free_disk_gb $minFreeGb" }
        } catch { $session.disk = "unavailable: $($_.Exception.Message)" }

        # Another CityCAT started from this same executable (outside the runner)?
        if ($script:IsWin -and (Test-Path -LiteralPath $ctx.ExePath)) {
            $procName = [System.IO.Path]::GetFileNameWithoutExtension($ctx.ExePath)
            $same = @()
            foreach ($p in @(Get-Process -Name $procName -ErrorAction SilentlyContinue)) {
                $pp = $null; try { $pp = $p.Path } catch { }
                if ($pp -and ([System.IO.Path]::GetFullPath($pp) -eq $ctx.ExePath)) { $same += $p.Id }
            }
            if ($same.Count -gt 0) { $pfErr += "a process from this executable is already running (PID $($same -join ',')); refusing to start a second simulation in the same directory" }
        }

        # ---------------- per-run pre-flight ----------------
        $plans = @{}
        $configCache = @{}
        foreach ($r in $runs) {
            $plan = [ordered]@{ run_id = $r.run_id; errors = @(); warnings = @(); config = $null; expected = @(); expected_active_cells = $r.expected_active_cells }
            $cfgPath = [System.IO.Path]::Combine($workDir, ('CityCat_Config_{0}.txt' -f $r.config_id))
            $rainPath = [System.IO.Path]::Combine($workDir, ('Rainfall_Data_{0}.txt' -f $r.rainfall_id))
            $plan.config_path = $cfgPath; $plan.rainfall_path = $rainPath
            if (-not (Test-Path -LiteralPath $cfgPath -PathType Leaf)) { $plan.errors += "config not found: $cfgPath" }
            else {
                if (-not $configCache.ContainsKey($cfgPath)) { $configCache[$cfgPath] = Read-CityCatConfig $cfgPath }
                $cfg = $configCache[$cfgPath]
                $plan.config = $cfg; $plan.config_sha256 = Get-Sha256 $cfgPath
                $plan.errors += $cfg.errors; $plan.warnings += $cfg.warnings
                if ($cfg.ok) {
                    $plan.runtime_s = $cfg.runtime_s; $plan.frequency_s = $cfg.frequency_s; $plan.create_max_depth = $cfg.create_max_depth
                    $plan.expected = Get-ExpectedOutputs $cfg.runtime_s $cfg.frequency_s
                }
                if ($cfg.rainfall_spatial -eq 'True' -and @(Get-Prop $inputsCfg 'spatial_rainfall_files' @()).Count -eq 0) {
                    $plan.errors += 'config uses spatial rainfall; list the spatial rainfall files under inputs.spatial_rainfall_files'
                }
                if ($cfg.init_wl_spatial -eq 'True' -and @(Get-Prop $inputsCfg 'spatial_initial_water_level_files' @()).Count -eq 0) {
                    if ($r.mesh_mode -ne 'none') { $plan.errors += 'config uses spatial initial water elevation; list its files under inputs.spatial_initial_water_level_files so they enter the mesh fingerprint' }
                    else { $plan.warnings += 'config uses spatial initial water elevation; its files are not declared (inputs.spatial_initial_water_level_files)' }
                }
            }
            if (-not (Test-Path -LiteralPath $rainPath -PathType Leaf)) { $plan.errors += "rainfall not found: $rainPath" }
            else {
                $plan.rainfall_sha256 = Get-Sha256 $rainPath
                if ($plan.config -and $plan.config.rainfall_spatial -ne 'True') {
                    $rt = Test-RainfallFile $rainPath $plan.runtime_s
                    $plan.errors += $rt.errors; $plan.warnings += $rt.warnings
                }
            }
            if ($r.mesh_mode -eq 'reuse') {
                $vh = @($ctx.ReuseValidatedHashes) -contains $ctx.ExeSha
                if (-not $vh -and -not $ctx.AllowUnvalidatedReuse) { $plan.errors += 'mesh reuse requested but not validated for this executable (see mesh.reuse_validated_for_executable_sha256)' }
                $createdBefore = @($runs | Select-Object -First ([array]::IndexOf($runs, $r)) | Where-Object { $_.mesh_mode -eq 'create' }).Count -gt 0
                if (-not $createdBefore -and $meshSource -eq 'runner_record' -and -not (Test-Path -LiteralPath $ctx.MeshRecordPath)) {
                    $plan.errors += 'mesh reuse requested but no mesh record exists and no earlier run in this manifest creates one'
                }
            }
            $plan.existing_outputs = [ordered]@{ state = 'not_checked' }
            if ($pfErr.Count -eq 0) {
                $plan.existing_outputs = Get-ExistingOutputState $ctx $r $plan
                if ($plan.existing_outputs.state -eq 'previously_validated') { $plan.warnings += 'will be skipped (skipped_previously_validated): ' + $plan.existing_outputs.detail }
                elseif ($plan.existing_outputs.state -eq 'unverified') { $plan.warnings += 'will be BLOCKED (blocked_existing_unverified_outputs): ' + $plan.existing_outputs.detail }
            }
            $plan.command_line = '{0} -r {1} -c {2}{3}' -f [System.IO.Path]::GetFileName($ctx.ExePath), $r.rainfall_id, $r.config_id, $(if ($r.mesh_mode -eq 'create') { ' -cmesh' } elseif ($r.mesh_mode -eq 'reuse') { ' -rmesh' } else { '' })
            $plans[$r.run_id] = $plan
            $session.preflight.runs += [ordered]@{ run_id = $r.run_id; command_line = $plan.command_line; expected_outputs = @($plan.expected).Count
                runtime_s = Get-Prop $plan 'runtime_s'; frequency_s = Get-Prop $plan 'frequency_s'
                existing_outputs = $plan.existing_outputs; errors = $plan.errors; warnings = $plan.warnings }
        }
        # Disk estimate: expected outputs (plus the max-depth file) x cells x
        # bytes per row, summed over the runs that would write outputs.
        $de = Get-DiskEstimate $ctx $M $runs $plans
        $session.disk_estimate = $de
        if ($de.status -eq 'insufficient') { $pfErr += $de.message } elseif ($de.status -eq 'low') { $pfWarn += $de.message }
        $session.preflight.disk_estimate = $de
        $session.preflight.errors = $pfErr
        $session.preflight.warnings += $pfWarn
        foreach ($w in $pfWarn) { Write-RunnerEvent $w 'WARN' }
        foreach ($e in $pfErr) { Write-RunnerEvent $e 'ERROR' }
        $runErrors = 0
        foreach ($r in $runs) {
            foreach ($e in $plans[$r.run_id].errors) { Write-RunnerEvent "$($r.run_id): $e" 'ERROR'; $runErrors++ }
            foreach ($w in $plans[$r.run_id].warnings) { Write-RunnerEvent "$($r.run_id): $w" 'WARN' }
        }

        if ($ValidateOnly) {
            foreach ($r in $runs) { Write-RunnerEvent "planned: $($plans[$r.run_id].command_line)" }
            $blocked = @($runs | Where-Object { $plans[$_.run_id].existing_outputs.state -eq 'unverified' } | ForEach-Object { $_.run_id })
            $skipped = @($runs | Where-Object { $plans[$_.run_id].existing_outputs.state -eq 'previously_validated' } | ForEach-Object { $_.run_id })
            $session.preflight.runs_to_skip_previously_validated = $skipped
            $session.preflight.runs_blocked_existing_unverified_outputs = $blocked
            if ($pfErr.Count -gt 0 -or $runErrors -gt 0) { $session.status = 'preflight_failed'; $exitCode = 2 }
            elseif ($blocked.Count -gt 0) { $session.status = 'preflight_passed_runs_blocked'; $exitCode = 1 }
            else { $session.status = 'preflight_passed'; $exitCode = 0 }
            $session.preflight.status = $session.status
            Write-JsonFile ([System.IO.Path]::Combine($sessionDir, 'preflight_report.json')) $session.preflight
            return $exitCode
        }
        if ($pfErr.Count -gt 0 -or ($runErrors -gt 0 -and $onFailure -eq 'stop')) {
            $session.status = 'preflight_failed'
            foreach ($r in $runs) {
                $row = New-SummaryRow $ctx $r
                $row.run_status = 'not_run_preflight_failed'
                $row.message = ((@($pfErr) + @($plans[$r.run_id].errors)) -join '; ')
                Add-CsvRow $ctx.SummaryCsv $script:SummaryColumns $row
            }
            Write-RunnerEvent 'pre-flight failed: nothing was launched' 'ERROR'
            return 2
        }

        # ---------------- execution ----------------
        # execution_plan.json: every requested run with command line, expected
        # outputs and input hashes, status 'pending', written before the first
        # launch and updated atomically at each transition.
        $script:ExecPlanPath = $ctx.ExecutionPlanPath
        $script:ExecPlan = [ordered]@{
            session_id = $sessionId; experiment_id = $expId; created_utc = (Get-Date).ToUniversalTime().ToString('o'); updated_utc = $null
            runner_version = $script:RunnerVersion; executable_sha256 = $ctx.ExeSha; inputs_sha256 = $ctx.InputSetSha
            mesh_inputs = $ctx.MeshInputState
            runs = @($runs | ForEach-Object {
                    $pl = $plans[$_.run_id]
                    [ordered]@{ run_id = $_.run_id; rainfall_id = $_.rainfall_id; config_id = $_.config_id; mesh_mode = $_.mesh_mode
                        command_line = $pl.command_line; expected_outputs = @($pl.expected).Count
                        expected_output_times_s = @(@($pl.expected) | ForEach-Object { $_.time_s })
                        config_sha256 = (Get-Prop $pl 'config_sha256'); rainfall_sha256 = (Get-Prop $pl 'rainfall_sha256')
                        status = 'pending'; status_history = @([ordered]@{ status = 'pending'; utc = (Get-Date).ToUniversalTime().ToString('o') }); message = '' }
                })
        }
        Write-JsonFile $script:ExecPlanPath $script:ExecPlan
        $session.execution_plan = $script:ExecPlanPath
        $session.status = 'running'
        Write-JsonFile $sessionMetaPath $session
        $stop = $false
        $results = @()
        # blocked_existing_unverified_outputs is a failure; a skip of previously validated outputs is not.
        # completed_quick_validated (rsl_validation_level quick, as requested) is not a failure either,
        # but it is never reported as validated and never qualifies for skipping.
        $okStatuses = @('completed_validated', 'completed_quick_validated', 'skipped_previously_validated')
        foreach ($r in $runs) {
            $plan = $plans[$r.run_id]
            if ($stop) {
                $row = New-SummaryRow $ctx $r
                $row.run_status = 'not_run_stopped_after_failure'; $row.message = 'on_failure=stop after an earlier failed run'
                Add-CsvRow $ctx.SummaryCsv $script:SummaryColumns $row
                Set-PlanRunStatus $r.run_id $row.run_status $row.message
                $results += $row.run_status
                continue
            }
            if ($plan.errors.Count -gt 0) {
                $row = New-SummaryRow $ctx $r
                $row.run_status = 'not_run_preflight_failed'; $row.message = ($plan.errors -join '; ')
                Add-CsvRow $ctx.SummaryCsv $script:SummaryColumns $row
                Set-PlanRunStatus $r.run_id $row.run_status $row.message
                $results += $row.run_status
                continue
            }
            $row = Invoke-CityCatRun $ctx $r $plan | Select-Object -Last 1
            $results += $row.run_status
            if ($row.run_status -notin $okStatuses -and $onFailure -eq 'stop') { $stop = $true }
        }
        $bad = @($results | Where-Object { $_ -notin $okStatuses })
        $session.status = $(if ($bad.Count -eq 0) { 'completed' } else { 'completed_with_failures' })
        $exitCode = $(if ($bad.Count -eq 0) { 0 } else { 1 })
        $session.run_statuses = $results
    } catch [System.Management.Automation.PipelineStoppedException] {
        $session.status = 'interrupted'
        $exitCode = 3
        throw
    } catch {
        # Unexpected exception: record it; runs not yet launched are marked.
        $msg = $_.Exception.Message
        Write-RunnerEvent "runner error: $msg" 'ERROR'
        $session.status = $(if (-not $lockHeld -and -not $ValidateOnly) { 'lock_refused' } else { 'runner_error' })
        $session.runner_error = [ordered]@{ message = $msg; type = $_.Exception.GetType().FullName; script_line = $_.InvocationInfo.ScriptLineNumber }
        $exitCode = 2
        if ($script:ExecPlan) {
            foreach ($pr in @($script:ExecPlan.runs | Where-Object { $_.status -eq 'pending' })) {
                $rs = $runs | Where-Object { $_.run_id -eq $pr.run_id } | Select-Object -First 1
                $row = New-SummaryRow $ctx $rs
                $row.run_status = 'not_launched_runner_error'; $row.message = "not launched: runner error in an earlier step: $msg"
                try { Add-CsvRow $ctx.SummaryCsv $script:SummaryColumns $row } catch { }
                Set-PlanRunStatus $pr.run_id $row.run_status $row.message
            }
        }
    } finally {
        if ($script:Interrupted) { $session.status = 'interrupted'; $exitCode = 3 }
        $endLocal = Get-Date
        $session.ended_local = $endLocal.ToString('o'); $session.ended_utc = $endLocal.ToUniversalTime().ToString('o')
        $session.utc_offset_minutes_at_end = Get-UtcOffsetMinutes $endLocal
        # The lock is released only once the launched CityCAT process has exited.
        $stillRunning = $null
        if ($script:ActiveChild) {
            $ac = $script:ActiveChild
            try { [void]$ac.WaitForExit([int]([math]::Max(0, $ctx.ChildExitWaitSeconds) * 1000)) } catch { }
            $exited = $true
            try { $exited = $ac.HasExited } catch { $exited = $true }
            if (-not $exited) { $stillRunning = $ac.Id } else { $script:ActiveChild = $null }
        }
        if ($null -ne $stillRunning) {
            $session.child_process_still_running = [ordered]@{ pid = $stillRunning; lock_kept = [System.IO.Path]::Combine($ctx.WorkDir, $ctx.LockName)
                note = 'CityCAT child did not exit; the working-directory lock is kept (child PID in the lock file) and blocks new runners until that process ends' }
            Write-RunnerEvent "child_process_still_running: CityCAT PID $stillRunning has not exited; the working-directory lock is kept" 'ERROR'
            if ($session.status -notin @('interrupted', 'runner_error')) { $session.status = 'runner_error' }
            $exitCode = 4
            if ($script:LockStream) { $script:LockStream.Dispose(); $script:LockStream = $null }
        } elseif ($lockHeld) { Exit-DirectoryLock $ctx }
        if (-not $ValidateOnly) {
            Invoke-Backup $ctx
            $session.backup_status = $ctx.BackupStatus
            $an = Get-Prop $M 'analysis'
            $py = [string](Get-Prop $an 'python_executable' '')
            if ($py -and $session.status -ne 'preflight_failed') {
                try {
                    $analysisScript = [System.IO.Path]::Combine($PSScriptRoot, 'analyse_citycat_performance.py')
                    $out = & $py $analysisScript session --session-dir $sessionDir 2>&1
                    [System.IO.File]::WriteAllText([System.IO.Path]::Combine($sessionDir, 'analysis_console.txt'), ($out | Out-String), $script:Utf8NoBom)
                    $session.analysis_exit_code = $LASTEXITCODE
                } catch { $session.analysis_exit_code = "failed: $($_.Exception.Message)" }
            }
        }
        Write-JsonFile $sessionMetaPath $session
        Write-RunnerEvent "session $sessionId finished with status $($session.status)"
        if ($ctx.BackupEnabled -and -not $ValidateOnly) { Invoke-Backup $ctx }
    }
    return $exitCode
}

try {
    $code = Invoke-Main | Select-Object -Last 1
    exit $code
} catch {
    $msg = $_.Exception.Message
    if ($script:EventLog) { Write-RunnerEvent $msg 'ERROR' } else { Write-Host "ERROR: $msg" }
    if ($script:Interrupted -or $_.Exception -is [System.Management.Automation.PipelineStoppedException]) { exit 3 }
    exit 2
} finally {
    # Reached when Ctrl+C stops the pipeline: 'exit' above is skipped then,
    # so set the documented exit code explicitly.
    if ($script:Interrupted) { [System.Environment]::Exit(3) }
}
