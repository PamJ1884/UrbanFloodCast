# CityCAT batch execution and performance monitoring

Runs CityCAT simulations from a JSON manifest, one process at a time, and
records the computational cost of each run in a form that can be compared
with the DNO, U-RNN and SWE-GNN surrogates.

| File | Purpose | Runs on |
|---|---|---|
| `run_citycat_batch.ps1` | Pre-flight checks, locked sequential execution, process monitoring, output validation | Windows PowerShell 5.1 (BLADES) |
| `CityCatTableValidator.cs` | Streaming row validator for full validation, compiled by the runner with `Add-Type` (C# 5); **copy it next to the runner** | Windows PowerShell 5.1 / .NET Framework 4.x |
| `analyse_citycat_performance.py` | Log parsing, timing decomposition, mesh-reuse output comparison | Any Python ≥ 3.9, standard library only |
| `run_manifest.example.json` | Mesh-reuse equivalence test on the 400-cell box | – |
| `tests/` | Unit tests, runner integration tests, mock CityCAT, synthetic logs, `validate_table.ps1` (runs the row validator on given files; also for throughput checks on BLADES) | Linux and BLADES (Windows PowerShell 5.1) |

> **Status: not yet approved for production.** The Round 1.2 code (`4cd36e7`)
> passed the test suite under Windows PowerShell 5.1 on BLADES and ran the
> 400-cell box with the real new CityCAT build (three mesh modes, EQUAL).
> The Round 2 code has so far been executed only on Linux with PowerShell
> 7.7.1 against the mock executable. See [Testing](#testing) and repeat the
> [BLADES acceptance procedure](#blades-acceptance-procedure) before any
> production run.

## Quick start (BLADES)

```powershell
cd C:\path\to\UrbanFloodCast\CityCAT\execution
# 1. Check everything without launching CityCAT
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_citycat_batch.ps1 -Manifest .\my_manifest.json -ValidateOnly
# 2. Run
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_citycat_batch.ps1 -Manifest .\my_manifest.json
# 3. Optional: run a subset
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\run_citycat_batch.ps1 -Manifest .\my_manifest.json -RunIds R1C1_cmesh
```

Then, wherever Python is available (BLADES or Linux after copying the logs):

```bash
python analyse_citycat_performance.py session --session-dir <working_dir>/citycat_runner_logs/sessions/<session_id>
```

Runner exit codes: `0` all requested runs validated, or skipped because the
run registry shows the same outputs were already validated
(`skipped_previously_validated`); `1` at least one run failed, was
incomplete, was not run or was blocked by existing unverified outputs (with
`-ValidateOnly`: pre-flight passed but at least one run would be blocked);
`2` manifest, pre-flight or lock error (nothing launched), or an unexpected
runner error (session status `runner_error`, see [Recovery](#recovery-and-durable-records));
`3` interrupted; `4` runner error and the CityCAT process could not be
confirmed as exited, so the working-directory lock is kept.
`completed_quick_validated` (requested `quick` validation) counts as
success for the exit code.

## BLADES acceptance procedure

Do these steps in order. Do not run the full Boulder event with this runner
before steps 1–4 pass.

1. **Windows test suite.** On BLADES, with any Python ≥ 3.9:
   ```powershell
   $env:CITYCAT_TEST_PWSH = "powershell.exe"
   python -m unittest discover -s CityCAT\execution\tests -v
   ```
   This runs the same integration tests under Windows PowerShell 5.1 with the
   mock CityCAT. The two POSIX-signal tests skip on Windows. To test
   interruption, press Ctrl+C during a long mock run by hand and check that
   `run_status = interrupted`, that the mock process is gone and that the lock
   file has been removed.
2. **400-cell box, real CityCAT.** Copy `EXP_RAIN_QC_01_NewBuild` to a new
   folder and create `Rainfall_Data_2.txt` and `Rainfall_Data_3.txt` as
   byte-identical copies of `Rainfall_Data_1.txt`. Point
   `run_manifest.example.json` at that folder, run `-ValidateOnly`, then run
   it. Check that:
   * all three runs have `run_status = completed_validated`;
   * `citycat_log_status = captured_verified`;
   * `stdout.txt` and `stderr.txt` exist. If CityCAT misbehaves with redirected
     output, set `"console_mode": "new_window"`;
   * `peak_working_set_source` starts with `GetProcessMemoryInfo` and
     `cpu_time_source` is `Process times read after exit`. Otherwise the
     Windows-only code paths fell back; record this;
   * `mesh_status` of R1 is `created_valid`, and
     `citycat_runner_logs/mesh/current_mesh.json` lists the mesh files the
     **new** build actually writes (on the flat box only
     `Domain_DEM.ASC.mod`, see [Mesh handling](#mesh-handling)); R3 (no
     flag) has `mesh_status = recorded_mesh_unchanged`.
3. **Mesh-reuse equivalence.** `EXP_RAIN_QC_01_NewBuild` runs 900 s with an
   output every 300 s, so each run must have exactly 4 outputs (T0–T3) of
   400 cells (20 × 20), plus the max-depth file. From the test folder:
   ```powershell
   python analyse_citycat_performance.py compare-outputs --dir-a R1C1_SurfaceMaps --dir-b R2C1_SurfaceMaps --runtime 900 --frequency 300 --expected-cells 400 --abs-tol 0 --neg-depth-tol 0 --out-csv reuse_vs_create.csv
   python analyse_citycat_performance.py compare-outputs --dir-a R1C1_SurfaceMaps --dir-b R3C1_SurfaceMaps --runtime 900 --frequency 300 --expected-cells 400 --abs-tol 0 --neg-depth-tol 0 --out-csv nomesh_vs_create.csv
   ```
   (with the script's full path if it is not in the current folder). Both
   must print `RESULT: EQUAL` and exit 0. The CSV lists T0–T3 and
   `max_depth` with 400 rows each and records the tolerances. Before
   relying on `--neg-depth-tol 0`, confirm with the CityCAT developers
   whether CityCAT can write slightly negative depths. If the result is
   DIFFERENT only because of small differences, do not raise the tolerance
   to make it pass: record the differences and decide explicitly.
   Compare the CityCAT logs of R1 and R2 as well. On the flat box
   (2026-12-26) they had the same stage lines in all three modes, so the log
   does **not** show whether `-rmesh` read the mesh file.

   **The flat-box EQUAL result is not enough to validate reuse.** Before
   adding the build's SHA-256 to `mesh.reuse_validated_for_executable_sha256`
   (never in an example or default), also:
   * repeat steps 2–3 on a **small case with relief, buildings, green areas
     and spatial friction** (`FrictionCoeffs.txt`), so that the mesh carries
     everything the production runs use: R1 `-cmesh` vs R2 `-rmesh` vs R3 no
     flag must be EQUAL with zero tolerance, and `current_mesh.json` shows
     which files that build writes when green areas exist;
   * run two **manual negative controls** on that case, outside the runner
     (plain `CityCat.exe` in a scratch copy):
     (a) `-rmesh` with the mesh file(s) removed, and
     (b) `-rmesh` with a mesh made from a **different DEM** (e.g. create the
     mesh with the DEM raised by 1 m, then restore the original DEM and
     reuse).
     If (a) still runs and (b) gives the same results as a correct mesh,
     `-rmesh` does not read the mesh file (or regenerates it) and reuse
     brings no saving; if (a) fails and (b) differs, `-rmesh` reads the file.
   Record the result in the README before changing any production manifest,
   and keep `allow_unvalidated_reuse` only for these tests.
4. **Boulder smoke test (BLD-SMK01).** In
   `C:\ProgramData\Water_Blade_Programs\Pamela\BLD_SMK01_GlobalFriction`, use
   one run, `rainfall_id 1`, `config_id 1`, `mesh_mode create` and
   `"rsl_validation_level": "full"` (about 10 s per 1.3 GB file at the
   throughput measured on Linux; check `validation_mb_per_s`). Expect 2
   outputs (T0, T1) with 300 s runtime and 300 s
   frequency. Compare `peak_working_set_bytes` with the 71.318 GiB observed
   before. Set `log_root` outside the folder if the folder must stay
   pristine.
5. Only then: the historical event (11 400 s, 39 outputs including T0).

## Manifest

Unknown keys are ignored (use `_comment`). Relative paths are resolved
against `working_directory`; `working_directory` itself is resolved against
the manifest's folder.

| Key | Default | Meaning |
|---|---|---|
| `schema_version` | required | `"1.0"` |
| `experiment_id` | required | `[A-Za-z0-9_.-]+`, used in backups |
| `working_directory` | required | CityCAT working folder (inputs, outputs) |
| `executable` | `CityCat.exe` | CityCAT executable; its SHA-256 is always recorded |
| `expected_executable_sha256` | – | if set, a mismatch aborts pre-flight |
| `launcher`, `launcher_args` | – | **testing only**: interpreter that runs `executable` (the mock). Logged as a warning |
| `log_root` | `citycat_runner_logs` | runner logs, metadata, mesh records |
| `citycat_log_name` | `CityCat_Log.txt` | the log CityCAT writes into the working folder |
| `monitor_interval_seconds` | `10` | resource sampling interval (≥ 0.2) |
| `output_poll_seconds` | `2` | output-folder polling for first-seen/size-change estimates |
| `output_layout` | `auto` | `legacy` (`R{r}C{c}_SurfaceMaps/`), `flat` or `auto` |
| `flat_output_directory` | `.` | where flat-layout RSL files are expected |
| `rsl_validation_level` | `full` | `full` validates every row (see [Output validation](#output-validation)); `quick` checks header, first and last row only and gives `completed_quick_validated`, never `completed_validated` (and never qualifies for skipping) |
| `validation.negative_depth_tolerance_m` | `0` | depths below −tolerance fail hydro QC. **Confirm the value with the CityCAT developers** |
| `validation.cell_centre_tolerance_m` | `0.001` | maximum distance of an output coordinate from its DEM cell centre (CityCAT prints 3 decimals, i.e. ±0.0005 m) |
| `validation.expected_active_cells` | – | optional independent active-cell count: every output must have exactly this many rows; also per run (`runs[].expected_active_cells`, overrides the global value) |
| `on_failure` | `stop` | `stop` or `continue` after a run that is not `completed_validated` |
| `console_mode` | `redirect` | `redirect` captures stdout/stderr; `new_window` behaves like `start /wait` (not captured) |
| `hash_inputs` | `true` | SHA-256 of all inputs in `session_metadata.json` (mesh-relevant inputs are always hashed when a mesh mode is used); with `false` there is no combined input SHA-256 and existing outputs are always blocked, never skipped |
| `min_free_disk_gb` | – | abort pre-flight below this free space |
| `disk_estimate.bytes_per_row` | – | bytes per output row for the pre-flight disk estimate; default: the latest validated run in this `log_root`, else 41 (400-cell box) |
| `max_runtime_seconds` | – | kill the launched process after this time; also per run. **A 1 m Boulder run may exceed 24 h**: set it per run with a wide margin (e.g. 172800) or leave it unset; the example's 600 s is for the 400-cell box only |
| `contention.max_other_citycat_processes` | `0` | `contention_flag` thresholds, see [Host contention](#host-contention-and-memory-pressure) |
| `contention.max_system_cpu_pct_excl_citycat` | `25` | mean system CPU % excluding CityCAT above which the run is flagged |
| `contention.min_free_ram_fraction` | `0.05` | minimum free RAM as a fraction of physical memory |
| `contention.hard_paging_pages_per_s`, `.hard_paging_min_consecutive_samples` | `100`, `3` | sustained hard paging: this many consecutive samples at or above this rate |
| `child_exit_wait_seconds` | `30` | how long the runner waits for the CityCAT process to exit before keeping the lock (see [Recovery](#recovery-and-durable-records)) |
| `inputs.dem`, `.buildings`, `.green_areas` | `Domain_DEM.asc`, `Buildings.txt`, `GreenAreas.txt` | required unless set to `null` |
| `inputs.optional` | `[]` | further files that must exist and be non-empty (e.g. `FrictionCoeffs.txt`) |
| `inputs.mesh_relevant_optional` | `[]` | optional files that also enter the mesh fingerprint |
| `inputs.spatial_rainfall_files` | `[]` | required if the config sets `RainfallData spatial="True"`; enter the mesh fingerprint |
| `inputs.spatial_initial_water_level_files` | `[]` | required for mesh runs if the config sets `InitSurfaceWaterElevation spatial="True"`; enter the mesh fingerprint |
| `mesh.source` | `runner_record` | `runner_record`, or `explicit_files` (experimental only: requires `allow_unvalidated_reuse`) |
| `mesh.explicit_mesh_files` | `[]` | your explicit mesh file list (for `explicit_files`), hashed at first use |
| `mesh.additional_inputs` | `[]` | further files the runner cannot infer that must enter the mesh fingerprint |
| `mesh.ignore_config_elements` | `[]` | config elements to leave out of the mesh comparison **in addition to** `SimulationRunTime`, `OutputFrequency`, `RainfallData`; recorded in `session_metadata.json`. Relax only with evidence (`compatibility_config_elements` is obsolete and ignored) |
| `mesh.reuse_validated_for_executable_sha256` | `[]` | executables for which `-rmesh` passed the equivalence test |
| `mesh.allow_unvalidated_reuse` | `false` | permit `-rmesh` anyway (equivalence test only) |
| `backup.enabled`, `.destination`, `.max_file_mb` | off, –, 512 | copy session logs and metadata to an existing folder |
| `analysis.python_executable` | – | run the analyser automatically after the session |
| `runs[]` | required | `rainfall_id`, `config_id`, `mesh_mode` (`create`/`reuse`/`none`), optional `run_id` (default `R{r}C{c}`), `max_runtime_seconds`, `notes` |

CityCAT file names follow the convention seen in every project folder:
`Rainfall_Data_{rainfall_id}.txt`, `CityCat_Config_{config_id}.txt`, and the
command line `CityCat.exe -r {rainfall_id} -c {config_id} [-cmesh|-rmesh]`.

## Run status

Every requested run gets exactly one row in `simulation_summary.csv`, with
four separate status fields:

| Field | Values |
|---|---|
| `execution_status` | `success` (exit code 0), `failed_exit_code`, `timeout_killed`, `interrupted`, `runner_error`, `launch_failed`, `not_launched` |
| `output_status` | `complete`, `incomplete` (expected file missing), `invalid` (structural error), `none_found`, `not_checked` |
| `hydro_qc_status` | `pass` (full validation of every row), `pass_sampled_rows_only` (quick), `fail_nonfinite_values`, `fail_negative_depth`, `interrupted_quick_only` (Ctrl+C or runner error), `not_evaluated` |
| `run_status` | combined, below |

`run_status`:

| Value | Meaning |
|---|---|
| `completed_validated` | exit 0, every expected output and (if requested) the max-depth file present and valid in every row, no non-finite values, no depth below −tolerance (full validation only) |
| `completed_quick_validated` | as above but `rsl_validation_level = quick`: only header, first and last rows were checked. Not a failure for the exit code, but never reported as validated and never skipped later |
| `completed_outputs_incomplete` / `_invalid` | exit 0 but outputs missing / structurally wrong |
| `completed_qc_failed` | exit 0, outputs complete, NaN/Inf/overflow or depth below −tolerance found |
| `failed_exit_code`, `timeout_killed`, `interrupted`, `runner_error`, `launch_failed` | as `execution_status` (outputs are still inventoried and validated) |
| `skipped_previously_validated` | outputs exist and `run_registry.csv` shows them as `completed_validated` with `full` validation and `hydro_qc_status = pass`, the same executable, config, rainfall and combined input SHA-256, and unchanged output files; not a failure |
| `blocked_existing_unverified_outputs` | any other existing output of this run (RSL or max-depth, either layout); not launched, files left untouched; **counts as a failure** |
| `blocked_mesh_unavailable`, `blocked_mesh_incompatible`, `blocked_reuse_not_validated` | `-rmesh` refused |
| `not_run_preflight_failed`, `not_run_stopped_after_failure` | not launched |

### Output validation

`full` validation (the default) streams every RSL file and the max-depth
file once through compiled C# (`CityCatTableValidator.cs`, loaded with
`Add-Type`): a 4 MiB read buffer, no per-token PowerShell code, memory
bounded by one bit per DEM cell (Boulder ≈ 88 M cells ≈ 11 MB, plus a copy
for the reference output), never by the number of rows. Per file it checks:

| Check | Failure | Effect |
|---|---|---|
| header `XCen YCen Depth Vx Vy T_<s>_sec`, time = expected, file-name minutes | wrong header or time | output invalid |
| every data row: exactly 5 whitespace-separated fields (RSL) or 3 comma-separated fields (max-depth); every field a plain decimal number (invariant culture: `[+-]digits[.digits][e±digits]`) | wrong field count, `abc`, `1_0`, `0x1`, `0,1`, … | output invalid (`malformed_rows`) |
| non-finite values, case-insensitive: `nan`, `inf`, `infinity`, `1.#IND`, `1.#QNAN`, `1.#INF`, `-nan(ind)`, `∞` (also `1.#SNAN`, `snan`, `qnan`, `nan(…)`), and overflow (`1e400`) | any | hydro QC `fail_nonfinite_values` |
| depth ≥ −`validation.negative_depth_tolerance_m` (default 0; **to be confirmed with the CityCAT developers**) | any | hydro QC `fail_negative_depth` |
| coordinates inside the DEM extent and within `validation.cell_centre_tolerance_m` of a DEM cell centre (`xll + (i + 0.5)·cellsize`) | any | output invalid |
| coordinates unique within the file (cell bit array) | any | output invalid |
| ordered coordinate stream (DEM cell index per row, SHA-256) equal to that of T0 (or the first output present) | any | output invalid |
| same row count as T0, and `expected_active_cells` if set | any | output invalid |
| max-depth file (if `CreateMaxDepthFile` is True): present, valid rows, same row count and the **same cell set** as T0 | missing, malformed or inconsistent | output set invalid (`max_depth_status`) |
| duplicate output index (two files for one `T<k>`) or an index beyond the run time | any | output set invalid |

Each problem class is reported with its count and the first offending line
(`rsl_validation.csv`: `malformed_rows`, `nonfinite_rows`,
`negative_depth_rows`, `outside_extent_rows`, `off_grid_rows`,
`duplicate_coordinate_rows`, `first_problem_line`, `coordinate_sha256`,
`coordinates_match_reference`, `active_cells_ok`, `validation_s`). The
max-depth result is in `run_metadata.json` (`max_depth_check`) and
`max_depth_status`. `qc_duration_s` (all validation) is separate from the
CityCAT runtime, and `validation_mb_per_s` gives the measured throughput.
Full validation needs the DEM header; without it pre-flight fails.

`quick` checks the header, file-name minutes and the first and last data
row only. It can never give `hydro_qc_status = pass`; the run becomes
`completed_quick_validated`. After Ctrl+C or a runner error only the quick
checks run, labelled `validation_level = hydro_qc_status =
interrupted_quick_only`, and the run status stays `interrupted` /
`runner_error`.

Measured throughput (Linux, pwsh 7.7.1, synthetic 205 MB RSL, 5.25 M rows):
about 150 MB/s, peak working set unchanged from the PowerShell baseline.
Boulder (39 × 1.3 GB) would take about 6 minutes at that rate. Windows
PowerShell 5.1 / .NET Framework has not been measured: run
`tests\validate_table.ps1` on BLADES (see the file header) to measure it.

## Outputs

```
<log_root>/
  run_registry.csv                      every launched or skipped run, all sessions, with executable/config/rainfall
                                        SHA-256, combined input SHA-256, validation level, hydro QC status and an
                                        output fingerprint (see "Existing outputs")
  mesh/current_mesh.json                active mesh record (+ archived records)
  stale_logs/                           pre-existing CityCat_Log.txt files moved aside
  sessions/<session_id>/
    session_metadata.json               host, executable SHA-256, input hashes, settings, pre-flight, status
    manifest_used.json                  exact manifest copy
    events.log                          timestamped runner log
    execution_plan.json                 every requested run (command line, expected outputs, input hashes) and its
                                        status history: pending -> launching -> running -> final (atomic writes)
    simulation_summary.csv              one row per requested run
    resource_monitoring.csv             process samples (incremental)
    output_observation_events.csv       first sighting / size change of each output file (incremental)
    output_inventory.csv                every output file: size, original last-write and creation times, origin
    rsl_validation.csv                  one row per expected output
    output_observations.csv             polling estimates of file appearance / last size change
    runs/<run_id>/run_metadata.json     written at launch (status running), updated at the end
    runs/<run_id>/CityCat_Log.txt       the run's own CityCAT log
    runs/<run_id>/stdout.txt, stderr.txt
    analysis/                           written by analyse_citycat_performance.py
      initialization_timings.csv
      timestep_timings.csv
      performance_summary.csv
      analysis_report.json
```

The session ID is `yyyyMMddTHHmmss_<host>_<pid>_<random>`. Missing
measurements are written as empty cells, each with a `*_source` column saying
where a value came from or why it is unavailable.

`resource_monitoring.csv` samples, every `monitor_interval_seconds`, the
launched process only (via its own handle): CPU total/user/kernel time,
working set, peak working set, private bytes, threads, handles, plus system
free RAM (`Win32_OperatingSystem.FreePhysicalMemory`). After exit, peak
working set and peak commit are read once with `GetProcessMemoryInfo` on the
still-open handle. If that fails, the last sampled `PeakWorkingSet64` is used
and labelled as possibly missing a final-interval peak.

### Normalised performance metrics

`performance_summary.csv` carries what is needed to compare resolutions
(1, 2, 4, 5 m), catchments and CityCAT against the surrogates:

| Column | Formula / source |
|---|---|
| `launch_delay_s` | process start time (OS) − runner clock immediately before `Start-Process` (0.6–2.4 s on BLADES) |
| `process_runtime_s` | process exit time − process start time (OS process times) |
| `active_cells` | validated RSL row count (`rsl_data_rows` when `output_status = complete`) |
| `cellsize_m`, `ncols`, `nrows` | DEM header |
| `total_output_bytes`, `n_outputs` | output files of the run, RSL files found |
| `runtime_basis`, `runtime_basis_s` | `process_runtime_s`; if unavailable `wall_clock_s` with `runtime_basis = wall_clock_s_fallback` and flag `runtime_basis_wall_clock_fallback` |
| `runtime_s_per_sim_hour` | `runtime_basis_s / (simulation_runtime_s / 3600)` |
| `runtime_s_per_sim_hour_per_million_cells` | `runtime_s_per_sim_hour / (active_cells / 10⁶)` |
| `wall_s_per_sim_hour` | `wall_clock_s / (simulation_runtime_s / 3600)`, includes the launch delay (reference only) |
| `cpu_core_hours` | `cpu_total_s / 3600` |
| `solver_est_s_per_sim_hour` | `sum_solver_and_overhead_est_s / (intervals with an estimate × output_frequency_s / 3600)`; empty unless `timing_qc_status = ok` |
| `mesh_phase_share` | `mesh_phase_s / end_to_end_s` |
| `mesh_creation_cost_s` | `mesh_phase_s` of a `create` run; amortised cost per reuse run = `mesh_creation_cost_s / runs reusing the mesh` |

The requested `wall_s_per_sim_hour` normalisation is provided as
`runtime_s_per_sim_hour`: it is based on the OS process runtime, because on
BLADES the `Start-Process` launch delay (up to 2.4 s) exceeded the runtime
of the box runs and made `-rmesh` look faster than it was. The derived
columns are computed for `completed_validated` and
`completed_quick_validated` runs only; the formulas are also in
`analysis_report.json` (`definitions.normalised_metrics`).

**Pre-flight disk estimate.** For every run that will write outputs:
(expected outputs + 1 if `CreateMaxDepthFile`) × cells × bytes per row,
summed. Cells: `expected_active_cells`, else DEM `ncols × nrows` (upper
bound). Bytes per row: `disk_estimate.bytes_per_row`, else the latest
validated run in this `log_root` (`total_output_bytes / (files × rows)`),
else 41 (measured on the 400-cell box). Free space below 1.5 × the estimate
is a warning, below the estimate a pre-flight error. Recorded in
`preflight_report.json` / `session_metadata.json` (`disk_estimate`). One
Boulder event (39 × 1.3 GB ≈ 51 GB) against the ≈ 193 GiB free on BLADES
leaves room for about four events.

### Host contention and memory pressure

BLADES is shared, so CityCAT runtimes are only comparable with the
surrogates when contention and paging are known. In every resource sample
(`resource_monitoring.csv`) the runner records:

| Column | Source (Windows) |
|---|---|
| `system_cpu_pct` | `Win32_PerfFormattedData_PerfOS_Processor` (`_Total`) `PercentProcessorTime` |
| `system_cpu_pct_excl_citycat` | estimate: `system_cpu_pct` − 100 × ΔCPU(CityCAT) / (Δt × logical processors) |
| `pages_input_per_s` | `Win32_PerfFormattedData_PerfOS_Memory.PagesInputPersec` (hard page faults read from disk) |
| `other_citycat_processes` | processes named like the executable (or `CityCat`), any path, excluding this run |
| `top_other_processes` | top 3 other processes by CPU seconds since the previous sample, `name(PID)=s`; **no command lines, no user names** (at launch: cumulative CPU) |
| `sample_cost_ms` | time spent collecting these readings |

At launch `other_citycat_processes_at_launch`, `priority_class` and
`processor_affinity` are recorded; after exit `page_fault_count`
(`GetProcessMemoryInfo.PageFaultCount`, soft and hard faults) and
`io_read_bytes` / `io_write_bytes` (`GetProcessIoCounters`). The summary
adds `mean_system_cpu_pct_excl_citycat`, `max_other_citycat_processes`,
`max_pages_input_per_s`, `mean_sample_cost_ms` and:

`contention_flag` = `contended` when **any** of: another CityCAT process ran
(> `max_other_citycat_processes`); mean system CPU excluding CityCAT >
`max_system_cpu_pct_excl_citycat` %; `min_system_free_ram_bytes` <
`min_free_ram_fraction` × physical memory; at least
`hard_paging_min_consecutive_samples` consecutive samples with ≥
`hard_paging_pages_per_s` pages input/s. Otherwise `not_detected`,
`not_detected_partial` (some indicators unavailable, listed in
`contention_reasons`) or `unavailable`. Thresholds are manifest-configurable
and recorded in `session_metadata.json` (`settings.contention_thresholds`).
These columns are passed through to `performance_summary.csv`.

On non-Windows test hosts the Windows counters are empty with a `*_source`
saying why. Sampling cost measured on Linux (pwsh 7.7.1): about 41 ms per
sample (process enumeration); the CIM queries on Windows add an unmeasured
amount, recorded per sample in `sample_cost_ms`. The test suite feeds
synthetic host samples through `CITYCAT_RUNNER_TEST_HOST_SAMPLES` (a JSON
list); never set it for real runs.

## Timing definitions

CityCAT output intervals are **not** numerical timesteps. CityCAT takes many
adaptive internal steps between two outputs, and its log does not report them.

| # | Quantity | Column | Definition | Precision |
|---|---|---|---|---|
| 1 | End-to-end runtime | `wall_clock_s` / `end_to_end_s` | `Stopwatch` from just before `Start-Process` to process exit | ms; includes process start-up (tens of ms) |
| 2 | Mesh creation/loading | `mesh_phase_s` | `Generating raster` → `Raster Generated`. Under `-cmesh` this is mesh creation. Under `-rmesh` the meaning is unknown until step 3 of the acceptance procedure | 1 s |
| 3 | Initialisation | `initialization_total_s` | launch → `Started writing` T0; split into input reading, raster sub-phases, solution set-up (`Create Simulation Solution` → `Simulation Solution Created`) | ±1 s |
| 4 | Output-to-output interval | `output_interval_wallclock_s` | difference of consecutive `Started writing` times: solver time for one output interval **plus** writing the previous file | 1 s |
| 5 | Estimated write / solver time | `write_duration_est_s`, `solver_and_overhead_est_s` | write = file last-write time − its log start; solver+overhead = interval − previous file's write estimate. Polling-based write estimates in `write_duration_poll_est_s` | estimates, provenance in `*_source` |
| 6 | Final phase | `final_phase_s` | last `Started writing` → process exit (last RSL, max-depth CSV, teardown) | ±1 s |

`timestep_timings.csv` has one row per **output**, not per numerical
timestep, despite its name (kept for compatibility).

Runner overhead is timed separately and is **not** part of `wall_clock_s`,
which remains CityCAT launch to exit only:

| Column (`simulation_summary.csv`, passed to `performance_summary.csv`) | Stopwatch around |
|---|---|
| `qc_duration_s` | output inventory and RSL/max-depth validation after exit |
| `mesh_bookkeeping_s` | `-rmesh` compatibility check (hashing the mesh files) or mesh-record archiving before launch, plus the mesh-record update after exit; empty for `mesh_mode: none` |
| `backup_duration_s` | the per-run backup; empty when backup is disabled |

`decomposition_residual_s = end_to_end − (init + output phase + final)` checks
consistency. CityCAT log times are local wall-clock time truncated to the
second. Runner times are floored to the second before being combined with
them. Time-only log lines take the date of the previous dated line. A
backwards step larger than 12 h is treated as a midnight rollover and
flagged; smaller backwards steps are flagged as non-monotonic. A change of UTC
offset during a run (DST) is flagged, not corrected.

### Timing QC

`timing_qc_status` is in `initialization_timings.csv`, `timestep_timings.csv`
and `performance_summary.csv`. It is independent of `hydro_qc_status`: a
hydrodynamically valid run can have unusable timings and vice versa.

| Value | Meaning | Log-derived columns |
|---|---|---|
| `ok` | log present, belongs to this run, monotonic, no warnings | published |
| `ok_with_warnings` | usable; see `flags` (missing events, inferred midnight rollover, estimates within the 1 s resolution, individual rows marked unreliable) | published |
| `unreliable` | stale log suspected (log predates launch, or runner `citycat_log_status` stale/mismatch), non-monotonic times, entries of another rainfall/config, duplicate entries, UTC offset change during the run | **empty**; reasons in `flags` |
| `unavailable` | no CityCAT log, or no timed lines in it | empty |
| `not_applicable` | run not launched | – |

* Log entries naming another rainfall/config are listed in `flags`
  (`log_run_mismatch:<file>`) and excluded from every timing calculation.
* In `timestep_timings.csv` a row is `unreliable` when its write or solver
  estimate is negative beyond the 1 s clock resolution. Its estimates are
  left empty and the run sums `sum_write_est_s` /
  `sum_solver_and_overhead_est_s` are suppressed (flag
  `estimate_sums_suppressed_unreliable_rows`). Negative values within 1 s are
  kept and flagged.
* Process metrics come from the runner and the OS, not from the CityCAT log,
  and are kept whatever the `timing_qc_status`: `end_to_end_s`, CPU time,
  peak memory and the overhead columns.
* Every row has a `timing_provenance` column listing each populated timing
  column with its class, e.g.
  `end_to_end_s=exact_stopwatch;mesh_phase_s=log_measured_1s;sum_write_est_s=estimate_mtime_minus_log`.
  Classes separate exact measurements (`exact_stopwatch`,
  `exact_process_counter`, `exact_os_peak_counter`), log measurements
  (`log_timestamp_1s`, `log_measured_1s`, `mixed_clock_pm1s`), estimates
  (`estimate_mtime_minus_log`, `estimate_poll_upper_bound`) and lower bounds
  (`lower_bound_stopwatch_until_termination` for killed or interrupted runs,
  `lower_bound_last_sample`, `lower_bound_sampled`). All classes are defined
  in `analysis_report.json` under `definitions.provenance_classes`.

## Mesh handling

**Evidence.**
* Legacy build (SHA-256 `0e06f7c0…`), Stockbridge Phase 2: R1 `-cmesh`
  created `Domain_DEM.ASC.mod` (an ESRI ASCII grid with the DEM header),
  `GreenAreas.txt.mod` and `GreenAreas.txt.mod.csv`; the `-rmesh` runs
  R2–R100 left their timestamps unchanged.
* New build 7.7.19.9426 (`3259c268…`), BLADES, 400-cell flat box without
  buildings or green areas (2026-12-26): `-cmesh` created **only**
  `Domain_DEM.ASC.mod`; `-rmesh` and no-flag runs did not change its size or
  last-write time; R1 vs R2 and R1 vs R3 were EQUAL with zero tolerance
  including max-depth; the log had the same stage lines in all three modes.
  What the new build writes when green areas exist, and whether `-rmesh`
  reads the mesh file at all, is **not** established.
* The apparent `-rmesh` speed-up in `wall_clock_s` on that box was a launch
  artefact (`Start-Process` took 0.6–2.4 s; process runtimes were
  1.17, 0.14 and 0.12 s).

The runner therefore applies conservative rules:

| Rule | Basis |
|---|---|
| Mesh files are what the create run wrote (new or modified top-level files), never a fixed list; `GreenAreas.txt.mod` is not assumed | established (legacy and new build write different sets) |
| `-rmesh` and no-flag runs must not change the mesh files (size, last-write time); if they do, the record becomes `invalidated` and reuse is blocked until a new create run | established for the flat box (new build) and Stockbridge (legacy); enforced always |
| Reuse requires the executable SHA-256 in `reuse_validated_for_executable_sha256` (or `allow_unvalidated_reuse` for tests) | conservative assumption: `-rmesh` reading the mesh is not established |
| Mesh fingerprint covers DEM, buildings, green areas, `FrictionCoeffs.txt`, `Spatial_GreenAreas.txt` (by name, present or absent), spatial rainfall and spatial initial water-level files, `mesh_relevant_optional` and `mesh.additional_inputs`; adding, removing or modifying any blocks reuse | conservative assumption: which inputs the mesh depends on is not established |
| All config elements except `SimulationRunTime`, `OutputFrequency`, `RainfallData` must equal the creation config (relax only with `mesh.ignore_config_elements`) | conservative assumption (e.g. whether `PermeableAreas` or `FrictionCoefficients` affect the mesh is unknown) |
| Inputs are re-hashed immediately before each reuse launch; any change since pre-flight or since creation blocks reuse | conservative |
| A mesh record is `valid` only if the create run reached `completed_validated` (full validation) and its inputs did not change during the run; otherwise `create_unvalidated` (reuse blocked) | conservative |
| A mesh file that starts with an ESRI ASCII header must match the DEM grid; no input may be newer than a mesh file | established for `Domain_DEM.ASC.mod` (both builds write the DEM header) |

* **`mesh_mode: create`** (`-cmesh`): the current record is archived first.
  After the run the record lists the files written (size, last-write time,
  SHA-256) and the fingerprint (executable SHA-256, input state, compared
  config elements, ignored elements), with `create_run_status` and
  `status`: `valid`, `create_unvalidated` or `no_mesh_files_detected`.
* **`mesh_mode: reuse`** (`-rmesh`): the gate above, then every recorded mesh
  file must exist, be non-empty and have the recorded size and SHA-256.
  After the run, mesh files are compared again (size, last-write time); a
  change invalidates the record.
* **`mesh_mode: none`**: when a valid record exists, its mesh files are
  checked before and after the run in the same way (`mesh_status =
  recorded_mesh_unchanged`, or `mesh_modified_during_run_record_invalidated`).
* **`mesh.source = explicit_files`** (experimental testing only, requires
  `allow_unvalidated_reuse`): the listed files are hashed at first use into
  `mesh/explicit_mesh_record.json` together with the fingerprint, verified
  (SHA-256, fingerprint) at every later use and checked after each run. An
  existence check alone is never sufficient.

## Safeguards

* **One run at a time per folder.** The lock file `.citycat_runner.lock` is
  held open with `FileShare.None` for the whole session. The OS enforces
  it, and it is released if the runner dies; the next session recovers it
  and records a warning. Pre-flight also refuses to start if a process from
  the same executable path is already running.
* **No overwriting, no false attribution** (see [Existing outputs](#existing-outputs)).
  Duplicate `run_id`s or duplicate rainfall/config pairs in a manifest abort
  pre-flight. Run folders are never reused.
* **No stale logs.** A `CityCat_Log.txt` present before launch is moved to
  `stale_logs/`. After the run the log is moved, not copied, into the run
  folder and checked: a last-write time before launch gives
  `stale_suspected_mtime_before_launch`; output names of another
  rainfall/config give `mismatch_other_run_files`.
* **Own process only.** Metrics, timeout and interruption handling use the
  `Process` object returned by `Start-Process`, never a process name. `Kill()`
  terminates that PID only.
* **Interruption.** Ctrl+C or any runner error stops the launched process (it
  must not outlive the lock). The runner then records the run as
  `interrupted` or `runner_error` and releases the lock only after the
  process has exited (see [Recovery](#recovery-and-durable-records)).
* **Backup** (optional): after each run and at the end, the session folder,
  logs and metadata only, is copied to
  `<destination>/<experiment_id>/<session_id>/`. The destination root must
  already exist; it is never created. `.rsl` files and files above
  `max_file_mb` are never copied. A failed backup is recorded, not fatal.

### Recovery and durable records

Every requested run stays identifiable after an interruption, an unexpected
exception or a hard termination of the runner:

* `execution_plan.json` is written before the first launch with every
  requested run (command line, expected outputs and times, config, rainfall,
  input and mesh-input hashes) at status `pending`, and updated with an
  atomic replace at every transition: `pending` → `launching` → `running`
  (with `child_pid`) → final status. Each entry keeps its status history.
* Resource samples and output observations are appended while the run is in
  progress (`resource_monitoring.csv`, `output_observation_events.csv`), so
  they survive a hard kill; `output_observations.csv` (one row per file) is
  written after the run.
* Unexpected exceptions: the current run gets `execution_status =
  run_status = runner_error` with the exception message, runs not yet
  launched get `not_launched_runner_error`, and the session status is
  `runner_error` with the message, type and script line (`runner_error`
  in `session_metadata.json`). Exit code 2.
* Before releasing the working-directory lock the runner waits up to
  `child_exit_wait_seconds` (default 30) for the CityCAT process and checks
  `HasExited`. If it has not exited, the session records
  `child_process_still_running` with the PID, the lock file keeps
  `child_pid` and its start time, and the runner exits with 4. A later
  runner refuses to start while that process is alive (same PID and start
  time), and recovers the lock once it has ended.
* The analyser reconciles `execution_plan.json` with
  `simulation_summary.csv` and `run_metadata.json`. A run without a summary
  row is `not_launched_session_terminated` if it was still `pending`, and
  `incomplete_unknown_runner_terminated` if it was `launching` or
  `running`. Success is never inferred. Observation times then come from
  the incremental events (flag `poll_observations_from_incremental_events`).
* Every date in every JSON file is an ISO 8601 round-trip string, including
  those inside `run_metadata.json` → `summary` (Windows PowerShell 5.1's
  `ConvertTo-Json` would write `\/Date(…)\/`); NaN and infinities are
  written as `null`.

The test suite injects runner faults through the environment variable
`CITYCAT_RUNNER_TEST_FAULT` (`exception_after_launch`,
`exception_after_launch_no_kill`). It is ignored unless set; never set it
for real runs.

### Existing outputs

An existing RSL file is not proof of a completed simulation. Before each run
(and in `-ValidateOnly`) the runner lists every output file of the run in both
layouts: all files in `R{r}C{c}_SurfaceMaps` and every `R{r}_C{c}_*` file
(RSL, `R{r}_C{c}_max_depth.csv`, others) in the flat output directory.

* No files: the run proceeds.
* Files present and `run_registry.csv` has a `completed_validated` entry for
  the same rainfall/config with **all** of:
  * the same executable, config and rainfall SHA-256;
  * the same combined input SHA-256 (`inputs_sha256`, below);
  * `validation_level = full` and `hydro_qc_status = pass` (a `quick`
    validation only samples rows and never qualifies, whatever level is
    requested now);
  * the same output fingerprint (SHA-256 over relative path, size and
    last-write time of every output file):

  then `skipped_previously_validated`. Not a failure.
* Anything else (no entry, a failed or incomplete earlier run, outputs copied
  in by hand, files changed or added since validation, another executable,
  config, rainfall or other input, a `quick` validation, input hashes
  unavailable): `blocked_existing_unverified_outputs`. Not launched, counts
  as a failure for the exit code, and `message` says why. To rerun, move the
  outputs aside yourself.

`inputs_sha256` (format `input-set-v2`) is one SHA-256 over the union of
* every declared input of the manifest's `inputs` block: DEM, buildings,
  green areas, each `optional` file and each `spatial_rainfall_files` entry,
  as `key|name|sha256` lines (inputs declared `null` as
  `key|<declared_null>`), and
* every mesh-relevant input of the [mesh fingerprint](#mesh-handling),
  computed for every run whatever its `mesh_mode`: the auto-detected
  `FrictionCoeffs.txt` and `Spatial_GreenAreas.txt`, spatial rainfall and
  spatial initial water-level files, `mesh_relevant_optional` and
  `mesh.additional_inputs`, each recorded as present with its SHA-256 or
  `absent`,

ordinal-sorted. Adding, removing or modifying any of them (e.g. creating
`FrictionCoeffs.txt` after a validated run) therefore blocks the skip. It is
computed only if `hash_inputs` is true and every declared input was hashed;
otherwise it is empty, a pre-flight warning says so, and no existing outputs
can be skipped (they are blocked). A run recorded with an empty
`inputs_sha256` can never be skipped later either. Registry entries written
before Round 2.1 (`input-set-v1`, without the auto-detected inputs) no longer
match: their outputs are blocked, not skipped; move them aside and rerun, or
keep them as they are.

Existing outputs are never overwritten, deleted or moved by the runner.
`-ValidateOnly` lists both cases in `preflight_report.json`
(`existing_outputs` per run, `runs_to_skip_previously_validated`,
`runs_blocked_existing_unverified_outputs`) and exits 1 if any run would be
blocked.

As a second guard, the output files of the run are snapshotted (name, size,
last-write time) immediately before launch. Files that appeared after the
existence check block the launch. After the run, `output_inventory.csv`
reports each file's `origin` (`created_during_run`, `pre_existing_modified`,
`pre_existing_unchanged`); an unchanged pre-existing RSL is never counted as a
valid output of the run. Because a non-empty snapshot already blocks the
launch, the two `pre_existing_*` values are a safety net and are not reached
in normal operation.

A `run_registry.csv` with an older column layout (v01 without the hash and
fingerprint columns, or Round 1 without `inputs_sha256`, `validation_level`
and `hydro_qc_status`) is refused at pre-flight. Move it aside; its entries
are not trusted for skipping.

## Performance analysis

```bash
python analyse_citycat_performance.py session --session-dir <session_dir> [--out-dir <dir>]
python analyse_citycat_performance.py log --log CityCat_Log.txt --runtime 7200 --frequency 300 \
    [--rsl-dir R1C1_SurfaceMaps] [--launch-local 2026-07-21T19:06:16] [--end-local ...] --out-dir out
python analyse_citycat_performance.py compare-outputs --dir-a A --dir-b B --runtime 900 --frequency 300 \
    [--expected-cells 400] [--abs-tol 0] [--abs-tol-depth X] [--abs-tol-velocity Y] [--neg-depth-tol 0] \
    [--no-max-depth] [--dem Domain_DEM.asc [--cell-centre-tol 0.001]] [--prefix-a R1_C1] [--prefix-b R2_C1] [--out-csv diff.csv]
```

`log` mode accepts `--rainfall-id` / `--config-id`; otherwise the run is
taken from the first output file named in the log.

### Output comparison (`compare-outputs`)

Used for the mesh-reuse equivalence test. It prints `RESULT: EQUAL` (exit 0)
only if **all** of the following hold in both directories:

* The expected outputs are known: `--runtime` and `--frequency`, or
  `--expected-outputs N` with `--frequency`. Without them it prints
  `RESULT: NOT_VERIFIED` and exits 2. Contradictory options are an error.
* Every expected index T0…T(N−1) is present exactly once. No missing,
  duplicate or unexpected index; a file missing in both directories is still
  DIFFERENT.
* Each header is `XCen YCen Depth Vx Vy T_<s>_sec` with the expected
  simulation time (±1e-3 s), and the file-name minutes agree with it to the
  precision printed.
* Each file has at least one data row, all files (all indices, both
  directories) have the same row count, and with `--expected-cells N`
  exactly N.
* Every data row has exactly 5 fields, each a finite decimal number. `nan`,
  `inf`, `infinity`, `1.#IND`, `1.#QNAN`, `1.#INF`, `-nan(ind)` and `∞` are
  recognised case-insensitively as non-finite, and overflow such as `1e400` is
  non-finite. Anything else that is not a plain decimal (`abc`, `1_0`, `0x1`)
  is malformed. Malformed rows never raise an exception: they make the file
  DIFFERENT with a reason.
* Coordinates are identical row by row between A and B, and unique within
  each file.
* Within each directory, every output and the max-depth file have exactly
  the coordinate set of the first output (T0), in any order. Compared
  exactly (IEEE-754 values, `-0.0` = `0.0`). The CSV columns
  `coordinate_set_reference_a/b` and `coordinates_not_in_reference_a/b`
  record the reference and the number of cells not in it.
* Depth ≥ −`--neg-depth-tol` (default 0). **The value must be confirmed with
  the CityCAT developers.**
* Max absolute differences ≤ tolerance: `--abs-tol` (default 0, i.e. exactly
  equal printed values) for depth and velocities, overridable by
  `--abs-tol-depth` and `--abs-tol-velocity`.
* `R{r}_C{c}_max_depth.csv` must be present in both directories (missing in
  one or in both is DIFFERENT), unless `--no-max-depth` is given for runs
  with `CreateMaxDepthFile` false; a max-depth file present in either
  directory is compared even then. It must have the header
  `XCen,YCen,Depth`, 3 finite fields per row, the same row count as the RSL
  outputs (and `--expected-cells` if given), the T0 coordinate set, the same
  coordinates row by row in A and B, depths ≥ −tol, and depth differences
  within `--abs-tol-depth`.
* Each directory holds the outputs of one run only, or `--prefix-a/-b`
  selects one.
* `--dir-a` and `--dir-b` must not be the same directory (after resolving
  `..` and links) with the same prefix: that is an error (exit 2), because
  a run compared with itself proves nothing. Two runs in one directory are
  compared with different `--prefix-a/-b`.

`--out-csv` writes one row per output (`kind=rsl`), one for the max-depth
file and a final `kind=result` row. Each row has status, reasons, row
counts, malformed/non-finite/negative-depth/duplicate-coordinate **row**
counts per side, coordinate mismatches, max absolute differences (empty when
no row could be compared) and the tolerances used. Two equally incomplete or
equally invalid simulations are never EQUAL.

**Memory and speed (`--dem`).** Without `--dem`, duplicate and
coordinate-set checks keep the exact coordinate pairs (16 bytes each, about
100 bytes per cell with set overhead) of the current file and of T0 per
directory: roughly 3 GB per file per side for Boulder. With `--dem
Domain_DEM.asc` every coordinate is mapped to its DEM cell: one bit per cell
for duplicates and for the set comparison with T0 (Boulder ≈ 88 M cells ≈
11 MB per bit array, four of them), plus a SHA-256 of the ordered cell
stream (equal to T0's: the set check is skipped). Coordinates outside the
DEM or more than `--cell-centre-tol` (default 0.001 m) from a cell centre
are reported (`off_grid_rows_*`, `outside_extent_rows_*`) and make the
result DIFFERENT. Both methods give identical results on every comparator
test (the whole test class is re-run with a DEM). Lines that are identical
in A and B are parsed once; a byte-identical pair (`byte_identical`) is read
and validated once and its numeric comparison skipped. Every row is still
validated.

Measured on Linux (Python 3.12, synthetic pair of 2 × 205 MB, 5.25 M rows
each):

| Case | Throughput (both sides) | Peak memory |
|---|---|---|
| near-identical pair, exact method | 42 MB/s | 1278 MiB |
| near-identical pair, `--dem` | 42 MB/s | 23 MiB |
| every row different, `--dem` | 25 MB/s | 23 MiB |
| previous implementation (Round 1.1), near-identical | 23 MB/s | 1273 MiB |

Extrapolated to Boulder (39 outputs of 1.3 GB per side, ≈ 101 GB read):
about 40 minutes for (near-)identical runs and about 70 minutes when every
row differs, both below 2 hours. Use `--dem` for Boulder.

`log` mode analyses historical logs (e.g. the Stockbridge Phase 2/3 runs). With
`--rsl-dir`, write estimates come from the files' modification times. The
legacy batch files kept only the last run's log, because CityCAT overwrites
`CityCat_Log.txt`.

## Testing

Executed on 2026-12-19 (Round 1 corrections re-run on 2026-12-22, Round 1.1, 1.2, 2 and 2.1 on 2026-12-26), Ubuntu, conda `catchgeo` (Python 3.12.16), pwsh 7.7.1 (snap):

| Test | Where | Result |
|---|---|---|
| `test_analyse_citycat_performance.py` (85 tests: phases, midnight rollover with full and time-only dates, incomplete runs, missing entries, invalid timestamps, non-monotonic and duplicate entries, 60/90 s frequencies, stale and mismatched logs, unrecognised events, write/solver estimates, schema, session reconciliation; Round 1: output comparison incl. header-only, NaN/negative depth, truncated, duplicate/unexpected indices, malformed rows, overflow, Windows non-finite tokens, max-depth, tolerances, 400-cell case; timing QC incl. exclusion of other-run entries, stale/non-monotonic/UTC-offset/missing log, negative estimates, provenance; Round 1.1: max-depth row count vs RSL and `--expected-cells`, max-depth missing in both and `--no-max-depth`, coordinate set vs T0 for RSL and max-depth, same-directory refusal; Round 2 EX-CR08: normalised metric formulas, wall-clock fallback, not computed for unvalidated runs and for log metrics when timing is unreliable; EX-CR09: all 25 comparator tests re-run with `--dem` (identical results), byte-identical pairs validated once, off-grid/outside rows and invalid DEM with `--dem`, 2 × 205 MB pair with bounded memory and throughput) | Linux | 85/85 pass |
| `test_run_citycat_batch.py` (84 tests, mock CityCAT: create/reuse, variable frequency, flat/legacy, quick/full, validate-only, backup, exit codes, missing/empty/invalid/NaN outputs, crash, timeout, launch failure, duplicate IDs, missing inputs, executable hash, no-overwrite, stale log, mesh reuse gating and incompatibility, explicit mesh files, concurrent runner, SIGINT, SIGKILL and stale-lock recovery, CSV schema; Round 1: existing unverified/previously validated outputs, changed outputs or config after validation, failed-run leftovers, pre-existing max-depth file, `-ValidateOnly` skip/block report, old registry schema, overhead columns; Round 1.1: changed DEM, changed green areas, input hashes unavailable, quick validation then full; Round 2 EX-CR01: compiled row validator (15 non-finite/overflow tokens, 8 malformed-row kinds, negative depth vs tolerance, off-grid, outside extent, duplicates, reordered rows, max-depth cell set, ≥ 200 MB file with memory bound and throughput), full validation through the runner (interior malformed rows, interior non-finite and overflow, negative depth beyond/within tolerance, off-grid/outside/duplicate/reordered coordinates, max-depth missing/malformed/inconsistent, expected_active_cells, duplicate and unexpected indices, DEM required, interrupted run quick only); EX-CR03: optional spatial input added/removed/modified, input modified after pre-flight, create with exit 0 but invalid outputs, quick-validated create, mesh modified during reuse, single mesh file and a no-flag run that modifies it, conservative config comparison and recorded relaxation, explicit files flag and first-use hashing, spatial initial water level declaration; EX-CR04: execution-plan transitions, injected runner exception, child still running keeps the lock, hard-kill recovery of pending and running runs with incremental observations, ISO dates in every JSON file; EX-CR07: contention columns present and unavailable with source on Linux, sampling cost, `contention_flag` on synthetic samples (quiet, busy CPU, other CityCAT, low RAM, sustained and intermittent paging, configurable threshold); EX-CR08: `launch_delay_s` and `process_runtime_s` with sources and analyser pass-through, not-launched sources, disk estimate ok/warning/failure and bytes-per-row sources; Round 2.1: `FrictionCoeffs.txt` added/modified/removed and `Spatial_GreenAreas.txt` added after a validated run block the skip, unchanged inputs still skip, v1 registry entries no longer match) | Linux, **pwsh 7.7.1** | 84/84 pass |
| `compare-outputs` and `log` on real CityCAT outputs of the 400-cell infiltration box (`03_experiments/CityCAT_Box_exp/citycat_infiltration_test`, 7200 s / 60 s, 121 outputs; read only) | Linux | R1C1 vs a byte copy EQUAL (121 × 400 + max-depth, max-depth cells = T0 cells); same directory refused (exit 2); C1 vs C2 DIFFERENT; `--expected-cells 399` DIFFERENT; log `timing_qc_status = ok` |
| PSScriptAnalyzer 1.25.0 `PSUseCompatibleSyntax` (5.1), `PSUseCompatibleCommands` / `PSUseCompatibleTypes` (profile `win-48_x64_10.0.17763.0_5.1…framework`) | Linux, static | no findings (the rules were confirmed to flag `??`, `-AsHashtable` and `Path.GetRelativePath`) |
| `CityCatTableValidator.cs` compiled with Roslyn under C# 5 language rules (the C# version of Windows PowerShell 5.1 `Add-Type`) | Linux, static | 0 diagnostics (control with C# 6 features rejected) |
| `-ValidateOnly` with the example manifest on a copy of `EXP_RAIN_QC_01_NewBuild` (real new-build exe, SHA-256 matched) | Linux | pre-flight passed, 3 × 4 expected outputs |
| `-ValidateOnly` on `BLD_SMK01_GlobalFriction` (1.1 GB DEM hashed; SHA-256 matches `SHA256SUMS.txt`) | Linux | pre-flight passed, 2 expected outputs, folder unchanged |

**BLADES, Windows PowerShell 5.1 (2026-12-26, Round 1.1 code `59103bb`, mock
CityCAT, run by the reviewer):** 102 tests, 2 failures, 1 error, 2 skipped.
* The 2 failures (`test_create_then_reuse_records_everything`,
  `test_overhead_columns_and_passthrough`) were a false
  `stale_suspected_mtime_before_launch`: the CityCAT log's last-write time
  was read from a `FileInfo` only after the log had been moved, and under 5.1
  that returns 1601-01-01. Fixed in Round 1.2 (timestamp read before the
  move); `test_create_then_reuse_records_everything` now also asserts
  `citycat_log_last_write_utc` ≥ `launch_utc` − 2 s.
* The error was `test_r11_same_directory_rejected`: creating a symlink needs
  a privilege on Windows (WinError 1314). Round 1.2 leaves out only the
  symlink case when it cannot be created.
* **Re-run at `4cd36e7` (2026-12-26, BLADES CEG-B10, Windows Server 2019,
  PowerShell 5.1.17763): 102 tests run, OK, 2 skipped** (the two POSIX-signal
  tests, which do not apply on Windows). Round 2 code has not yet been run on
  BLADES.

**Not tested:** real CityCAT on Windows. Windows-only paths (CIM queries,
`GetProcessMemoryInfo`, CPU times after exit) have only been exercised with
the mock executable in the BLADES run above; Ctrl+C in a Windows console is
untested. Also untested: real CityCAT with redirected output, real
`-cmesh`/`-rmesh` behaviour of the new build and network backup
destinations. The snap build of pwsh used here aborts when its
output is not piped, so the tests pipe it; this does not affect Windows.

Run all tests:

```bash
python -m unittest discover -s CityCAT/execution/tests -v           # Linux (pwsh on PATH)
$env:CITYCAT_TEST_PWSH="powershell.exe"; python -m unittest discover -s CityCAT\execution\tests -v   # Windows PowerShell 5.1
```

## Design decisions

* **Validation in PowerShell, analysis in Python.** BLADES may have no
  Python, so everything needed to decide whether a run succeeded runs in the
  runner. The analyser uses only the standard library.
* **`Start-Process` with file redirection** rather than
  `System.Diagnostics.Process` event handlers. There are no pipe-buffer
  deadlocks and no PowerShell event threads. `$proc.Handle` is touched
  right after start because Windows PowerShell 5.1 otherwise returns a null
  `ExitCode`.
* **Monotonic stopwatch for runtime.** Wall-clock timestamps are recorded
  separately, in local time and UTC.
* **Streaming row validation in compiled C#** (`Add-Type`, C# 5 so that
  Windows PowerShell 5.1 can compile it): every row parsed once, 4 MiB
  buffer, one bit per DEM cell for duplicates. PowerShell loops over tokens
  would be orders of magnitude slower at Boulder scale.
* **Separate statuses** for execution, outputs and hydrodynamic QC. A zero
  exit code alone never counts as success.
* **Conservative mesh logic**: observed files plus fingerprint plus a
  validation gate per executable hash, rather than file names written into
  the code.
* **Append-only CSVs with a schema guard**: an existing file with a
  different header is never appended to.

## Known limitations

* Round 2 code not yet run on Windows or with real CityCAT (above). Until
  the acceptance procedure passes again, treat the new Windows-specific code
  as unverified: `Add-Type` compilation of `CityCatTableValidator.cs`, the
  CIM performance counters, `GetProcessIoCounters`, `File.Replace`, and the
  child-exit check before the lock is released.
* `launch_delay_s` on Linux can be slightly negative (OS start time from
  `/proc` has 10 ms resolution and its own clock); the source column says
  so. On Windows both times come from the same clock.
* `-rmesh` log lines of the new build are unknown; `mesh_phase_s` for reuse
  runs may be empty or mean regeneration. Unknown timed lines are listed in
  `unrecognised_timed_events`.
* Mesh detection only looks at top-level files in the working folder. If
  `-cmesh` does not rewrite mesh files that already exist, nothing is detected
  and reuse is blocked. Start mesh creation from a clean folder.
* Whether `-rmesh` reads the mesh file at all is not established (see the
  acceptance procedure for the negative controls). Spatial input file names
  other than `FrictionCoeffs.txt` and `Spatial_GreenAreas.txt` cannot be
  inferred from the config: declare them (`spatial_rainfall_files`,
  `spatial_initial_water_level_files`, `mesh.additional_inputs`).
* Mesh inputs are re-hashed before each reuse launch (about 3–5 s for the
  1.1 GB Boulder DEM).
* Full-validation throughput under Windows PowerShell 5.1 / .NET Framework
  is not measured (150 MB/s on Linux, pwsh 7.7.1). `quick` checks only the
  header, first and last row and cannot detect problems in interior rows.
* The C# 5 compatibility of `CityCatTableValidator.cs` was checked
  statically (Roslyn with C# 5 language rules, positive control rejected);
  compilation by Windows PowerShell 5.1's `Add-Type` is still to be
  confirmed on BLADES.
* `compare-outputs` is pure Python (standard library): about 40–70 minutes
  for a Boulder pair with `--dem`, measured on Linux and extrapolated, not
  measured on BLADES. Without `--dem` it needs about 3 GB per file per side.
* `--neg-depth-tol 0` and `--abs-tol 0` are defaults, not CityCAT-confirmed
  values.
* The per-run backup runs before that run's summary row is appended, so that
  `backup_duration_s` can be recorded. The run's metadata is in the per-run
  backup; its summary row reaches the backup at the next run's or the
  session-end backup.
* The rainfall check assumes the single-zone text format used in all project
  files. How CityCAT is told to use optional spatial inputs (e.g.
  `FrictionCoeffs.txt`) is not established here; the runner only verifies
  that listed files exist.
* Polling estimates have the resolution of `output_poll_seconds`. Log-based
  durations have ±1 s resolution. Process memory is sampled, so working set
  between samples is not seen, except the OS-tracked peak.
* System free RAM via CIM costs tens of milliseconds per sample. Other
  users' load on BLADES affects free RAM and runtime; record the host and
  repeat runs when comparing timings.
