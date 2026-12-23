# CityCAT batch execution and performance monitoring

Runs CityCAT simulations from a JSON manifest, one process at a time, and
records the computational cost of each run in a form that can be compared
with the DNO, U-RNN and SWE-GNN surrogates.

| File | Purpose | Runs on |
|---|---|---|
| `run_citycat_batch.ps1` | Pre-flight checks, locked sequential execution, process monitoring, output validation | Windows PowerShell 5.1 (BLADES) |
| `analyse_citycat_performance.py` | Log parsing, timing decomposition, mesh-reuse output comparison | Any Python ≥ 3.9, standard library only |
| `run_manifest.example.json` | Mesh-reuse equivalence test on the 400-cell box | – |
| `tests/` | Unit tests, runner integration tests, mock CityCAT, synthetic logs | Linux (executed), Windows (to do) |

> **Status: not yet approved for production.** The runner has been executed
> only on Linux with PowerShell 7.7.1 against a mock executable. It has not run
> under Windows PowerShell 5.1 and has never launched the real CityCAT. See
> [Testing](#testing) and run the [BLADES acceptance procedure](#blades-acceptance-procedure)
> first.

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

Runner exit codes: `0` all requested runs validated (or skipped because their
outputs already exist), `1` at least one run failed, was incomplete or was not
run, `2` manifest, pre-flight or lock error (nothing launched), `3` interrupted.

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
     **new** build actually writes. Only the legacy build's files are known
     (see [Mesh handling](#mesh-handling)).
3. **Mesh-reuse equivalence.**
   ```bash
   python analyse_citycat_performance.py compare-outputs --dir-a R1C1_SurfaceMaps --dir-b R2C1_SurfaceMaps --out-csv reuse_vs_create.csv
   python analyse_citycat_performance.py compare-outputs --dir-a R1C1_SurfaceMaps --dir-b R3C1_SurfaceMaps --out-csv nomesh_vs_create.csv
   ```
   Compare the CityCAT logs of R1 and R2 as well. They show what `-rmesh`
   skips, which the timing analysis needs to label the mesh phase. Only if
   reuse is **EQUAL**, add the new build's SHA-256 to
   `mesh.reuse_validated_for_executable_sha256` in production manifests and
   remove `allow_unvalidated_reuse`.
4. **Boulder smoke test (BLD-SMK01).** In
   `C:\ProgramData\Water_Blade_Programs\Pamela\BLD_SMK01_GlobalFriction`, use
   one run, `rainfall_id 1`, `config_id 1`, `mesh_mode create` and
   `"rsl_validation_level": "quick"` (full validation reads every byte; see
   limitations). Expect 2 outputs (T0, T1) with 300 s runtime and 300 s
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
| `rsl_validation_level` | `full` | `full` streams every byte; `quick` checks header, first and last row only |
| `on_failure` | `stop` | `stop` or `continue` after a run that is not `completed_validated` |
| `console_mode` | `redirect` | `redirect` captures stdout/stderr; `new_window` behaves like `start /wait` (not captured) |
| `hash_inputs` | `true` | SHA-256 of all inputs in `session_metadata.json` (mesh-relevant inputs are always hashed when a mesh mode is used) |
| `min_free_disk_gb` | – | abort pre-flight below this free space |
| `max_runtime_seconds` | – | kill the launched process after this time; also per run |
| `inputs.dem`, `.buildings`, `.green_areas` | `Domain_DEM.asc`, `Buildings.txt`, `GreenAreas.txt` | required unless set to `null` |
| `inputs.optional` | `[]` | further files that must exist and be non-empty (e.g. `FrictionCoeffs.txt`) |
| `inputs.mesh_relevant_optional` | `[]` | optional files that also enter the mesh fingerprint |
| `inputs.spatial_rainfall_files` | `[]` | required if the config sets `RainfallData spatial="True"` |
| `mesh.source` | `runner_record` | `runner_record` or `explicit_files` |
| `mesh.explicit_mesh_files` | `[]` | your explicit mesh file list (for `explicit_files`) |
| `mesh.compatibility_config_elements` | `["BuildingsAlgorithm"]` | config elements that must match the mesh's creation config |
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
| `hydro_qc_status` | `pass` (full scan), `pass_sampled_rows_only` (quick), `fail_nonfinite_values`, `not_evaluated` |
| `run_status` | combined, below |

`run_status`:

| Value | Meaning |
|---|---|
| `completed_validated` | exit 0, every expected output present and valid, no non-finite values |
| `completed_outputs_incomplete` / `_invalid` | exit 0 but outputs missing / structurally wrong |
| `completed_qc_failed` | exit 0, outputs complete, NaN/Inf found |
| `failed_exit_code`, `timeout_killed`, `interrupted`, `runner_error`, `launch_failed` | as `execution_status` (outputs are still inventoried and validated) |
| `skipped_existing_outputs` | RSL files for this rainfall/config already exist; nothing overwritten |
| `blocked_mesh_unavailable`, `blocked_mesh_incompatible`, `blocked_reuse_not_validated` | `-rmesh` refused |
| `not_run_preflight_failed`, `not_run_stopped_after_failure` | not launched |

## Outputs

```
<log_root>/
  run_registry.csv                      every launched or skipped run, all sessions
  mesh/current_mesh.json                active mesh record (+ archived records)
  stale_logs/                           pre-existing CityCat_Log.txt files moved aside
  sessions/<session_id>/
    session_metadata.json               host, executable SHA-256, input hashes, settings, pre-flight, status
    manifest_used.json                  exact manifest copy
    events.log                          timestamped runner log
    simulation_summary.csv              one row per requested run
    resource_monitoring.csv             process samples (incremental)
    output_inventory.csv                every output file: size, original last-write and creation times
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

`decomposition_residual_s = end_to_end − (init + output phase + final)` checks
consistency. CityCAT log times are local wall-clock time truncated to the
second. Runner times are floored to the second before being combined with
them. Time-only log lines take the date of the previous dated line. A
backwards step larger than 12 h is treated as a midnight rollover and
flagged; smaller backwards steps are flagged as non-monotonic. A change of UTC
offset during a run (DST) is flagged, not corrected.

## Mesh handling

**Evidence.** In the Stockbridge Phase 2 folder (legacy build, SHA-256
`0e06f7c0…`), the R1 run at 19:06 created `Domain_DEM.ASC.mod` (an ESRI ASCII
grid with the DEM header), `GreenAreas.txt.mod` and `GreenAreas.txt.mod.csv`.
The `-rmesh` runs R2–R100, up to 20:14, left their timestamps unchanged. No
evidence exists yet for the new build (`3259c268…`). The runner therefore
never assumes file names:

* **`mesh_mode: create`** (`-cmesh`): the current mesh record is archived
  first. After a successful run, the record lists every top-level file the run
  created or modified, excluding outputs, the log, the lock, the config,
  rainfall and declared inputs, with size and SHA-256. It also stores the
  fingerprint used to create the mesh: executable SHA-256, DEM/Buildings/
  GreenAreas SHA-256 (plus `mesh_relevant_optional`) and the values of
  `compatibility_config_elements`. If no file changed, the record status is
  `no_mesh_files_detected` and reuse is blocked.
* **`mesh_mode: reuse`** (`-rmesh`) is allowed only if the executable is
  listed in `reuse_validated_for_executable_sha256` (or
  `allow_unvalidated_reuse`). It also requires the record (or your
  `explicit_mesh_files`) to exist and every mesh file to be present,
  non-empty and unchanged (size and SHA-256). The fingerprint must match, no
  input may be newer than the mesh files, and any mesh file that starts with
  an ASCII grid header must match the DEM grid. After the run, a rewritten
  mesh file is flagged.

## Safeguards

* **One run at a time per folder.** The lock file `.citycat_runner.lock` is
  held open with `FileShare.None` for the whole session. The OS enforces
  it, and it is released if the runner dies; the next session recovers it
  and records a warning. Pre-flight also refuses to start if a process from
  the same executable path is already running.
* **No overwriting.** A run whose rainfall/config already has RSL files in
  either layout is skipped (`skipped_existing_outputs`). Duplicate `run_id`s
  or duplicate rainfall/config pairs in a manifest abort pre-flight. Run
  folders are never reused.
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
  `interrupted` or `runner_error` and releases the lock. After a hard kill of
  the runner, `run_metadata.json` remains with `status: running` and the
  analyser reports `incomplete_unknown_runner_terminated`.
* **Backup** (optional): after each run and at the end, the session folder,
  logs and metadata only, is copied to
  `<destination>/<experiment_id>/<session_id>/`. The destination root must
  already exist; it is never created. `.rsl` files and files above
  `max_file_mb` are never copied. A failed backup is recorded, not fatal.

## Performance analysis

```bash
python analyse_citycat_performance.py session --session-dir <session_dir> [--out-dir <dir>]
python analyse_citycat_performance.py log --log CityCat_Log.txt --runtime 7200 --frequency 300 \
    [--rsl-dir R1C1_SurfaceMaps] [--launch-local 2026-07-21T19:06:16] [--end-local ...] --out-dir out
python analyse_citycat_performance.py compare-outputs --dir-a A --dir-b B [--abs-tol 0] [--out-csv diff.csv]
```

`log` mode analyses historical logs (e.g. the Stockbridge Phase 2/3 runs). With
`--rsl-dir`, write estimates come from the files' modification times. The
legacy batch files kept only the last run's log, because CityCAT overwrites
`CityCat_Log.txt`.

## Testing

Executed on 2026-12-19, Ubuntu, conda `catchgeo` (Python 3.12.16), pwsh 7.7.1 (snap):

| Test | Where | Result |
|---|---|---|
| `test_analyse_citycat_performance.py` (20 tests: phases, midnight rollover with full and time-only dates, incomplete runs, missing entries, invalid timestamps, non-monotonic and duplicate entries, 60/90 s frequencies, stale and mismatched logs, unrecognised events, write/solver estimates, schema, session reconciliation, output comparison) | Linux | 20/20 pass |
| `test_run_citycat_batch.py` (34 tests, mock CityCAT: create/reuse, variable frequency, flat/legacy, quick/full, validate-only, backup, exit codes, missing/empty/invalid/NaN outputs, crash, timeout, launch failure, duplicate IDs, missing inputs, executable hash, no-overwrite, stale log, mesh reuse gating and incompatibility, explicit mesh files, concurrent runner, SIGINT, SIGKILL and stale-lock recovery, CSV schema) | Linux, **pwsh 7.7.1** | 34/34 pass |
| PSScriptAnalyzer 1.25.0 `PSUseCompatibleSyntax` (5.1), `PSUseCompatibleCommands` / `PSUseCompatibleTypes` (profile `win-48_x64_10.0.17763.0_5.1…framework`) | Linux, static | no findings (the rules were confirmed to flag `??`, `-AsHashtable` and `Path.GetRelativePath`) |
| `-ValidateOnly` with the example manifest on a copy of `EXP_RAIN_QC_01_NewBuild` (real new-build exe, SHA-256 matched) | Linux | pre-flight passed, 3 × 4 expected outputs |
| `-ValidateOnly` on `BLD_SMK01_GlobalFriction` (1.1 GB DEM hashed; SHA-256 matches `SHA256SUMS.txt`) | Linux | pre-flight passed, 2 expected outputs, folder unchanged |

**Not tested:** Windows PowerShell 5.1 at runtime. Windows-only paths:
CIM queries, `GetProcessMemoryInfo`, CPU times after exit, Ctrl+C in a
Windows console. Also untested: real CityCAT with redirected output, real
`-cmesh`/`-rmesh` behaviour of the new build, network backup destinations,
and any run on BLADES. The snap build of pwsh used here aborts when its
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
* **Streaming RSL validation** in 4 MiB chunks: line counts, NaN/Inf
  detection, tail read by seek. Memory stays bounded for 1 GB+ files.
* **Separate statuses** for execution, outputs and hydrodynamic QC. A zero
  exit code alone never counts as success.
* **Conservative mesh logic**: observed files plus fingerprint plus a
  validation gate per executable hash, rather than file names written into
  the code.
* **Append-only CSVs with a schema guard**: an existing file with a
  different header is never appended to.

## Known limitations

* Not yet run on Windows or with real CityCAT (above). Until the acceptance
  procedure passes, treat all Windows-specific behaviour as unverified.
* `-rmesh` log lines of the new build are unknown; `mesh_phase_s` for reuse
  runs may be empty or mean regeneration. Unknown timed lines are listed in
  `unrecognised_timed_events`.
* Mesh detection only looks at top-level files in the working folder. If
  `-cmesh` does not rewrite mesh files that already exist, nothing is detected
  and reuse is blocked. Start mesh creation from a clean folder.
* Mesh compatibility compares DEM, Buildings, GreenAreas, the executable and
  `BuildingsAlgorithm`. Whether other config elements (e.g. `PermeableAreas`)
  affect the mesh is not established; add them to
  `compatibility_config_elements` to be strict.
* `full` validation reads every RSL byte in PowerShell. For Boulder
  (≈30 M rows, ≈1.3 GB per file, 39 files) expect minutes; `quick` checks only
  header, first and last row and cannot detect NaN in interior rows.
* Field counts are checked on the first and last data rows only. Interior
  malformed rows are caught only through row-count differences between
  timesteps or non-finite tokens.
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
