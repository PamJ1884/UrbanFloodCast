"""Integration tests for run_citycat_batch.ps1 with a mock CityCAT executable.

The runner is executed for real by PowerShell; CityCAT is replaced by
``mock_citycat.py`` (launched through the manifest ``launcher`` field).

PowerShell selection:
  * default: ``pwsh`` on PATH (PowerShell 7);
  * set ``CITYCAT_TEST_PWSH=powershell.exe`` on Windows to test Windows
    PowerShell 5.1.
The whole module is skipped when no PowerShell is found.

Run from the repository root:

    python -m unittest discover -s CityCAT/execution/tests -v
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXECUTION = HERE.parent
RUNNER = EXECUTION / "run_citycat_batch.ps1"
MOCK = HERE / "mock_citycat.py"
sys.path.insert(0, str(EXECUTION))

import analyse_citycat_performance as acp  # noqa: E402

PWSH = os.environ.get("CITYCAT_TEST_PWSH") or shutil.which("pwsh")
IS_WINDOWS_PS = bool(PWSH) and Path(PWSH).name.lower().startswith("powershell")

SUMMARY_COLUMNS = None  # read from the first summary written, then compared across tests

CONFIG_TEMPLATE = """<CityCatConfiguration>
    <NumericalScheme><Scheme>6</Scheme><FluxLimiterFunction>1</FluxLimiterFunction><SlopeLimiterFunction>4</SlopeLimiterFunction></NumericalScheme>
    <SimulationRunTime units="secs">{runtime}</SimulationRunTime>
    <OutputFrequency units="secs">{freq}</OutputFrequency>
    <InitialDt units="secs">0.001</InitialDt>
    <BuildingsAlgorithm>{ba}</BuildingsAlgorithm>
    <RainfallData spatial="False" zones="1" />
    <PermeableAreas>1</PermeableAreas>
    <CreateMaxDepthFile fileformat="csv">True</CreateMaxDepthFile>
    <OpenExternalBoundaries>False</OpenExternalBoundaries>
</CityCatConfiguration>
"""


def make_workdir(root: Path, rainfalls=(1, 2, 3), configs=None) -> Path:
    """400-cell (20 x 20) flat box like EXP_RAIN_QC_01_NewBuild."""
    configs = configs or {1: (900, 300)}
    wd = root / "wd"
    wd.mkdir()
    hdr = "ncols 20\nnrows 20\nxllcorner 446340\nyllcorner 129215\ncellsize 5\nNODATA_value -9999\n"
    (wd / "Domain_DEM.asc").write_text(hdr + "\n".join(" ".join(["10.000"] * 20) for _ in range(20)) + "\n")
    (wd / "Buildings.txt").write_text("0\n")
    (wd / "GreenAreas.txt").write_text("0\n")
    for c, (rt, fq) in configs.items():
        (wd / f"CityCat_Config_{c}.txt").write_text(CONFIG_TEMPLATE.format(runtime=rt, freq=fq, ba=1))
    for r in rainfalls:
        rt = max(v[0] for v in configs.values())
        (wd / f"Rainfall_Data_{r}.txt").write_text(f"* * * test {r}\n* * *\n3\n* * * time_s rainfall_m_s\n0 0\n300 0.00002\n{rt} 0\n")
    return wd


def write_manifest(wd: Path, runs: list[dict], behaviour: dict | None = None, **over) -> Path:
    m = {
        "schema_version": "1.0", "experiment_id": "TEST", "working_directory": str(wd),
        "executable": str(MOCK), "launcher": sys.executable,
        "monitor_interval_seconds": 0.3, "output_poll_seconds": 0.1,
        "mesh": {"allow_unvalidated_reuse": True},
        "runs": runs,
    }
    for k, v in over.items():
        m[k] = v
    p = wd.parent / "manifest.json"
    p.write_text(json.dumps(m, indent=2))
    if behaviour is not None:
        (wd / "mock_behaviour.json").write_text(json.dumps(behaviour))
    return p


def pwsh_cmd(manifest: Path, *extra: str) -> list[str]:
    cmd = [PWSH, "-NoProfile", "-NonInteractive"]
    if IS_WINDOWS_PS:
        cmd += ["-ExecutionPolicy", "Bypass"]
    return cmd + ["-File", str(RUNNER), "-Manifest", str(manifest), *extra]


def run_runner(manifest: Path, *extra: str, timeout: int = 180, env: dict | None = None) -> subprocess.CompletedProcess:
    # stdout is piped: the snap build of pwsh used for development aborts when
    # attached to a non-interactive console.
    full_env = None if env is None else {**os.environ, **env}
    return subprocess.run(pwsh_cmd(manifest, *extra), capture_output=True, text=True, timeout=timeout, env=full_env)


def sessions(wd: Path) -> list[Path]:
    root = wd / "citycat_runner_logs" / "sessions"
    return sorted(root.iterdir()) if root.exists() else []


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summary(sd: Path) -> dict[str, dict]:
    return {r["run_id"]: r for r in read_csv(sd / "simulation_summary.csv")}


def header(p: Path) -> list[str]:
    with open(p, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh))


def pid_alive(pid: int) -> bool:
    """Read-only liveness check. Never use os.kill(pid, 0) on Windows: there
    it terminates the process instead of probing it."""
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # zombie processes still answer kill(0)
        return "Z" not in Path(f"/proc/{pid}/stat").read_text().split()[2]
    except OSError:
        return True


@unittest.skipUnless(PWSH, "PowerShell (pwsh or powershell.exe) not available")
class RunnerTestCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def assertRun(self, proc: subprocess.CompletedProcess, code: int):
        self.assertEqual(proc.returncode, code, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")


class TestSuccessfulRuns(RunnerTestCase):
    def test_create_then_reuse_records_everything(self):
        wd = make_workdir(self.root)
        m = write_manifest(wd, [
            {"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"},
            {"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"},
        ], {"default": {"seconds_per_output": 0.4}})
        p = run_runner(m)
        self.assertRun(p, 0)
        sd = sessions(wd)[-1]
        s = summary(sd)
        self.assertEqual(list(s), ["R1C1", "R2C1"])
        for rid in s:
            self.assertEqual(s[rid]["run_status"], "completed_validated")
            self.assertEqual(s[rid]["execution_status"], "success")
            self.assertEqual(s[rid]["output_status"], "complete")
            self.assertEqual(s[rid]["hydro_qc_status"], "pass")
            self.assertEqual(s[rid]["exit_code"], "0")
            self.assertEqual(s[rid]["exit_code_source"], "Process.ExitCode")
            self.assertEqual(s[rid]["expected_outputs"], "4")
            self.assertEqual(s[rid]["valid_outputs"], "4")
            self.assertEqual(s[rid]["rsl_data_rows"], "400")
            self.assertEqual(s[rid]["citycat_log_status"], "captured_verified")
            self.assertGreater(float(s[rid]["wall_clock_s"]), 1.0)
            self.assertIn("Stopwatch", s[rid]["wall_clock_source"])
            self.assertGreaterEqual(int(s[rid]["n_resource_samples"]), 2)
            self.assertTrue(s[rid]["peak_working_set_bytes"])
            self.assertTrue(s[rid]["min_system_free_ram_bytes"])
            self.assertTrue((sd / "runs" / rid / "CityCat_Log.txt").exists())
            self.assertTrue((sd / "runs" / rid / "stdout.txt").exists())
            self.assertTrue((sd / "runs" / rid / "stderr.txt").exists())
        self.assertEqual(s["R1C1"]["mesh_status"], "created_valid")
        self.assertEqual(s["R2C1"]["mesh_status"], "reuse_verified_unvalidated_executable")
        self.assertIn("created:Domain_DEM.ASC.mod", s["R1C1"]["workdir_changes"])
        self.assertFalse((wd / "CityCat_Log.txt").exists(), "log must be moved into the run folder")
        rec = json.loads((wd / "citycat_runner_logs" / "mesh" / "current_mesh.json").read_text())
        self.assertEqual(rec["status"], "valid")
        self.assertEqual(sorted(f["name"] for f in rec["mesh_files"]), ["Domain_DEM.ASC.mod", "GreenAreas.txt.mod"])
        # resource samples are of the launched process only and incremental
        res = read_csv(sd / "resource_monitoring.csv")
        self.assertEqual({r["run_id"] for r in res}, {"R1C1", "R2C1"})
        self.assertTrue(all(r["free_ram_source"] for r in res))
        self.assertIn("final_after_exit", {r["sample_status"] for r in res})
        # inventory with original timestamps, validation for every expected output
        inv = read_csv(sd / "output_inventory.csv")
        self.assertEqual(len([r for r in inv if r["run_id"] == "R1C1"]), 5)  # 4 rsl + max depth
        self.assertTrue(all(r["last_write_utc"] for r in inv))
        val = read_csv(sd / "rsl_validation.csv")
        self.assertEqual([r["output_index"] for r in val if r["run_id"] == "R1C1"], ["0", "1", "2", "3"])
        obs = read_csv(sd / "output_observations.csv")
        self.assertTrue(all(r["provenance"].startswith("estimate") for r in obs))
        meta = json.loads((sd / "runs" / "R1C1" / "run_metadata.json").read_text())
        self.assertEqual(meta["status"], "completed_validated")
        self.assertIn("child_pid", meta)
        # Round 1.2: the log timestamp is read before the log is moved. Read after
        # the move, Windows PowerShell 5.1 returned 1601-01-01 (false stale log).
        for rid in s:
            rm = json.loads((sd / "runs" / rid / "run_metadata.json").read_text())
            self.assertGreaterEqual(parse_dotnet_utc(rm["citycat_log_last_write_utc"]),
                                    parse_dotnet_utc(rm["launch_utc"]) - timedelta(seconds=2), rid)
        smeta = json.loads((sd / "session_metadata.json").read_text())
        self.assertEqual(smeta["status"], "completed")
        self.assertEqual(len(smeta["executable"]["sha256"]), 64)
        self.assertGreaterEqual(smeta["host"]["logical_processors_env"], 1)
        self.assertTrue(smeta["host"]["total_physical_memory_bytes"])
        self.assertFalse((wd / ".citycat_runner.lock").exists())
        reg = read_csv(wd / "citycat_runner_logs" / "run_registry.csv")
        self.assertEqual([r["run_status"] for r in reg], ["completed_validated"] * 2)
        # analyser consumes the session
        acp.analyse_session(sd)
        perf = {r["run_id"]: r for r in read_csv(sd / "analysis" / "performance_summary.csv")}
        self.assertEqual(perf["R1C1"]["logged_outputs"], "4")
        self.assertEqual(perf["R1C1"]["mesh_phase_label"], "mesh_creation")
        self.assertGreaterEqual(float(perf["R1C1"]["initialization_total_s"]), 0)

    def test_variable_output_frequency(self):
        wd = make_workdir(self.root, rainfalls=(1,), configs={2: (450, 90)})
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 2, "mesh_mode": "none"}])
        self.assertRun(run_runner(m), 0)
        sd = sessions(wd)[-1]
        s = summary(sd)["R1C2"]
        self.assertEqual(s["expected_outputs"], "6")
        self.assertEqual(s["run_status"], "completed_validated")
        names = [r["file_name"] for r in read_csv(sd / "rsl_validation.csv")]
        self.assertIn("R1_C2_T1_1.5min.rsl", names)

    def test_runtime_not_multiple_of_frequency(self):
        wd = make_workdir(self.root, rainfalls=(1,), configs={1: (1000, 300)})
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])
        p = run_runner(m)
        self.assertRun(p, 0)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["expected_outputs"], "4")
        self.assertIn("not a multiple", s["message"])

    def test_flat_layout(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"layout": "flat"}})
        self.assertRun(run_runner(m), 0)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["output_layout"], "flat")
        self.assertEqual(s["run_status"], "completed_validated")

    def test_quick_validation_level(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], rsl_validation_level="quick")
        self.assertRun(run_runner(m), 0)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["hydro_qc_status"], "pass_sampled_rows_only")
        self.assertEqual(s["rsl_data_rows"], "")
        # EX-CR01: quick validation samples rows only and is never reported as validated
        self.assertEqual(s["run_status"], "completed_quick_validated")
        self.assertEqual(s["max_depth_status"], "checked_quick")

    def test_validate_only_launches_nothing(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}])
        p = run_runner(m, "-ValidateOnly")
        self.assertRun(p, 0)
        self.assertIn("planned: mock_citycat.py -r 1 -c 1 -cmesh", p.stdout)
        self.assertFalse((wd / "R1C1_SurfaceMaps").exists())
        sd = sessions(wd)[-1]
        self.assertTrue(sd.name.endswith("_validate"))
        self.assertTrue((sd / "preflight_report.json").exists())

    def test_backup_copies_logs_but_not_outputs(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        dest = self.root / "backup"
        dest.mkdir()
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}],
                           backup={"enabled": True, "destination": str(dest)})
        self.assertRun(run_runner(m), 0)
        sd = sessions(wd)[-1]
        copied = list((dest / "TEST" / sd.name).rglob("*"))
        names = {p.name for p in copied}
        self.assertIn("simulation_summary.csv", names)
        self.assertIn("CityCat_Log.txt", names)
        self.assertFalse([p for p in copied if p.suffix == ".rsl"])
        self.assertTrue(json.loads((sd / "session_metadata.json").read_text())["backup_status"].startswith("ok"))

    def test_backup_destination_unavailable_does_not_fail_run(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}],
                           backup={"enabled": True, "destination": str(self.root / "no_such_share")})
        self.assertRun(run_runner(m), 0)
        smeta = json.loads((sessions(wd)[-1] / "session_metadata.json").read_text())
        self.assertTrue(smeta["backup_status"].startswith("destination_unavailable"))
        self.assertFalse((self.root / "no_such_share").exists())


class TestFailures(RunnerTestCase):
    def test_failed_exit_code_stops_batch(self):
        wd = make_workdir(self.root)
        m = write_manifest(wd, [
            {"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
            {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"},
        ], {"R1": {"exit_code": 3}})
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])
        self.assertEqual(s["R1C1"]["run_status"], "failed_exit_code")
        self.assertEqual(s["R1C1"]["exit_code"], "3")
        self.assertEqual(s["R1C1"]["output_status"], "complete")  # outputs exist but the run is not a success
        self.assertEqual(s["R2C1"]["run_status"], "not_run_stopped_after_failure")

    def test_continue_policy_runs_remaining(self):
        wd = make_workdir(self.root)
        m = write_manifest(wd, [
            {"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
            {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"},
        ], {"R1": {"exit_code": 3}}, on_failure="continue")
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])
        self.assertEqual(s["R2C1"]["run_status"], "completed_validated")

    def test_missing_output_timestep(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"skip_indices": [2]}})
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["execution_status"], "success")
        self.assertEqual(s["run_status"], "completed_outputs_incomplete")
        self.assertEqual(s["missing_output_indices"], "2")

    def test_crash_after_two_outputs(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}],
                           {"default": {"outputs_to_write": 2, "exit_code": -1073741819}})
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "failed_exit_code")
        self.assertEqual(s["output_status"], "incomplete")
        self.assertEqual(s["missing_output_indices"], "2;3")

    def test_wrong_header_timestamp_is_invalid(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"wrong_header_time_index": 1}})
        self.assertRun(run_runner(m), 1)
        sd = sessions(wd)[-1]
        s = summary(sd)["R1C1"]
        self.assertEqual(s["run_status"], "completed_outputs_invalid")
        self.assertEqual(s["invalid_output_indices"], "1")
        v = [r for r in read_csv(sd / "rsl_validation.csv") if r["output_index"] == "1"][0]
        self.assertEqual(v["time_ok"], "false")

    def test_empty_result_file_is_invalid(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"empty_index": 3}})
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "completed_outputs_invalid")
        self.assertEqual(s["rsl_data_rows"], "inconsistent")

    def test_nonfinite_values_fail_qc_not_execution(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"nan_at_index": 2}})
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["execution_status"], "success")
        self.assertEqual(s["output_status"], "complete")
        self.assertEqual(s["hydro_qc_status"], "fail_nonfinite_values")
        self.assertEqual(s["run_status"], "completed_qc_failed")

    def test_timeout_kills_only_launched_process(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none", "max_runtime_seconds": 2}],
                           {"default": {"hang_seconds": 60}})
        t = time.monotonic()
        self.assertRun(run_runner(m), 1)
        self.assertLess(time.monotonic() - t, 40)
        sd = sessions(wd)[-1]
        s = summary(sd)["R1C1"]
        self.assertEqual(s["run_status"], "timeout_killed")
        self.assertEqual(s["output_status"], "none_found")
        pid = json.loads((sd / "runs" / "R1C1" / "run_metadata.json").read_text())["child_pid"]
        self.assertFalse(pid_alive(pid))

    def test_launch_failure_is_recorded(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        not_exec = self.root / "not_executable.py"
        shutil.copy(MOCK, not_exec)
        os.chmod(not_exec, 0o644)
        # a non-executable script without launcher cannot be started
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], launcher="", executable=str(not_exec))
        p = run_runner(m)
        s = summary(sessions(wd)[-1])["R1C1"]
        if s["run_status"] == "launch_failed":
            self.assertRun(p, 1)
            self.assertEqual(s["exit_code_source"], "not_launched")
        else:  # some platforms run .py files through file association
            self.skipTest(f"platform launched the script directly ({s['run_status']})")


class TestSafeguards(RunnerTestCase):
    def test_duplicate_run_ids_rejected(self):
        wd = make_workdir(self.root)
        m = write_manifest(wd, [
            {"run_id": "A", "rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
            {"run_id": "A", "rainfall_id": 2, "config_id": 1, "mesh_mode": "none"},
        ])
        p = run_runner(m)
        self.assertRun(p, 2)
        self.assertIn("duplicate run_id 'A'", p.stdout)
        self.assertEqual(sessions(wd), [])
        self.assertFalse(list(wd.glob("R*C*_SurfaceMaps")))

    def test_duplicate_rainfall_config_pair_rejected(self):
        wd = make_workdir(self.root)
        m = write_manifest(wd, [
            {"run_id": "A", "rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
            {"run_id": "B", "rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
        ])
        p = run_runner(m)
        self.assertRun(p, 2)
        self.assertIn("appears more than once", p.stdout)

    def test_missing_input_aborts_before_launch(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        (wd / "GreenAreas.txt").unlink()
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])
        p = run_runner(m)
        self.assertRun(p, 2)
        self.assertEqual(summary(sessions(wd)[-1])["R1C1"]["run_status"], "not_run_preflight_failed")
        self.assertFalse((wd / "R1C1_SurfaceMaps").exists())

    def test_executable_hash_enforced(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], expected_executable_sha256="0" * 64)
        p = run_runner(m)
        self.assertRun(p, 2)
        self.assertIn("does not match expected_executable_sha256", p.stdout)

    def test_existing_outputs_never_overwritten(self):
        # v01 status 'skipped_existing_outputs' is replaced (EX-CR06) by
        # 'skipped_previously_validated', granted only via the run registry.
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])
        self.assertRun(run_runner(m), 0)
        f = wd / "R1C1_SurfaceMaps" / "R1_C1_T3_15min.rsl"
        before = (f.stat().st_mtime_ns, f.read_bytes())
        time.sleep(1.1)
        self.assertRun(run_runner(m), 0)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "skipped_previously_validated")
        self.assertEqual((f.stat().st_mtime_ns, f.read_bytes()), before)

    def test_stale_log_is_quarantined_not_attributed(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        (wd / "CityCat_Log.txt").write_text("Started writing file R9_C1_T0_0min.rsl at 2026-01-01 00:00:00\r\n")
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"write_log": False}})
        self.assertRun(run_runner(m), 0)
        sd = sessions(wd)[-1]
        s = summary(sd)["R1C1"]
        self.assertEqual(s["citycat_log_status"], "missing")
        self.assertIn("CityCAT log status: missing", s["message"])
        self.assertFalse((sd / "runs" / "R1C1" / "CityCat_Log.txt").exists())
        stale = list((wd / "citycat_runner_logs" / "stale_logs").iterdir())
        self.assertEqual(len(stale), 1)
        self.assertIn("R9_C1", stale[0].read_text())

    def test_reuse_without_mesh_rejected_in_preflight(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "reuse"}])
        p = run_runner(m)
        self.assertRun(p, 2)
        self.assertIn("no mesh record exists", p.stdout)

    def test_reuse_requires_validation_for_executable(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        runs = [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}, {"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"}]
        m = write_manifest(wd, runs, mesh={})
        p = run_runner(m)
        self.assertRun(p, 2)
        self.assertIn("not validated for this executable", p.stdout)
        sha = __import__("hashlib").sha256(MOCK.read_bytes()).hexdigest()
        m = write_manifest(wd, runs, mesh={"reuse_validated_for_executable_sha256": [sha.upper()]})
        self.assertRun(run_runner(m), 0)
        self.assertEqual(summary(sessions(wd)[-1])["R2C1"]["mesh_status"], "reuse_verified")

    def test_reuse_blocked_when_inputs_changed(self):
        wd = make_workdir(self.root, rainfalls=(1, 2, 3))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}])
        self.assertRun(run_runner(m), 0)
        dem = wd / "Domain_DEM.asc"
        dem.write_text(dem.read_text().replace("10.000", "11.000", 1))
        m = write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"}])
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R2C1"]
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("input 'dem' differs", s["message"])
        self.assertIn("newer than mesh file", s["message"])
        self.assertFalse((wd / "R2C1_SurfaceMaps").exists())

    def test_reuse_blocked_when_buildings_algorithm_changed(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}])
        self.assertRun(run_runner(m), 0)
        cfg = wd / "CityCat_Config_1.txt"
        cfg.write_text(cfg.read_text().replace("<BuildingsAlgorithm>1<", "<BuildingsAlgorithm>0<"))
        m = write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"}])
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R2C1"]
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("BuildingsAlgorithm", s["message"])

    def test_reuse_blocked_when_mesh_file_altered(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}])
        self.assertRun(run_runner(m), 0)
        (wd / "GreenAreas.txt.mod").write_text("tampered\r\n")
        m = write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"}])
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R2C1"]
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("GreenAreas.txt.mod", s["message"])

    def test_create_without_detectable_mesh_blocks_reuse(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [
            {"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"},
            {"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"},
        ], {"default": {"mesh_files": [], "require_mesh_on_rmesh": False}})
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])
        self.assertEqual(s["R1C1"]["mesh_status"], "created_no_mesh_files_detected")
        self.assertEqual(s["R2C1"]["run_status"], "blocked_mesh_unavailable")

    def test_explicit_mesh_files_with_grid_check(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        (wd / "Domain_DEM.ASC.mod").write_text("ncols 21\nnrows 20\nxllcorner 446340\nyllcorner 129215\ncellsize 5\nNODATA_value -9999\n")
        (wd / "GreenAreas.txt.mod").write_text("1\n")
        mesh = {"source": "explicit_files", "explicit_mesh_files": ["Domain_DEM.ASC.mod", "GreenAreas.txt.mod"], "allow_unvalidated_reuse": True}
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "reuse"}], mesh=mesh)
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("grid ncols differs", s["message"])
        (wd / "Domain_DEM.ASC.mod").write_text("ncols 20\nnrows 20\nxllcorner 446340\nyllcorner 129215\ncellsize 5\nNODATA_value -9999\n")
        self.assertRun(run_runner(m), 0)
        self.assertEqual(summary(sessions(wd)[-1])["R1C1"]["mesh_status"], "reuse_explicit_files_checked_unvalidated_executable")

    def test_concurrent_runner_refused(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m1 = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"seconds_per_output": 2.0}})
        first = subprocess.Popen(pwsh_cmd(m1), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            lock = wd / ".citycat_runner.lock"
            deadline = time.monotonic() + 30
            while not lock.exists() and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertTrue(lock.exists())
            m2 = self.root / "manifest2.json"
            d = json.loads(m1.read_text())
            d["runs"] = [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}]
            m2.write_text(json.dumps(d))
            p2 = run_runner(m2)
            self.assertRun(p2, 2)
            self.assertIn("locked by another runner", p2.stdout)
            self.assertFalse((wd / "R2C1_SurfaceMaps").exists())
        finally:
            out, _ = first.communicate(timeout=120)
        self.assertEqual(first.returncode, 0, out)

    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_interrupted_runner_records_status_and_stops_child(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"hang_seconds": 60}})
        proc = subprocess.Popen(pwsh_cmd(m), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        meta_path = None
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            ss = sessions(wd)
            if ss:
                cand = ss[-1] / "runs" / "R1C1" / "run_metadata.json"
                if cand.exists() and "child_pid" in cand.read_text():
                    meta_path = cand
                    break
            time.sleep(0.2)
        self.assertIsNotNone(meta_path)
        child = json.loads(meta_path.read_text())["child_pid"]
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=60)
        sd = meta_path.parent.parent.parent
        rows = summary(sd) if (sd / "simulation_summary.csv").exists() else {}
        if "R1C1" not in rows:
            os.kill(child, signal.SIGKILL) if pid_alive(child) else None
            self.fail(f"no summary row after SIGINT (exit {proc.returncode}); output:\n{out}")
        self.assertEqual(rows["R1C1"]["run_status"], "interrupted")
        self.assertEqual(rows["R1C1"]["validation_level"], "interrupted_quick_only")  # EX-CR01
        self.assertEqual(proc.returncode, 3, out)
        time.sleep(0.5)
        self.assertFalse(pid_alive(child))
        self.assertFalse((wd / ".citycat_runner.lock").exists())
        self.assertEqual(json.loads((sd / "session_metadata.json").read_text())["status"], "interrupted")

    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_killed_runner_leaves_reconstructable_state(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"hang_seconds": 60}})
        proc = subprocess.Popen(pwsh_cmd(m), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        meta_path = None
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            ss = sessions(wd)
            if ss:
                cand = ss[-1] / "runs" / "R1C1" / "run_metadata.json"
                if cand.exists() and "child_pid" in cand.read_text():
                    meta_path = cand
                    break
            time.sleep(0.2)
        self.assertIsNotNone(meta_path)
        child = json.loads(meta_path.read_text())["child_pid"]
        res_csv = meta_path.parent.parent.parent / "resource_monitoring.csv"
        while time.monotonic() < deadline and not (res_csv.exists() and len(res_csv.read_text().splitlines()) >= 2):
            time.sleep(0.1)
        proc.kill()
        proc.communicate(timeout=30)
        os.kill(child, signal.SIGKILL)  # the orphaned mock; a hard kill gives the runner no chance
        sd = meta_path.parent.parent.parent
        self.assertTrue((sd / "resource_monitoring.csv").exists(), "samples are written incrementally")
        acp.analyse_session(sd)
        perf = {r["run_id"]: r for r in read_csv(sd / "analysis" / "performance_summary.csv")}
        self.assertEqual(perf["R1C1"]["run_status"], "incomplete_unknown_runner_terminated")
        # the next runner recovers the stale lock and records that it did
        (wd / "mock_behaviour.json").unlink()
        m2 = write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}])
        self.assertRun(run_runner(m2), 0)
        smeta = json.loads((sessions(wd)[-1] / "session_metadata.json").read_text())
        self.assertTrue(any("stale lock" in w for w in smeta["preflight"]["warnings"]))


class TestMeshProvenance(RunnerTestCase):
    """EX-CR03: conservative mesh compatibility and provenance."""

    CREATE = {"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}
    REUSE2 = {"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"}

    def created(self, behaviour: dict | None = None, rainfalls=(1, 2, 3)) -> Path:
        wd = make_workdir(self.root, rainfalls=rainfalls)
        self.assertRun(run_runner(write_manifest(wd, [self.CREATE], behaviour)), 0)
        return wd

    def mesh_record(self, wd: Path) -> dict:
        return json.loads((wd / "citycat_runner_logs" / "mesh" / "current_mesh.json").read_text())

    def reuse(self, wd: Path, code: int, **over) -> dict:
        self.assertRun(run_runner(write_manifest(wd, [self.REUSE2], **over)), code)
        return summary(sessions(wd)[-1])["R2C1"]

    def test_optional_spatial_input_added_removed_modified(self):
        wd = self.created()
        rec = self.mesh_record(wd)
        self.assertEqual(rec["fingerprint"]["inputs"]["friction_coeffs"], "absent")
        self.assertEqual(rec["fingerprint"]["inputs"]["spatial_green_areas"], "absent")
        (wd / "FrictionCoeffs.txt").write_text("1\n0.03 4 0 0 0 5 5 5 5 0\n")
        s = self.reuse(wd, 1)
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("input 'friction_coeffs' added", s["message"])
        # mesh created WITH the friction file: modifying or removing it blocks reuse
        for root in ("mod", "rm"):
            self._td2 = getattr(self, "_td2", [])
            d = self.root / root
            d.mkdir()
            w = make_workdir(d, rainfalls=(1, 2))
            (w / "FrictionCoeffs.txt").write_text("1\n0.03 4 0 0 0 5 5 5 5 0\n")
            self.assertRun(run_runner(write_manifest(w, [self.CREATE])), 0)
            self.assertTrue(self.mesh_record(w)["fingerprint"]["inputs"]["friction_coeffs"].startswith("sha256:"))
            if root == "mod":
                (w / "FrictionCoeffs.txt").write_text("1\n0.05 4 0 0 0 5 5 5 5 0\n")
                self.assertIn("input 'friction_coeffs' differs", self.reuse(w, 1)["message"])
            else:
                (w / "FrictionCoeffs.txt").unlink()
                self.assertIn("input 'friction_coeffs' removed", self.reuse(w, 1)["message"])

    def test_input_modified_after_preflight_blocks_reuse(self):
        wd = make_workdir(self.root, rainfalls=(1, 2, 3))
        runs = [self.CREATE, {"rainfall_id": 3, "config_id": 1, "mesh_mode": "none"}, self.REUSE2]
        m = write_manifest(wd, runs, {"R3": {"touch_files": ["Buildings.txt"]}}, on_failure="continue")
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])
        self.assertEqual(s["R1C1"]["mesh_status"], "created_valid")
        self.assertEqual(s["R2C1"]["run_status"], "blocked_mesh_incompatible")
        self.assertIn("input 'buildings'", s["R2C1"]["message"])
        self.assertIn("since pre-flight", s["R2C1"]["message"])

    def test_create_with_exit0_but_invalid_outputs_gives_no_valid_record(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [self.CREATE, self.REUSE2], {"R1": {"wrong_header_time_index": 1}}, on_failure="continue")
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])
        self.assertEqual((s["R1C1"]["execution_status"], s["R1C1"]["run_status"], s["R1C1"]["mesh_status"]),
                         ("success", "completed_outputs_invalid", "create_unvalidated"))
        rec = self.mesh_record(wd)
        self.assertEqual((rec["status"], rec["create_run_status"]), ("create_unvalidated", "completed_outputs_invalid"))
        self.assertEqual(s["R2C1"]["run_status"], "blocked_mesh_unavailable")
        self.assertIn("create_unvalidated", s["R2C1"]["message"])

    def test_quick_validated_create_is_not_a_valid_mesh(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        self.assertRun(run_runner(write_manifest(wd, [self.CREATE], rsl_validation_level="quick")), 0)
        self.assertEqual(self.mesh_record(wd)["status"], "create_unvalidated")

    def test_mesh_modified_during_reuse_invalidates_record(self):
        wd = make_workdir(self.root, rainfalls=(1, 2, 3))
        runs = [self.CREATE, self.REUSE2, {"rainfall_id": 3, "config_id": 1, "mesh_mode": "reuse"}]
        m = write_manifest(wd, runs, {"R2": {"touch_files": ["Domain_DEM.ASC.mod"]}}, on_failure="continue")
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])
        self.assertEqual(s["R2C1"]["mesh_status"], "reuse_verified_unvalidated_executable;mesh_modified_during_run_record_invalidated")
        self.assertEqual(self.mesh_record(wd)["status"], "invalidated")
        self.assertIn("Domain_DEM.ASC.mod rewritten", self.mesh_record(wd)["status_reason"])
        self.assertEqual(s["R3C1"]["run_status"], "blocked_mesh_unavailable")
        self.assertIn("invalidated", s["R3C1"]["message"])

    def test_single_mesh_file_and_noflag_run_that_modifies_it(self):
        beh = {"default": {"mesh_files": ["Domain_DEM.ASC.mod"]}}
        wd = make_workdir(self.root, rainfalls=(1, 2, 3))
        runs = [self.CREATE, {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}]
        self.assertRun(run_runner(write_manifest(wd, runs, beh)), 0)
        rec = self.mesh_record(wd)
        self.assertEqual([f["name"] for f in rec["mesh_files"]], ["Domain_DEM.ASC.mod"])  # detected, not assumed
        self.assertEqual(rec["status"], "valid")
        self.assertEqual(summary(sessions(wd)[-1])["R2C1"]["mesh_status"], "recorded_mesh_unchanged")
        beh["R3"] = {"touch_files": ["Domain_DEM.ASC.mod"]}
        self.assertRun(run_runner(write_manifest(wd, [{"rainfall_id": 3, "config_id": 1, "mesh_mode": "none"}], beh)), 0)
        s = summary(sessions(wd)[-1])["R3C1"]
        self.assertEqual(s["mesh_status"], "mesh_modified_during_run_record_invalidated")
        self.assertEqual(self.mesh_record(wd)["status"], "invalidated")

    def test_config_elements_compared_conservatively(self):
        wd = self.created()
        cfg = wd / "CityCat_Config_1.txt"
        cfg.write_text(cfg.read_text().replace("<PermeableAreas>1<", "<PermeableAreas>2<"))
        s = self.reuse(wd, 1)
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("config element 'PermeableAreas'", s["message"])
        # run-specific elements never block reuse
        cfg.write_text(cfg.read_text().replace("<PermeableAreas>2<", "<PermeableAreas>1<").replace(">900<", ">600<"))
        (wd / "R2C1_SurfaceMaps").exists() and shutil.rmtree(wd / "R2C1_SurfaceMaps")
        self.assertEqual(self.reuse(wd, 0)["run_status"], "completed_validated")
        # explicit relaxation is honoured and recorded in the session metadata
        cfg.write_text(cfg.read_text().replace("<PermeableAreas>1<", "<PermeableAreas>2<"))
        m = write_manifest(wd, [{"rainfall_id": 3, "config_id": 1, "mesh_mode": "reuse"}],
                           mesh={"allow_unvalidated_reuse": True, "ignore_config_elements": ["PermeableAreas"]})
        self.assertRun(run_runner(m), 0)
        smeta = json.loads((sessions(wd)[-1] / "session_metadata.json").read_text())
        self.assertEqual(smeta["settings"]["mesh_ignore_config_elements_from_manifest"], ["PermeableAreas"])
        self.assertIn("PermeableAreas", smeta["settings"]["mesh_ignored_config_elements"])

    def test_explicit_files_require_flag_and_are_hashed_at_first_use(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        hdr = "ncols 20\nnrows 20\nxllcorner 446340\nyllcorner 129215\ncellsize 5\nNODATA_value -9999\n"
        (wd / "Domain_DEM.ASC.mod").write_text(hdr)
        (wd / "GreenAreas.txt.mod").write_text(hdr)
        files = ["Domain_DEM.ASC.mod", "GreenAreas.txt.mod"]
        p = run_runner(write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "reuse"}],
                                      mesh={"source": "explicit_files", "explicit_mesh_files": files}))
        self.assertRun(p, 2)
        self.assertIn("requires mesh.allow_unvalidated_reuse", p.stdout)
        mesh = {"source": "explicit_files", "explicit_mesh_files": files, "allow_unvalidated_reuse": True}
        self.assertRun(run_runner(write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "reuse"}], mesh=mesh)), 0)
        er = json.loads((wd / "citycat_runner_logs" / "mesh" / "explicit_mesh_record.json").read_text())
        self.assertEqual(er["source"], "explicit_files_first_use")
        self.assertTrue(all(len(f["sha256"]) == 64 for f in er["mesh_files"]))
        # same size, different content: an existence (or size) check alone would pass
        (wd / "GreenAreas.txt.mod").write_text(hdr.replace("446340", "446341"))
        s = self.reuse(wd, 1, mesh=mesh)
        self.assertEqual(s["run_status"], "blocked_mesh_incompatible")
        self.assertIn("mesh file content changed: GreenAreas.txt.mod", s["message"])

    def test_spatial_initial_water_level_must_be_declared_for_mesh_runs(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        cfg = wd / "CityCat_Config_1.txt"
        cfg.write_text(cfg.read_text().replace("<PermeableAreas>", '<InitSurfaceWaterElevation set="True" spatial="True">0</InitSurfaceWaterElevation><PermeableAreas>'))
        p = run_runner(write_manifest(wd, [self.CREATE]), "-ValidateOnly")
        self.assertRun(p, 2)
        self.assertIn("inputs.spatial_initial_water_level_files", p.stdout)
        (wd / "IWL.txt").write_text("1\n")
        p = run_runner(write_manifest(wd, [self.CREATE], inputs={"spatial_initial_water_level_files": ["IWL.txt"]}), "-ValidateOnly")
        self.assertRun(p, 0)
        smeta = json.loads((sessions(wd)[-1] / "session_metadata.json").read_text())
        self.assertTrue(smeta["mesh_inputs"]["spatial_initial_water_level:IWL.txt"].startswith("sha256:"))


ISO_RX = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)?$")


class TestDurableRecords(RunnerTestCase):
    """EX-CR04: every requested run stays identifiable after errors and hard kills."""

    def plan(self, sd: Path) -> dict:
        return {r["run_id"]: r for r in json.loads((sd / "execution_plan.json").read_text())["runs"]}

    def test_execution_plan_transitions(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        self.assertRun(run_runner(write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])), 0)
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
                                {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}])
        self.assertRun(run_runner(m), 0)
        pl = self.plan(sessions(wd)[-1])
        self.assertEqual([h["status"] for h in pl["R1C1"]["status_history"]], ["pending", "skipped_previously_validated"])
        self.assertEqual([h["status"] for h in pl["R2C1"]["status_history"]], ["pending", "launching", "running", "completed_validated"])
        self.assertEqual(pl["R2C1"]["command_line"], "mock_citycat.py -r 2 -c 1")
        self.assertEqual((pl["R2C1"]["expected_outputs"], pl["R2C1"]["expected_output_times_s"]), (4, [0, 300, 600, 900]))
        self.assertEqual(len(pl["R2C1"]["config_sha256"]), 64)
        self.assertEqual(len(pl["R2C1"]["rainfall_sha256"]), 64)
        self.assertIsInstance(pl["R2C1"]["child_pid"], int)

    def test_injected_exception_gives_runner_error_and_releases_lock_after_child_exit(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
                                {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}], {"default": {"hang_seconds": 60}})
        p = run_runner(m, env={"CITYCAT_RUNNER_TEST_FAULT": "exception_after_launch"})
        self.assertRun(p, 2)
        sd = sessions(wd)[-1]
        smeta = json.loads((sd / "session_metadata.json").read_text())
        self.assertEqual(smeta["status"], "runner_error")
        self.assertIn("injected test fault", smeta["runner_error"]["message"])
        s = summary(sd)
        self.assertEqual((s["R1C1"]["run_status"], s["R1C1"]["execution_status"]), ("runner_error", "runner_error"))
        self.assertIn("injected test fault", s["R1C1"]["message"])
        self.assertEqual(s["R1C1"]["validation_level"], "interrupted_quick_only")
        self.assertEqual(s["R2C1"]["run_status"], "not_launched_runner_error")
        pl = self.plan(sd)
        self.assertEqual((pl["R1C1"]["status"], pl["R2C1"]["status"]), ("runner_error", "not_launched_runner_error"))
        self.assertFalse(pid_alive(pl["R1C1"]["child_pid"]), "child must have exited")
        self.assertFalse((wd / ".citycat_runner.lock").exists(), "lock released after the child exited")

    @unittest.skipIf(os.name == "nt", "kills the orphaned mock with POSIX signals")
    def test_child_still_running_keeps_lock(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"hang_seconds": 60}},
                           child_exit_wait_seconds=1)
        p = run_runner(m, env={"CITYCAT_RUNNER_TEST_FAULT": "exception_after_launch_no_kill"})
        sd = sessions(wd)[-1]
        child = self.plan(sd)["R1C1"]["child_pid"]
        try:
            self.assertRun(p, 4)
            smeta = json.loads((sd / "session_metadata.json").read_text())
            self.assertEqual(smeta["child_process_still_running"]["pid"], child)
            self.assertTrue(pid_alive(child))
            lock = wd / ".citycat_runner.lock"
            self.assertTrue(lock.exists())
            self.assertIn(f"child_pid={child}", lock.read_text())
            m2 = write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}])
            p2 = run_runner(m2)
            self.assertRun(p2, 2)
            self.assertIn(f"CityCAT process PID {child}", p2.stdout)
            self.assertFalse((wd / "R2C1_SurfaceMaps").exists())
        finally:
            if pid_alive(child):
                os.kill(child, signal.SIGKILL)
        time.sleep(0.5)
        (wd / "mock_behaviour.json").unlink()
        self.assertRun(run_runner(write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}])), 0)

    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_hard_kill_recovery(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
                                {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}],
                           {"default": {"outputs_to_write": 2, "hang_after_outputs_seconds": 60}})
        proc = subprocess.Popen(pwsh_cmd(m), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 40
        sd = None
        while time.monotonic() < deadline:
            ss = sessions(wd)
            ev = ss[-1] / "output_observation_events.csv" if ss else None
            res = ss[-1] / "resource_monitoring.csv" if ss else None
            if ev and ev.exists() and len(read_csv(ev)) >= 2 and res.exists() and len(read_csv(res)) >= 1:
                sd = ss[-1]
                break
            time.sleep(0.2)
        self.assertIsNotNone(sd, "observation events and samples are written during the run")
        child = self.plan(sd)["R1C1"]["child_pid"]
        proc.kill()
        proc.communicate(timeout=30)
        if pid_alive(child):
            os.kill(child, signal.SIGKILL)
        pl = self.plan(sd)
        self.assertEqual((pl["R1C1"]["status"], pl["R2C1"]["status"]), ("running", "pending"))
        self.assertFalse((sd / "simulation_summary.csv").exists())
        self.assertGreaterEqual(len(read_csv(sd / "resource_monitoring.csv")), 1)
        names = {r["file_name"] for r in read_csv(sd / "output_observation_events.csv")}
        self.assertTrue({"R1_C1_T0_0min.rsl", "R1_C1_T1_5min.rsl"} <= names)
        acp.analyse_session(sd)
        perf = {r["run_id"]: r for r in read_csv(sd / "analysis" / "performance_summary.csv")}
        self.assertEqual(perf["R1C1"]["run_status"], "incomplete_unknown_runner_terminated")
        self.assertIn("poll_observations_from_incremental_events", perf["R1C1"]["flags"])
        self.assertEqual(perf["R2C1"]["run_status"], "not_launched_session_terminated")
        self.assertEqual(perf["R2C1"]["timing_qc_status"], "not_applicable")

    def test_iso_dates_in_every_json_file(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"},
                                {"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"}])
        self.assertRun(run_runner(m), 0)
        self.assertRun(run_runner(m, "-ValidateOnly"), 0)  # adds preflight_report.json (both runs would be skipped)
        files = list((wd / "citycat_runner_logs").rglob("*.json"))
        self.assertGreaterEqual(len(files), 6)
        checked = 0

        def walk(o, key=""):
            nonlocal checked
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, k)
            elif isinstance(o, list):
                for v in o:
                    walk(v, key)
            elif isinstance(o, str):
                self.assertNotIn("/Date(", o)
                if o and (key.endswith(("_utc", "_local")) or key in ("utc",)):
                    self.assertRegex(o, ISO_RX, key)
                    checked += 1
        for f in files:
            text = f.read_text(encoding="utf-8-sig")
            self.assertNotIn("\\/Date(", text, f)
            walk(json.loads(text))
        meta = json.loads((sessions(wd)[-2] / "runs" / "R1C1" / "run_metadata.json").read_text())
        for k in ("launch_local", "launch_utc", "end_local", "end_utc"):
            self.assertRegex(meta["summary"][k], ISO_RX, k)
        self.assertGreater(checked, 20)


class TestContention(RunnerTestCase):
    """EX-CR07: host contention and memory pressure."""

    def run_case(self, samples: list[dict] | None, **over) -> dict:
        d = self.root / f"c{len(list(self.root.iterdir()))}"
        d.mkdir()
        wd = make_workdir(d, rainfalls=(1,))
        env = None
        if samples is not None:
            sp = d / "host_samples.json"
            sp.write_text(json.dumps(samples))
            env = {"CITYCAT_RUNNER_TEST_HOST_SAMPLES": str(sp)}
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"seconds_per_output": 0.5}}, **over)
        self.assertRun(run_runner(m, env=env), 0)
        self.sd = sessions(wd)[-1]
        return summary(self.sd)["R1C1"]

    @unittest.skipIf(os.name == "nt", "checks the non-Windows fallbacks")
    def test_columns_present_and_unavailable_on_non_windows(self):
        s = self.run_case(None)
        self.assertIn("non-Windows host", s["system_cpu_source"])
        self.assertIn("non-Windows host", s["paging_source"])
        self.assertIn("non-Windows host", s["page_fault_source"])
        self.assertIn("non-Windows host", s["io_counters_source"])
        self.assertEqual((s["page_fault_count"], s["io_read_bytes"], s["io_write_bytes"], s["mean_system_cpu_pct_excl_citycat"]), ("", "", "", ""))
        self.assertEqual(s["contention_flag"], "not_detected_partial")
        self.assertEqual(s["max_other_citycat_processes"], "0")
        self.assertEqual(s["other_citycat_processes_at_launch"], "0")
        self.assertTrue(s["priority_class"])
        self.assertTrue(s["processor_affinity"].startswith("0x"))
        res = [r for r in read_csv(self.sd / "resource_monitoring.csv") if r["sample_status"] != "final_after_exit"]
        self.assertGreaterEqual(len(res), 2)
        for r in res:
            self.assertNotIn(" ", r["top_other_processes"], "process names only, never command lines")
        cost = float(s["mean_sample_cost_ms"])
        print(f"\n[EX-CR07] host-load sampling cost: mean {cost:.1f} ms per sample over {len(res)} samples "
              f"(max {max(float(r['sample_cost_ms']) for r in res):.1f} ms)")
        self.assertLess(cost, 2000)
        acp.analyse_session(self.sd)
        perf = read_csv(self.sd / "analysis" / "performance_summary.csv")[0]
        self.assertEqual(perf["contention_flag"], "not_detected_partial")

    def test_contention_flag_on_synthetic_samples(self):
        quiet = {"system_cpu_pct": 5, "pages_input_per_s": 0, "other_citycat_processes": 0, "system_free_ram_bytes": 2**50}
        cases = {
            "quiet": ([quiet], "not_detected", None),
            "busy_cpu": ([quiet | {"system_cpu_pct": 95}], "contended", "system CPU excluding CityCAT"),
            "other_citycat": ([quiet | {"other_citycat_processes": 1}], "contended", "other CityCAT process(es) running"),
            "low_ram": ([quiet | {"system_free_ram_bytes": 1000}], "contended", "minimum free RAM"),
            "sustained_paging": ([quiet | {"pages_input_per_s": 500}], "contended", "sustained hard paging"),
            "intermittent_paging": ([quiet | {"pages_input_per_s": 500}, quiet], "not_detected", None),
        }
        for name, (samples, flag, needle) in cases.items():
            with self.subTest(case=name):
                s = self.run_case(samples)
                self.assertEqual(s["contention_flag"], flag, s["contention_reasons"])
                if needle:
                    self.assertIn(needle, s["contention_reasons"])
                self.assertEqual(s["system_cpu_source"].split(" ")[0], "test_hook_synthetic")
        # thresholds are configurable
        s = self.run_case([quiet | {"system_cpu_pct": 95}], contention={"max_system_cpu_pct_excl_citycat": 99})
        self.assertEqual(s["contention_flag"], "not_detected")
        smeta = json.loads((self.sd / "session_metadata.json").read_text())
        self.assertEqual(smeta["settings"]["contention_thresholds"]["max_system_cpu_pct_excl_citycat"], 99)


class TestNormalisedRunner(RunnerTestCase):
    """EX-CR08: launch delay, process runtime and the disk estimate."""

    def test_launch_delay_and_process_runtime(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        self.assertRun(run_runner(write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"}],
                                                 {"default": {"seconds_per_output": 0.3}})), 0)
        sd = sessions(wd)[-1]
        s = summary(sd)["R1C1"]
        ld, pr, wall = float(s["launch_delay_s"]), float(s["process_runtime_s"]), float(s["wall_clock_s"])
        self.assertIn("Process.StartTime", s["launch_delay_source"])
        self.assertIn("Process.ExitTime", s["process_runtime_source"])
        self.assertLess(abs(ld), 5)
        self.assertGreater(pr, 0.5)
        self.assertLess(pr, wall + 0.5)
        acp.analyse_session(sd)
        perf = read_csv(sd / "analysis" / "performance_summary.csv")[0]
        self.assertEqual((perf["runtime_basis"], perf["active_cells"], perf["ncols"], perf["nrows"], perf["cellsize_m"], perf["n_outputs"]),
                         ("process_runtime_s", "400", "20", "20", "5", "4"))
        self.assertAlmostEqual(float(perf["runtime_s_per_sim_hour"]), pr / (900 / 3600), places=2)
        self.assertAlmostEqual(float(perf["runtime_s_per_sim_hour_per_million_cells"]), pr / (900 / 3600) / 0.0004, delta=1)
        print(f"\n[EX-CR08] launch_delay_s {ld:.3f}, process_runtime_s {pr:.3f}, wall_clock_s {wall:.3f}")

    def test_not_launched_rows_have_sources(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        out = wd / "R1C1_SurfaceMaps"
        out.mkdir()
        (out / "R1_C1_T0_0min.rsl").write_text("XCen YCen Depth Vx Vy T_0.000_sec\r\n")
        self.assertRun(run_runner(write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual((s["launch_delay_source"], s["process_runtime_source"]), ("not_launched", "not_launched"))

    def test_disk_estimate_warning_failure_and_sources(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        runs = [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}]

        def report(**over) -> tuple[subprocess.CompletedProcess, dict]:
            p = run_runner(write_manifest(wd, runs, **over), "-ValidateOnly")
            return p, json.loads((sessions(wd)[-1] / "preflight_report.json").read_text())["disk_estimate"]

        p, de = report()
        self.assertRun(p, 0)
        self.assertEqual((de["status"], de["bytes_per_row"]), ("ok", 41))
        self.assertIn("default", de["bytes_per_row_source"])
        self.assertEqual(de["estimate_bytes"], 5 * 400 * 41)  # (4 outputs + max-depth) x 400 DEM cells x 41
        p, de = report(disk_estimate={"bytes_per_row": 1e15})
        self.assertRun(p, 2)
        self.assertEqual(de["status"], "insufficient")
        self.assertIn("exceeds free disk space", p.stdout)
        free = shutil.disk_usage(Path(wd).anchor).free
        p, de = report(disk_estimate={"bytes_per_row": free / 1.25 / (5 * 400)})
        self.assertRun(p, 0)
        self.assertEqual(de["status"], "low")
        self.assertIn("less than 1.5 x the estimated output size", p.stdout)
        p, de = report(validation={"expected_active_cells": 100})
        self.assertEqual(de["runs"][0]["cells_source"], "expected_active_cells")
        # after a validated run, bytes per row come from that run
        self.assertRun(run_runner(write_manifest(wd, runs)), 0)
        s = summary(sessions(wd)[-1])["R1C1"]
        (wd / "Rainfall_Data_2.txt").write_text((wd / "Rainfall_Data_1.txt").read_text())
        p = run_runner(write_manifest(wd, [{"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}]), "-ValidateOnly")
        self.assertRun(p, 0)
        de = json.loads((sessions(wd)[-1] / "preflight_report.json").read_text())["disk_estimate"]
        self.assertIn("previous run R1C1", de["bytes_per_row_source"])
        self.assertAlmostEqual(de["bytes_per_row"], int(s["total_output_bytes"]) / (5 * 400), places=3)


VALIDATOR_HELPER = HERE / "validate_table.ps1"


def run_validator(spec: dict, root: Path) -> dict:
    """Run the runner's compiled row validator (CityCatTableValidator.cs) through tests/validate_table.ps1."""
    sp = root / f"spec_{time.monotonic_ns()}.json"
    sp.write_text(json.dumps(spec))
    cmd = [PWSH, "-NoProfile", "-NonInteractive"] + (["-ExecutionPolicy", "Bypass"] if IS_WINDOWS_PS else []) + [
        "-File", str(VALIDATOR_HELPER), "-Spec", str(sp)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    return json.loads(p.stdout)


def rsl_text(rows: list[str], t: float = 0.0) -> str:
    return f"XCen YCen Depth Vx Vy T_{t:.3f}_sec\r\n" + "".join(r + "\r\n" for r in rows)


GRID4 = {"ncols": 4, "nrows": 4, "xllcorner": 0, "yllcorner": 0, "cellsize": 5, "tolerance": 0.001}


@unittest.skipUnless(PWSH, "PowerShell (pwsh or powershell.exe) not available")
class TestTableValidator(unittest.TestCase):
    """EX-CR01: the compiled row validator used by full validation."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def files(self, texts: dict[str, str]) -> list[dict]:
        out = []
        for name, text in texts.items():
            f = self.root / name
            f.write_bytes(text.encode("utf-8"))
            out.append({"path": str(f), "max_depth": name.endswith(".csv")})
        return out

    def test_nonfinite_tokens_and_overflow(self):
        toks = ["nan", "NaN", "inf", "-Inf", "infinity", "Infinity", "1.#IND", "1.#QNAN", "1.#INF", "-1.#IND",
                "-nan(ind)", "\u221e", "-\u221e", "1e400", "-1E400"]
        texts = {f"t{i}.rsl": rsl_text(["2.500 2.500 0.1 0 0", f"7.500 2.500 {t} 0 0", "12.500 2.500 0.1 0 0"])
                 for i, t in enumerate(toks)}
        res = run_validator({"grid": GRID4, "negative_depth_tolerance": 0, "files": self.files(texts)}, self.root)["results"]
        for t, r in zip(toks, res):
            with self.subTest(token=t):
                self.assertEqual((r["nonfinite_rows"], r["malformed_rows"], r["first_nonfinite_line"], r["data_rows"]), (1, 0, 3, 3))

    def test_malformed_rows(self):
        bad = {"four_fields": "7.500 2.500 0.1 0", "six_fields": "7.500 2.500 0.1 0 0 0", "word": "7.500 2.500 abc 0 0",
               "underscore": "7.500 2.500 1_0 0 0", "hex": "7.500 2.500 0x1 0 0", "two_dots": "7.500 2.500 1.2.3 0 0",
               "comma_decimal": "7.500 2.500 0,1 0 0", "bare_exponent": "7.500 2.500 1e 0 0"}
        texts = {f"{k}.rsl": rsl_text(["2.500 2.500 0.1 0 0", "2.500 7.500 0.1 0 0", v, "12.500 2.500 0.1 0 0"]) for k, v in bad.items()}
        texts["md_bad.csv"] = "XCen,YCen,Depth\r\n2.500,2.500,0.1\r\n7.500,2.500\r\n12.500,,0.1\r\n"
        res = run_validator({"grid": GRID4, "negative_depth_tolerance": 0, "files": self.files(texts)}, self.root)["results"]
        for (k, _), r in zip(list(bad.items()), res):
            with self.subTest(case=k):
                self.assertEqual((r["malformed_rows"], r["first_malformed_line"], r["data_rows"]), (1, 4, 4))
        self.assertEqual((res[-1]["malformed_rows"], res[-1]["first_malformed_line"]), (2, 3))

    def test_negative_depth_tolerance(self):
        texts = {"a.rsl": rsl_text(["2.500 2.500 -0.0005 0 0", "7.500 2.500 -0.002 0 0", "12.500 2.500 -0.000 0 0"])}
        f = self.files(texts)
        r0 = run_validator({"grid": GRID4, "negative_depth_tolerance": 0, "files": f}, self.root)["results"][0]
        r1 = run_validator({"grid": GRID4, "negative_depth_tolerance": 0.001, "files": f}, self.root)["results"][0]
        self.assertEqual((r0["negative_depth_rows"], r0["first_negative_depth_line"]), (2, 2))  # -0.000 is not negative
        self.assertEqual((r1["negative_depth_rows"], r1["first_negative_depth_line"]), (1, 3))

    def test_coordinates_grid_extent_duplicates_and_order(self):
        good = ["2.500 2.500 0 0 0", "7.500 2.500 0 0 0", "2.500 7.500 0 0 0"]
        texts = {
            "t0.rsl": rsl_text(good),
            "reordered.rsl": rsl_text([good[1], good[0], good[2]]),
            "off_grid.rsl": rsl_text(good[:2] + ["2.500 7.600 0 0 0"]),
            "outside.rsl": rsl_text(good[:2] + ["22.500 2.500 0 0 0"]),
            "below.rsl": rsl_text(good[:2] + ["2.500 -2.500 0 0 0"]),
            "duplicate.rsl": rsl_text(good + ["7.500 2.500 0.1 0 0"]),
            "within_tol.rsl": rsl_text(["2.5004 2.4996 0 0 0", good[1], good[2]]),
            "md_other_set.csv": "XCen,YCen,Depth\r\n2.500,2.500,0\r\n7.500,2.500,0\r\n7.500,7.500,0\r\n",
        }
        res = {Path(r["path"]).name: r for r in run_validator({"grid": GRID4, "negative_depth_tolerance": 0,
                                                              "files": self.files(texts)}, self.root)["results"]}
        t0 = res["t0.rsl"]
        self.assertEqual(sum(t0[k] for k in ("malformed_rows", "off_grid_rows", "outside_extent_rows", "duplicate_rows")), 0)
        self.assertNotEqual(res["reordered.rsl"]["coordinate_sha256"], t0["coordinate_sha256"])  # order matters
        self.assertTrue(res["reordered.rsl"]["same_cells_as_first"])                           # same cells
        self.assertEqual((res["off_grid.rsl"]["off_grid_rows"], res["off_grid.rsl"]["first_off_grid_line"]), (1, 4))
        self.assertEqual((res["outside.rsl"]["outside_extent_rows"], res["outside.rsl"]["first_outside_extent_line"]), (1, 4))
        self.assertEqual(res["below.rsl"]["outside_extent_rows"], 1)
        self.assertEqual((res["duplicate.rsl"]["duplicate_rows"], res["duplicate.rsl"]["first_duplicate_line"]), (1, 5))
        self.assertEqual(res["within_tol.rsl"]["coordinate_sha256"], t0["coordinate_sha256"])  # cell index, not text
        self.assertFalse(res["md_other_set.csv"]["same_cells_as_first"])

    def test_large_file_bounded_memory_and_throughput(self):
        """>= 200 MB synthetic RSL: memory stays at the PowerShell baseline, throughput is reported."""
        nc, nr = 2500, 2100
        big = self.root / "big.rsl"
        with open(big, "w", newline="") as fh:
            fh.write("XCen YCen Depth Vx Vy T_0.000_sec\r\n")
            for i in range(nc):
                x = f"{446000 + i + 0.5:.3f}"
                fh.write("".join(f"{x} {129000 + j + 0.5:.3f} 0.010 0.000 0.000\r\n" for j in range(nr)))
        size = big.stat().st_size
        self.assertGreaterEqual(size, 200 * 1024 * 1024)
        grid = {"ncols": nc, "nrows": nr, "xllcorner": 446000, "yllcorner": 129000, "cellsize": 1, "tolerance": 0.001}
        small = self.files({"small.rsl": rsl_text(["446000.500 129000.500 0 0 0"])})
        base = run_validator({"grid": grid, "negative_depth_tolerance": 0, "files": small}, self.root)
        out = run_validator({"grid": grid, "negative_depth_tolerance": 0, "files": [{"path": str(big), "max_depth": False}]}, self.root)
        r = out["results"][0]
        self.assertEqual((r["data_rows"], r["malformed_rows"], r["duplicate_rows"], r["off_grid_rows"]), (nc * nr, 0, 0, 0))
        growth = out["peak_working_set_bytes"] - base["peak_working_set_bytes"]
        print(f"\n[EX-CR01] full validation of {size / 2**20:.0f} MB, {nc * nr} rows: {r['seconds']:.2f} s, "
              f"{r['mb_per_s']:.0f} MB/s; peak working set {out['peak_working_set_bytes'] / 2**20:.0f} MiB "
              f"(baseline {base['peak_working_set_bytes'] / 2**20:.0f} MiB, PowerShell {out['powershell']})")
        self.assertLess(growth, 64 * 2**20, "memory must not grow with the file size")
        self.assertGreater(r["mb_per_s"], 5.0)


class TestFullValidation(RunnerTestCase):
    """EX-CR01: every row of every output is validated at rsl_validation_level full."""

    def fresh(self) -> Path:
        self._n = getattr(self, "_n", 0) + 1
        d = self.root / f"case{self._n}"
        d.mkdir()
        return d

    def run_one(self, behaviour: dict, code: int, **over) -> tuple[dict, list[dict], dict]:
        wd = make_workdir(self.fresh(), rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": behaviour}, **over)
        p = run_runner(m)
        self.assertRun(p, code)
        sd = sessions(wd)[-1]
        meta = json.loads((sd / "runs" / "R1C1" / "run_metadata.json").read_text())
        return summary(sd)["R1C1"], [r for r in read_csv(sd / "rsl_validation.csv")], meta

    def test_clean_run_records_full_checks(self):
        s, val, meta = self.run_one({}, 0)
        self.assertEqual((s["run_status"], s["hydro_qc_status"], s["max_depth_status"]), ("completed_validated", "pass", "valid"))
        self.assertTrue(all(v["malformed_rows"] == "0" and v["duplicate_coordinate_rows"] == "0" for v in val))
        self.assertEqual({v["coordinate_sha256"] for v in val}.__len__(), 1)
        self.assertEqual([v["coordinates_match_reference"] for v in val], ["true"] * 4)
        self.assertGreater(float(s["validation_mb_per_s"]), 0)
        self.assertGreaterEqual(float(s["qc_duration_s"]), 0)

    def test_malformed_interior_rows(self):
        s, val, _ = self.run_one({"row_overrides": {"2": {"150": "446342.500 129217.500 0.010 0.000",
                                                          "151": "446342.500 129222.500 abc 0.000 0.000"}}}, 1)
        self.assertEqual(s["run_status"], "completed_outputs_invalid")
        self.assertEqual(s["invalid_output_indices"], "2")
        v2 = [v for v in val if v["output_index"] == "2"][0]
        self.assertEqual((v2["malformed_rows"], v2["first_problem_line"]), ("2", "152"))
        self.assertIn("first at line 152", v2["errors"])

    def test_interior_nonfinite_and_overflow(self):
        for tok in ("1.#INF", "1e400"):
            with self.subTest(token=tok):
                s, val, _ = self.run_one({"row_overrides": {"1": {"200": f"446392.500 129217.500 {tok} 0.000 0.000"}}}, 1)
                self.assertEqual((s["run_status"], s["hydro_qc_status"], s["nonfinite_output_indices"]),
                                 ("completed_qc_failed", "fail_nonfinite_values", "1"))

    def test_negative_depth_beyond_and_within_tolerance(self):
        beh = {"row_overrides": {"3": {"10": "446342.500 129267.500 -0.0005 0.000 0.000"}}}
        s, _, _ = self.run_one(beh, 1)
        self.assertEqual((s["run_status"], s["hydro_qc_status"], s["negative_depth_output_indices"]),
                         ("completed_qc_failed", "fail_negative_depth", "3"))
        s, _, _ = self.run_one(beh, 0, validation={"negative_depth_tolerance_m": 0.001})
        self.assertEqual((s["run_status"], s["hydro_qc_status"]), ("completed_validated", "pass"))

    def test_coordinates_off_grid_outside_duplicate_and_reordered(self):
        cases = {
            "off_grid": ({"1": {"5": "446342.700 129242.500 0.001 0.000 0.000"}}, "not on a DEM cell centre"),
            "outside": ({"1": {"5": "446442.500 129242.500 0.001 0.000 0.000"}}, "outside the DEM extent"),
            "duplicate": ({"1": {"5": "446342.500 129217.500 0.001 0.000 0.000"}}, "duplicate coordinate"),
            "reordered": ({"2": {"0": "446342.500 129222.500 0.002 0.000 0.000", "1": "446342.500 129217.500 0.002 0.000 0.000"}},
                          "differs from T0"),
        }
        for name, (ov, needle) in cases.items():
            with self.subTest(case=name):
                s, val, _ = self.run_one({"row_overrides": ov}, 1)
                bad = [v for v in val if v["valid"] == "false"]
                self.assertEqual(s["run_status"], "completed_outputs_invalid")
                self.assertEqual(len(bad), 1)
                self.assertIn(needle, bad[0]["errors"])

    def test_max_depth_missing_malformed_inconsistent(self):
        cases = {
            "missing": ({"max_depth_skip": True}, "missing", "max-depth file missing"),
            "malformed": ({"row_overrides": {"max_depth": {"7": "446342.500,129252.500"}}}, "invalid", "malformed"),
            "fewer_rows": ({"max_depth_rows": 399}, "invalid", "differ from RSL rows 400"),
            "other_cell": ({"row_overrides": {"max_depth": {"0": "446347.500,129217.500,0.01"}}}, "invalid", "duplicate"),
        }
        for name, (beh, status, needle) in cases.items():
            with self.subTest(case=name):
                s, _, meta = self.run_one(beh, 1)
                self.assertEqual((s["run_status"], s["output_status"], s["max_depth_status"]),
                                 ("completed_outputs_invalid", "invalid", status))
                self.assertIn("max_depth", s["invalid_output_indices"])
                self.assertIn(needle, s["message"])

    def test_expected_active_cells(self):
        s, val, _ = self.run_one({}, 1, validation={"expected_active_cells": 399})
        self.assertEqual(s["run_status"], "completed_outputs_invalid")
        self.assertEqual([v["active_cells_ok"] for v in val], ["false"] * 4)
        wd = make_workdir(self.fresh(), rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none", "expected_active_cells": 400}],
                           validation={"expected_active_cells": 399})
        self.assertRun(run_runner(m), 0)  # the per-run value overrides the global one

    def test_duplicate_and_unexpected_indices(self):
        s, _, _ = self.run_one({"duplicate_index": 2}, 1)
        self.assertEqual(s["run_status"], "completed_outputs_invalid")
        self.assertIn("duplicate output indices: 2", s["message"])
        s, _, _ = self.run_one({"outputs_to_write": 5}, 1)
        self.assertEqual((s["run_status"], s["output_status"]), ("completed_outputs_invalid", "invalid"))
        self.assertIn("unexpected output indices: 4", s["message"])

    def test_full_validation_needs_dem(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], inputs={"dem": None})
        p = run_runner(m, "-ValidateOnly")
        self.assertRun(p, 2)
        self.assertIn("full validation needs the DEM header", p.stdout)

    @unittest.skipIf(os.name == "nt", "POSIX signals")
    def test_interrupted_run_is_quick_only(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}],
                           {"default": {"outputs_to_write": 2, "hang_after_outputs_seconds": 60}})
        proc = subprocess.Popen(pwsh_cmd(m), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 40
        out_dir = wd / "R1C1_SurfaceMaps"
        while time.monotonic() < deadline and len(list(out_dir.glob("*.rsl")) if out_dir.exists() else []) < 2:
            time.sleep(0.2)
        time.sleep(0.5)
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=60)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(proc.returncode, 3, out)
        self.assertEqual((s["run_status"], s["validation_level"], s["hydro_qc_status"]),
                         ("interrupted", "interrupted_quick_only", "interrupted_quick_only"))


def parse_dotnet_utc(text: str) -> datetime:
    """.NET round-trip ('o') time -> aware UTC datetime (7 fraction digits and
    'Z' are not accepted by datetime.fromisoformat before Python 3.11)."""
    m = re.match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)?$", text)
    assert m, f"not a .NET round-trip time: {text!r}"
    dt = datetime.fromisoformat(m.group(1) + "." + (m.group(2) or "0")[:6].ljust(6, "0") + (
        "+00:00" if m.group(3) in (None, "Z") else m.group(3)))
    return dt.astimezone(timezone.utc)


def tree_state(d: Path) -> dict:
    """name -> (size, mtime_ns, bytes) of every file below d."""
    return {str(p.relative_to(d)): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
            for p in sorted(d.rglob("*")) if p.is_file()}


class TestExistingOutputs(RunnerTestCase):
    """EX-CR06: an existing output file is not proof of a completed simulation."""

    def one_run(self, wd: Path, **over) -> Path:
        return write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], **over)

    def test_existing_incomplete_outputs_blocked_and_untouched(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        out = wd / "R1C1_SurfaceMaps"
        out.mkdir()
        (out / "R1_C1_T0_0min.rsl").write_text("XCen YCen Depth Vx Vy T_0.000_sec\r\n")
        (out / "R1_C1_T1_5min.rsl").write_text("XCen YCen Depth Vx Vy T_300.000_sec\r\n1 2 0.1 0 0\r\n")
        before = tree_state(out)
        p = run_runner(self.one_run(wd))
        self.assertRun(p, 1)
        sd = sessions(wd)[-1]
        s = summary(sd)["R1C1"]
        self.assertEqual(s["run_status"], "blocked_existing_unverified_outputs")
        self.assertEqual(s["execution_status"], "not_launched")
        self.assertIn("2 existing output file(s) (2 RSL, 0 max-depth)", s["message"])
        self.assertEqual(tree_state(out), before)
        self.assertFalse((wd / "CityCat_Log.txt").exists(), "CityCAT must not have been launched")
        self.assertEqual(json.loads((sd / "session_metadata.json").read_text())["status"], "completed_with_failures")

    def test_previously_validated_outputs_skipped(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = self.one_run(wd)
        self.assertRun(run_runner(m), 0)
        reg = read_csv(wd / "citycat_runner_logs" / "run_registry.csv")[0]
        self.assertEqual(reg["run_status"], "completed_validated")
        self.assertEqual(len(reg["executable_sha256"]), 64)
        self.assertEqual(len(reg["output_fingerprint"]), 64)
        self.assertEqual(reg["output_file_count"], "5")
        self.assertEqual(len(reg["inputs_sha256"]), 64)
        self.assertEqual((reg["validation_level"], reg["hydro_qc_status"]), ("full", "pass"))
        before = tree_state(wd / "R1C1_SurfaceMaps")
        self.assertRun(run_runner(m), 0)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "skipped_previously_validated")
        self.assertIn("validated in session", s["message"])
        self.assertEqual(tree_state(wd / "R1C1_SurfaceMaps"), before)

    def test_validated_outputs_changed_afterwards_are_blocked(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = self.one_run(wd)
        self.assertRun(run_runner(m), 0)
        with open(wd / "R1C1_SurfaceMaps" / "R1_C1_T3_15min.rsl", "a", newline="") as fh:
            fh.write("1 2 0.1 0 0\r\n")
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "blocked_existing_unverified_outputs")
        self.assertIn("output files changed since validation", s["message"])

    def test_validated_outputs_with_changed_config_are_blocked(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = self.one_run(wd)
        self.assertRun(run_runner(m), 0)
        cfg = wd / "CityCat_Config_1.txt"
        cfg.write_text(cfg.read_text().replace(">0.001</InitialDt>", ">0.002</InitialDt>"))
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "blocked_existing_unverified_outputs")
        self.assertIn("config SHA-256 differs", s["message"])

    def test_failed_run_outputs_block_rerun(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}], {"default": {"exit_code": 3, "outputs_to_write": 2}})
        self.assertRun(run_runner(m), 1)
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "blocked_existing_unverified_outputs")
        self.assertIn("no completed_validated entry", s["message"])

    def test_preexisting_max_depth_file_detected(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        md = wd / "R1_C1_max_depth.csv"
        md.write_text("XCen,YCen,Depth\r\n1,2,0.1\r\n")
        before = tree_state(wd)[md.name]
        m = self.one_run(wd)
        p = run_runner(m, "-ValidateOnly")
        self.assertRun(p, 1)
        rep = json.loads((sessions(wd)[-1] / "preflight_report.json").read_text())
        ex = rep["runs"][0]["existing_outputs"]
        self.assertEqual((ex["state"], ex["max_depth_files"], ex["rsl_files"]), ("unverified", 1, 0))
        self.assertEqual(rep["status"], "preflight_passed_runs_blocked")
        self.assertRun(run_runner(m), 1)
        self.assertEqual(summary(sessions(wd)[-1])["R1C1"]["run_status"], "blocked_existing_unverified_outputs")
        self.assertEqual(tree_state(wd)[md.name], before)

    def test_validate_only_reports_skip_and_block(self):
        wd = make_workdir(self.root, rainfalls=(1, 2))
        self.assertRun(run_runner(self.one_run(wd)), 0)
        (wd / "R2C1_SurfaceMaps").mkdir()
        (wd / "R2C1_SurfaceMaps" / "R2_C1_T0_0min.rsl").write_text("XCen YCen Depth Vx Vy T_0.000_sec\r\n")
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
                                {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"}])
        p = run_runner(m, "-ValidateOnly")
        self.assertRun(p, 1)
        self.assertIn("will be skipped (skipped_previously_validated)", p.stdout)
        self.assertIn("will be BLOCKED (blocked_existing_unverified_outputs)", p.stdout)
        rep = json.loads((sessions(wd)[-1] / "preflight_report.json").read_text())
        self.assertEqual(rep["runs_to_skip_previously_validated"], ["R1C1"])
        self.assertEqual(rep["runs_blocked_existing_unverified_outputs"], ["R2C1"])
        self.assertEqual([r["existing_outputs"]["state"] for r in rep["runs"]], ["previously_validated", "unverified"])

    # -- Round 1.1: registry must match all declared inputs and a full validation
    def assert_blocked_after_change(self, wd: Path, m: Path, needle: str) -> None:
        before = tree_state(wd / "R1C1_SurfaceMaps")
        p = run_runner(m)
        self.assertRun(p, 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual(s["run_status"], "blocked_existing_unverified_outputs")
        self.assertEqual(s["execution_status"], "not_launched")
        self.assertIn(needle, s["message"])
        self.assertEqual(tree_state(wd / "R1C1_SurfaceMaps"), before)

    def test_r11_changed_dem_blocks_skip(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = self.one_run(wd)
        self.assertRun(run_runner(m), 0)
        dem = wd / "Domain_DEM.asc"
        dem.write_text(dem.read_text().replace("10.000", "10.500", 1))
        self.assert_blocked_after_change(wd, m, "combined input SHA-256 differs")

    def test_r11_changed_green_areas_blocks_skip(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = self.one_run(wd)
        self.assertRun(run_runner(m), 0)
        (wd / "GreenAreas.txt").write_text("1\n4 0 0 0 5 5 5 5 0\n")
        self.assert_blocked_after_change(wd, m, "combined input SHA-256 differs")

    def test_r11_input_hashes_unavailable_never_skip(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        self.assertRun(run_runner(self.one_run(wd)), 0)
        m = self.one_run(wd, hash_inputs=False)
        p = run_runner(m, "-ValidateOnly")
        self.assertRun(p, 1)
        self.assertIn("combined input SHA-256 unavailable (hash_inputs is false", p.stdout)
        self.assert_blocked_after_change(wd, m, "combined input SHA-256 unavailable")
        # a run validated without input hashes is recorded with an empty
        # inputs_sha256 and cannot be skipped later either
        root2 = self.root / "second"
        root2.mkdir()
        wd2 = make_workdir(root2, rainfalls=(1,))
        m2 = self.one_run(wd2, hash_inputs=False)
        self.assertRun(run_runner(m2), 0)
        reg = read_csv(wd2 / "citycat_runner_logs" / "run_registry.csv")
        self.assertEqual((reg[-1]["run_status"], reg[-1]["inputs_sha256"]), ("completed_validated", ""))
        self.assert_blocked_after_change(wd2, m2, "combined input SHA-256 unavailable")

    def test_r21_autodetected_inputs_in_registry_fingerprint(self):
        """Round 2.1: FrictionCoeffs.txt / Spatial_GreenAreas.txt are part of inputs_sha256 (any mesh_mode)."""
        friction = "1\n0.03 4 0 0 0 5 5 5 5 0\n"
        cases = {
            "unchanged": (lambda w: None, None),
            "friction_added": (lambda w: (w / "FrictionCoeffs.txt").write_text(friction), "combined input SHA-256 differs"),
            "spatial_green_added": (lambda w: (w / "Spatial_GreenAreas.txt").write_text("1\n"), "combined input SHA-256 differs"),
        }
        for name, (change, needle) in cases.items():
            with self.subTest(case=name):
                d = self.root / name
                d.mkdir()
                wd = make_workdir(d, rainfalls=(1,))
                m = self.one_run(wd)
                self.assertRun(run_runner(m), 0)
                change(wd)
                if needle is None:
                    self.assertRun(run_runner(m), 0)
                    self.assertEqual(summary(sessions(wd)[-1])["R1C1"]["run_status"], "skipped_previously_validated")
                else:
                    self.assert_blocked_after_change(wd, m, needle)
        # mesh created with the friction file present: modifying or removing it blocks the skip
        for name in ("friction_modified", "friction_removed"):
            with self.subTest(case=name):
                d = self.root / name
                d.mkdir()
                wd = make_workdir(d, rainfalls=(1,))
                (wd / "FrictionCoeffs.txt").write_text(friction)
                m = self.one_run(wd)
                self.assertRun(run_runner(m), 0)
                smeta = json.loads((sessions(wd)[-1] / "session_metadata.json").read_text())
                self.assertTrue(smeta["mesh_inputs"]["friction_coeffs"].startswith("sha256:"))  # computed for a mesh_mode none run
                if name == "friction_modified":
                    (wd / "FrictionCoeffs.txt").write_text(friction.replace("0.03", "0.05"))
                else:
                    (wd / "FrictionCoeffs.txt").unlink()
                self.assert_blocked_after_change(wd, m, "combined input SHA-256 differs")

    def test_r21_v1_registry_entries_no_longer_match(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        m = self.one_run(wd)
        self.assertRun(run_runner(m), 0)
        reg = wd / "citycat_runner_logs" / "run_registry.csv"
        rows = read_csv(reg)
        rows[0]["inputs_sha256"] = "0" * 64  # an entry written with the v1 input-set hash
        with open(reg, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\r\n")
            w.writeheader()
            w.writerows(rows)
        self.assert_blocked_after_change(wd, m, "combined input SHA-256 differs")

    def test_r11_quick_validation_does_not_qualify_for_skip(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        self.assertRun(run_runner(self.one_run(wd, rsl_validation_level="quick")), 0)
        reg = read_csv(wd / "citycat_runner_logs" / "run_registry.csv")[0]
        # EX-CR01: a quick-validated run is completed_quick_validated (was completed_validated in Round 1.1)
        self.assertEqual((reg["run_status"], reg["validation_level"], reg["hydro_qc_status"]),
                         ("completed_quick_validated", "quick", "pass_sampled_rows_only"))
        # EX-CR01: the quick run is no longer completed_validated, so there is no candidate entry at all
        self.assert_blocked_after_change(wd, self.one_run(wd), "no completed_validated entry")

    def test_old_registry_schema_rejected_in_preflight(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        logs = wd / "citycat_runner_logs"
        logs.mkdir()
        (logs / "run_registry.csv").write_text("recorded_utc,session_id,experiment_id,run_id,rainfall_id,config_id,run_status,output_directory\r\n")
        p = run_runner(self.one_run(wd))
        self.assertRun(p, 2)
        self.assertIn("run_registry.csv has a different column layout", p.stdout)


class TestRunnerOverhead(RunnerTestCase):
    """EX-CR05: runner overhead timed separately from the CityCAT process."""

    def test_overhead_columns_and_passthrough(self):
        wd = make_workdir(self.root, rainfalls=(1, 2, 3))
        dest = self.root / "backup"
        dest.mkdir()
        m = write_manifest(wd, [
            {"rainfall_id": 1, "config_id": 1, "mesh_mode": "create"},
            {"rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse"},
            {"rainfall_id": 3, "config_id": 1, "mesh_mode": "none"},
        ], backup={"enabled": True, "destination": str(dest)})
        self.assertRun(run_runner(m), 0)
        sd = sessions(wd)[-1]
        s = summary(sd)
        for rid in s:
            self.assertGreater(float(s[rid]["qc_duration_s"]), 0, rid)
            self.assertGreater(float(s[rid]["backup_duration_s"]), 0, rid)
            self.assertIn("launch to process exit", s[rid]["wall_clock_source"])
        self.assertGreater(float(s["R1C1"]["mesh_bookkeeping_s"]), 0)
        self.assertGreater(float(s["R2C1"]["mesh_bookkeeping_s"]), 0)
        # EX-CR03: a no-flag run now verifies the recorded mesh files before and after
        # the run, so its mesh bookkeeping time is no longer empty (it was in Round 1).
        self.assertGreater(float(s["R3C1"]["mesh_bookkeeping_s"]), 0)
        self.assertEqual(s["R3C1"]["mesh_status"], "recorded_mesh_unchanged")
        inv = read_csv(sd / "output_inventory.csv")
        self.assertEqual({r["origin"] for r in inv}, {"created_during_run"})
        acp.analyse_session(sd)
        perf = {r["run_id"]: r for r in read_csv(sd / "analysis" / "performance_summary.csv")}
        self.assertEqual(perf["R1C1"]["qc_duration_s"], f"{float(s['R1C1']['qc_duration_s']):.3f}".rstrip("0").rstrip("."))
        self.assertEqual(perf["R1C1"]["timing_qc_status"], "ok")
        self.assertIn("qc_duration_s=exact_stopwatch", perf["R1C1"]["timing_provenance"])

    def test_blocked_run_without_backup_has_no_overhead_values(self):
        wd = make_workdir(self.root, rainfalls=(1,))
        (wd / "R1_C1_T0_0min.rsl").write_text("XCen YCen Depth Vx Vy T_0.000_sec\r\n")
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])
        self.assertRun(run_runner(m), 1)
        s = summary(sessions(wd)[-1])["R1C1"]
        self.assertEqual((s["qc_duration_s"], s["backup_duration_s"], s["wall_clock_s"]), ("", "", ""))


class TestSchemaConsistency(RunnerTestCase):
    def test_summary_schema_identical_for_all_statuses(self):
        wd = make_workdir(self.root, rainfalls=(1, 2, 3))
        m = write_manifest(wd, [
            {"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"},
            {"rainfall_id": 2, "config_id": 1, "mesh_mode": "none"},
            {"rainfall_id": 3, "config_id": 1, "mesh_mode": "none"},
        ], {"R2": {"exit_code": 4}}, on_failure="continue")
        self.assertRun(run_runner(m), 1)
        m = write_manifest(wd, [{"rainfall_id": 1, "config_id": 1, "mesh_mode": "none"}])
        self.assertRun(run_runner(m), 0)  # skipped
        h = [header(sd / "simulation_summary.csv") for sd in sessions(wd)]
        self.assertEqual(h[0], h[1])
        for sd in sessions(wd):
            with open(sd / "simulation_summary.csv", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertTrue(all(len(r) == len(rows[0]) for r in rows))
        for name in ("resource_monitoring.csv", "output_inventory.csv", "rsl_validation.csv", "output_observations.csv"):
            self.assertTrue(header(sessions(wd)[0] / name))


if __name__ == "__main__":
    unittest.main()
