"""Tests for analyse_citycat_performance.py (synthetic fixtures only).

Run from the repository root:

    python -m unittest discover -s CityCAT/execution/tests -v
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXECUTION = HERE.parent
LOGS = HERE / "fixtures" / "logs"
sys.path.insert(0, str(EXECUTION))

import analyse_citycat_performance as acp  # noqa: E402


def run_log(name: str, **kw) -> tuple[dict, list[dict], dict]:
    text = (LOGS / name).read_text()
    freq = kw.pop("frequency", 300.0)
    runtime = kw.pop("runtime", None)
    expected = [(k, k * freq) for k in range(int(runtime // freq) + 1)] if runtime else []
    ctx = acp.RunContext(session_id="S", run_id="R", rainfall_id=kw.pop("r", 1), config_id=kw.pop("c", 1),
                         frequency_s=freq, runtime_s=runtime, expected=expected, **kw)
    return acp.analyse_run(ctx, text)


def header(path: Path) -> list[str]:
    with open(path, newline="") as fh:
        return next(csv.reader(fh))


class TestLogParsing(unittest.TestCase):
    def test_prompt_example_phases(self):
        init, rows, perf = run_log("prompt_example.log", runtime=300)
        self.assertEqual(init["mesh_phase_s"], 1504.0)             # 14:19:39 -> 14:44:43
        self.assertEqual(init["remove_excess_cells_s"], 43.0)      # 14:31:17 -> 14:32:00
        self.assertEqual(init["building_cell_removal_s"], 7.0)
        self.assertEqual(init["green_area_location_s"], 754.0)
        self.assertEqual(init["raster_finalisation_s"], 2.0)
        self.assertEqual(init["solution_setup_s"], 80.0)           # time-only lines get the date
        self.assertEqual(init["pre_first_output_s"], 0.0)
        self.assertEqual(init["initialization_from_log_only_s"], 1584.0)
        self.assertIsNone(init["initialization_total_s"])          # no runner launch time
        self.assertEqual(rows[1]["output_interval_wallclock_s"], 2134.0)
        self.assertEqual(init["missing_events"], [])
        self.assertEqual(perf["logged_outputs"], 2)

    def test_launch_time_floored_to_log_resolution(self):
        init, _, _ = run_log("prompt_example.log", runtime=300, launch_local=datetime(2026, 12, 19, 14, 19, 30, 900000))
        self.assertEqual(init["input_reading_s"], 9.0)
        self.assertEqual(init["initialization_total_s"], 1593.0)

    def test_midnight_rollover_full_dates(self):
        init, rows, perf = run_log("midnight_rollover_full_dates.log", runtime=600)
        self.assertEqual(rows[1]["output_interval_wallclock_s"], 300.0)
        self.assertEqual(rows[2]["output_interval_wallclock_s"], 315.0)
        self.assertFalse(any(f.startswith("non_monotonic") for f in perf["flags"]))

    def test_midnight_rollover_time_only(self):
        init, rows, perf = run_log("midnight_rollover_time_only.log", runtime=300)
        self.assertEqual(init["solution_setup_s"], 80.0)
        self.assertEqual(init["t_simulation_solution_created"], datetime(2026, 12, 20, 0, 1, 10))
        self.assertTrue(any(f.startswith("date_rollover_inferred") for f in perf["flags"]))
        self.assertEqual(init["pre_first_output_s"], 0.0)

    def test_incomplete_run(self):
        init, rows, perf = run_log("incomplete_run.log", runtime=7200)
        self.assertEqual(len(rows), 25)
        self.assertEqual([r["status"] for r in rows[:3]], ["logged"] * 3)
        self.assertTrue(all(r["status"] == "not_in_log" for r in rows[3:]))
        self.assertIn("outputs_missing_in_log:22", perf["flags"])
        self.assertEqual(perf["logged_outputs"], 3)
        self.assertEqual(perf["output_phase_s"], 128.0)

    def test_missing_entries(self):
        init, rows, perf = run_log("missing_entries.log", runtime=600)
        self.assertIsNone(init["solution_setup_s"])
        self.assertIn("create_simulation_solution", init["missing_events"])
        self.assertIn("locate_green_areas", init["missing_events"])
        self.assertEqual(rows[1]["status"], "not_in_log")
        self.assertNotIn("output_interval_wallclock_s", rows[2])  # no interval across a gap

    def test_invalid_timestamps(self):
        init, rows, perf = run_log("invalid_timestamps.log", runtime=300)
        self.assertIsNone(init["t_generating_raster"])
        self.assertIsNone(init["mesh_phase_s"])
        self.assertIsNone(init["solution_setup_s"])
        self.assertTrue(sum(f.startswith("invalid_timestamp") for f in perf["flags"]) >= 3)
        self.assertIsNone(rows[1]["log_write_start_local"])

    def test_non_monotonic_and_duplicate(self):
        _, rows, perf = run_log("non_monotonic.log", runtime=300)
        self.assertTrue(any(f.startswith("non_monotonic") for f in perf["flags"]))
        self.assertIn("duplicate_output_entry:R1_C1_T1_5min.rsl", perf["flags"])
        self.assertLess(rows[1]["output_interval_wallclock_s"], 0)

    def test_frequency_90s(self):
        init, rows, perf = run_log("frequency_90s.log", runtime=270, frequency=90.0, r=3, c=2)
        self.assertEqual([r["sim_time_s"] for r in rows], [0.0, 90.0, 180.0, 270.0])
        self.assertEqual(rows[1]["file_name"], "R3_C2_T1_1.5min.rsl")
        self.assertEqual(rows[3]["output_interval_wallclock_s"], 45.0)
        self.assertAlmostEqual(rows[3]["sim_seconds_per_wall_second"], 2.0)

    def test_frequency_60s(self):
        _, rows, _ = run_log("frequency_60s.log", runtime=120, frequency=60.0, c=3)
        self.assertEqual([r["output_interval_wallclock_s"] for r in rows[1:]], [10.0, 10.0])

    def test_stale_log_flagged(self):
        _, _, perf = run_log("stale_previous_day.log", runtime=300, launch_local=datetime(2026, 12, 19, 9, 0, 0))
        self.assertIn("log_predates_launch_possible_stale_log", perf["flags"])

    def test_other_run_files_flagged(self):
        _, _, perf = run_log("other_run_files.log", runtime=300)
        self.assertIn("log_run_mismatch:R7_C1_T0_0min.rsl", perf["flags"])

    def test_unrecognised_events_reported(self):
        init, _, _ = run_log("unrecognised_events.log", runtime=300, r=2, mesh_mode="reuse")
        self.assertEqual(init["unrecognised_timed_events"], ["Loading mesh@2026-12-19 10:00:00", "Mesh loaded@2026-12-19 10:00:04"])
        self.assertIsNone(init["mesh_phase_s"])
        self.assertEqual(init["mesh_phase_label"], "mesh_loading_or_regeneration")

    def test_write_and_solver_estimates(self):
        text = (LOGS / "incomplete_run.log").read_text()
        mt = {"R1_C1_T0_0min.rsl": datetime(2026, 12, 19, 10, 0, 14), "R1_C1_T1_5min.rsl": datetime(2026, 12, 19, 10, 1, 15)}
        ctx = acp.RunContext(session_id="S", run_id="R", rainfall_id=1, config_id=1, frequency_s=300, runtime_s=600,
                             expected=[(0, 0.0), (1, 300.0), (2, 600.0)], mtimes=mt)
        _, rows, perf = acp.analyse_run(ctx, text)
        self.assertEqual(rows[0]["write_duration_est_s"], 2.0)
        self.assertEqual(rows[1]["solver_and_overhead_est_s"], 58.0)   # 60 s interval - 2 s write of T0
        self.assertEqual(rows[2]["solver_and_overhead_est_s"], 65.0)   # 68 s - 3 s
        self.assertIn("estimate", rows[0]["write_duration_est_source"])
        self.assertEqual(perf["sum_write_est_s"], 5.0)

    def test_missing_log(self):
        ctx = acp.RunContext(session_id="S", run_id="R", expected=[(0, 0.0)])
        init, rows, perf = acp.analyse_run(ctx, None)
        self.assertIn("citycat_log_missing", perf["flags"])
        self.assertEqual(rows[0]["status"], "not_in_log")


class TestOutputsAndSchema(unittest.TestCase):
    def test_write_csv_rejects_unknown_columns(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                acp.write_csv(Path(td) / "x.csv", ["a"], [{"a": 1, "b": 2}])

    def test_log_cli_writes_all_tables_with_fixed_schema(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rc = acp.main(["log", "--log", str(LOGS / "incomplete_run.log"), "--runtime", "7200", "--frequency", "300",
                           "--launch-local", "2026-12-19T09:59:58", "--end-local", "2026-12-19T10:02:30", "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            self.assertEqual(header(out / "initialization_timings.csv"), acp.INIT_COLUMNS)
            self.assertEqual(header(out / "timestep_timings.csv"), acp.TIMESTEP_COLUMNS)
            self.assertEqual(header(out / "performance_summary.csv"), acp.PERF_COLUMNS)
            with open(out / "performance_summary.csv") as fh:
                p = next(csv.DictReader(fh))
            self.assertEqual(p["end_to_end_s"], "152")
            self.assertEqual(p["final_phase_s"], "10")

    def _make_session(self, root: Path) -> Path:
        sd = root / "sess"
        (sd / "runs" / "R1C1").mkdir(parents=True)
        (sd / "runs" / "R2C1").mkdir(parents=True)
        (sd / "session_metadata.json").write_text(json.dumps({"session_id": "SESS", "status": "interrupted", "host": {"hostname": "h"}}))
        cols = ["session_id", "run_id", "rainfall_id", "config_id", "mesh_mode", "run_status", "execution_status",
                "output_status", "hydro_qc_status", "exit_code", "launch_local", "end_local", "wall_clock_s",
                "wall_clock_source", "simulation_runtime_s", "output_frequency_s", "valid_outputs", "peak_working_set_bytes"]
        rows = [
            {"session_id": "SESS", "run_id": "R1C1", "rainfall_id": "1", "config_id": "1", "mesh_mode": "create",
             "run_status": "failed_exit_code", "execution_status": "failed_exit_code", "output_status": "incomplete",
             "hydro_qc_status": "not_evaluated", "exit_code": "3", "launch_local": "2026-12-19T09:59:58.5+00:00",
             "end_local": "2026-12-19T10:02:30.2+00:00", "wall_clock_s": "151.7", "wall_clock_source": "Stopwatch",
             "simulation_runtime_s": "7200", "output_frequency_s": "300", "valid_outputs": "3",
             "peak_working_set_bytes": str(71.318 * 1024**3)},
            {"session_id": "SESS", "run_id": "R3C1", "rainfall_id": "3", "config_id": "1", "mesh_mode": "reuse",
             "run_status": "blocked_mesh_incompatible", "execution_status": "not_launched", "output_status": "not_checked",
             "hydro_qc_status": "not_evaluated"},
        ]
        with open(sd / "simulation_summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, cols)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        (sd / "runs" / "R1C1" / "CityCat_Log.txt").write_text((LOGS / "incomplete_run.log").read_text())
        (sd / "runs" / "R1C1" / "run_metadata.json").write_text(json.dumps({
            "run_id": "R1C1", "utc_offset_minutes_at_launch": 0, "utc_offset_minutes_at_end": 0,
            "launch_local": "2026-12-19T09:59:58.5000000+00:00", "end_local": "2026-12-19T10:02:30.2000000+00:00",
            "expected_outputs": [{"index": k, "time_s": k * 300} for k in range(25)]}))
        # R2C1: runner killed while CityCAT was running -> no summary row
        (sd / "runs" / "R2C1" / "run_metadata.json").write_text(json.dumps({
            "run_id": "R2C1", "rainfall_id": 2, "config_id": 1, "mesh_mode": "reuse", "status": "running",
            "launch_local": "2026-12-19T10:03:00+00:00", "expected_outputs": [{"index": 0, "time_s": 0}]}))
        with open(sd / "output_inventory.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, ["session_id", "run_id", "file_name", "last_write_utc"])
            w.writeheader()
            w.writerow({"session_id": "SESS", "run_id": "R1C1", "file_name": "R1_C1_T0_0min.rsl", "last_write_utc": "2026-12-19T10:00:14.1234567Z"})
        return sd

    def test_session_analysis_reconciles_failed_blocked_and_interrupted_runs(self):
        with tempfile.TemporaryDirectory() as td:
            sd = self._make_session(Path(td))
            rep = acp.analyse_session(sd)
            out = sd / "analysis"
            for name, cols in (("initialization_timings.csv", acp.INIT_COLUMNS), ("timestep_timings.csv", acp.TIMESTEP_COLUMNS),
                               ("performance_summary.csv", acp.PERF_COLUMNS)):
                self.assertEqual(header(out / name), cols, name)
            with open(out / "performance_summary.csv") as fh:
                perf = {r["run_id"]: r for r in csv.DictReader(fh)}
            self.assertEqual(set(perf), {"R1C1", "R2C1", "R3C1"})
            self.assertEqual(perf["R1C1"]["run_status"], "failed_exit_code")
            self.assertEqual(perf["R1C1"]["exit_code"], "3")
            self.assertEqual(perf["R1C1"]["peak_working_set_gib"], "71.318")
            self.assertEqual(perf["R1C1"]["initialization_total_s"], "14")
            self.assertEqual(perf["R1C1"]["sim_seconds_per_wall_second_overall"], "")  # not a validated run
            self.assertEqual(perf["R2C1"]["run_status"], "incomplete_unknown_runner_terminated")
            self.assertIn("no_summary_row_reconstructed_from_metadata", perf["R2C1"]["flags"])
            self.assertEqual(perf["R3C1"]["run_status"], "blocked_mesh_incompatible")
            self.assertEqual(perf["R3C1"]["flags"], "not_launched")
            with open(out / "timestep_timings.csv") as fh:
                ts = [r for r in csv.DictReader(fh) if r["run_id"] == "R1C1"]
            self.assertEqual(ts[0]["write_duration_est_s"], "2.123")
            self.assertEqual(json.loads((out / "analysis_report.json").read_text())["session_status"], "interrupted")


class TestCompareOutputs(unittest.TestCase):
    def _write(self, d: Path, k: int, depth: str, rows: int = 3) -> None:
        d.mkdir(exist_ok=True)
        with open(d / f"R1_C1_T{k}_{k * 5}min.rsl", "w") as fh:
            fh.write(f"XCen YCen Depth Vx Vy T_{k * 300:.3f}_sec\r\n")
            for i in range(rows):
                fh.write(f"{i}.500 0.500 {depth} 0.000 0.000\r\n")

    def test_equal_and_different(self):
        with tempfile.TemporaryDirectory() as td:
            a, b, c = Path(td) / "a", Path(td) / "b", Path(td) / "c"
            for k in (0, 1):
                self._write(a, k, "0.010")
                self._write(b, k, "0.010")
                self._write(c, k, "0.012" if k else "0.010")
            self.assertEqual(acp.compare_outputs(a, b, 0.0, Path(td) / "ab.csv"), 0)
            self.assertEqual(acp.compare_outputs(a, c, 0.0, None), 1)
            self.assertEqual(acp.compare_outputs(a, c, 0.005, None), 0)
            self.assertEqual(header(Path(td) / "ab.csv"), acp.COMPARE_COLUMNS)

    def test_missing_file_and_row_count(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            self._write(a, 0, "0.010")
            self._write(a, 1, "0.010")
            self._write(b, 0, "0.010", rows=2)
            self.assertEqual(acp.compare_outputs(a, b, 0.0, None), 1)


if __name__ == "__main__":
    unittest.main()
