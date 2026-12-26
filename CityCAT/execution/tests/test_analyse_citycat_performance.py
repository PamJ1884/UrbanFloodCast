"""Tests for analyse_citycat_performance.py (synthetic fixtures only).

Run from the repository root:

    python -m unittest discover -s CityCAT/execution/tests -v
"""

from __future__ import annotations

import contextlib
import csv
import io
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
        # v01 published the negative interval (asserted < 0 here). EX-CR05:
        # non-monotonic or duplicated logs make the timings unreliable, so the
        # log-derived columns are now left empty and the reason kept in flags.
        _, rows, perf = run_log("non_monotonic.log", runtime=300)
        self.assertTrue(any(f.startswith("non_monotonic") for f in perf["flags"]))
        self.assertIn("duplicate_output_entry:R1_C1_T1_5min.rsl", perf["flags"])
        self.assertEqual(perf["timing_qc_status"], "unreliable")
        self.assertNotIn("output_interval_wallclock_s", rows[1])
        self.assertEqual(rows[1]["timing_qc_status"], "unreliable")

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


def write_rsl(d: Path, k: int, *, r: int = 1, depth: str = "0.010", cells: int = 3, freq: float = 300.0,
              header_t: float | None = None, minutes: str | None = None, rows: list[str] | None = None) -> Path:
    """One synthetic RSL file (CRLF, CityCAT header and naming)."""
    d.mkdir(parents=True, exist_ok=True)
    t = k * freq
    mins = minutes if minutes is not None else (f"{t / 60:g}")
    f = d / f"R{r}_C1_T{k}_{mins}min.rsl"
    with open(f, "w", newline="") as fh:
        fh.write(f"XCen YCen Depth Vx Vy T_{(t if header_t is None else header_t):.3f}_sec\r\n")
        if rows is None:
            rows = [f"{446342.5 + 5 * i:.3f} 129217.500 {depth} 0.000 0.000" for i in range(cells)]
        for line in rows:
            fh.write(line + "\r\n")
    return f


def write_max_depth(d: Path, r: int = 1, cells: int = 3, depth: str = "0.010", rows: list[str] | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"R{r}_C1_max_depth.csv"
    with open(f, "w", newline="") as fh:
        fh.write("XCen,YCen,Depth\r\n")
        if rows is None:
            rows = [f"{446342.5 + 5 * i:.3f},129217.500,{depth}" for i in range(cells)]
        for line in rows:
            fh.write(line + "\r\n")
    return f


def compare(a: Path, b: Path, n: int | None = 2, freq: float = 300.0, **kw) -> int:
    """Round 1.1: the max-depth file is now required unless no_max_depth. Most
    tests here exercise RSL checks only, so the helper defaults to
    no_max_depth=True; max-depth tests pass no_max_depth=False."""
    expected = [(k, k * freq) for k in range(n)] if n is not None else None
    kw.setdefault("no_max_depth", True)
    return acp.compare_outputs(a, b, expected=expected, **kw)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


class TestCompareOutputs(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.a, self.b = self.root / "a", self.root / "b"

    def tearDown(self):
        self._td.cleanup()

    def pair(self, n: int = 2, **kw) -> None:
        for k in range(n):
            write_rsl(self.a, k, r=1, **kw)
            write_rsl(self.b, k, r=2, **kw)

    # -- v01 tests, adapted to the EX-CR02 interface (expected outputs now required)
    def test_equal_and_different(self):
        c = self.root / "c"
        for k in (0, 1):
            write_rsl(self.a, k, depth="0.010")
            write_rsl(self.b, k, depth="0.010")
            write_rsl(c, k, depth="0.012" if k else "0.010")
        self.assertEqual(compare(self.a, self.b, out_csv=self.root / "ab.csv"), 0)
        self.assertEqual(compare(self.a, c), 1)
        self.assertEqual(compare(self.a, c, abs_tol_depth=0.005), 0)
        self.assertEqual(header(self.root / "ab.csv"), acp.COMPARE_COLUMNS)

    def test_missing_file_and_row_count(self):
        write_rsl(self.a, 0)
        write_rsl(self.a, 1)
        write_rsl(self.b, 0, cells=2)
        self.assertEqual(compare(self.a, self.b), 1)

    # -- EX-CR02 regressions
    def test_header_only_files_are_different(self):
        write_rsl(self.a, 0, rows=[])
        write_rsl(self.b, 0, rows=[])
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, n=1, out_csv=out), 1)
        r = read_rows(out)[0]
        self.assertEqual(r["status"], "different")
        self.assertIn("a: no data rows", r["reasons"])
        self.assertEqual(r["max_abs_diff_depth"], "")  # nothing compared: no zero difference reported

    def test_nan_coordinates_and_negative_depth_are_different(self):
        write_rsl(self.a, 0, rows=["NaN NaN -5.0 0 0"])
        write_rsl(self.b, 0, rows=["NaN NaN -5.0 0 0"])
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, n=1, out_csv=out), 1)
        r = read_rows(out)[0]
        self.assertEqual((r["nonfinite_rows_a"], r["negative_depth_rows_a"]), ("1", "1"))

    def test_negative_depth_alone_is_different_unless_within_tolerance(self):
        for d in (self.a, self.b):
            write_rsl(d, 0, rows=["1.5 2.5 -0.0004 0 0", "6.5 2.5 0.1 0 0"])
        self.assertEqual(compare(self.a, self.b, n=1), 1)
        self.assertEqual(compare(self.a, self.b, n=1, neg_depth_tol=0.001), 0)

    def test_identically_truncated_simulations_are_different(self):
        self.pair(n=2)  # T0, T1 written in both; T2, T3 expected
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, n=4, out_csv=out), 1)
        rows = {r["output_index"]: r for r in read_rows(out) if r["kind"] == "rsl"}
        self.assertEqual(rows["2"]["reasons"], "missing in a | missing in b")

    def test_duplicate_output_index_is_different(self):
        self.pair(n=2)
        write_rsl(self.a, 1, minutes="5.0")  # second file for T1
        write_rsl(self.b, 1, r=2, minutes="5.0")
        self.assertEqual(compare(self.a, self.b), 1)

    def test_unexpected_output_index_is_different(self):
        self.pair(n=3)
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, n=2, out_csv=out), 1)
        self.assertIn("unexpected output index", [r for r in read_rows(out) if r["output_index"] == "2"][0]["reasons"])

    def test_header_time_and_name_minutes_checked(self):
        for k in range(2):
            write_rsl(self.a, k, header_t=k * 300 + 7 if k == 1 else None)
            write_rsl(self.b, k, r=2, header_t=k * 300 + 7 if k == 1 else None)
        self.assertEqual(compare(self.a, self.b), 1)
        c, d = self.root / "c", self.root / "d"
        for k in range(2):
            write_rsl(c, k, minutes="6" if k == 1 else None)
            write_rsl(d, k, r=2, minutes="6" if k == 1 else None)
        self.assertEqual(compare(c, d), 1)

    def test_malformed_interior_rows_do_not_raise(self):
        for bad in ("1.5 2.5 0.1 0", "1.5 2.5 abc 0 0", "1.5 2.5 0.1 0 0 9", "1.5 2.5 1_0 0 0", "1.5 2.5 0x1 0 0"):
            with self.subTest(bad=bad):
                a, b = self.root / f"a{abs(hash(bad))}", self.root / f"b{abs(hash(bad))}"
                rows = ["1.5 7.5 0.1 0 0", bad, "1.5 12.5 0.1 0 0"]
                write_rsl(a, 0, rows=rows)
                write_rsl(b, 0, rows=rows)
                out = a.parent / f"{a.name}.csv"
                self.assertEqual(compare(a, b, n=1, out_csv=out), 1)
                self.assertEqual(read_rows(out)[0]["malformed_rows_a"], "1")

    def test_numeric_overflow_is_nonfinite(self):
        rows = ["1.5 2.5 1e400 0 0"]
        write_rsl(self.a, 0, rows=rows)
        write_rsl(self.b, 0, rows=rows)
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, n=1, out_csv=out), 1)
        self.assertEqual(read_rows(out)[0]["nonfinite_rows_a"], "1")

    def test_windows_nonfinite_tokens(self):
        tokens = ["nan", "NaN", "inf", "-Infinity", "INFINITY", "1.#IND", "-1.#IND", "1.#QNAN", "1.#INF",
                  "-nan(ind)", "∞", "-∞"]
        for i, tok in enumerate(tokens):
            with self.subTest(token=tok):
                self.assertEqual(acp.classify_token(tok)[0], "nonfinite")
                a, b = self.root / f"ta{i}", self.root / f"tb{i}"
                for d in (a, b):
                    d.mkdir()
                    with open(d / "R1_C1_T0_0min.rsl", "w", newline="", encoding="utf-8") as fh:
                        fh.write(f"XCen YCen Depth Vx Vy T_0.000_sec\r\n1.5 2.5 0.1 {tok} 0\r\n")
                out = self.root / f"t{i}.csv"
                self.assertEqual(compare(a, b, n=1, out_csv=out), 1)
                self.assertEqual(read_rows(out)[0]["nonfinite_rows_a"], "1")

    def test_nonfinite_rows_counts_rows_not_columns(self):
        rows = ["1.5 2.5 nan nan nan", "6.5 2.5 0.1 0 0"]
        write_rsl(self.a, 0, rows=rows)
        write_rsl(self.b, 0, rows=rows)
        out = self.root / "x.csv"
        compare(self.a, self.b, n=1, out_csv=out)
        self.assertEqual(read_rows(out)[0]["nonfinite_rows_a"], "1")

    def test_coordinate_mismatch_and_duplicates(self):
        write_rsl(self.a, 0, rows=["1.5 2.5 0.1 0 0", "6.5 2.5 0.1 0 0"])
        write_rsl(self.b, 0, rows=["1.5 2.5 0.1 0 0", "6.5 7.5 0.1 0 0"])
        self.assertEqual(compare(self.a, self.b, n=1), 1)
        c, d = self.root / "c", self.root / "d"
        for x in (c, d):
            write_rsl(x, 0, rows=["1.5 2.5 0.1 0 0", "1.5 2.5 0.1 0 0"])
        out = self.root / "x.csv"
        self.assertEqual(compare(c, d, n=1, out_csv=out), 1)
        self.assertEqual(read_rows(out)[0]["duplicate_coordinates_a"], "1")

    def test_row_count_must_match_across_outputs(self):
        write_rsl(self.a, 0, cells=3)
        write_rsl(self.b, 0, r=2, cells=3)
        write_rsl(self.a, 1, cells=2)
        write_rsl(self.b, 1, r=2, cells=2)
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, out_csv=out), 1)
        self.assertIn("row counts differ between outputs", read_rows(out)[-1]["reasons"])

    def test_max_depth_missing_in_one_directory(self):
        self.pair(n=2)
        write_max_depth(self.a)
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, out_csv=out), 1)
        md = [r for r in read_rows(out) if r["kind"] == "max_depth"][0]
        self.assertEqual(md["reasons"], "max-depth file missing in b")
        write_max_depth(self.b, r=2)
        self.assertEqual(compare(self.a, self.b), 0)
        write_max_depth(self.b, r=2, depth="0.020")
        self.assertEqual(compare(self.a, self.b), 1)
        self.assertEqual(compare(self.a, self.b, abs_tol_depth=0.02), 0)

    def test_velocity_tolerance_separate_and_recorded(self):
        write_rsl(self.a, 0, rows=["1.5 2.5 0.1 0.000 0 "])
        write_rsl(self.b, 0, r=2, rows=["1.5 2.5 0.1 0.004 0"])
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, n=1, abs_tol_depth=0.0, abs_tol_velocity=0.005, out_csv=out), 0)
        self.assertEqual(compare(self.a, self.b, n=1, abs_tol_depth=0.01, abs_tol_velocity=0.001), 1)
        res = read_rows(out)[-1]
        self.assertEqual((res["kind"], res["status"]), ("result", "EQUAL"))
        self.assertEqual((res["abs_tol_depth"], res["abs_tol_velocity"], res["neg_depth_tol"]), ("0", "0.005", "0"))

    def test_without_expected_outputs_never_equal(self):
        self.pair(n=2)
        self.assertEqual(compare(self.a, self.b, n=None), 2)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(acp.main(["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(self.b)]), 2)
        self.assertIn("RESULT: NOT_VERIFIED", buf.getvalue())
        self.assertIn("--runtime and --frequency", buf.getvalue())

    def test_contradictory_expected_outputs_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            acp.main(["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(self.b), "--runtime", "900",
                      "--frequency", "300", "--expected-outputs", "3"])
        self.assertEqual(cm.exception.code, 2)

    def test_directory_with_several_runs_needs_prefix(self):
        self.pair(n=2)
        write_rsl(self.a, 0, r=9)
        self.assertEqual(compare(self.a, self.b), 1)
        self.assertEqual(compare(self.a, self.b, prefix_a="R1_C1"), 0)

    def test_400_cell_experiment(self):
        """EXP_RAIN_QC_01_NewBuild: 900 s, output every 300 s -> T0..T3, 400 cells (20 x 20)."""
        def grid(d: Path, r: int, cells: int = 400) -> None:
            xy = [(446342.5 + 5 * (i // 20), 129217.5 + 5 * (i % 20)) for i in range(cells)]
            for k in range(4):
                write_rsl(d, k, r=r, rows=[f"{x:.3f} {y:.3f} {0.001 * k:.3f} 0.000 0.000" for x, y in xy])
            # Round 1.1: the max-depth file must cover the same 400 cells (v1 of this
            # test wrote a 3-row max-depth file, which EX-CR02 3a now rejects).
            write_max_depth(d, r=r, rows=[f"{x:.3f},{y:.3f},0.003" for x, y in xy])
        grid(self.a, 1)
        grid(self.b, 2)
        args = ["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(self.b), "--runtime", "900",
                "--frequency", "300", "--expected-cells", "400", "--out-csv", str(self.root / "x.csv")]
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(acp.main(args), 0)
        self.assertIn("RESULT: EQUAL", buf.getvalue())
        rows = read_rows(self.root / "x.csv")
        self.assertEqual([r["output_index"] for r in rows if r["kind"] == "rsl"], ["0", "1", "2", "3"])
        self.assertTrue(all(r["rows_a"] == "400" for r in rows if r["kind"] == "rsl"))
        c, d = self.root / "c", self.root / "d"
        grid(c, 1, cells=399)
        grid(d, 2, cells=399)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(acp.main(args[:2] + [str(c), "--dir-b", str(d)] + args[5:]), 1)

    # -- Round 1.1 regressions
    def test_r11_3a_max_depth_row_count(self):
        """Two 7-row max-depth files passed with --expected-cells 400."""
        rows400 = [f"{1000 + i}.000 2000.000 0.010 0.000 0.000" for i in range(400)]
        for d, r in ((self.a, 1), (self.b, 2)):
            for k in range(2):
                write_rsl(d, k, r=r, rows=rows400)
            write_max_depth(d, r=r, rows=[f"{1000 + i}.000,2000.000,0.010" for i in range(7)])
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, expected_cells=400, no_max_depth=False, out_csv=out), 1)
        md = [r for r in read_rows(out) if r["kind"] == "max_depth"][0]
        self.assertEqual(md["status"], "different")
        self.assertIn("a: 7 rows, expected 400 cells", md["reasons"])
        # without --expected-cells the mismatch with the RSL row count still fails
        self.assertEqual(compare(self.a, self.b, no_max_depth=False, out_csv=out), 1)
        md = [r for r in read_rows(out) if r["kind"] == "max_depth"][0]
        self.assertIn("a: max-depth has 7 rows, RSL outputs have 400", md["reasons"])
        for d, r in ((self.a, 1), (self.b, 2)):
            write_max_depth(d, r=r, rows=[f"{1000 + i}.000,2000.000,0.010" for i in range(400)])
        self.assertEqual(compare(self.a, self.b, expected_cells=400, no_max_depth=False), 0)

    def test_r11_3b_max_depth_missing_in_both(self):
        self.pair(n=2)
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, no_max_depth=False, out_csv=out), 1)
        md = [r for r in read_rows(out) if r["kind"] == "max_depth"][0]
        self.assertIn("missing in both directories", md["reasons"])
        self.assertEqual(compare(self.a, self.b, no_max_depth=True), 0)
        base = ["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(self.b), "--runtime", "300", "--frequency", "300"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(acp.main(base), 1)
            self.assertEqual(acp.main(base + ["--no-max-depth"]), 0)

    def test_r11_3c_coordinate_set_differs_from_t0(self):
        t0 = ["1.000 1.000 0.1 0 0", "2.000 1.000 0.1 0 0", "3.000 1.000 0.1 0 0"]
        t1 = ["1.000 1.000 0.1 0 0", "2.000 1.000 0.1 0 0", "9.000 9.000 0.1 0 0"]  # same in A and B, not T0's cells
        for d, r in ((self.a, 1), (self.b, 2)):
            write_rsl(d, 0, r=r, rows=t0)
            write_rsl(d, 1, r=r, rows=t1)
            write_max_depth(d, r=r, rows=[x.replace(" ", ",", 2).rsplit(" ", 2)[0] for x in t0])
        out = self.root / "x.csv"
        self.assertEqual(compare(self.a, self.b, no_max_depth=False, out_csv=out), 1)
        t1row = [r for r in read_rows(out) if r["output_index"] == "1"][0]
        self.assertEqual(t1row["coordinate_mismatches"], "0")  # A and B agree row by row
        self.assertEqual((t1row["coordinates_not_in_reference_a"], t1row["coordinate_set_reference_a"]), ("1", "T0"))
        self.assertIn("coordinate set differs from T0 of the same directory", t1row["reasons"])
        # max-depth with a cell that T0 does not have
        for d, r in ((self.a, 1), (self.b, 2)):
            write_rsl(d, 1, r=r, rows=list(reversed(t0)))  # same set, other order: fine
            write_max_depth(d, r=r, rows=["1.000,1.000,0.1", "2.000,1.000,0.1", "3.000,7.000,0.1"])
        self.assertEqual(compare(self.a, self.b, no_max_depth=False, out_csv=out), 1)
        rows = read_rows(out)
        self.assertEqual([r["status"] for r in rows if r["kind"] == "rsl"], ["equal_within_tolerance"] * 2)
        md = [r for r in rows if r["kind"] == "max_depth"][0]
        self.assertIn("coordinate set differs from T0", md["reasons"])
        for d, r in ((self.a, 1), (self.b, 2)):
            write_max_depth(d, r=r, rows=["3.000,1.000,0.1", "1.000,1.000,0.1", "2.000,1.000,0.1"])
        self.assertEqual(compare(self.a, self.b, no_max_depth=False), 0)

    def test_r11_same_directory_rejected(self):
        self.pair(n=2)
        base = ["--runtime", "300", "--frequency", "300", "--no-max-depth"]
        cases = [(self.a, []), (self.root / "a" / ".." / "a", []),
                 (self.a, ["--prefix-a", "R1_C1", "--prefix-b", "R1_C1"])]
        alias = self.root / "a_alias"
        try:
            alias.symlink_to(self.a, target_is_directory=True)
            cases.append((alias, []))
        except OSError:  # Windows without the symlink privilege (WinError 1314): skip only this case
            pass
        for dir_b, extra in cases:
            with self.subTest(dir_b=str(dir_b), extra=extra), contextlib.redirect_stderr(io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as cm:
                acp.main(["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(dir_b)] + base + extra)
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("same directory with the same prefix", err.getvalue())
        # two different runs in one directory are allowed with different prefixes
        for k in range(2):
            write_rsl(self.a, k, r=2)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(acp.main(["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(self.a),
                                       "--prefix-a", "R1_C1", "--prefix-b", "R2_C1"] + base), 0)


class TestTimingQC(unittest.TestCase):
    SUMMARY = {"execution_status": "success", "cpu_total_s": "100.5", "cpu_time_source": "Process times read after exit",
               "peak_working_set_bytes": str(2 * 1024**3), "peak_working_set_source": "GetProcessMemoryInfo.PeakWorkingSetSize after exit",
               "qc_duration_s": "1.25", "mesh_bookkeeping_s": "0.5", "backup_duration_s": ""}

    def ctx(self, **kw) -> "acp.RunContext":
        base = dict(session_id="S", run_id="R", rainfall_id=1, config_id=1, frequency_s=300.0, runtime_s=600.0,
                    expected=[(0, 0.0), (1, 300.0), (2, 600.0)], end_to_end_s=150.0,
                    end_to_end_source="System.Diagnostics.Stopwatch (launch to process exit)", summary=dict(self.SUMMARY))
        base.update(kw)
        return acp.RunContext(**base)

    def assert_process_metrics_kept(self, perf: dict) -> None:
        self.assertEqual(perf["end_to_end_s"], 150.0)
        self.assertEqual(perf["cpu_total_s"], 100.5)
        self.assertEqual(perf["peak_working_set_gib"], 2.0)
        self.assertEqual(perf["qc_duration_s"], 1.25)
        self.assertIn("end_to_end_s=exact_stopwatch", perf["timing_provenance"])

    def test_clean_log_is_ok_with_provenance(self):
        init, rows, perf = acp.analyse_run(self.ctx(expected=[(0, 0.0), (1, 300.0)]), (LOGS / "prompt_example.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "ok")
        self.assertEqual(init["timing_qc_status"], "ok")
        self.assertEqual([r["timing_qc_status"] for r in rows], ["ok", "ok"])
        self.assertIn("mesh_phase_s=log_measured_1s", init["timing_provenance"])
        self.assertIn("output_interval_wallclock_s=log_measured_1s", rows[1]["timing_provenance"])
        self.assertIn("mesh_bookkeeping_s=exact_stopwatch", perf["timing_provenance"])
        self.assertNotIn("backup_duration_s", perf["timing_provenance"])  # empty column: no label

    def test_other_run_entries_excluded_from_timings(self):
        _, rows, perf = acp.analyse_run(self.ctx(), (LOGS / "mixed_run_entries.log").read_text())
        self.assertIn("log_run_mismatch:R7_C1_T1_5min.rsl", perf["flags"])
        self.assertEqual(rows[1]["file_name"], "R1_C1_T1_5min.rsl")  # not the R7 entry logged first
        self.assertEqual(perf["logged_outputs"], 3)
        self.assertEqual(perf["timing_qc_status"], "unreliable")
        self.assertIsNone(perf["output_phase_s"])
        self.assertNotIn("output_interval_wallclock_s", rows[1])
        self.assert_process_metrics_kept(perf)
        # the only output entry belongs to another run: nothing is attributed
        _, rows, perf = acp.analyse_run(self.ctx(expected=[(0, 0.0)]), (LOGS / "other_run_files.log").read_text())
        self.assertEqual(rows[0]["status"], "not_in_log")
        self.assertEqual(perf["logged_outputs"], 0)

    def test_stale_log_unreliable_and_columns_empty(self):
        init, rows, perf = acp.analyse_run(self.ctx(launch_local=datetime(2026, 12, 19, 9, 0, 0)),
                                           (LOGS / "stale_previous_day.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "unreliable")
        for c in acp.PERF_LOG_DERIVED:
            self.assertIsNone(perf[c], c)
        for c in acp.INIT_LOG_DERIVED:
            self.assertIsNone(init[c], c)
        self.assertNotIn("log_write_start_local", rows[0])
        self.assertIn("log_predates_launch_possible_stale_log", perf["flags"])
        self.assertIn("log_derived_timings_suppressed:unreliable", perf["flags"])
        self.assert_process_metrics_kept(perf)

    def test_runner_log_status_makes_timings_unreliable(self):
        sm = dict(self.SUMMARY, citycat_log_status="mismatch_other_run_files")
        _, _, perf = acp.analyse_run(self.ctx(summary=sm), (LOGS / "prompt_example.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "unreliable")

    def test_utc_offset_change_unreliable(self):
        _, _, perf = acp.analyse_run(self.ctx(flags=["utc_offset_changed_during_run_mixed_clock_values_unreliable"]),
                                     (LOGS / "prompt_example.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "unreliable")
        self.assert_process_metrics_kept(perf)

    def test_non_monotonic_unreliable_process_metrics_kept(self):
        init, rows, perf = acp.analyse_run(self.ctx(), (LOGS / "non_monotonic.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "unreliable")
        self.assertIsNone(init["mesh_phase_s"])
        self.assertTrue(all(r["timing_qc_status"] == "unreliable" for r in rows))
        self.assert_process_metrics_kept(perf)

    def test_missing_log_unavailable_process_metrics_kept(self):
        init, rows, perf = acp.analyse_run(self.ctx(), None)
        self.assertEqual(perf["timing_qc_status"], "unavailable")
        self.assertEqual(init["timing_qc_status"], "unavailable")
        self.assertTrue(all(r["timing_qc_status"] == "unavailable" for r in rows))
        self.assert_process_metrics_kept(perf)

    def test_negative_estimate_beyond_resolution_marks_row_unreliable(self):
        text = (LOGS / "incomplete_run.log").read_text()
        # T1 file last written 3 s before its log write-start: impossible beyond the 1 s resolution
        mt = {"R1_C1_T0_0min.rsl": datetime(2026, 12, 19, 10, 0, 14), "R1_C1_T1_5min.rsl": datetime(2026, 12, 19, 10, 1, 9),
              "R1_C1_T2_10min.rsl": datetime(2026, 12, 19, 10, 2, 23)}
        _, rows, perf = acp.analyse_run(self.ctx(mtimes=mt), text)
        self.assertEqual(rows[1]["timing_qc_status"], "unreliable")
        self.assertNotIn("write_duration_est_s", rows[1])
        self.assertEqual(rows[1]["output_interval_wallclock_s"], 60.0)  # log-measured interval is kept
        self.assertEqual(rows[0]["timing_qc_status"], "ok_with_warnings")  # run is incomplete -> warnings
        self.assertEqual(rows[0]["write_duration_est_s"], 2.0)
        self.assertIsNone(perf["sum_write_est_s"])
        self.assertEqual(perf["timing_qc_status"], "ok_with_warnings")
        self.assertIn("unreliable_timestep_estimates:1", perf["flags"])

    def test_negative_solver_estimate_beyond_resolution(self):
        text = (LOGS / "incomplete_run.log").read_text()
        # T0 apparently still being written 63 s after its start, i.e. after T1 started (10:01:12)
        mt = {"R1_C1_T0_0min.rsl": datetime(2026, 12, 19, 10, 1, 15)}
        _, rows, perf = acp.analyse_run(self.ctx(mtimes=mt), text)
        self.assertEqual(rows[1]["timing_qc_status"], "unreliable")
        self.assertNotIn("solver_and_overhead_est_s", rows[1])
        self.assertIn("negative_solver_estimate_beyond_clock_resolution", rows[1]["flags"])

    def test_interrupted_run_end_to_end_is_lower_bound(self):
        sm = dict(self.SUMMARY, execution_status="interrupted", cpu_time_source="last monitoring sample (lower bound)")
        _, _, perf = acp.analyse_run(self.ctx(summary=sm, end_to_end_source="System.Diagnostics.Stopwatch (launch to interruption)"),
                                     (LOGS / "incomplete_run.log").read_text())
        self.assertIn("end_to_end_s=lower_bound_stopwatch_until_termination", perf["timing_provenance"])
        self.assertIn("cpu_total_s=lower_bound_last_sample", perf["timing_provenance"])

    def test_definitions_state_intervals_are_not_numerical_timesteps(self):
        self.assertIn("not per numerical timestep", acp.DEFINITIONS["output_interval_not_numerical_timestep"])



class TestNormalisedMetrics(unittest.TestCase):
    """EX-CR08: normalised performance metrics."""

    SUMMARY = {"execution_status": "success", "output_status": "complete", "rsl_data_rows": "2000000",
               "total_output_bytes": "246000000", "found_outputs": "2", "cpu_total_s": "7200",
               "cpu_time_source": "Process times read after exit", "launch_delay_s": "2.5",
               "launch_delay_source": "Process.StartTime (OS) minus runner clock immediately before Start-Process",
               "process_runtime_s": "3900", "process_runtime_source": "Process.ExitTime - Process.StartTime (OS process times)"}

    def ctx(self, **kw) -> "acp.RunContext":
        base = dict(session_id="S", run_id="R", rainfall_id=1, config_id=1, mesh_mode="create", run_status="completed_validated",
                    frequency_s=300.0, runtime_s=600.0, expected=[(0, 0.0), (1, 300.0)], end_to_end_s=4000.0,
                    end_to_end_source="System.Diagnostics.Stopwatch (launch to process exit)", summary=dict(self.SUMMARY),
                    grid={"ncols": 2000, "nrows": 1000, "cellsize": 1.0},
                    mtimes={"R1_C1_T0_0min.rsl": datetime(2026, 12, 19, 14, 46, 5)})
        base.update(kw)
        return acp.RunContext(**base)

    def test_formulas(self):
        _, rows, perf = acp.analyse_run(self.ctx(), (LOGS / "prompt_example.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "ok", perf["flags"])
        self.assertEqual((perf["active_cells"], perf["ncols"], perf["nrows"], perf["cellsize_m"]), (2000000, 2000, 1000, 1.0))
        self.assertEqual((perf["total_output_bytes"], perf["n_outputs"], perf["launch_delay_s"]), (246000000, 2, 2.5))
        self.assertEqual((perf["runtime_basis"], perf["runtime_basis_s"]), ("process_runtime_s", 3900.0))
        self.assertAlmostEqual(perf["runtime_s_per_sim_hour"], 3900 / (600 / 3600))            # 23400
        self.assertAlmostEqual(perf["runtime_s_per_sim_hour_per_million_cells"], 23400 / 2.0)  # 11700
        self.assertAlmostEqual(perf["wall_s_per_sim_hour"], 4000 / (600 / 3600))
        self.assertAlmostEqual(perf["cpu_core_hours"], 2.0)
        # mesh phase 'Generating raster' 14:19:39 -> 'Raster Generated' 14:44:43 = 1504 s
        self.assertEqual(perf["mesh_creation_cost_s"], 1504.0)
        self.assertAlmostEqual(perf["mesh_phase_share"], 1504 / 4000)
        # one solver estimate: interval 14:46:03 -> 15:21:37 (2134 s) minus T0 write estimate 2 s, over 300 sim s
        self.assertAlmostEqual(perf["solver_est_s_per_sim_hour"], 2132 / (300 / 3600))
        self.assertIn("runtime_s_per_sim_hour=derived_from_os_process_times", perf["timing_provenance"])
        self.assertIn("process_runtime_s=os_process_times", perf["timing_provenance"])

    def test_fallback_to_wall_clock_and_reuse_runs(self):
        sm = dict(self.SUMMARY, process_runtime_s="", process_runtime_source="unavailable: process did not exit")
        _, _, perf = acp.analyse_run(self.ctx(summary=sm, mesh_mode="reuse"), (LOGS / "prompt_example.log").read_text())
        self.assertEqual((perf["runtime_basis"], perf["runtime_basis_s"]), ("wall_clock_s_fallback", 4000.0))
        self.assertIn("runtime_basis_wall_clock_fallback", perf["flags"])
        self.assertAlmostEqual(perf["runtime_s_per_sim_hour"], 24000.0)
        self.assertIn("runtime_s_per_sim_hour=derived_from_exact_stopwatch_fallback", perf["timing_provenance"])
        self.assertIsNone(perf.get("mesh_creation_cost_s"))  # only create runs carry the creation cost

    def test_not_computed_for_unvalidated_or_unreliable_runs(self):
        _, _, perf = acp.analyse_run(self.ctx(run_status="completed_outputs_invalid"), (LOGS / "prompt_example.log").read_text())
        self.assertIsNone(perf.get("runtime_s_per_sim_hour"))
        self.assertIn("normalised_metrics_not_computed:completed_outputs_invalid", perf["flags"])
        _, _, perf = acp.analyse_run(self.ctx(), (LOGS / "non_monotonic.log").read_text())
        self.assertEqual(perf["timing_qc_status"], "unreliable")
        self.assertIsNone(perf.get("solver_est_s_per_sim_hour"))
        self.assertIsNone(perf.get("mesh_phase_share"))
        self.assertIsNotNone(perf.get("runtime_s_per_sim_hour"))  # process metrics are kept



def auto_dem_grid(*dirs: Path) -> "acp.DemGrid":
    """A DEM grid (cell 0.5 m) whose cell centres include every coordinate in
    the test files (all test coordinates are multiples of 0.5 m)."""
    xs, ys = [], []
    for d in dirs:
        for f in list(d.glob("*.rsl")) + list(d.glob("*.csv")) if d.is_dir() else []:
            for line in f.read_text(errors="replace").splitlines()[1:]:
                toks = line.replace(",", " ").split()
                try:
                    x, y = float(toks[0]), float(toks[1])
                except (IndexError, ValueError):
                    continue
                if x == x and y == y and abs(x) < 1e12 and abs(y) < 1e12:
                    xs.append(x)
                    ys.append(y)
    if not xs:
        return acp.DemGrid(1, 1, 0.0, 0.0, 0.5, 0.001)
    cs = 0.5
    return acp.DemGrid(int(round((max(xs) - min(xs)) / cs)) + 1, int(round((max(ys) - min(ys)) / cs)) + 1,
                       min(xs) - cs / 2, min(ys) - cs / 2, cs, 0.001)


class TestCompareOutputsWithDem(TestCompareOutputs):
    """EX-CR09: every comparator test again, with the DEM cell bit array
    (--dem) instead of the exact coordinate sets: identical results."""

    def setUp(self):
        super().setUp()
        self._orig = acp.compare_outputs

        def with_dem(dir_a, dir_b, **kw):
            if kw.get("grid") is None:
                kw["grid"] = auto_dem_grid(Path(dir_a), Path(dir_b))
            return self._orig(dir_a, dir_b, **kw)
        acp.compare_outputs = with_dem

    def tearDown(self):
        acp.compare_outputs = self._orig
        super().tearDown()


class TestCompareAtScale(unittest.TestCase):
    """EX-CR09: --dem mode, byte-identical pairs, bounded memory."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.a, self.b = self.root / "a", self.root / "b"

    def tearDown(self):
        self._td.cleanup()

    def dem(self, ncols=3, nrows=1) -> Path:
        f = self.root / "dem.asc"
        f.write_text(f"ncols {ncols}\nnrows {nrows}\nxllcorner 446340\nyllcorner 129215\ncellsize 5\nNODATA_value -9999\n")
        return f

    def cli(self, *extra: str, runtime: str = "300") -> tuple[int, list[dict]]:
        out = self.root / "x.csv"
        args = ["compare-outputs", "--dir-a", str(self.a), "--dir-b", str(self.b), "--runtime", runtime, "--frequency", "300",
                "--no-max-depth", "--out-csv", str(out), *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            code = acp.main(args)
        return code, read_rows(out)

    def test_byte_identical_pair_validated_once_and_still_checked(self):
        for k in (0, 1):
            write_rsl(self.a, k)
            (self.b / f"R2_C1_T{k}_{k * 5}min.rsl").parent.mkdir(exist_ok=True)
            (self.b / f"R2_C1_T{k}_{k * 5}min.rsl").write_bytes((self.a / f"R1_C1_T{k}_{k * 5}min.rsl").read_bytes())
        code, rows = self.cli("--dem", str(self.dem()))
        self.assertEqual(code, 0)
        self.assertEqual([r["byte_identical"] for r in rows if r["kind"] == "rsl"], ["true", "true"])
        self.assertEqual([r["coordinate_check"] for r in rows if r["kind"] == "rsl"], ["dem_cell_bits"] * 2)
        # identical but invalid content is still DIFFERENT (validated, not skipped)
        bad = ["446342.500 129217.500 nan 0 0", "446347.500 129217.500 0.01 0 0", "446352.500 129217.500 0.01 0 0"]
        for d, r in ((self.a, 1), (self.b, 2)):
            write_rsl(d, 1, r=r, rows=bad)
        code, rows = self.cli("--dem", str(self.dem()))
        self.assertEqual(code, 1)
        t1 = [r for r in rows if r["output_index"] == "1"][0]
        self.assertEqual((t1["byte_identical"], t1["nonfinite_rows_a"], t1["nonfinite_rows_b"]), ("true", "1", "1"))

    def test_dem_off_grid_outside_and_bad_dem(self):
        rows = ["446342.500 129217.500 0.01 0 0", "446347.700 129217.500 0.01 0 0", "446372.500 129217.500 0.01 0 0"]
        for d, r in ((self.a, 1), (self.b, 2)):
            write_rsl(d, 0, r=r, rows=rows)
        code, out = self.cli("--dem", str(self.dem()), runtime="0")
        self.assertEqual(code, 1)
        t0 = out[0]
        self.assertEqual((t0["off_grid_rows_a"], t0["outside_extent_rows_a"]), ("1", "1"))
        self.assertIn("not on a DEM cell centre", t0["reasons"])
        self.assertIn("outside the DEM extent", t0["reasons"])
        code, out = self.cli(runtime="0")  # exact method: no grid checks, the rows themselves are fine
        self.assertEqual((code, out[0]["coordinate_check"], out[0]["off_grid_rows_a"]), (0, "exact_coordinate_set", ""))
        bad = self.root / "bad.asc"
        bad.write_text("not a grid\n")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self.cli("--dem", str(bad), runtime="0")
        self.assertEqual(cm.exception.code, 2)

    def test_large_pair_bounded_memory_and_throughput(self):
        """>= 200 MB per side, --dem: memory bounded by the grid; throughput and Boulder extrapolation reported."""
        nc, nr = 2500, 2100
        self.a.mkdir()
        self.b.mkdir()
        fa = self.a / "R1_C1_T0_0min.rsl"
        with open(fa, "w", newline="") as fh:
            fh.write("XCen YCen Depth Vx Vy T_0.000_sec\r\n")
            for i in range(nc):
                x = f"{446000 + i + 0.5:.3f}"
                fh.write("".join(f"{x} {129000 + j + 0.5:.3f} 0.010 0.000 0.000\r\n" for j in range(nr)))
        data = fa.read_bytes()
        (self.b / "R2_C1_T0_0min.rsl").write_bytes(data.replace(b" 0.010 ", b" 0.011 ", 1))  # one row differs
        size = len(data)
        del data
        self.assertGreaterEqual(size, 200 * 2**20)
        dem = self.root / "dem.asc"
        dem.write_text(f"ncols {nc}\nnrows {nr}\nxllcorner 446000\nyllcorner 129000\ncellsize 1\nNODATA_value -9999\n")
        script = (
            "import sys, time, json\n"
            f"sys.path.insert(0, {str(EXECUTION)!r})\n"
            "import analyse_citycat_performance as acp\n"
            "t = time.perf_counter()\n"
            f"code = acp.main(['compare-outputs', '--dir-a', {str(self.a)!r}, '--dir-b', {str(self.b)!r}, '--runtime', '0', "
            f"'--frequency', '300', '--no-max-depth', '--abs-tol', '0.01', '--dem', {str(dem)!r}])\n"
            "dt = time.perf_counter() - t\n"
            # VmHWM: peak resident set of this process image (ru_maxrss would include the parent at fork)
            "rss = None\n"
            "try:\n"
            "    for ln in open('/proc/self/status'):\n"
            "        if ln.startswith('VmHWM:'): rss = int(ln.split()[1]) * 1024\n"
            "except OSError:\n    pass\n"
            "print(json.dumps({'code': code, 'seconds': dt, 'maxrss': rss}))\n")
        import subprocess
        p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=900)
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertEqual(r["code"], 0)
        mbps = 2 * size / 2**20 / r["seconds"]
        boulder_h = 2 * 39 * 1.3e9 / (mbps * 2**20) / 3600
        print(f"\n[EX-CR09] compare-outputs --dem on 2 x {size / 2**20:.0f} MB ({nc * nr} rows each): {r['seconds']:.1f} s, "
              f"{mbps:.1f} MB/s over both sides, peak RSS {('%.0f MiB' % (r['maxrss'] / 2**20)) if r['maxrss'] else 'n/a'}; "
              f"extrapolated to 39 outputs of 1.3 GB per side: {boulder_h:.2f} h")
        if r["maxrss"] is not None:
            self.assertLess(r["maxrss"], 150 * 2**20, "memory must not grow with the number of rows")


if __name__ == "__main__":
    unittest.main()
