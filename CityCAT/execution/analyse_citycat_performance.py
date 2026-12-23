#!/usr/bin/env python3
"""Computational performance analysis of CityCAT runs.

Reads the session directory written by ``run_citycat_batch.ps1`` (or a single
raw ``CityCat_Log.txt``) and writes:

* ``initialization_timings.csv`` – one row per run: input reading, raster/mesh
  phase and its sub-phases, solution set-up, total initialisation;
* ``timestep_timings.csv`` – one row per expected output: output-to-output
  wall-clock interval and *estimated* write and solver times;
* ``performance_summary.csv`` – one row per run: end-to-end runtime and its
  decomposition, resource statistics and status;
* ``analysis_report.json`` – flags, provenance and definitions.

Definitions (see README.md, "Timing definitions"):

1. End-to-end runtime: runner monotonic stopwatch, process launch to exit.
2. Mesh phase: ``Generating raster`` -> ``Raster Generated`` (mesh creation for
   ``-cmesh``, mesh loading or regeneration otherwise; what CityCAT does in
   this phase under ``-rmesh`` must be confirmed per executable).
3. Initialisation: launch -> ``Started writing`` of T0.
4. Output-to-output interval: difference between consecutive ``Started
   writing`` log times. This is wall-clock time for one *output interval*
   (many internal numerical timesteps plus writing the previous file). It is
   never an exact solver time.
5. Estimated write and solver times: write = file mtime (or last observed
   size change) minus its log start time; solver+overhead = interval minus
   the previous file's estimated write time. Both are estimates with their
   provenance recorded.
6. Final phase: last ``Started writing`` -> process exit (last RSL, max-depth
   file, teardown).

CityCAT log times have one-second resolution and are local wall-clock time.

Standard library only, so it also runs where only a plain Python is
available.

Usage::

    python analyse_citycat_performance.py session --session-dir <dir> [--out-dir <dir>]
    python analyse_citycat_performance.py log --log CityCat_Log.txt --runtime 7200 --frequency 300 \
        [--launch-local 2026-12-19T14:19:30] [--end-local ...] [--out-dir <dir>]
    python analyse_citycat_performance.py compare-outputs --dir-a A --dir-b B [--abs-tol 0]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

TOOL_VERSION = "1.0.0"
LOG_RESOLUTION_S = 1.0
ROLLOVER_THRESHOLD = timedelta(hours=12)

# ---------------------------------------------------------------------------
# CSV schemas
# ---------------------------------------------------------------------------
INIT_COLUMNS = [
    "session_id", "run_id", "mesh_mode", "run_status", "launch_local",
    "t_generating_raster", "t_raster_generated", "t_create_simulation_solution",
    "t_simulation_solution_created", "t_first_output_write_start",
    "input_reading_s", "remove_excess_cells_s", "building_cell_removal_s",
    "green_area_location_s", "raster_finalisation_s",
    "mesh_phase_label", "mesh_phase_s", "solution_setup_s", "pre_first_output_s",
    "initialization_total_s", "initialization_from_log_only_s",
    "log_resolution_s", "missing_events", "unrecognised_timed_events", "flags", "provenance",
]
TIMESTEP_COLUMNS = [
    "session_id", "run_id", "output_index", "sim_time_s", "file_name", "status",
    "log_write_start_local", "output_interval_wallclock_s", "sim_seconds_per_wall_second",
    "file_mtime_local", "write_duration_est_s", "write_duration_est_source",
    "poll_last_size_change_local", "write_duration_poll_est_s",
    "solver_and_overhead_est_s", "solver_est_source", "flags",
]
PERF_COLUMNS = [
    "session_id", "run_id", "rainfall_id", "config_id", "mesh_mode", "run_status",
    "execution_status", "output_status", "hydro_qc_status", "exit_code",
    "end_to_end_s", "end_to_end_source", "log_span_s",
    "initialization_total_s", "mesh_phase_label", "mesh_phase_s", "output_phase_s", "final_phase_s",
    "decomposition_residual_s", "sum_write_est_s", "sum_solver_and_overhead_est_s",
    "expected_outputs", "logged_outputs", "valid_outputs", "simulation_runtime_s",
    "sim_seconds_per_wall_second_overall",
    "cpu_total_s", "mean_cpu_cores_used", "peak_working_set_gib", "peak_working_set_source",
    "peak_private_gib", "min_system_free_ram_gib", "n_resource_samples",
    "flags",
]
COMPARE_COLUMNS = [
    "output_index", "file_a", "file_b", "status", "rows_a", "rows_b", "header_time_a", "header_time_b",
    "coordinate_mismatches", "max_abs_diff_depth", "max_abs_diff_vx", "max_abs_diff_vy", "nonfinite_rows",
]

# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------
KNOWN_EVENTS = [
    ("generating_raster", re.compile(r"^Generating raster\s+(?P<ts>.+?)\s*$")),
    ("remove_excess_cells", re.compile(r"^Remove excess cells\s+(?P<ts>.+?)\s*$")),
    ("remove_cells_within_buildings", re.compile(r"^Remove cells within buildings\s+(?P<ts>.+?)\s*$")),
    ("cells_removed_within_buildings", re.compile(r"^Cells removed within buildings\s+(?P<ts>.+?)\s*$")),
    ("locate_green_areas", re.compile(r"^Locate green areas\s+(?P<ts>.+?)\s*$")),
    ("green_areas_located", re.compile(r"^Green areas located\s+(?P<ts>.+?)\s*$")),
    ("raster_generated", re.compile(r"^Raster Generated\s+(?P<ts>.+?)\s*$")),
    ("create_simulation_solution", re.compile(r"^Create Simulation Solution\s+(?P<ts>.+?)\s*$")),
    ("simulation_solution_created", re.compile(r"^Simulation Solution Created\s+(?P<ts>.+?)\s*$")),
    ("output_write_start", re.compile(r"^Started writing file\s+(?P<file>\S+)\s+at\s+(?P<ts>.+?)\s*$")),
]
GENERIC_TIMED = re.compile(r"^(?P<label>.*?\S)\s+(?P<ts>\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}:\d{2}|\d{1,2}:\d{2}:\d{2})\s*$")
RSL_NAME = re.compile(r"^R(?P<r>\d+)_C(?P<c>\d+)_T(?P<k>\d+)_(?P<min>.+)min\.rsl$")
FULL_FMT = "%Y-%m-%d %H:%M:%S"
TIME_FMT = "%H:%M:%S"
INIT_EVENT_ORDER = [
    "generating_raster", "remove_excess_cells", "remove_cells_within_buildings",
    "cells_removed_within_buildings", "locate_green_areas", "green_areas_located",
    "raster_generated", "create_simulation_solution", "simulation_solution_created",
]


@dataclass
class LogEvent:
    line_no: int
    kind: str
    label: str
    raw_ts: str
    dt: datetime | None = None
    file: str | None = None
    flags: list[str] = field(default_factory=list)


@dataclass
class ParsedLog:
    events: list[LogEvent]
    flags: list[str]
    untimed_lines: list[str]

    def first(self, kind: str) -> LogEvent | None:
        for e in self.events:
            if e.kind == kind and e.dt is not None:
                return e
        return None

    def outputs(self) -> list[LogEvent]:
        return [e for e in self.events if e.kind == "output_write_start"]


def _parse_ts(raw: str) -> tuple[str, Any]:
    """Return ('full', datetime) | ('time', time) | ('invalid', None)."""
    raw = raw.strip()
    try:
        return "full", datetime.strptime(raw, FULL_FMT)
    except ValueError:
        pass
    try:
        return "time", datetime.strptime(raw, TIME_FMT).time()
    except ValueError:
        return "invalid", None


def parse_log(text: str, launch_local: datetime | None = None) -> ParsedLog:
    """Parse CityCAT log text and resolve every timestamp to a local datetime.

    Lines with only a time of day take the date of the previous dated event
    (or the launch date). If that makes time go backwards by more than 12 h a
    midnight rollover is inferred (+1 day) and flagged; a smaller backwards
    step is flagged as non-monotonic and left as is.
    """
    events: list[LogEvent] = []
    flags: list[str] = []
    untimed: list[str] = []
    for i, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        ev = None
        for kind, rx in KNOWN_EVENTS:
            m = rx.match(s)
            if m:
                ev = LogEvent(i, kind, s, m.group("ts"), file=m.groupdict().get("file"))
                break
        if ev is None:
            m = GENERIC_TIMED.match(s)
            if m:
                ev = LogEvent(i, "unrecognised_timed", m.group("label"), m.group("ts"))
        if ev is None:
            untimed.append(s)
            continue
        events.append(ev)

    current_date: date | None = launch_local.date() if launch_local else None
    prev: datetime | None = None
    for ev in events:
        kind, val = _parse_ts(ev.raw_ts)
        if kind == "invalid":
            ev.flags.append("invalid_timestamp")
            flags.append(f"invalid_timestamp:line{ev.line_no}")
            continue
        if kind == "full":
            dt = val
        else:
            if current_date is None:
                current_date = date(1900, 1, 1)
                flags.append("date_unknown_time_only_events")
            dt = datetime.combine(current_date, val)
            if prev is not None and dt < prev and (prev - dt) > ROLLOVER_THRESHOLD:
                dt += timedelta(days=1)
                ev.flags.append("date_rollover_inferred")
                flags.append(f"date_rollover_inferred:line{ev.line_no}")
        if prev is not None and dt < prev:
            ev.flags.append("non_monotonic")
            flags.append(f"non_monotonic:line{ev.line_no}")
        ev.dt = dt
        current_date = dt.date()
        if prev is None or dt > prev:
            prev = dt

    seen: dict[str, int] = {}
    for ev in events:
        if ev.kind == "output_write_start" and ev.file:
            if ev.file in seen:
                flags.append(f"duplicate_output_entry:{ev.file}")
            seen[ev.file] = ev.line_no
    return ParsedLog(events, flags, untimed)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def secs(a: datetime | None, b: datetime | None) -> float | None:
    if a is None or b is None:
        return None
    return (b - a).total_seconds()


def to_local_naive(iso: str | None, offset_minutes: int | None) -> datetime | None:
    """ISO 8601 (with or without offset) -> naive local datetime."""
    if not iso:
        return None
    s = iso.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)  # .NET writes 7 fractional digits
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt
    if offset_minutes is None:
        offset_minutes = int(dt.utcoffset().total_seconds() // 60)
    return dt.astimezone(timezone(timedelta(minutes=offset_minutes))).replace(tzinfo=None)


def fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        return f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else repr(v)
    if isinstance(v, datetime):
        return v.isoformat(sep=" ")
    if isinstance(v, (list, tuple)):
        return ";".join(fmt(x) for x in v)
    return str(v)


def write_csv(path: Path, columns: list[str], rows: Iterable[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for r in rows:
            unknown = set(r) - set(columns)
            if unknown:
                raise ValueError(f"row has columns not in schema of {path.name}: {sorted(unknown)}")
            w.writerow([fmt(r.get(c)) for c in columns])
    tmp.replace(path)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def ffloat(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def first_int(*vals: Any) -> int | None:
    for v in vals:
        if v is None or v == "":
            continue
        try:
            return int(v)
        except (TypeError, ValueError):
            continue
    return None


def gib(v: Any) -> float | None:
    f = ffloat(v)
    return None if f is None else f / 1024**3


# ---------------------------------------------------------------------------
# Per-run timing analysis
# ---------------------------------------------------------------------------
@dataclass
class RunContext:
    session_id: str
    run_id: str
    rainfall_id: int | None = None
    config_id: int | None = None
    mesh_mode: str = ""
    run_status: str = ""
    launch_local: datetime | None = None
    end_local: datetime | None = None
    end_to_end_s: float | None = None
    end_to_end_source: str = ""
    runtime_s: float | None = None
    frequency_s: float | None = None
    expected: list[tuple[int, float]] = field(default_factory=list)
    mtimes: dict[str, datetime] = field(default_factory=dict)
    poll_last_change: dict[str, datetime] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)


def floor_second(dt: datetime | None) -> datetime | None:
    """Runner times are floored to whole seconds before they are combined
    with CityCAT log times, which are truncated to the second."""
    return dt.replace(microsecond=0) if dt is not None else None


def analyse_run(ctx: RunContext, log_text: str | None) -> tuple[dict, list[dict], dict]:
    flags = list(ctx.flags)
    launch_s = floor_second(ctx.launch_local)
    end_s = floor_second(ctx.end_local)
    parsed = parse_log(log_text, ctx.launch_local) if log_text is not None else None
    if parsed is None:
        flags.append("citycat_log_missing")
    else:
        flags.extend(parsed.flags)

    def t(kind: str) -> datetime | None:
        if parsed is None:
            return None
        e = parsed.first(kind)
        return e.dt if e else None

    outputs_by_index: dict[int, LogEvent] = {}
    if parsed:
        for e in parsed.outputs():
            m = RSL_NAME.match(e.file or "")
            if not m:
                flags.append(f"unparsed_output_name:{e.file}")
                continue
            if ctx.rainfall_id is not None and (int(m["r"]) != ctx.rainfall_id or int(m["c"]) != ctx.config_id):
                flags.append(f"log_run_mismatch:{e.file}")
            k = int(m["k"])
            if k not in outputs_by_index:
                outputs_by_index[k] = e

    t0 = outputs_by_index.get(0).dt if 0 in outputs_by_index else None
    first_log = None
    if parsed:
        timed = [e.dt for e in parsed.events if e.dt is not None]
        first_log = min(timed) if timed else None
        last_log = max(timed) if timed else None
    else:
        last_log = None
    if launch_s and first_log and first_log < launch_s - timedelta(seconds=LOG_RESOLUTION_S):
        flags.append("log_predates_launch_possible_stale_log")

    # ---------------- initialization ----------------
    missing = [k for k in INIT_EVENT_ORDER if t(k) is None] if parsed else list(INIT_EVENT_ORDER)
    if parsed and t0 is None:
        missing.append("first_output_write_start")
    unrec = [f"{e.label}@{e.raw_ts}" for e in parsed.events if e.kind == "unrecognised_timed"] if parsed else []
    mesh_label = {"create": "mesh_creation", "reuse": "mesh_loading_or_regeneration"}.get(ctx.mesh_mode, "raster_generation")
    gen, rgen = t("generating_raster"), t("raster_generated")
    init = {
        "session_id": ctx.session_id, "run_id": ctx.run_id, "mesh_mode": ctx.mesh_mode,
        "run_status": ctx.run_status, "launch_local": ctx.launch_local,
        "t_generating_raster": gen, "t_raster_generated": rgen,
        "t_create_simulation_solution": t("create_simulation_solution"),
        "t_simulation_solution_created": t("simulation_solution_created"),
        "t_first_output_write_start": t0,
        "input_reading_s": secs(launch_s, gen),
        "remove_excess_cells_s": secs(t("remove_excess_cells"), t("remove_cells_within_buildings")),
        "building_cell_removal_s": secs(t("remove_cells_within_buildings"), t("cells_removed_within_buildings")),
        "green_area_location_s": secs(t("locate_green_areas"), t("green_areas_located")),
        "raster_finalisation_s": secs(t("green_areas_located"), rgen),
        "mesh_phase_label": mesh_label,
        "mesh_phase_s": secs(gen, rgen),
        "solution_setup_s": secs(t("create_simulation_solution"), t("simulation_solution_created")),
        "pre_first_output_s": secs(t("simulation_solution_created"), t0),
        "initialization_total_s": secs(launch_s, t0),
        "initialization_from_log_only_s": secs(gen, t0),
        "log_resolution_s": LOG_RESOLUTION_S,
        "missing_events": missing,
        "unrecognised_timed_events": unrec,
        "flags": [],
        "provenance": "CityCAT log (local time, truncated to 1 s); runner launch time floored to 1 s for mixed-clock durations (uncertainty +/-1 s)",
    }
    if ctx.launch_local is None:
        init["provenance"] = "CityCAT log only (no runner launch time)"

    # ---------------- per-output timings ----------------
    rows: list[dict] = []
    expected = ctx.expected or [(k, (k * ctx.frequency_s) if ctx.frequency_s else None) for k in sorted(outputs_by_index)]
    write_est: dict[int, float] = {}
    sum_write = 0.0
    sum_solver = 0.0
    n_solver = 0
    prev_dt: datetime | None = None
    prev_k: int | None = None
    for k, sim_t in expected:
        e = outputs_by_index.get(k)
        rflags: list[str] = []
        row = {"session_id": ctx.session_id, "run_id": ctx.run_id, "output_index": k, "sim_time_s": sim_t}
        if e is None:
            row["status"] = "not_in_log"
            row["file_name"] = ""
            rows.append(row)
            prev_dt = None
            prev_k = None
            continue
        row["file_name"] = e.file
        row["status"] = "logged"
        row["log_write_start_local"] = e.dt
        rflags.extend(e.flags)
        if e.dt is not None and prev_dt is not None and prev_k == k - 1:
            interval = secs(prev_dt, e.dt)
            row["output_interval_wallclock_s"] = interval
            if interval and interval > 0 and ctx.frequency_s:
                row["sim_seconds_per_wall_second"] = ctx.frequency_s / interval
            if prev_k in write_est and interval is not None:
                est = interval - write_est[prev_k]
                row["solver_and_overhead_est_s"] = est
                row["solver_est_source"] = "output interval minus estimated write time of previous file"
                if est < 0:
                    rflags.append("negative_estimate_within_clock_resolution")
                sum_solver += est
                n_solver += 1
            elif interval is not None:
                row["solver_est_source"] = "unavailable: no write-time estimate for previous file"
        mt = ctx.mtimes.get(e.file or "")
        if mt is not None:
            row["file_mtime_local"] = mt
            if e.dt is not None:
                w = secs(e.dt, mt)
                row["write_duration_est_s"] = w
                row["write_duration_est_source"] = "estimate: filesystem last-write time minus log write-start (1 s log resolution)"
                if w is not None and w < -LOG_RESOLUTION_S:
                    rflags.append("mtime_before_log_start")
                if w is not None:
                    write_est[k] = max(w, 0.0)
                    sum_write += max(w, 0.0)
        pl = ctx.poll_last_change.get(e.file or "")
        if pl is not None:
            row["poll_last_size_change_local"] = pl
            if e.dt is not None:
                row["write_duration_poll_est_s"] = secs(e.dt, pl)
        row["flags"] = rflags
        rows.append(row)
        prev_dt, prev_k = e.dt, k

    # ---------------- summary ----------------
    logged = [k for k, _ in expected if k in outputs_by_index]
    last_k = max(logged) if logged else None
    t_last = outputs_by_index[last_k].dt if last_k is not None else None
    output_phase = secs(t0, t_last)
    final_phase = secs(t_last, end_s)
    init_total = init["initialization_total_s"]
    residual = None
    if None not in (ctx.end_to_end_s, init_total, output_phase, final_phase):
        residual = ctx.end_to_end_s - (init_total + output_phase + final_phase)
    exp_k = [k for k, _ in expected]
    if exp_k and logged and len(logged) < len(exp_k):
        flags.append(f"outputs_missing_in_log:{len(exp_k) - len(logged)}")
    sm = ctx.summary
    overall = None
    if ctx.runtime_s and ctx.end_to_end_s and ctx.run_status == "completed_validated":
        overall = ctx.runtime_s / ctx.end_to_end_s
    perf = {
        "session_id": ctx.session_id, "run_id": ctx.run_id, "rainfall_id": ctx.rainfall_id,
        "config_id": ctx.config_id, "mesh_mode": ctx.mesh_mode, "run_status": ctx.run_status,
        "execution_status": sm.get("execution_status"), "output_status": sm.get("output_status"),
        "hydro_qc_status": sm.get("hydro_qc_status"), "exit_code": sm.get("exit_code"),
        "end_to_end_s": ctx.end_to_end_s, "end_to_end_source": ctx.end_to_end_source,
        "log_span_s": secs(first_log, last_log),
        "initialization_total_s": init_total, "mesh_phase_label": mesh_label, "mesh_phase_s": init["mesh_phase_s"],
        "output_phase_s": output_phase, "final_phase_s": final_phase, "decomposition_residual_s": residual,
        "sum_write_est_s": sum_write if write_est else None,
        "sum_solver_and_overhead_est_s": sum_solver if n_solver else None,
        "expected_outputs": len(exp_k) if ctx.expected else None, "logged_outputs": len(logged),
        "valid_outputs": sm.get("valid_outputs"), "simulation_runtime_s": ctx.runtime_s,
        "sim_seconds_per_wall_second_overall": overall,
        "cpu_total_s": ffloat(sm.get("cpu_total_s")), "mean_cpu_cores_used": ffloat(sm.get("mean_cpu_cores_used")),
        "peak_working_set_gib": gib(sm.get("peak_working_set_bytes")),
        "peak_working_set_source": sm.get("peak_working_set_source"),
        "peak_private_gib": gib(sm.get("peak_private_bytes")),
        "min_system_free_ram_gib": gib(sm.get("min_system_free_ram_bytes")),
        "n_resource_samples": sm.get("n_resource_samples"),
        "flags": sorted(set(flags)),
    }
    init["flags"] = sorted(set(flags))
    return init, rows, perf


# ---------------------------------------------------------------------------
# Session analysis
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def analyse_session(session_dir: Path, out_dir: Path | None = None) -> dict:
    session_dir = session_dir.resolve()
    out_dir = (out_dir or session_dir / "analysis").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    smeta = load_json(session_dir / "session_metadata.json") or {}
    session_id = smeta.get("session_id", session_dir.name)
    summary_rows = {r["run_id"]: r for r in read_csv(session_dir / "simulation_summary.csv")}
    inventory = read_csv(session_dir / "output_inventory.csv")
    observations = read_csv(session_dir / "output_observations.csv")
    runs_dir = session_dir / "runs"
    run_ids = list(summary_rows)
    if runs_dir.exists():
        for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            if d.name not in summary_rows:
                run_ids.append(d.name)

    init_rows, ts_rows, perf_rows = [], [], []
    report_runs = []
    for rid in run_ids:
        sm = summary_rows.get(rid, {})
        meta = load_json(runs_dir / rid / "run_metadata.json") or {}
        flags: list[str] = []
        status = sm.get("run_status") or ""
        if not sm:
            st = meta.get("status", "unknown")
            status = "incomplete_unknown_runner_terminated" if st in ("launching", "running", "preparing") else f"no_summary_row:{st}"
            flags.append("no_summary_row_reconstructed_from_metadata")
        offset = meta.get("utc_offset_minutes_at_launch")
        off_end = meta.get("utc_offset_minutes_at_end")
        if offset is not None and off_end is not None and offset != off_end:
            flags.append("utc_offset_changed_during_run_mixed_clock_values_unreliable")
        launch = to_local_naive(meta.get("launch_local") or sm.get("launch_local"), offset)
        end = to_local_naive(meta.get("end_local") or sm.get("end_local"), offset)
        expected = [(int(e["index"]), float(e["time_s"])) for e in meta.get("expected_outputs", []) or []]
        mt = {r["file_name"]: to_local_naive(r.get("last_write_utc"), offset) for r in inventory if r.get("run_id") == rid}
        pl = {r["file_name"]: to_local_naive(r.get("last_size_change_utc"), offset) for r in observations if r.get("run_id") == rid}
        ctx = RunContext(
            session_id=session_id, run_id=rid,
            rainfall_id=first_int(sm.get("rainfall_id"), meta.get("rainfall_id")),
            config_id=first_int(sm.get("config_id"), meta.get("config_id")),
            mesh_mode=sm.get("mesh_mode") or meta.get("mesh_mode", ""), run_status=status,
            launch_local=launch, end_local=end,
            end_to_end_s=ffloat(sm.get("wall_clock_s")), end_to_end_source=sm.get("wall_clock_source", ""),
            runtime_s=ffloat(sm.get("simulation_runtime_s")) or ffloat(meta.get("simulation_runtime_s")),
            frequency_s=ffloat(sm.get("output_frequency_s")) or ffloat(meta.get("output_frequency_s")),
            expected=expected, mtimes={k: v for k, v in mt.items() if v}, poll_last_change={k: v for k, v in pl.items() if v},
            summary=sm, flags=flags,
        )
        launched = sm.get("execution_status", "not_launched") != "not_launched" or not sm
        log_path = runs_dir / rid / "CityCat_Log.txt"
        if not launched:
            perf_rows.append({c: None for c in PERF_COLUMNS} | {
                "session_id": session_id, "run_id": rid, "rainfall_id": ctx.rainfall_id, "config_id": ctx.config_id,
                "mesh_mode": ctx.mesh_mode, "run_status": status, "execution_status": sm.get("execution_status"),
                "output_status": sm.get("output_status"), "hydro_qc_status": sm.get("hydro_qc_status"),
                "flags": ["not_launched"]})
            report_runs.append({"run_id": rid, "run_status": status, "launched": False})
            continue
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else None
        init, rows, perf = analyse_run(ctx, log_text)
        init_rows.append(init)
        ts_rows.extend(rows)
        perf_rows.append(perf)
        report_runs.append({"run_id": rid, "run_status": status, "launched": True, "flags": perf["flags"]})

    write_csv(out_dir / "initialization_timings.csv", INIT_COLUMNS, init_rows)
    write_csv(out_dir / "timestep_timings.csv", TIMESTEP_COLUMNS, ts_rows)
    write_csv(out_dir / "performance_summary.csv", PERF_COLUMNS, perf_rows)
    report = {
        "tool": "analyse_citycat_performance.py", "tool_version": TOOL_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(), "session_dir": str(session_dir),
        "session_id": session_id, "session_status": smeta.get("status"),
        "host": {k: smeta.get("host", {}).get(k) for k in ("hostname", "logical_processors_env", "logical_processors_cim", "total_physical_memory_bytes", "processor_names")},
        "executable": smeta.get("executable"),
        "runs": report_runs,
        "definitions": DEFINITIONS,
    }
    with open(out_dir / "analysis_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return report


DEFINITIONS = {
    "end_to_end_s": "runner monotonic stopwatch from immediately before process launch to process exit",
    "initialization_total_s": "launch (runner clock) to 'Started writing' of T0 (CityCAT log, 1 s resolution)",
    "mesh_phase_s": "'Generating raster' to 'Raster Generated'; mesh creation under -cmesh, loading/regeneration otherwise (to be confirmed per executable)",
    "output_interval_wallclock_s": "difference of consecutive 'Started writing' log times: wall-clock time of one output interval, NOT an exact solver time",
    "write_duration_est_s": "estimate: file last-write time minus its log write-start time",
    "solver_and_overhead_est_s": "estimate: output interval minus the estimated write time of the previous file",
    "final_phase_s": "last 'Started writing' to process exit (last RSL, max-depth file, teardown); mixed clocks, runner time floored to 1 s",
    "decomposition_residual_s": "end_to_end_s minus (initialization + output phase + final phase); non-zero by clock resolution and launch overhead",
}


# ---------------------------------------------------------------------------
# Output comparison (mesh-reuse equivalence test)
# ---------------------------------------------------------------------------
def _rsl_index(directory: Path) -> dict[int, Path]:
    out = {}
    for p in directory.glob("*.rsl"):
        m = RSL_NAME.match(p.name)
        if m:
            out[int(m["k"])] = p
    return out


def compare_rsl_files(a: Path, b: Path, abs_tol: float) -> dict:
    res = {"file_a": a.name, "file_b": b.name, "rows_a": 0, "rows_b": 0, "coordinate_mismatches": 0,
           "max_abs_diff_depth": 0.0, "max_abs_diff_vx": 0.0, "max_abs_diff_vy": 0.0, "nonfinite_rows": 0}
    with open(a, encoding="ascii", errors="replace") as fa, open(b, encoding="ascii", errors="replace") as fb:
        ha, hb = fa.readline(), fb.readline()
        res["header_time_a"] = ha.split()[-1] if ha.split() else ""
        res["header_time_b"] = hb.split()[-1] if hb.split() else ""
        while True:
            la, lb = fa.readline(), fb.readline()
            if not la and not lb:
                break
            if la:
                res["rows_a"] += 1
            if lb:
                res["rows_b"] += 1
            if not la or not lb:
                continue
            ta, tb = la.split(), lb.split()
            if len(ta) != 5 or len(tb) != 5 or ta[0] != tb[0] or ta[1] != tb[1]:
                res["coordinate_mismatches"] += 1
                continue
            for col, i in (("depth", 2), ("vx", 3), ("vy", 4)):
                va, vb = float(ta[i]), float(tb[i])
                if not (math.isfinite(va) and math.isfinite(vb)):
                    res["nonfinite_rows"] += 1
                    continue
                d = abs(va - vb)
                key = f"max_abs_diff_{col}"
                if d > res[key]:
                    res[key] = d
    same = (res["rows_a"] == res["rows_b"] and res["coordinate_mismatches"] == 0 and res["nonfinite_rows"] == 0
            and res["header_time_a"] == res["header_time_b"]
            and max(res["max_abs_diff_depth"], res["max_abs_diff_vx"], res["max_abs_diff_vy"]) <= abs_tol)
    res["status"] = "equal_within_tolerance" if same else "different"
    return res


def compare_outputs(dir_a: Path, dir_b: Path, abs_tol: float, out_csv: Path | None) -> int:
    ia, ib = _rsl_index(dir_a), _rsl_index(dir_b)
    rows = []
    for k in sorted(set(ia) | set(ib)):
        if k not in ia or k not in ib:
            rows.append({"output_index": k, "file_a": ia[k].name if k in ia else "", "file_b": ib[k].name if k in ib else "",
                         "status": "missing_in_a" if k not in ia else "missing_in_b"})
            continue
        r = compare_rsl_files(ia[k], ib[k], abs_tol)
        r["output_index"] = k
        rows.append(r)
    if out_csv:
        write_csv(out_csv, COMPARE_COLUMNS, rows)
    ok = bool(rows) and all(r["status"] == "equal_within_tolerance" for r in rows)
    for r in rows:
        print(f"T{r['output_index']}: {r['status']}  depth {fmt(r.get('max_abs_diff_depth'))}  vx {fmt(r.get('max_abs_diff_vx'))}  vy {fmt(r.get('max_abs_diff_vy'))}")
    print("RESULT:", "EQUAL" if ok else "DIFFERENT", f"(abs_tol={abs_tol})")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("session", help="analyse a run_citycat_batch.ps1 session directory")
    s.add_argument("--session-dir", required=True, type=Path)
    s.add_argument("--out-dir", type=Path)
    lg = sub.add_parser("log", help="analyse one raw CityCat_Log.txt")
    lg.add_argument("--log", required=True, type=Path)
    lg.add_argument("--run-id", default="")
    lg.add_argument("--runtime", type=float, help="SimulationRunTime (s)")
    lg.add_argument("--frequency", type=float, help="OutputFrequency (s)")
    lg.add_argument("--mesh-mode", default="", choices=["", "create", "reuse", "none"])
    lg.add_argument("--launch-local", help="process launch, local ISO time (optional)")
    lg.add_argument("--end-local", help="process exit, local ISO time (optional)")
    lg.add_argument("--rsl-dir", type=Path, help="directory with this run's RSL files (adds mtime-based write estimates)")
    lg.add_argument("--out-dir", type=Path, required=True)
    c = sub.add_parser("compare-outputs", help="compare RSL outputs of two runs (mesh-reuse equivalence)")
    c.add_argument("--dir-a", required=True, type=Path)
    c.add_argument("--dir-b", required=True, type=Path)
    c.add_argument("--abs-tol", type=float, default=0.0)
    c.add_argument("--out-csv", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "session":
        if not args.session_dir.is_dir():
            ap.error(f"not a directory: {args.session_dir}")
        rep = analyse_session(args.session_dir, args.out_dir)
        print(f"analysed {len(rep['runs'])} run(s); outputs in {(args.out_dir or args.session_dir / 'analysis')}")
        return 0
    if args.cmd == "log":
        text = args.log.read_text(encoding="utf-8", errors="replace")
        expected = []
        if args.runtime and args.frequency:
            n = int(math.floor(args.runtime / args.frequency + 1e-9))
            expected = [(k, k * args.frequency) for k in range(n + 1)]
        launch = to_local_naive(args.launch_local, None)
        end = to_local_naive(args.end_local, None)
        e2e = secs(launch, end)
        m = re.search(r"R(\d+)_C(\d+)_T\d+_", text)
        ctx = RunContext(session_id="", run_id=args.run_id or args.log.stem,
                         rainfall_id=int(m.group(1)) if m else None, config_id=int(m.group(2)) if m else None,
                         mesh_mode=args.mesh_mode, run_status="unknown_raw_log", launch_local=launch, end_local=end,
                         end_to_end_s=e2e, end_to_end_source="--launch-local/--end-local (wall clock)" if e2e is not None else "",
                         runtime_s=args.runtime, frequency_s=args.frequency, expected=expected)
        if args.rsl_dir:
            for p in args.rsl_dir.glob("*.rsl"):
                ctx.mtimes[p.name] = datetime.fromtimestamp(p.stat().st_mtime)
        init, rows, perf = analyse_run(ctx, text)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_csv(args.out_dir / "initialization_timings.csv", INIT_COLUMNS, [init])
        write_csv(args.out_dir / "timestep_timings.csv", TIMESTEP_COLUMNS, rows)
        write_csv(args.out_dir / "performance_summary.csv", PERF_COLUMNS, [perf])
        print(f"wrote timing tables to {args.out_dir}")
        return 0
    if args.cmd == "compare-outputs":
        return compare_outputs(args.dir_a, args.dir_b, args.abs_tol, args.out_csv)
    return 2


if __name__ == "__main__":
    sys.exit(main())
