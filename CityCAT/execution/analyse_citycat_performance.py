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
    python analyse_citycat_performance.py compare-outputs --dir-a A --dir-b B --runtime 900 --frequency 300 \
        [--expected-cells 400] [--abs-tol 0] [--neg-depth-tol 0] [--out-csv diff.csv]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from array import array
import json
import math
import os
import re
import struct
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
    "log_resolution_s", "missing_events", "unrecognised_timed_events", "timing_qc_status", "flags", "provenance",
    "timing_provenance",
]
TIMESTEP_COLUMNS = [
    "session_id", "run_id", "output_index", "sim_time_s", "file_name", "status",
    "log_write_start_local", "output_interval_wallclock_s", "sim_seconds_per_wall_second",
    "file_mtime_local", "write_duration_est_s", "write_duration_est_source",
    "poll_last_size_change_local", "write_duration_poll_est_s",
    "solver_and_overhead_est_s", "solver_est_source", "timing_qc_status", "flags", "timing_provenance",
]
PERF_COLUMNS = [
    "session_id", "run_id", "rainfall_id", "config_id", "mesh_mode", "run_status",
    "execution_status", "output_status", "hydro_qc_status", "timing_qc_status", "exit_code",
    "end_to_end_s", "end_to_end_source", "launch_delay_s", "launch_delay_source", "process_runtime_s", "process_runtime_source",
    "log_span_s",
    "initialization_total_s", "mesh_phase_label", "mesh_phase_s", "output_phase_s", "final_phase_s",
    "decomposition_residual_s", "sum_write_est_s", "sum_solver_and_overhead_est_s",
    "expected_outputs", "logged_outputs", "valid_outputs", "simulation_runtime_s",
    "sim_seconds_per_wall_second_overall",
    "cpu_total_s", "cpu_time_source", "mean_cpu_cores_used", "peak_working_set_gib", "peak_working_set_source",
    "peak_private_gib", "min_system_free_ram_gib", "n_resource_samples",
    "qc_duration_s", "mesh_bookkeeping_s", "backup_duration_s",
    "active_cells", "cellsize_m", "ncols", "nrows", "total_output_bytes", "n_outputs",
    "runtime_basis", "runtime_basis_s", "wall_s_per_sim_hour", "runtime_s_per_sim_hour",
    "runtime_s_per_sim_hour_per_million_cells", "cpu_core_hours", "solver_est_s_per_sim_hour", "mesh_phase_share",
    "mesh_creation_cost_s",
    "contention_flag", "contention_reasons", "mean_system_cpu_pct_excl_citycat", "max_other_citycat_processes",
    "max_pages_input_per_s", "page_fault_count", "io_read_bytes", "io_write_bytes",
    "flags", "timing_provenance",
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
    grid: dict = field(default_factory=dict)


def floor_second(dt: datetime | None) -> datetime | None:
    """Runner times are floored to whole seconds before they are combined
    with CityCAT log times, which are truncated to the second."""
    return dt.replace(microsecond=0) if dt is not None else None


# Provenance classes (see DEFINITIONS["provenance_classes"]).
INIT_PROVENANCE = {
    **{c: "log_timestamp_1s" for c in ("t_generating_raster", "t_raster_generated", "t_create_simulation_solution",
                                        "t_simulation_solution_created", "t_first_output_write_start")},
    **{c: "log_measured_1s" for c in ("remove_excess_cells_s", "building_cell_removal_s", "green_area_location_s",
                                       "raster_finalisation_s", "mesh_phase_s", "solution_setup_s",
                                       "pre_first_output_s", "initialization_from_log_only_s")},
    "input_reading_s": "mixed_clock_pm1s", "initialization_total_s": "mixed_clock_pm1s",
}
INIT_LOG_DERIVED = list(INIT_PROVENANCE)
TIMESTEP_PROVENANCE = {
    "log_write_start_local": "log_timestamp_1s", "output_interval_wallclock_s": "log_measured_1s",
    "sim_seconds_per_wall_second": "derived_from_log_measured_1s", "file_mtime_local": "filesystem_timestamp",
    "write_duration_est_s": "estimate_mtime_minus_log", "poll_last_size_change_local": "poll_observation",
    "write_duration_poll_est_s": "estimate_poll_upper_bound", "solver_and_overhead_est_s": "estimate_mtime_minus_log",
}
TIMESTEP_LOG_DERIVED = ["log_write_start_local", "output_interval_wallclock_s", "sim_seconds_per_wall_second",
                        "write_duration_est_s", "write_duration_poll_est_s", "solver_and_overhead_est_s",
                        "write_duration_est_source", "solver_est_source"]
TIMESTEP_ESTIMATES = ["write_duration_est_s", "write_duration_poll_est_s", "solver_and_overhead_est_s",
                      "write_duration_est_source", "solver_est_source"]
PERF_PROVENANCE = {
    "end_to_end_s": "exact_stopwatch", "log_span_s": "log_measured_1s", "initialization_total_s": "mixed_clock_pm1s",
    "mesh_phase_s": "log_measured_1s", "output_phase_s": "log_measured_1s", "final_phase_s": "mixed_clock_pm1s",
    "decomposition_residual_s": "derived_mixed_clock", "sum_write_est_s": "estimate_mtime_minus_log",
    "sum_solver_and_overhead_est_s": "estimate_mtime_minus_log",
    "sim_seconds_per_wall_second_overall": "derived_from_exact_stopwatch",
    "cpu_total_s": "exact_process_counter", "mean_cpu_cores_used": "derived_from_exact_stopwatch",
    "peak_working_set_gib": "exact_os_peak_counter", "peak_private_gib": "exact_os_peak_counter",
    "min_system_free_ram_gib": "sampled_lower_bound",
    "qc_duration_s": "exact_stopwatch", "mesh_bookkeeping_s": "exact_stopwatch", "backup_duration_s": "exact_stopwatch",
    "mean_system_cpu_pct_excl_citycat": "estimate_sampled_system_counter", "max_pages_input_per_s": "sampled_system_counter",
    "launch_delay_s": "os_process_time_minus_runner_clock", "process_runtime_s": "os_process_times",
    "runtime_basis_s": "os_process_times", "wall_s_per_sim_hour": "derived_from_exact_stopwatch",
    "runtime_s_per_sim_hour": "derived_from_os_process_times", "runtime_s_per_sim_hour_per_million_cells": "derived_from_os_process_times",
    "cpu_core_hours": "derived_from_exact_process_counter", "solver_est_s_per_sim_hour": "derived_from_estimates",
    "mesh_phase_share": "derived_mixed_clock", "mesh_creation_cost_s": "log_measured_1s",
    "page_fault_count": "exact_process_counter", "io_read_bytes": "exact_process_counter", "io_write_bytes": "exact_process_counter",
}
PERF_LOG_DERIVED = ["log_span_s", "initialization_total_s", "mesh_phase_s", "output_phase_s", "final_phase_s",
                    "decomposition_residual_s", "sum_write_est_s", "sum_solver_and_overhead_est_s"]
# Flags that make every log-derived timing of a run untrustworthy.
UNRELIABLE_FLAG_PREFIXES = ("non_monotonic", "log_run_mismatch", "duplicate_output_entry", "duplicate_output_index",
                            "log_predates_launch", "utc_offset_changed", "runner_citycat_log_status")
RUNNER_UNRELIABLE_LOG_STATUS = ("stale_suspected_mtime_before_launch", "mismatch_other_run_files")


def provenance_label(row: dict, mapping: dict[str, str], overrides: dict[str, str] | None = None) -> str:
    """'column=class;...' for every populated timing column of a row."""
    overrides = overrides or {}
    parts = [f"{c}={overrides.get(c, cls)}" for c, cls in mapping.items() if row.get(c) not in (None, "", [])]
    return ";".join(parts)


def timing_status(unreliable: list[str], warnings: list[str], available: bool) -> str:
    if not available:
        return "unavailable"
    if unreliable:
        return "unreliable"
    return "ok_with_warnings" if warnings else "ok"


def analyse_run(ctx: RunContext, log_text: str | None) -> tuple[dict, list[dict], dict]:
    flags = list(ctx.flags)
    launch_s = floor_second(ctx.launch_local)
    end_s = floor_second(ctx.end_local)
    parsed = parse_log(log_text, ctx.launch_local) if log_text is not None else None
    sm = ctx.summary
    if parsed is None:
        flags.append("citycat_log_missing")
    else:
        flags.extend(parsed.flags)
    runner_log_status = sm.get("citycat_log_status") or ""
    if runner_log_status in RUNNER_UNRELIABLE_LOG_STATUS:
        flags.append(f"runner_citycat_log_status:{runner_log_status}")

    def t(kind: str) -> datetime | None:
        if parsed is None:
            return None
        e = parsed.first(kind)
        return e.dt if e else None

    # Output events of another rainfall/config are listed in flags and
    # excluded from every timing calculation.
    outputs_by_index: dict[int, LogEvent] = {}
    excluded: set[int] = set()
    if parsed:
        for e in parsed.outputs():
            m = RSL_NAME.match(e.file or "")
            if not m:
                flags.append(f"unparsed_output_name:{e.file}")
                excluded.add(e.line_no)
                continue
            if ctx.rainfall_id is not None and (int(m["r"]) != ctx.rainfall_id or
                                                (ctx.config_id is not None and int(m["c"]) != ctx.config_id)):
                flags.append(f"log_run_mismatch:{e.file}")
                excluded.add(e.line_no)
                continue
            k = int(m["k"])
            if k in outputs_by_index:
                if outputs_by_index[k].file != e.file:
                    flags.append(f"duplicate_output_index:{k}")
                continue
            outputs_by_index[k] = e

    t0 = outputs_by_index.get(0).dt if 0 in outputs_by_index else None
    first_log = last_log = None
    if parsed:
        timed = [e.dt for e in parsed.events if e.dt is not None and e.line_no not in excluded]
        first_log = min(timed) if timed else None
        last_log = max(timed) if timed else None
    if launch_s and first_log and first_log < launch_s - timedelta(seconds=LOG_RESOLUTION_S):
        flags.append("log_predates_launch_possible_stale_log")
    log_available = first_log is not None
    if parsed is not None and not log_available:
        flags.append("citycat_log_has_no_timed_events")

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
    unreliable_rows: list[int] = []
    prev_dt: datetime | None = None
    prev_k: int | None = None
    for k, sim_t in expected:
        e = outputs_by_index.get(k)
        rflags: list[str] = []
        row_unreliable: list[str] = []
        row = {"session_id": ctx.session_id, "run_id": ctx.run_id, "output_index": k, "sim_time_s": sim_t}
        mt_name = e.file if e is not None else None
        if e is None:
            row["status"] = "not_in_log"
            row["file_name"] = ""
            row["_rflags"], row["_unreliable"] = rflags, row_unreliable
            rows.append(row)
            prev_dt = None
            prev_k = None
            continue
        row["file_name"] = e.file
        row["status"] = "logged"
        row["log_write_start_local"] = e.dt
        rflags.extend(e.flags)
        if "non_monotonic" in e.flags:
            row_unreliable.append("non_monotonic")
        mt = ctx.mtimes.get(mt_name or "")
        w = None
        if mt is not None:
            row["file_mtime_local"] = mt
            if e.dt is not None:
                w = secs(e.dt, mt)
                row["write_duration_est_s"] = w
                row["write_duration_est_source"] = "estimate: filesystem last-write time minus log write-start (1 s log resolution)"
                if w is not None and w < -LOG_RESOLUTION_S:
                    rflags.append("mtime_before_log_start_beyond_clock_resolution")
                    row_unreliable.append("negative_write_estimate")
        if e.dt is not None and prev_dt is not None and prev_k == k - 1:
            interval = secs(prev_dt, e.dt)
            row["output_interval_wallclock_s"] = interval
            if interval and interval > 0 and ctx.frequency_s:
                row["sim_seconds_per_wall_second"] = ctx.frequency_s / interval
            if prev_k in write_est and interval is not None:
                est = interval - write_est[prev_k]
                row["solver_and_overhead_est_s"] = est
                row["solver_est_source"] = "estimate: output interval minus estimated write time of previous file"
                if est < -LOG_RESOLUTION_S:
                    rflags.append("negative_solver_estimate_beyond_clock_resolution")
                    row_unreliable.append("negative_solver_estimate")
                elif est < 0:
                    rflags.append("negative_estimate_within_clock_resolution")
            elif interval is not None:
                row["solver_est_source"] = "unavailable: no write-time estimate for previous file"
        if row_unreliable:
            unreliable_rows.append(k)
        else:
            if w is not None:
                write_est[k] = max(w, 0.0)
                sum_write += max(w, 0.0)
            if row.get("solver_and_overhead_est_s") is not None:
                sum_solver += row["solver_and_overhead_est_s"]
                n_solver += 1
        pl = ctx.poll_last_change.get(mt_name or "")
        if pl is not None:
            row["poll_last_size_change_local"] = pl
            if e.dt is not None:
                row["write_duration_poll_est_s"] = secs(e.dt, pl)
        row["_rflags"], row["_unreliable"] = rflags, row_unreliable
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
    if unreliable_rows:
        flags.append("unreliable_timestep_estimates:" + ",".join(str(k) for k in unreliable_rows))
        flags.append("estimate_sums_suppressed_unreliable_rows")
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
        "sum_write_est_s": sum_write if write_est and not unreliable_rows else None,
        "sum_solver_and_overhead_est_s": sum_solver if n_solver and not unreliable_rows else None,
        "expected_outputs": len(exp_k) if ctx.expected else None, "logged_outputs": len(logged),
        "valid_outputs": sm.get("valid_outputs"), "simulation_runtime_s": ctx.runtime_s,
        "sim_seconds_per_wall_second_overall": overall,
        "cpu_total_s": ffloat(sm.get("cpu_total_s")), "cpu_time_source": sm.get("cpu_time_source"),
        "mean_cpu_cores_used": ffloat(sm.get("mean_cpu_cores_used")),
        "peak_working_set_gib": gib(sm.get("peak_working_set_bytes")),
        "peak_working_set_source": sm.get("peak_working_set_source"),
        "peak_private_gib": gib(sm.get("peak_private_bytes")),
        "min_system_free_ram_gib": gib(sm.get("min_system_free_ram_bytes")),
        "n_resource_samples": sm.get("n_resource_samples"),
        "qc_duration_s": ffloat(sm.get("qc_duration_s")), "mesh_bookkeeping_s": ffloat(sm.get("mesh_bookkeeping_s")),
        "backup_duration_s": ffloat(sm.get("backup_duration_s")),
        "contention_flag": sm.get("contention_flag"), "contention_reasons": sm.get("contention_reasons"),
        "mean_system_cpu_pct_excl_citycat": ffloat(sm.get("mean_system_cpu_pct_excl_citycat")),
        "max_other_citycat_processes": sm.get("max_other_citycat_processes"),
        "max_pages_input_per_s": ffloat(sm.get("max_pages_input_per_s")),
        "page_fault_count": sm.get("page_fault_count"), "io_read_bytes": sm.get("io_read_bytes"), "io_write_bytes": sm.get("io_write_bytes"),
    }

    # ---------------- timing QC ----------------
    flags = sorted(set(flags))
    unreliable = [f for f in flags if f.startswith(UNRELIABLE_FLAG_PREFIXES)]
    warnings = [f for f in flags if f not in unreliable] + (["missing_events"] if missing else [])
    run_qc = timing_status(unreliable, warnings, log_available)
    suppress = run_qc in ("unreliable", "unavailable")
    if suppress:
        for c in INIT_LOG_DERIVED:
            init[c] = None
        for c in PERF_LOG_DERIVED:
            perf[c] = None
        flags.append(f"log_derived_timings_suppressed:{run_qc}")
    init["timing_qc_status"] = perf["timing_qc_status"] = run_qc
    init["flags"] = perf["flags"] = flags

    for row in rows:
        rflags, row_unrel = row.pop("_rflags"), row.pop("_unreliable")
        if suppress:
            row["timing_qc_status"] = run_qc
            for c in TIMESTEP_LOG_DERIVED:
                row.pop(c, None)
            rflags.append(f"log_derived_timings_suppressed:{run_qc}")
        elif row_unrel:
            row["timing_qc_status"] = "unreliable"
            for c in TIMESTEP_ESTIMATES:
                row.pop(c, None)
            rflags.append("estimates_suppressed:" + ",".join(row_unrel))
        elif row["status"] == "not_in_log":
            row["timing_qc_status"] = "unavailable"
        else:
            row["timing_qc_status"] = "ok_with_warnings" if (rflags or run_qc == "ok_with_warnings") else "ok"
        row["flags"] = rflags
        row["timing_provenance"] = provenance_label(row, TIMESTEP_PROVENANCE)

    add_normalised_metrics(ctx, perf, rows, flags)
    init["timing_provenance"] = provenance_label(init, INIT_PROVENANCE)
    over: dict[str, str] = {}
    if perf.get("runtime_basis") == "wall_clock_s_fallback":
        for c in ("runtime_basis_s", "runtime_s_per_sim_hour", "runtime_s_per_sim_hour_per_million_cells"):
            over[c] = "derived_from_exact_stopwatch_fallback"
    e2e_src = (ctx.end_to_end_source or "").lower()
    if "interrupt" in e2e_src or sm.get("execution_status") in ("interrupted", "timeout_killed", "runner_error"):
        over["end_to_end_s"] = "lower_bound_stopwatch_until_termination"
    elif e2e_src and "stopwatch" not in e2e_src:
        over["end_to_end_s"] = "wall_clock_difference"
    if "lower bound" in (sm.get("cpu_time_source") or ""):
        over["cpu_total_s"] = over["mean_cpu_cores_used"] = "lower_bound_last_sample"
    if "after exit" not in (sm.get("peak_working_set_source") or "after exit"):
        over["peak_working_set_gib"] = "lower_bound_sampled"
    if "after exit" not in (sm.get("peak_private_source") or "after exit"):
        over["peak_private_gib"] = "lower_bound_sampled"
    perf["timing_provenance"] = provenance_label(perf, PERF_PROVENANCE, over)
    return init, rows, perf


NORMALISED_STATUSES = ("completed_validated", "completed_quick_validated")


def add_normalised_metrics(ctx: RunContext, perf: dict, rows: list[dict], flags: list[str]) -> None:
    """Pass-through and derived metrics for comparing resolutions, catchments
    and surrogates (formulas in DEFINITIONS["normalised_metrics"])."""
    sm = ctx.summary or {}
    perf["launch_delay_s"] = ffloat(sm.get("launch_delay_s"))
    perf["launch_delay_source"] = sm.get("launch_delay_source")
    perf["process_runtime_s"] = ffloat(sm.get("process_runtime_s"))
    perf["process_runtime_source"] = sm.get("process_runtime_source")
    rows_s = str(sm.get("rsl_data_rows") or "")
    active = int(rows_s) if rows_s.isdigit() and sm.get("output_status") == "complete" else None
    grid = ctx.grid or {}
    perf.update(active_cells=active, cellsize_m=ffloat(grid.get("cellsize")), ncols=first_int(grid.get("ncols")),
                nrows=first_int(grid.get("nrows")), total_output_bytes=first_int(sm.get("total_output_bytes")),
                n_outputs=first_int(sm.get("found_outputs")))
    cpu = perf.get("cpu_total_s")
    if cpu is not None:
        perf["cpu_core_hours"] = cpu / 3600.0
    sim_h = ctx.runtime_s / 3600.0 if ctx.runtime_s else None
    if ctx.run_status in NORMALISED_STATUSES and sim_h:
        basis, name = perf["process_runtime_s"], "process_runtime_s"
        if basis is None:
            basis, name = ctx.end_to_end_s, "wall_clock_s_fallback"
            flags.append("runtime_basis_wall_clock_fallback")
        if basis is not None:
            perf["runtime_basis"], perf["runtime_basis_s"] = name, basis
            perf["runtime_s_per_sim_hour"] = basis / sim_h
            if active:
                perf["runtime_s_per_sim_hour_per_million_cells"] = perf["runtime_s_per_sim_hour"] / (active / 1e6)
        if ctx.end_to_end_s is not None:
            perf["wall_s_per_sim_hour"] = ctx.end_to_end_s / sim_h
    else:
        flags.append(f"normalised_metrics_not_computed:{ctx.run_status or 'unknown'}")
    n_solver = sum(1 for r in rows if r.get("solver_and_overhead_est_s") is not None)
    if perf.get("timing_qc_status") == "ok" and perf.get("sum_solver_and_overhead_est_s") is not None and n_solver and ctx.frequency_s:
        perf["solver_est_s_per_sim_hour"] = perf["sum_solver_and_overhead_est_s"] / (n_solver * ctx.frequency_s / 3600.0)
    if perf.get("mesh_phase_s") is not None and ctx.end_to_end_s:
        perf["mesh_phase_share"] = perf["mesh_phase_s"] / ctx.end_to_end_s
        if ctx.mesh_mode == "create":
            perf["mesh_creation_cost_s"] = perf["mesh_phase_s"]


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
    obs_events = read_csv(session_dir / "output_observation_events.csv")
    plan = load_json(session_dir / "execution_plan.json") or {}
    plan_runs = {r["run_id"]: r for r in plan.get("runs", []) if r.get("run_id")}
    runs_dir = session_dir / "runs"
    # Every requested run: the execution plan first (written before the first
    # launch), then summary rows and run folders not in the plan.
    run_ids = list(plan_runs)
    run_ids += [r for r in summary_rows if r not in plan_runs]
    if runs_dir.exists():
        for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            if d.name not in run_ids:
                run_ids.append(d.name)

    init_rows, ts_rows, perf_rows = [], [], []
    report_runs = []
    for rid in run_ids:
        sm = summary_rows.get(rid, {})
        meta = load_json(runs_dir / rid / "run_metadata.json") or {}
        pr = plan_runs.get(rid, {})
        flags: list[str] = []
        status = sm.get("run_status") or ""
        plan_launched = False
        if not sm:
            # Reconstruction never infers success.
            pst = pr.get("status")
            st = meta.get("status") or pst or "unknown"
            if pst in ("launching", "running") or st in ("launching", "running", "preparing"):
                status = "incomplete_unknown_runner_terminated"
                plan_launched = True
            elif pst == "pending" and not meta:
                status = "not_launched_session_terminated"
            else:
                status = f"no_summary_row:{st}"
                plan_launched = bool(meta)
            flags.append("no_summary_row_reconstructed_from_plan" if pr else "no_summary_row_reconstructed_from_metadata")
        offset = meta.get("utc_offset_minutes_at_launch")
        off_end = meta.get("utc_offset_minutes_at_end")
        if offset is not None and off_end is not None and offset != off_end:
            flags.append("utc_offset_changed_during_run_mixed_clock_values_unreliable")
        launch = to_local_naive(meta.get("launch_local") or sm.get("launch_local"), offset)
        end = to_local_naive(meta.get("end_local") or sm.get("end_local"), offset)
        expected = [(int(e["index"]), float(e["time_s"])) for e in meta.get("expected_outputs", []) or []]
        mt = {r["file_name"]: to_local_naive(r.get("last_write_utc"), offset) for r in inventory if r.get("run_id") == rid}
        pl = {r["file_name"]: to_local_naive(r.get("last_size_change_utc"), offset) for r in observations if r.get("run_id") == rid}
        if not pl:  # runner killed before the end-of-run table: use the incremental events
            for r in obs_events:
                if r.get("run_id") == rid:
                    pl[r["file_name"]] = to_local_naive(r.get("utc"), offset)
            if pl:
                flags.append("poll_observations_from_incremental_events")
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
            summary=sm, flags=flags, grid=(smeta.get("inputs", {}).get("dem", {}) or {}).get("grid") or {},
        )
        launched = (sm.get("execution_status", "not_launched") != "not_launched") if sm else plan_launched
        log_path = runs_dir / rid / "CityCat_Log.txt"
        if not launched:
            perf_rows.append({c: None for c in PERF_COLUMNS} | {
                "session_id": session_id, "run_id": rid, "rainfall_id": ctx.rainfall_id, "config_id": ctx.config_id,
                "mesh_mode": ctx.mesh_mode, "run_status": status, "execution_status": sm.get("execution_status"),
                "output_status": sm.get("output_status"), "hydro_qc_status": sm.get("hydro_qc_status"),
                "timing_qc_status": "not_applicable", "flags": ["not_launched"] + flags})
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
        "execution_plan": {"present": bool(plan), "planned_runs": list(plan_runs),
                           "plan_status": {k: v.get("status") for k, v in plan_runs.items()}},
        "definitions": DEFINITIONS,
    }
    with open(out_dir / "analysis_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return report


DEFINITIONS = {
    "output_interval_not_numerical_timestep": (
        "timestep_timings.csv has one row per OUTPUT, not per numerical timestep. CityCAT's internal "
        "(adaptive) numerical timesteps are not logged; an output interval contains many of them plus "
        "the writing of the previous file."),
    "end_to_end_s": "runner monotonic stopwatch from immediately before process launch to process exit (CityCAT process only; runner QC, mesh bookkeeping and backup are excluded and reported separately)",
    "qc_duration_s": "runner stopwatch: output inventory and RSL/max-depth validation after the process exited",
    "mesh_bookkeeping_s": "runner stopwatch: mesh compatibility check before launch plus mesh record update after exit",
    "backup_duration_s": "runner stopwatch: per-run backup of logs and metadata (empty when backup is disabled)",
    "initialization_total_s": "launch (runner clock) to 'Started writing' of T0 (CityCAT log, 1 s resolution)",
    "mesh_phase_s": "'Generating raster' to 'Raster Generated'; mesh creation under -cmesh, loading/regeneration otherwise (to be confirmed per executable)",
    "output_interval_wallclock_s": "difference of consecutive 'Started writing' log times: wall-clock time of one output interval, NOT an exact solver time and NOT a numerical timestep",
    "write_duration_est_s": "estimate: file last-write time minus its log write-start time",
    "solver_and_overhead_est_s": "estimate: output interval minus the estimated write time of the previous file",
    "final_phase_s": "last 'Started writing' to process exit (last RSL, max-depth file, teardown); mixed clocks, runner time floored to 1 s",
    "decomposition_residual_s": "end_to_end_s minus (initialization + output phase + final phase); non-zero by clock resolution and launch overhead",
    "normalised_metrics": {
        "basis": "runtime_basis_s = process_runtime_s (OS process exit minus start: excludes the Start-Process launch delay, which reached 0.6-2.4 s on BLADES); if unavailable, wall_clock_s with runtime_basis = wall_clock_s_fallback and flag runtime_basis_wall_clock_fallback. Computed for completed_validated and completed_quick_validated runs only",
        "launch_delay_s": "process start time (OS) minus the runner clock immediately before Start-Process",
        "active_cells": "validated RSL row count (summary rsl_data_rows when output_status is complete)",
        "wall_s_per_sim_hour": "wall_clock_s / (simulation_runtime_s / 3600); includes the launch delay (reference only)",
        "runtime_s_per_sim_hour": "runtime_basis_s / (simulation_runtime_s / 3600)",
        "runtime_s_per_sim_hour_per_million_cells": "runtime_s_per_sim_hour / (active_cells / 1e6)",
        "cpu_core_hours": "cpu_total_s / 3600",
        "solver_est_s_per_sim_hour": "sum_solver_and_overhead_est_s / (n intervals with an estimate x output_frequency_s / 3600); empty unless timing_qc_status is ok",
        "mesh_phase_share": "mesh_phase_s / end_to_end_s",
        "mesh_creation_cost_s": "mesh_phase_s of a mesh_mode=create run (log-measured, +/-1 s); amortised cost per reuse run = mesh_creation_cost_s / number of runs reusing that mesh",
    },
    "contention_flag": {
        "contended": "another CityCAT process ran, or system CPU excluding CityCAT exceeded the threshold (mean), or minimum free RAM fell below the fraction of physical memory, or hard paging was sustained (thresholds in session_metadata.json settings.contention_thresholds)",
        "not_detected": "all four indicators available, none exceeded",
        "not_detected_partial": "no indicator exceeded, but some were unavailable (listed in contention_reasons)",
        "unavailable": "no indicator available",
    },
    "timing_qc_status": {
        "ok": "CityCAT log present, belongs to this run, monotonic, no warnings",
        "ok_with_warnings": "usable; see flags (e.g. missing events, inferred midnight rollover, estimates within clock resolution, rows marked unreliable)",
        "unreliable": "stale log suspected, non-monotonic times, entries of another run, duplicate entries or UTC offset change; log-derived columns are left empty, reasons in flags",
        "unavailable": "no CityCAT log (or no timed events); log-derived columns are empty",
        "not_applicable": "run not launched",
        "row_level": "in timestep_timings.csv a row is 'unreliable' when its write or solver estimate is negative beyond the 1 s clock resolution; its estimates are left empty and excluded from the run sums",
        "process_metrics": "end_to_end_s, CPU time and peak memory come from the runner and the OS and are kept whatever the timing_qc_status",
    },
    "reconstructed_run_status": {
        "not_launched_session_terminated": "in execution_plan.json at 'pending' and no summary row: never launched before the session ended",
        "incomplete_unknown_runner_terminated": "left at 'launching' or 'running' (plan or run_metadata.json) without a summary row: outcome unknown, never treated as success",
        "no_summary_row:<status>": "a final status in the plan or metadata but no summary row (should not occur); reported as found, never as success",
    },
    "provenance_classes": {
        "exact_stopwatch": "runner System.Diagnostics.Stopwatch (monotonic, sub-millisecond)",
        "lower_bound_stopwatch_until_termination": "stopwatch until the process was killed or the runner stopped: a lower bound of the runtime",
        "wall_clock_difference": "difference of two wall-clock times given on the command line",
        "log_timestamp_1s": "CityCAT log time, local, truncated to the second",
        "log_measured_1s": "difference of two CityCAT log times (+/-1 s)",
        "mixed_clock_pm1s": "runner time floored to the second combined with a CityCAT log time (+/-1 s)",
        "derived_from_log_measured_1s": "computed from log_measured_1s values",
        "derived_from_exact_stopwatch": "computed from an exact_stopwatch value",
        "derived_mixed_clock": "computed from exact_stopwatch and mixed_clock_pm1s values",
        "filesystem_timestamp": "file last-write time from the filesystem",
        "estimate_mtime_minus_log": "estimate from filesystem last-write time and CityCAT log time",
        "poll_observation": "runner directory polling: true event lies within one poll interval before",
        "estimate_poll_upper_bound": "poll observation minus log time: an upper-bound estimate",
        "exact_process_counter": "OS process counter read after exit",
        "lower_bound_last_sample": "last monitoring sample before exit: a lower bound",
        "exact_os_peak_counter": "OS peak counter (GetProcessMemoryInfo after exit)",
        "lower_bound_sampled": "maximum of periodic samples: a lower bound",
        "sampled_lower_bound": "minimum of periodic samples (true minimum may be lower)",
        "sampled_system_counter": "system-wide performance counter, sampled every monitor interval",
        "estimate_sampled_system_counter": "sampled system CPU minus the CityCAT process's share of all logical processors (estimate)",
        "os_process_times": "OS process start and exit times (Windows: creation/exit time, ~16 ms resolution)",
        "os_process_time_minus_runner_clock": "OS process start time minus the runner's clock before launch",
        "derived_from_os_process_times": "computed from os_process_times values",
        "derived_from_exact_stopwatch_fallback": "computed from the stopwatch because the OS process runtime was unavailable",
        "derived_from_exact_process_counter": "computed from an exact_process_counter value",
        "derived_from_estimates": "computed from estimate_mtime_minus_log values",
    },
}


# ---------------------------------------------------------------------------
# Output comparison (mesh-reuse equivalence test)
# ---------------------------------------------------------------------------
# EQUAL is reported only when both directories hold the complete, valid and
# identical-within-tolerance output set of one run each. Two equally
# incomplete or equally invalid simulations are DIFFERENT, never EQUAL.
NUMBER_RX = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
NONFINITE_TOKENS = {
    "nan", "inf", "infinity", "1.#ind", "1.#qnan", "1.#snan", "1.#inf", "nan(ind)", "nan(snan)",
    "snan", "qnan", "\u221e",
}
RSL_HEADER_RX = re.compile(r"^\s*XCen\s+YCen\s+Depth\s+Vx\s+Vy\s+T_(?P<t>[-+0-9.eE]+)_sec\s*$")
MAX_DEPTH_NAME = re.compile(r"^R(?P<r>\d+)_C(?P<c>\d+)_max_depth\.csv$")
TIME_TOL_S = 1e-3
MAX_REASONS = 8
COMPARE_COLUMNS = [
    "kind", "output_index", "expected_time_s", "file_a", "file_b", "status", "reasons",
    "rows_a", "rows_b", "header_time_a", "header_time_b",
    "malformed_rows_a", "malformed_rows_b", "nonfinite_rows_a", "nonfinite_rows_b",
    "negative_depth_rows_a", "negative_depth_rows_b", "duplicate_coordinates_a", "duplicate_coordinates_b",
    "coordinate_mismatches", "coordinate_set_reference_a", "coordinate_set_reference_b",
    "coordinates_not_in_reference_a", "coordinates_not_in_reference_b", "coordinate_check", "byte_identical",
    "off_grid_rows_a", "off_grid_rows_b", "outside_extent_rows_a", "outside_extent_rows_b", "max_abs_diff_depth", "max_abs_diff_vx", "max_abs_diff_vy",
    "abs_tol_depth", "abs_tol_velocity", "neg_depth_tol", "expected_cells", "expected_outputs",
]


def classify_token(tok: str) -> tuple[str, float | None]:
    """Return ('ok', value) | ('nonfinite', None) | ('malformed', None).

    Strict decimal syntax only (Python's float() would also accept '1_0',
    'nan', 'infinity'). Windows CRT / .NET spellings of NaN and infinity are
    recognised case-insensitively; a value that overflows to +/-inf (e.g.
    1e400) is non-finite.
    """
    if NUMBER_RX.match(tok):
        v = float(tok)
        return ("ok", v) if math.isfinite(v) else ("nonfinite", None)
    low = tok.lower().lstrip("+-")
    if low in NONFINITE_TOKENS or low.startswith("nan(") or "\u221e" in low:
        return "nonfinite", None
    return "malformed", None


def parse_data_row(line: str, nfields: int, sep: str | None) -> tuple[str, list[float | None] | None]:
    """('ok', values) | ('nonfinite', values with None for non-finite fields) | ('malformed', None)."""
    toks = line.strip().split(sep) if sep else line.split()
    if len(toks) != nfields:
        return "malformed", None
    vals: list[float | None] = []
    status = "ok"
    for t in toks:
        st, v = classify_token(t.strip())
        if st == "malformed":
            return "malformed", None
        if st == "nonfinite":
            status = "nonfinite"
        vals.append(v)
    return status, vals


def _data_lines(fh) -> Iterable[tuple[int, str]]:
    for i, line in enumerate(fh, start=2):
        if line.strip():
            yield i, line


def minutes_label_consistent(label: str, t: float) -> bool:
    """File-name minutes agree with the simulation time to the precision the
    label is printed with (half a unit in its last digit, at least 1e-3 s)."""
    if not NUMBER_RX.match(label):
        return False
    decimals = len(label.split(".", 1)[1]) if "." in label else 0
    tol = max(TIME_TOL_S, 60.0 * 0.5 * 10.0 ** (-decimals))
    return abs(float(label) * 60.0 - t) <= tol


_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
# One compiled match per line (fast path); anything else goes through
# parse_data_row, so the classification is unchanged.
RSL_LINE_RX = re.compile(rf"^[ \t]*({_NUM})[ \t]+({_NUM})[ \t]+({_NUM})[ \t]+({_NUM})[ \t]+({_NUM})\s*$")
MD_LINE_RX = re.compile(rf"^[ \t]*({_NUM})[ \t]*,[ \t]*({_NUM})[ \t]*,[ \t]*({_NUM})\s*$")


def parse_row_fast(line: str, rsl: bool) -> tuple[str, list[float | None] | None]:
    m = (RSL_LINE_RX if rsl else MD_LINE_RX).match(line)
    if m is None:
        return parse_data_row(line, 5 if rsl else 3, None if rsl else ",")
    vals = [float(g) for g in m.groups()]
    if all(math.isfinite(v) for v in vals):
        return "ok", vals
    return "nonfinite", [v if math.isfinite(v) else None for v in vals]  # type: ignore[misc]


@dataclass
class DemGrid:
    """ESRI ASCII header of the DEM (--dem): coordinates map to cell indices."""
    ncols: int
    nrows: int
    xll: float
    yll: float
    cellsize: float
    tol: float

    def new_bits(self) -> bytearray:
        return bytearray((self.ncols * self.nrows + 7) // 8)


def read_dem_grid(path: Path, tol: float) -> DemGrid:
    hdr: dict[str, float] = {}
    with open(path, encoding="ascii", errors="replace") as fh:
        for _ in range(6):
            parts = fh.readline().split()
            if len(parts) < 2 or parts[0].lower() not in ("ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter", "cellsize", "nodata_value"):
                break
            hdr[parts[0].lower()] = float(parts[1])
    if not {"ncols", "nrows", "cellsize"} <= hdr.keys():
        raise ValueError(f"{path}: not an ESRI ASCII grid header")
    cs = hdr["cellsize"]
    xll = hdr["xllcorner"] if "xllcorner" in hdr else hdr["xllcenter"] - cs / 2 if "xllcenter" in hdr else None
    yll = hdr["yllcorner"] if "yllcorner" in hdr else hdr["yllcenter"] - cs / 2 if "yllcenter" in hdr else None
    if xll is None or yll is None:
        raise ValueError(f"{path}: header has no lower-left corner or centre")
    return DemGrid(int(hdr["ncols"]), int(hdr["nrows"]), xll, yll, cs, tol)


def _popcount(b: bytes) -> int:
    return bin(int.from_bytes(b, "little")).count("1")


def _cells_not_in(a: bytearray, b: bytearray) -> int:
    return bin(int.from_bytes(a, "little") & ~int.from_bytes(b, "little")).count("1")


class _Side:
    """Per-file statistics of one side (A or B) of a comparison.

    Without a DEM grid: exact coordinate set (16 bytes per cell). With a DEM
    grid (--dem): one bit per DEM cell plus a SHA-256 of the ordered cell
    stream; memory is bounded by the grid, not by the number of rows."""

    def __init__(self, grid: DemGrid | None = None) -> None:
        self.rows = 0
        self.malformed = 0
        self.nonfinite = 0
        self.negative = 0
        self.duplicates = 0
        self.off_grid = 0
        self.outside = 0
        self.first_bad: list[str] = []
        self.grid = grid
        # Exact coordinate keys (IEEE-754 bytes of x and y): no hash collisions.
        self.seen: set[bytes] | None = set() if grid is None else None
        self.ref: set[bytes] | None = None
        self.not_in_ref = 0
        self.bits = grid.new_bits() if grid else None
        self._hash = hashlib.sha256() if grid else None
        self._buf = array("q")
        self.stream_sha256 = ""

    def note(self, msg: str) -> None:
        if len(self.first_bad) < 3:
            self.first_bad.append(msg)

    def _h(self, v: int) -> None:
        self._buf.append(v)
        if len(self._buf) >= 65536:
            self._hash.update(self._buf.tobytes())  # type: ignore[union-attr]
            self._buf = array("q")

    def finish(self) -> None:
        if self._hash is not None:
            self._hash.update(self._buf.tobytes())
            self.stream_sha256 = self._hash.hexdigest()

    def add(self, line_no: int, line: str, nfields: int, sep: str | None, neg_tol: float) -> list[float] | None:
        return self.record(line_no, *parse_row_fast(line, nfields == 5), neg_tol)

    def record(self, line_no: int, st: str, vals: list[float | None] | None, neg_tol: float) -> list[float] | None:
        self.rows += 1
        if st == "malformed":
            self.malformed += 1
            self.note(f"line {line_no} malformed")
            if self.grid:
                self._h(-1)
            return None
        assert vals is not None
        if st == "nonfinite":
            self.nonfinite += 1
            self.note(f"line {line_no} non-finite")
        x, y = vals[0], vals[1]
        if x is not None and y is not None:
            g = self.grid
            if g is None:
                key = struct.pack("<dd", x + 0.0, y + 0.0)  # +0.0 folds -0.0 into 0.0
                if key in self.seen:  # type: ignore[operator]
                    self.duplicates += 1
                    self.note(f"line {line_no} duplicate coordinates")
                else:
                    self.seen.add(key)  # type: ignore[union-attr]
                    if self.ref is not None and key not in self.ref:
                        self.not_in_ref += 1
            else:
                fc = (x - g.xll) / g.cellsize - 0.5
                fr = (y - g.yll) / g.cellsize - 0.5
                c, r = round(fc), round(fr)
                if not (0 <= c < g.ncols and 0 <= r < g.nrows):
                    self.outside += 1
                    self.note(f"line {line_no} outside the DEM extent")
                    self._h(-3)
                elif abs(fc - c) * g.cellsize > g.tol or abs(fr - r) * g.cellsize > g.tol:
                    self.off_grid += 1
                    self.note(f"line {line_no} not on a DEM cell centre")
                    self._h(-4)
                else:
                    cell = r * g.ncols + c
                    i, m = cell >> 3, 1 << (cell & 7)
                    if self.bits[i] & m:  # type: ignore[index]
                        self.duplicates += 1
                        self.note(f"line {line_no} duplicate coordinates")
                    else:
                        self.bits[i] |= m  # type: ignore[index]
                    self._h(cell)
        elif self.grid:
            self._h(-2)
        if vals[2] is not None and vals[2] < -neg_tol:
            self.negative += 1
            self.note(f"line {line_no} depth {vals[2]} < -{neg_tol}")
        return vals if st == "ok" else None  # type: ignore[return-value]


def files_identical(a: Path, b: Path, chunk: int = 1 << 20) -> bool:
    """Byte-for-byte comparison, stopping at the first differing chunk."""
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                ca, cb = fa.read(chunk), fb.read(chunk)
                if ca != cb:
                    return False
                if not ca:
                    return True
    except OSError:
        return False


def compare_table_files(a: Path, b: Path, *, kind: str, expected_time: float | None, minutes_a: str | None,
                        minutes_b: str | None, tol_depth: float, tol_vel: float, neg_tol: float,
                        expected_cells: int | None, ref_a: tuple | None = None,
                        ref_b: tuple | None = None, grid: DemGrid | None = None) -> dict:
    """Stream two RSL (kind='rsl') or max-depth (kind='max_depth') files row by
    row. Never raises on malformed content: every problem becomes a reason.

    ref_a/ref_b describe the reference output of the same directory (its
    first RSL file): (label, coordinate set) without a grid, (label, cell
    bits, ordered-stream SHA-256) with a grid. This file's coordinate set must
    equal it. The returned '_ref_a'/'_ref_b' describe this file in the same
    form. Lines that are identical in A and B are parsed once; a byte-identical
    pair is read and validated once and its numeric comparison is skipped."""
    rsl = kind == "rsl"
    res: dict[str, Any] = {"kind": kind, "file_a": a.name, "file_b": b.name, "expected_time_s": expected_time,
                           "coordinate_mismatches": 0, "max_abs_diff_depth": 0.0,
                           "coordinate_check": "dem_cell_bits" if grid else "exact_coordinate_set"}
    if rsl:
        res.update(max_abs_diff_vx=0.0, max_abs_diff_vy=0.0)
    n_compared = 0
    reasons: list[str] = []
    sa, sb = _Side(grid), _Side(grid)
    if grid is None:
        sa.ref = ref_a[1] if ref_a else None
        sb.ref = ref_b[1] if ref_b else None
    identical = files_identical(a, b)
    res["byte_identical"] = identical
    cols = (("depth", 2), ("vx", 3), ("vy", 4)) if rsl else (("depth", 2),)
    try:
        with open(a, encoding="utf-8", errors="replace", newline=None) as fa, \
                open(b if not identical else a, encoding="utf-8", errors="replace", newline=None) as fb:
            ha = fa.readline().strip()
            hb = ha if identical else fb.readline().strip()
            for side, h, mins in (("a", ha, minutes_a), ("b", hb, minutes_b)):
                if rsl:
                    m = RSL_HEADER_RX.match(h)
                    if not m:
                        reasons.append(f"{side}: header missing or unexpected ({h[:60]!r})")
                        continue
                    st, ht = classify_token(m["t"])
                    res[f"header_time_{side}"] = ht if st == "ok" else m["t"]
                    if st != "ok" or expected_time is None or abs(ht - expected_time) > TIME_TOL_S:  # type: ignore[operator]
                        reasons.append(f"{side}: header time {m['t']} s != expected {fmt(expected_time)} s")
                    if mins is not None and (expected_time is None or not minutes_label_consistent(mins, expected_time)):
                        reasons.append(f"{side}: file-name minutes '{mins}' inconsistent with {fmt(expected_time)} s")
                elif not re.match(r"^XCen,YCen,Depth$", h.replace(" ", "")):
                    reasons.append(f"{side}: max-depth header unexpected ({h[:60]!r})")
            if not rsl and ha != hb:
                reasons.append("max-depth headers differ")
            ia = _data_lines(fa)
            ib = ia if identical else _data_lines(fb)
            sentinel = (0, None)
            while True:
                na, la = next(ia, sentinel)
                nb, lb = (na, la) if identical else next(ib, sentinel)
                if la is None and lb is None:
                    break
                if la is not None and la == lb:
                    st, vals = parse_row_fast(la, rsl)
                    va = sa.record(na, st, vals, neg_tol)
                    vb = sb.record(nb, st, vals, neg_tol)
                    if va is not None and vb is not None:
                        n_compared += 1  # identical text: coordinates equal, differences zero
                    continue
                va = sa.record(na, *parse_row_fast(la, rsl), neg_tol) if la is not None else None
                vb = sb.record(nb, *parse_row_fast(lb, rsl), neg_tol) if lb is not None else None
                if va is None or vb is None:
                    continue
                if va[0] != vb[0] or va[1] != vb[1]:
                    res["coordinate_mismatches"] += 1
                    continue
                n_compared += 1
                for col, i in cols:
                    d = abs(va[i] - vb[i])
                    key = f"max_abs_diff_{col}"
                    if d > res[key]:
                        res[key] = d
    except OSError as exc:
        reasons.append(f"read error: {exc}")
    for side, s, ref in (("a", sa, ref_a), ("b", sb, ref_b)):
        s.finish()
        res[f"rows_{side}"] = s.rows
        res[f"malformed_rows_{side}"] = s.malformed
        res[f"nonfinite_rows_{side}"] = s.nonfinite
        res[f"negative_depth_rows_{side}"] = s.negative
        res[f"duplicate_coordinates_{side}"] = s.duplicates
        res[f"off_grid_rows_{side}"] = s.off_grid if grid else None
        res[f"outside_extent_rows_{side}"] = s.outside if grid else None
        if s.rows == 0:
            reasons.append(f"{side}: no data rows")
        if s.malformed:
            reasons.append(f"{side}: {s.malformed} malformed row(s) ({'; '.join(s.first_bad)})")
        if s.nonfinite:
            reasons.append(f"{side}: {s.nonfinite} row(s) with non-finite values")
        if s.negative:
            reasons.append(f"{side}: {s.negative} row(s) with depth < -{neg_tol}")
        if s.duplicates:
            reasons.append(f"{side}: {s.duplicates} duplicate coordinate pair(s)")
        if s.outside:
            reasons.append(f"{side}: {s.outside} row(s) outside the DEM extent")
        if s.off_grid:
            reasons.append(f"{side}: {s.off_grid} row(s) not on a DEM cell centre")
        if expected_cells is not None and s.rows != expected_cells:
            reasons.append(f"{side}: {s.rows} rows, expected {expected_cells} cells")
        if ref is not None:
            res[f"coordinate_set_reference_{side}"] = ref[0]
            if grid is None:
                not_in, n_self, n_ref = s.not_in_ref, len(s.seen), len(ref[1])  # type: ignore[arg-type]
            elif s.stream_sha256 == ref[2]:
                not_in = 0
                n_self = n_ref = 0
            else:
                not_in, n_self, n_ref = _cells_not_in(s.bits, ref[1]), _popcount(s.bits), _popcount(ref[1])  # type: ignore[arg-type]
            res[f"coordinates_not_in_reference_{side}"] = not_in
            if not_in or n_self != n_ref:
                reasons.append(f"{side}: coordinate set differs from {ref[0]} of the same directory "
                               f"({not_in} coordinate(s) not in {ref[0]}; {n_self} vs {n_ref} unique)")
        res[f"_ref_{side}"] = (s.seen,) if grid is None else (s.bits, s.stream_sha256)
    if sa.rows != sb.rows:
        reasons.append(f"row counts differ (a {sa.rows}, b {sb.rows})")
    if res["coordinate_mismatches"]:
        reasons.append(f"{res['coordinate_mismatches']} row(s) with different coordinates")
    if res["max_abs_diff_depth"] > tol_depth:
        reasons.append(f"depth difference {res['max_abs_diff_depth']:.6g} > {tol_depth}")
    if rsl:
        for col in ("vx", "vy"):
            if res[f"max_abs_diff_{col}"] > tol_vel:
                reasons.append(f"{col} difference {res[f'max_abs_diff_{col}']:.6g} > {tol_vel}")
    if n_compared == 0:  # nothing was compared: do not report a zero difference
        for col in ("depth", "vx", "vy"):
            if f"max_abs_diff_{col}" in res:
                res[f"max_abs_diff_{col}"] = None
    res["reasons"] = reasons[:MAX_REASONS] + ([f"... {len(reasons) - MAX_REASONS} more"] if len(reasons) > MAX_REASONS else [])
    res["status"] = "different" if reasons else "equal_within_tolerance"
    return res


def index_outputs(directory: Path, prefix: str | None) -> dict:
    """RSL and max-depth files of one directory, grouped by output index."""
    out: dict[str, Any] = {"rsl": {}, "max_depth": [], "runs": set(), "problems": []}
    if not directory.is_dir():
        out["problems"].append(f"not a directory: {directory}")
        return out
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        m = RSL_NAME.match(p.name)
        md = MAX_DEPTH_NAME.match(p.name)
        if not (m or md):
            continue
        rc = f"R{(m or md)['r']}_C{(m or md)['c']}"
        if prefix and rc != prefix:
            continue
        out["runs"].add(rc)
        if m:
            out["rsl"].setdefault(int(m["k"]), []).append((p, m["min"]))
        else:
            out["max_depth"].append(p)
    if len(out["runs"]) > 1:
        out["problems"].append(f"outputs of more than one run ({', '.join(sorted(out['runs']))}); select one with --prefix")
    return out


def expected_from_args(runtime: float | None, frequency: float | None,
                       n_outputs: int | None) -> tuple[list[tuple[int, float]] | None, str]:
    """Expected (index, time) list, or (None, reason). Reasons starting with
    'error:' are contradictory or invalid options."""
    if frequency is not None and (not math.isfinite(frequency) or frequency <= 0):
        return None, "error: --frequency must be > 0"
    if runtime is not None and (not math.isfinite(runtime) or runtime < 0):
        return None, "error: --runtime must be >= 0"
    if n_outputs is not None and n_outputs < 1:
        return None, "error: --expected-outputs must be >= 1"
    if frequency is None:
        if runtime is not None or n_outputs is not None:
            return None, "expected simulation times unknown: --frequency is required with --runtime or --expected-outputs"
        return None, ""
    if runtime is not None:
        n = int(math.floor(runtime / frequency + 1e-9)) + 1
        if n_outputs is not None and n_outputs != n:
            return None, f"error: --expected-outputs {n_outputs} contradicts --runtime/--frequency ({n} outputs)"
    elif n_outputs is not None:
        n = n_outputs
    else:
        return None, "expected outputs unknown: --frequency needs --runtime or --expected-outputs"
    return [(k, k * frequency) for k in range(n)], ""


def compare_outputs(dir_a: Path, dir_b: Path, *, expected: list[tuple[int, float]] | None,
                    expected_cells: int | None = None, abs_tol_depth: float = 0.0, abs_tol_velocity: float = 0.0,
                    neg_depth_tol: float = 0.0, prefix_a: str | None = None, prefix_b: str | None = None,
                    out_csv: Path | None = None, not_verified_reason: str = "", no_max_depth: bool = False,
                    grid: DemGrid | None = None) -> int:
    """Return 0 (EQUAL), 1 (DIFFERENT) or 2 (NOT_VERIFIED: expected outputs unknown).
    The max-depth file is required in both directories unless no_max_depth;
    it is compared whenever either directory has one."""
    tol = {"abs_tol_depth": abs_tol_depth, "abs_tol_velocity": abs_tol_velocity, "neg_depth_tol": neg_depth_tol,
           "expected_cells": expected_cells, "expected_outputs": len(expected) if expected is not None else None}
    xa, xb = index_outputs(dir_a, prefix_a), index_outputs(dir_b, prefix_b)
    rows: list[dict] = []
    set_reasons: list[str] = [f"a: {p}" for p in xa["problems"]] + [f"b: {p}" for p in xb["problems"]]
    exp_times = dict(expected) if expected is not None else {}
    indices = sorted(set(xa["rsl"]) | set(xb["rsl"]) | set(exp_times))
    rsl_rows: list[int] = []
    # Coordinate-set reference per directory: its first compared RSL file (T0
    # when present). Every later output and the max-depth file must match it.
    refs: dict[str, tuple | None] = {"a": None, "b": None}

    def run_compare(fa_: Path, fb_: Path, label: str, **kw: Any) -> dict:
        r_ = compare_table_files(fa_, fb_, tol_depth=abs_tol_depth, tol_vel=abs_tol_velocity, neg_tol=neg_depth_tol,
                                 expected_cells=expected_cells, ref_a=refs["a"], ref_b=refs["b"], grid=grid, **kw)
        for side in ("a", "b"):
            mine = r_.pop(f"_ref_{side}")
            if refs[side] is None and label != "max_depth":
                refs[side] = (label,) + mine
        return r_

    for k in indices:
        fa, fb = xa["rsl"].get(k, []), xb["rsl"].get(k, [])
        row: dict[str, Any] = {"kind": "rsl", "output_index": k, "expected_time_s": exp_times.get(k),
                               "file_a": ";".join(p.name for p, _ in fa), "file_b": ";".join(p.name for p, _ in fb)}
        reasons = []
        if expected is not None and k not in exp_times:
            reasons.append("unexpected output index")
        for side, files in (("a", fa), ("b", fb)):
            if not files:
                reasons.append(f"missing in {side}")
            elif len(files) > 1:
                reasons.append(f"duplicate output index in {side}")
        if reasons or expected is None:
            if not reasons and len(fa) == 1 and len(fb) == 1:
                # expected outputs unknown: still compare for diagnostics
                r = run_compare(fa[0][0], fb[0][0], f"T{k}", kind="rsl", expected_time=None, minutes_a=None, minutes_b=None)
                r["reasons"] = ["expected simulation time unknown"] + [x for x in r["reasons"] if "header time" not in x]
                r["status"] = "not_verified"
                row.update(r)
                row["output_index"] = k
            else:
                row.update(status="different", reasons=reasons)
            rows.append(row | tol)
            continue
        r = run_compare(fa[0][0], fb[0][0], f"T{k}", kind="rsl", expected_time=exp_times[k], minutes_a=fa[0][1],
                        minutes_b=fb[0][1])
        row.update(r)
        row["output_index"] = k
        rsl_rows += [r["rows_a"], r["rows_b"]]
        rows.append(row | tol)
    if len(set(rsl_rows)) > 1:
        set_reasons.append(f"row counts differ between outputs ({', '.join(str(n) for n in sorted(set(rsl_rows)))})")
    if not indices:
        set_reasons.append("no RSL outputs found")

    # Max-depth files: compared whenever either directory has one; required
    # in both unless --no-max-depth. Same cells as the RSL outputs.
    ma, mb = xa["max_depth"], xb["max_depth"]
    if not ma and not mb and not no_max_depth:
        rows.append({"kind": "max_depth", "status": "different",
                     "reasons": ["max-depth file missing in both directories (give --no-max-depth if "
                                 "CreateMaxDepthFile is false for these runs)"]} | tol)
    elif ma or mb:
        row = {"kind": "max_depth", "file_a": ";".join(p.name for p in ma), "file_b": ";".join(p.name for p in mb)}
        if len(ma) == 1 and len(mb) == 1:
            r = run_compare(ma[0], mb[0], "max_depth", kind="max_depth", expected_time=None, minutes_a=None,
                            minutes_b=None)
            if len(set(rsl_rows)) == 1:
                n_rsl = rsl_rows[0]
                for side in ("a", "b"):
                    if r[f"rows_{side}"] != n_rsl:
                        r["reasons"].append(f"{side}: max-depth has {r[f'rows_{side}']} rows, RSL outputs have {n_rsl}")
                        r["status"] = "different"
            row.update(r)
        else:
            why = [f"max-depth file missing in {s}" for s, f in (("a", ma), ("b", mb)) if not f]
            why += [f"more than one max-depth file in {s}" for s, f in (("a", ma), ("b", mb)) if len(f) > 1]
            row.update(status="different", reasons=why)
        rows.append(row | tol)

    file_ok = all(r["status"] == "equal_within_tolerance" for r in rows)
    if expected is None:
        result, code = "NOT_VERIFIED", 2
        set_reasons.insert(0, not_verified_reason or "expected outputs unknown: give --runtime and --frequency "
                           "(or --expected-outputs with --frequency); completeness cannot be verified")
    elif file_ok and not set_reasons:
        result, code = "EQUAL", 0
    else:
        result, code = "DIFFERENT", 1
    n_bad = sum(r["status"] != "equal_within_tolerance" for r in rows)
    if n_bad:
        set_reasons.append(f"{n_bad} file comparison(s) not equal within tolerance or not verified")
    rows.append({"kind": "result", "status": result, "reasons": set_reasons} | tol)
    if out_csv:
        write_csv(out_csv, COMPARE_COLUMNS, [r | {"reasons": " | ".join(r.get("reasons") or [])} for r in rows])
    for r in rows[:-1]:
        label = f"T{r['output_index']}" if r["kind"] == "rsl" else "max_depth"
        print(f"{label}: {r['status']}  rows {fmt(r.get('rows_a'))}/{fmt(r.get('rows_b'))}  "
              f"depth {fmt(r.get('max_abs_diff_depth'))}  vx {fmt(r.get('max_abs_diff_vx'))}  vy {fmt(r.get('max_abs_diff_vy'))}"
              + (f"  [{'; '.join(r['reasons'])}]" if r.get("reasons") else ""))
    for reason in set_reasons:
        print(f"  - {reason}")
    print(f"RESULT: {result} (abs_tol_depth={abs_tol_depth}, abs_tol_velocity={abs_tol_velocity}, "
          f"neg_depth_tol={neg_depth_tol}, expected_outputs={tol['expected_outputs']}, expected_cells={expected_cells})")
    return code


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
    lg.add_argument("--rainfall-id", type=int, help="rainfall ID of the run (default: first R<r>_C<c> file named in the log)")
    lg.add_argument("--config-id", type=int, help="config ID of the run (default: as --rainfall-id)")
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
    c.add_argument("--runtime", type=float, help="SimulationRunTime (s); with --frequency defines the expected outputs")
    c.add_argument("--frequency", type=float, help="OutputFrequency (s)")
    c.add_argument("--expected-outputs", type=int, help="number of outputs T0..T(N-1); needs --frequency for their times")
    c.add_argument("--expected-cells", type=int, help="require exactly this many data rows in every RSL file and in the max-depth file")
    c.add_argument("--abs-tol", type=float, default=0.0, help="absolute tolerance for depth and velocities (default 0: bitwise-equal values)")
    c.add_argument("--abs-tol-depth", type=float, help="override --abs-tol for depth (also used for max-depth files)")
    c.add_argument("--abs-tol-velocity", type=float, help="override --abs-tol for Vx and Vy")
    c.add_argument("--neg-depth-tol", type=float, default=0.0,
                   help="depths below -tol are invalid (default 0; confirm with the CityCAT developers)")
    c.add_argument("--no-max-depth", action="store_true",
                   help="do not require R{r}_C{c}_max_depth.csv (runs with CreateMaxDepthFile false); "
                        "a max-depth file present in either directory is still compared")
    c.add_argument("--dem", type=Path, help="DEM (ESRI ASCII) of the runs: duplicate and coordinate-set checks use one bit per "
                   "DEM cell and an ordered-stream hash (bounded memory, for Boulder-scale outputs); without it the exact "
                   "coordinate sets are kept in memory")
    c.add_argument("--cell-centre-tol", type=float, default=0.001,
                   help="with --dem: maximum distance (m) of a coordinate from its DEM cell centre (default 0.001)")
    c.add_argument("--prefix-a", help="select one run in dir A, e.g. R1_C1 (needed if A holds several runs)")
    c.add_argument("--prefix-b", help="select one run in dir B, e.g. R2_C1")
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
        rid = args.rainfall_id if args.rainfall_id is not None else (int(m.group(1)) if m else None)
        cid = args.config_id if args.config_id is not None else (int(m.group(2)) if m else None)
        ctx = RunContext(session_id="", run_id=args.run_id or args.log.stem, rainfall_id=rid, config_id=cid,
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
        expected, why = expected_from_args(args.runtime, args.frequency, args.expected_outputs)
        for name in ("abs_tol", "abs_tol_depth", "abs_tol_velocity", "neg_depth_tol"):
            v = getattr(args, name)
            if v is not None and (not math.isfinite(v) or v < 0):
                ap.error(f"--{name.replace('_', '-')} must be a finite number >= 0")
        if args.expected_cells is not None and args.expected_cells < 1:
            ap.error("--expected-cells must be >= 1")
        if why.startswith("error:"):
            ap.error(why[6:].strip())
        grid = None
        if args.dem is not None:
            if not math.isfinite(args.cell_centre_tol) or args.cell_centre_tol <= 0:
                ap.error("--cell-centre-tol must be a finite number > 0")
            try:
                grid = read_dem_grid(args.dem, args.cell_centre_tol)
            except (OSError, ValueError) as exc:
                ap.error(f"--dem: {exc}")
        try:
            same_dir = os.path.samefile(args.dir_a, args.dir_b)
        except OSError:
            same_dir = args.dir_a.resolve() == args.dir_b.resolve()
        if same_dir and (args.prefix_a or None) == (args.prefix_b or None):
            ap.error("--dir-a and --dir-b are the same directory with the same prefix: a run compared with "
                     "itself proves nothing (give different --prefix-a/--prefix-b to compare two runs in one directory)")
        return compare_outputs(
            args.dir_a, args.dir_b, expected=expected, expected_cells=args.expected_cells,
            abs_tol_depth=args.abs_tol if args.abs_tol_depth is None else args.abs_tol_depth,
            abs_tol_velocity=args.abs_tol if args.abs_tol_velocity is None else args.abs_tol_velocity,
            neg_depth_tol=args.neg_depth_tol, prefix_a=args.prefix_a, prefix_b=args.prefix_b,
            out_csv=args.out_csv, not_verified_reason=why, no_max_depth=args.no_max_depth, grid=grid)
    return 2


if __name__ == "__main__":
    sys.exit(main())
