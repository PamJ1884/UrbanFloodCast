#!/usr/bin/env python3
"""Mock CityCAT executable for testing run_citycat_batch.ps1.

NOT a hydrodynamic model. It reproduces the externally visible behaviour of
CityCAT that the batch runner depends on, as observed in real runs
(Stockbridge legacy build, Box experiments):

* command line ``-r <rainfall> -c <config> [-cmesh | -rmesh]``;
* reads ``CityCat_Config_<c>.txt`` (XML) for SimulationRunTime and
  OutputFrequency;
* overwrites ``CityCat_Log.txt`` with the same event lines as CityCAT;
* writes ``R<r>_C<c>_T<k>_<min>min.rsl`` files with the header
  ``XCen YCen Depth Vx Vy T_<sec>_sec`` into ``R<r>C<c>_SurfaceMaps``
  (legacy layout) or into the working directory (flat layout);
* writes ``R<r>_C<c>_max_depth.csv``;
* ``-cmesh`` writes mesh files, ``-rmesh`` requires them.

Behaviour can be altered per rainfall ID through ``mock_behaviour.json`` in
the working directory::

    {"default": {...}, "R2": {"exit_code": 3}}

Keys: exit_code, outputs_to_write, skip_indices, layout, init_seconds,
seconds_per_output, nan_at_index, write_log, wrong_header_time_index,
empty_index, mesh_files, require_mesh_on_rmesh, allocate_mb, hang_seconds,
stdout_text, stderr_text, log_rc_override,
row_overrides ({"<k>|max_depth": {"<data row index>": "replacement line"}}),
max_depth_skip, max_depth_rows (keep only the first N rows), duplicate_index
(also write T<k> under a second file name), touch_files (rewrite these files
in the working directory, e.g. a mesh file during a run),
hang_after_outputs_seconds.
"""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

CRLF = "\r\n"


def parse_args(argv: list[str]) -> tuple[int, int, str]:
    r = c = None
    mesh = "none"
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-r":
            r = int(argv[i + 1])
            i += 2
        elif a == "-c":
            c = int(argv[i + 1])
            i += 2
        elif a == "-cmesh":
            mesh = "create"
            i += 1
        elif a == "-rmesh":
            mesh = "reuse"
            i += 1
        else:
            print(f"Unknown argument {a}", file=sys.stderr)
            sys.exit(64)
    if r is None or c is None:
        print("Usage: -r <id> -c <id> [-cmesh|-rmesh]", file=sys.stderr)
        sys.exit(64)
    return r, c, mesh


def now_full() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_time() -> str:
    return datetime.now().strftime("%H:%M:%S")


def fmt_minutes(seconds: float) -> str:
    minutes = seconds / 60.0
    if abs(minutes - round(minutes)) < 1e-9:
        return str(int(round(minutes)))
    return f"{minutes:g}"


def main() -> int:
    r, c, mesh = parse_args(sys.argv[1:])
    wd = Path.cwd()
    behaviour_path = wd / "mock_behaviour.json"
    beh: dict = {}
    if behaviour_path.exists():
        allb = json.loads(behaviour_path.read_text())
        beh.update(allb.get("default", {}))
        beh.update(allb.get(f"R{r}", {}))

    cfg = ET.parse(wd / f"CityCat_Config_{c}.txt").getroot()
    runtime = float(cfg.findtext("SimulationRunTime"))
    freq = float(cfg.findtext("OutputFrequency"))

    dem_lines = (wd / "Domain_DEM.asc").read_text().splitlines()
    hdr = {ln.split()[0].lower(): float(ln.split()[1]) for ln in dem_lines[:6]}
    ncols, nrows = int(hdr["ncols"]), int(hdr["nrows"])
    x0, y0, cs = hdr["xllcorner"], hdr["yllcorner"], hdr["cellsize"]

    if beh.get("stdout_text"):
        print(beh["stdout_text"], flush=True)
    if beh.get("stderr_text"):
        print(beh["stderr_text"], file=sys.stderr, flush=True)

    ballast = bytearray(int(beh.get("allocate_mb", 0)) * 1024 * 1024)
    for i in range(0, len(ballast), 4096):
        ballast[i] = 1  # touch pages so they count in the working set

    mesh_files = beh.get("mesh_files", ["Domain_DEM.ASC.mod", "GreenAreas.txt.mod"])
    if mesh == "reuse" and beh.get("require_mesh_on_rmesh", True):
        missing = [m for m in mesh_files if not (wd / m).exists()]
        if missing:
            print(f"Mesh file(s) not found: {missing}", file=sys.stderr)
            return 5

    write_log = beh.get("write_log", True)
    log = open(wd / "CityCat_Log.txt", "w", newline="") if write_log else None

    def log_line(text: str) -> None:
        if log:
            log.write(text + CRLF)
            log.flush()

    log_line("Reading Buildings")
    log_line("Reading Green Areas")
    log_line("GreenAreas: 0")
    log_line("Reading Rainfall")
    time.sleep(float(beh.get("init_seconds", 0.0)))
    log_line(f"Generating raster {now_full()}")
    log_line(f"Remove excess cells {now_full()}")
    log_line(f"Remove cells within buildings {now_full()}")
    log_line(f"Cells removed within buildings {now_full()}")
    log_line(f"Locate green areas {now_full()}")
    log_line(f"Green areas located {now_full()}")
    if mesh == "create":
        for m in mesh_files:
            with open(wd / m, "w", newline="") as fh:
                fh.write(CRLF.join(dem_lines[:6]) + CRLF + "mesh-placeholder" + CRLF)
    log_line(f"Raster Generated {now_full()}")
    log_line(f"Create Simulation Solution {now_time()}")
    log_line(f"Simulation Solution Created {now_time()}")

    if beh.get("hang_seconds"):
        time.sleep(float(beh["hang_seconds"]))

    layout = beh.get("layout", "legacy")
    out_dir = wd / f"R{r}C{c}_SurfaceMaps" if layout == "legacy" else wd
    out_dir.mkdir(exist_ok=True)

    n_expected = int(runtime // freq) + 1
    n_write = beh.get("outputs_to_write")
    n_write = n_expected if n_write is None else int(n_write)
    skip = set(beh.get("skip_indices", []))
    overrides = beh.get("row_overrides", {})
    for name in beh.get("touch_files", []):
        with open(wd / name, "a", newline="") as fh:
            fh.write("touched during run" + CRLF)
    for k in range(n_write):
        t = k * freq
        name = f"R{r}_C{c}_T{k}_{fmt_minutes(t)}min.rsl"
        if k in skip:
            continue
        if k > 0:
            time.sleep(float(beh.get("seconds_per_output", 0.0)))
        log_line(f"Started writing file {name} at {now_full()}")
        hdr_t = t + 7.0 if beh.get("wrong_header_time_index") == k else t
        rows_k = overrides.get(str(k), {})
        with open(out_dir / name, "w", newline="") as fh:
            fh.write(f"XCen YCen Depth Vx Vy T_{hdr_t:.3f}_sec{CRLF}")
            if beh.get("empty_index") == k:
                continue
            n = 0
            for i in range(ncols):
                for j in range(nrows):
                    depth = "nan" if beh.get("nan_at_index") == k and i == 0 and j == 0 else f"{0.001 * k:.3f}"
                    line = rows_k.get(str(n), f"{x0 + (i + 0.5) * cs:.3f} {y0 + (j + 0.5) * cs:.3f} {depth} 0.000 0.000")
                    fh.write(line + CRLF)
                    n += 1
        if beh.get("duplicate_index") == k:
            (out_dir / f"R{r}_C{c}_T{k}_{fmt_minutes(t)}.0min.rsl").write_bytes((out_dir / name).read_bytes())

    if beh.get("hang_after_outputs_seconds"):
        time.sleep(float(beh["hang_after_outputs_seconds"]))
    if n_write >= n_expected and not beh.get("max_depth_skip"):
        rows_md = overrides.get("max_depth", {})
        keep = beh.get("max_depth_rows")
        with open(out_dir / f"R{r}_C{c}_max_depth.csv", "w", newline="") as fh:
            fh.write("XCen,YCen,Depth" + CRLF)
            n = 0
            for i in range(ncols):
                for j in range(nrows):
                    if keep is not None and n >= int(keep):
                        break
                    fh.write(rows_md.get(str(n), f"{x0 + (i + 0.5) * cs:.3f},{y0 + (j + 0.5) * cs:.3f},0.010") + CRLF)
                    n += 1
    if log:
        log.close()
    del ballast
    return int(beh.get("exit_code", 0))


if __name__ == "__main__":
    sys.exit(main())
