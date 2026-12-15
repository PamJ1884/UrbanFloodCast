#!/usr/bin/env python3
"""Export spatially distributed Manning's roughness to CityCAT FrictionCoeffs.txt.

File format (verified against nclwater/CityCAT-FrictionCoeffs-Docker, script.py,
function ``geoseries_with_value_to_string``)::

    Number_of_polygons
    N Manning_n X1 X2 ... XN Y1 Y2 ... YN

N counts the vertices of the closed exterior ring, including the repeated
closing vertex. CityCAT polygon records cannot carry interior rings, so
polygons with holes are decomposed into hole-free, area-preserving pieces.

Two modes:

* ``vector``: Manning zones from a Shapefile/GeoPackage polygon layer with a
  numeric coefficient attribute.
* ``raster``: a categorical land-cover raster aligned with the reference DEM
  plus a JSON lookup ``{"class_code": manning_n}``. Classes sharing one
  coefficient are grouped and contiguous cells are merged into non-overlapping
  axis-aligned rectangles (horizontal runs merged vertically), streaming the
  raster block by block.

Every run reopens the written file and validates it independently of the
in-memory geometries, then writes a JSON QC report beside the output.
The output only replaces ``--output`` after validation has passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

# Reuse the tested CityCAT polygon helpers of the Buildings/GreenAreas exporter.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_vector_to_citycat import (  # noqa: E402
    polygon_parts,
    polygon_record,
    simple_polygons,
)


LOG = logging.getLogger("export_citycat_friction")

TOOL_VERSION = "1.0.1"
DEFAULT_BLOCK_ROWS = 512
AREA_ABS_TOL_M2 = 1e-6          # absolute area tolerance (m^2)
AREA_REL_TOL = 1e-9             # relative area tolerance
OVERLAP_TOL_M2 = 1e-6           # intersections at or below this are "touching"
GRID_TOL_M = 1e-6               # grid alignment / cell-edge snapping tolerance (m)
METRE_UNITS = {"metre", "meter", "metres", "meters", "m"}


class FrictionExportError(Exception):
    """An input was rejected or the export could not be completed."""


class FrictionValidationError(FrictionExportError):
    """The written FrictionCoeffs.txt failed independent validation."""


def area_tolerance(area: float) -> float:
    """Documented tolerance for comparing two areas of magnitude ``area``."""

    return max(AREA_ABS_TOL_M2, abs(area) * AREA_REL_TOL)


# --------------------------------------------------------------------------
# CRS and reference grid
# --------------------------------------------------------------------------

def projected_metric_crs(crs: Any, label: str):
    """Return a pyproj CRS after checking it is projected with metre units."""

    from pyproj import CRS

    if crs is None:
        raise FrictionExportError(f"{label} has no CRS")
    wkt = crs.to_wkt() if hasattr(crs, "to_wkt") else crs
    pcrs = CRS.from_user_input(wkt)
    if pcrs.is_geographic or not pcrs.is_projected:
        raise FrictionExportError(
            f"{label} CRS is not projected: {pcrs.to_string()}"
        )
    units = {axis.unit_name.lower() for axis in pcrs.axis_info}
    if not units or not units <= METRE_UNITS:
        raise FrictionExportError(
            f"{label} CRS does not use metre units: {sorted(units)}"
        )
    return pcrs


def same_crs(a, b) -> bool:
    """Treat two pyproj CRSs as equal if equivalent or same EPSG code."""

    if a.equals(b, ignore_axis_order=True):
        return True
    code_a, code_b = a.to_epsg(), b.to_epsg()
    return code_a is not None and code_a == code_b


def crs_label(pcrs) -> str:
    code = pcrs.to_epsg()
    return f"EPSG:{code}" if code is not None else pcrs.to_string()


@dataclass(frozen=True)
class ReferenceGrid:
    """Geometry of the reference DEM grid."""

    path: Path
    crs: Any            # pyproj CRS
    transform: Any      # affine.Affine
    width: int
    height: int
    nodata: Any
    dtype: str

    @property
    def cell_area(self) -> float:
        return abs(self.transform.a * self.transform.e)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)

    def report(self) -> dict:
        return {
            "path": str(self.path),
            "crs": crs_label(self.crs),
            "width": self.width,
            "height": self.height,
            "total_cells": self.width * self.height,
            "resolution_m": [self.transform.a, -self.transform.e],
            "bounds": dict(zip(("xmin", "ymin", "xmax", "ymax"), self.bounds)),
            "transform": list(self.transform)[:6],
            "nodata": None if self.nodata is None else float(self.nodata),
            "dtype": self.dtype,
        }


def read_reference_grid(dem_path: Path) -> ReferenceGrid:
    """Open the reference DEM and check it is a north-up projected grid."""

    import rasterio

    if not dem_path.is_file():
        raise FrictionExportError(f"Reference DEM not found: {dem_path}")
    with rasterio.open(dem_path) as src:
        if src.count != 1:
            raise FrictionExportError(
                f"Reference DEM must have one band, found {src.count}"
            )
        pcrs = projected_metric_crs(src.crs, f"Reference DEM {dem_path}")
        t = src.transform
        if t.b != 0 or t.d != 0:
            raise FrictionExportError("Reference DEM grid is rotated")
        if not (t.a > 0 and t.e < 0):
            raise FrictionExportError("Reference DEM grid is not north-up")
        return ReferenceGrid(
            path=dem_path, crs=pcrs, transform=t, width=src.width,
            height=src.height, nodata=src.nodata, dtype=src.dtypes[0],
        )


def dem_active_block(src, window) -> np.ndarray:
    """Active (finite, non-NoData, unmasked) DEM cells for one window."""

    block = src.read(1, window=window, masked=True)
    return ~np.ma.getmaskarray(block) & np.isfinite(block.data)


def row_windows(height: int, width: int, block_rows: int):
    from rasterio.windows import Window

    for r0 in range(0, height, block_rows):
        rows = min(block_rows, height - r0)
        yield r0, Window(0, r0, width, rows)


# --------------------------------------------------------------------------
# Record formatting
# --------------------------------------------------------------------------

def format_coefficient(value: float) -> str:
    """Shortest exact round-trip text for a positive finite coefficient."""

    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise FrictionExportError(f"Invalid Manning coefficient: {value!r}")
    text = repr(value)
    if float(text) != value:
        raise FrictionExportError(f"Coefficient does not round-trip: {value!r}")
    return text


def friction_record(coords, coefficient_text: str) -> str:
    """CityCAT friction record: N Manning_n X1..XN Y1..YN."""

    base = polygon_record(coords)  # "N X1..XN Y1..YN\n", closed-ring checked
    count, rest = base.split(" ", 1)
    return f"{count} {coefficient_text} {rest}"


def rectangle_coords(transform, c0: int, c1: int, r0: int, r1: int):
    """Closed counter-clockwise ring of cell block [r0:r1, c0:c1].

    The affine transform is applied explicitly rather than with ``transform *``
    (deprecated in affine 3.x) or ``transform @ tuple`` (unsupported in
    affine 2.x). The arithmetic order is the same as affine's own
    (``col*a + row*b + c``), so the coordinates are bit-identical.
    """

    t = transform

    def apply(col: int, row: int) -> tuple[float, float]:
        return (col * t.a + row * t.b + t.c, col * t.d + row * t.e + t.f)

    x0, y0 = apply(c0, r1)
    x1, y1 = apply(c1, r0)
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


# --------------------------------------------------------------------------
# Vector mode
# --------------------------------------------------------------------------

def find_overlaps(geoms: np.ndarray, values: np.ndarray, tol: float = OVERLAP_TOL_M2,
                  chunk: int = 100_000) -> dict:
    """Pairwise overlaps with intersection area > ``tol`` (edges/points ignored)."""

    import shapely

    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="intersects")
    keep = left < right
    left, right = left[keep], right[keep]

    result = {
        "candidate_pairs": int(left.size),
        "conflicting_pairs": 0, "conflicting_area_m2": 0.0,
        "same_value_pairs": 0, "same_value_area_m2": 0.0,
        "conflicting_examples": [],
    }
    for s in range(0, left.size, chunk):
        l, r = left[s:s + chunk], right[s:s + chunk]
        areas = shapely.area(shapely.intersection(geoms[l], geoms[r]))
        significant = areas > tol
        differ = values[l] != values[r]
        conflict = significant & differ
        same = significant & ~differ
        result["conflicting_pairs"] += int(conflict.sum())
        result["conflicting_area_m2"] += float(areas[conflict].sum())
        result["same_value_pairs"] += int(same.sum())
        result["same_value_area_m2"] += float(areas[same].sum())
        for i, j, a in zip(l[conflict], r[conflict], areas[conflict]):
            if len(result["conflicting_examples"]) >= 10:
                break
            result["conflicting_examples"].append({
                "feature_a": int(i), "feature_b": int(j),
                "value_a": float(values[i]), "value_b": float(values[j]),
                "overlap_area_m2": float(a),
            })
    return result


def load_manning_zones(path: Path, layer: str | None, field: str,
                       grid: ReferenceGrid, report: dict):
    """Read and validate Manning zones. Returns (geometries, coefficients)."""

    import geopandas as gpd
    import pandas as pd
    import pyogrio
    import shapely

    if not path.is_file():
        raise FrictionExportError(f"Vector input not found: {path}")
    layers = [str(name) for name in pyogrio.list_layers(path)[:, 0]]
    if layer is None and len(layers) > 1:
        raise FrictionExportError(
            f"{path} has several layers {layers}; select one with --layer"
        )
    if layer is not None and layer not in layers:
        raise FrictionExportError(f"Layer {layer!r} not in {path}: {layers}")

    gdf = gpd.read_file(path, layer=layer)
    report["input_layer"] = layer if layer is not None else layers[0]
    report["input_features"] = int(len(gdf))
    if gdf.empty:
        raise FrictionExportError(f"Vector input has no features: {path}")

    pcrs = projected_metric_crs(gdf.crs, f"Vector input {path}")
    report["input_crs"] = crs_label(pcrs)
    if not same_crs(pcrs, grid.crs):
        raise FrictionExportError(
            f"CRS mismatch: vector {crs_label(pcrs)} vs DEM {crs_label(grid.crs)}"
        )

    if field not in gdf.columns:
        raise FrictionExportError(
            f"Manning field {field!r} missing; available: "
            f"{[c for c in gdf.columns if c != gdf.geometry.name]}"
        )
    raw = gdf[field]
    numeric = pd.to_numeric(raw, errors="coerce").astype("float64")
    problems = []
    for idx in np.flatnonzero(raw.isna().to_numpy()):
        problems.append((int(idx), "missing value"))
    for idx in np.flatnonzero((numeric.isna() & raw.notna()).to_numpy()):
        problems.append((int(idx), f"non-numeric value {raw.iloc[idx]!r}"))
    vals = numeric.to_numpy()
    with np.errstate(invalid="ignore"):
        for idx in np.flatnonzero(~np.isnan(vals) & ~np.isfinite(vals)):
            problems.append((int(idx), f"non-finite value {vals[idx]!r}"))
        for idx in np.flatnonzero(np.isfinite(vals) & (vals <= 0)):
            problems.append((int(idx), f"non-positive value {vals[idx]!r}"))
    if problems:
        problems.sort()
        report["invalid_coefficient_features"] = len(problems)
        raise FrictionExportError(
            f"{len(problems)} feature(s) with invalid {field!r}: {problems[:10]}"
        )

    geoms = gdf.geometry.to_numpy()
    missing = shapely.is_missing(geoms) | shapely.is_empty(geoms)
    if missing.any():
        raise FrictionExportError(
            f"{int(missing.sum())} null/empty geometries, e.g. features "
            f"{np.flatnonzero(missing)[:10].tolist()}"
        )
    types = shapely.get_type_id(geoms)
    bad_type = ~np.isin(types, (3, 6))  # Polygon, MultiPolygon
    if bad_type.any():
        idx = np.flatnonzero(bad_type)[:10]
        raise FrictionExportError(
            "Only Polygon/MultiPolygon supported; offending features "
            f"{[(int(i), geoms[i].geom_type) for i in idx]}"
        )
    invalid = ~shapely.is_valid(geoms)
    if invalid.any():
        idx = np.flatnonzero(invalid)[:10]
        raise FrictionExportError(
            f"{int(invalid.sum())} invalid geometries: "
            f"{[(int(i), shapely.is_valid_reason(geoms[i])) for i in idx]}"
        )
    zero = shapely.area(geoms) <= 0
    if zero.any():
        raise FrictionExportError(
            f"Zero-area geometries: {np.flatnonzero(zero)[:10].tolist()}"
        )

    overlaps = find_overlaps(geoms, vals)
    report["input_overlaps"] = overlaps
    if overlaps["conflicting_pairs"]:
        raise FrictionExportError(
            f"{overlaps['conflicting_pairs']} conflicting overlap(s) between zones "
            f"with different coefficients (total {overlaps['conflicting_area_m2']:.6g}"
            f" m2): {overlaps['conflicting_examples'][:5]}"
        )
    if overlaps["same_value_pairs"]:
        report["warnings"].append(
            f"{overlaps['same_value_pairs']} overlapping pair(s) with identical "
            f"coefficients ({overlaps['same_value_area_m2']:.6g} m2); the overlap "
            "is exported twice with the same value"
        )

    domain = shapely.box(*grid.bounds)
    outside = float((shapely.area(geoms) - shapely.area(
        shapely.intersection(geoms, domain))).sum())
    report["input_area_outside_dem_bounds_m2"] = outside
    if outside > area_tolerance(outside):
        report["warnings"].append(
            f"{outside:.6g} m2 of Manning zones lie outside the DEM bounds"
        )
    return geoms, vals


def vector_expectations(geoms: np.ndarray, vals: np.ndarray) -> dict:
    """Input-derived quantities used by the independent validator."""

    import shapely
    from shapely.geometry import Polygon

    texts = [format_coefficient(v) for v in vals]
    area_by_coef: dict[str, float] = {}
    for text, area in zip(texts, shapely.area(geoms)):
        area_by_coef[text] = area_by_coef.get(text, 0.0) + float(area)
    holes, polygons = [], 0
    for geom in geoms:
        for poly in polygon_parts(geom):
            polygons += 1
            holes.extend(Polygon(ring) for ring in poly.interiors)
    return {
        "coefficient_text": texts,
        "geometries": geoms,
        "area_by_coefficient": dict(sorted(area_by_coef.items(),
                                           key=lambda kv: float(kv[0]))),
        "holes": holes,
        "input_polygons": polygons,
    }


def vector_friction_records(geoms: np.ndarray, coef_texts: list[str],
                            stats: dict) -> Iterator[str]:
    """Yield CityCAT friction records; holes removed by area-preserving CDT."""

    from shapely.geometry.polygon import orient

    stats.update(polygons_with_holes=0, interior_rings=0, decomposed_pieces=0)
    total = len(geoms)
    for i, (geom, text) in enumerate(zip(geoms, coef_texts)):
        for poly in polygon_parts(geom):
            try:
                pieces = list(simple_polygons(poly))
            except (AssertionError, ValueError) as exc:
                raise FrictionExportError(
                    f"Hole decomposition failed for feature {i}: {exc!r}"
                ) from exc
            piece_area = sum(p.area for p in pieces)
            if abs(piece_area - poly.area) > area_tolerance(poly.area):
                raise FrictionExportError(
                    f"Decomposition of feature {i} changed area "
                    f"{poly.area!r} -> {piece_area!r}"
                )
            if poly.interiors:
                stats["polygons_with_holes"] += 1
                stats["interior_rings"] += len(poly.interiors)
                stats["decomposed_pieces"] += len(pieces)
            for piece in pieces:
                yield friction_record(orient(piece, sign=1.0).exterior.coords, text)
        if (i + 1) % 1000 == 0 or i + 1 == total:
            LOG.info("Vector features processed: %d/%d", i + 1, total)


# --------------------------------------------------------------------------
# Raster mode
# --------------------------------------------------------------------------

def load_lookup(path: Path) -> dict[int, float]:
    """Read ``{"class_code": manning_n}``; reject duplicates and bad values."""

    if not path.is_file():
        raise FrictionExportError(f"Lookup table not found: {path}")

    def no_duplicates(pairs):
        keys = [k for k, _ in pairs]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise FrictionExportError(f"Duplicate lookup keys: {dup}")
        return dict(pairs)

    try:
        data = json.loads(path.read_text(), object_pairs_hook=no_duplicates)
    except json.JSONDecodeError as exc:
        raise FrictionExportError(f"Lookup is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise FrictionExportError("Lookup must be a non-empty JSON object")

    mapping: dict[int, float] = {}
    for key, value in data.items():
        try:
            code = int(key)
        except (TypeError, ValueError):
            code = None
        if code is None or str(code) != str(key).strip():
            raise FrictionExportError(f"Lookup key is not an integer code: {key!r}")
        if code in mapping:
            raise FrictionExportError(f"Lookup code repeated: {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FrictionExportError(f"Coefficient for {key!r} is not numeric: {value!r}")
        if not math.isfinite(value) or value <= 0:
            raise FrictionExportError(
                f"Coefficient for {key!r} must be finite and > 0: {value!r}"
            )
        mapping[code] = float(value)
    return dict(sorted(mapping.items()))


class CoefficientTable:
    """Distinct coefficients -> compact labels 1..K (0 = unassigned)."""

    def __init__(self, mapping: dict[int, float]):
        self.values = sorted(set(mapping.values()))
        self.texts = [format_coefficient(v) for v in self.values]
        self.label_of_value = {v: k + 1 for k, v in enumerate(self.values)}
        self.class_label = {c: self.label_of_value[v] for c, v in mapping.items()}
        # Label 0 means "unassigned", so K labels need max value >= K.
        count = len(self.values)
        if count <= np.iinfo(np.uint8).max:
            self.dtype = np.uint8
        elif count <= np.iinfo(np.uint16).max:
            self.dtype = np.uint16
        else:
            raise FrictionExportError(
                f"{count} distinct Manning coefficients exceed the supported "
                f"maximum of {np.iinfo(np.uint16).max}")

    def text(self, label: int) -> str:
        return self.texts[label - 1]

    def classes_by_label(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for code, label in self.class_label.items():
            out.setdefault(label, []).append(code)
        return out

    def label_block(self, codes: np.ndarray, classified: np.ndarray):
        """Return (labels, mapped) for a block of class codes."""

        labels = np.zeros(codes.shape, dtype=self.dtype)
        mapped = np.zeros(codes.shape, dtype=bool)
        for code, label in self.class_label.items():
            hit = codes == code
            labels[hit] = label
            mapped |= hit
        mapped &= classified
        labels[~mapped] = 0
        return labels, mapped


def check_raster_alignment(src, grid: ReferenceGrid, label: str) -> None:
    """Exact CRS / shape / transform agreement with the reference grid."""

    if src.count != 1:
        raise FrictionExportError(f"{label} must have one band, found {src.count}")
    pcrs = projected_metric_crs(src.crs, label)
    if not same_crs(pcrs, grid.crs):
        raise FrictionExportError(
            f"CRS mismatch: {label} {crs_label(pcrs)} vs DEM {crs_label(grid.crs)}"
        )
    if (src.width, src.height) != (grid.width, grid.height):
        raise FrictionExportError(
            f"Grid size mismatch: {label} {src.width}x{src.height} vs DEM "
            f"{grid.width}x{grid.height}"
        )
    diff = max(abs(a - b) for a, b in zip(list(src.transform)[:6],
                                          list(grid.transform)[:6]))
    if diff > GRID_TOL_M:
        raise FrictionExportError(
            f"Grid transform mismatch: {label} {tuple(src.transform)[:6]} vs DEM "
            f"{tuple(grid.transform)[:6]} (max difference {diff:g})"
        )


def row_runs(labels: np.ndarray) -> set[tuple[int, int, int]]:
    """Maximal runs (start, end, label) of identical non-zero labels in a row."""

    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [labels.size]))
    values = labels[starts]
    keep = values != 0
    return set(zip(starts[keep].tolist(), ends[keep].tolist(),
                   values[keep].tolist()))


class RectangleMerger:
    """Merge identical horizontal runs vertically into rectangles.

    Same algorithm as ``convert_vector_to_citycat.raster_records`` generalised
    from a boolean mask to integer labels. Rectangles are disjoint and their
    union is exactly the set of labelled cells.
    """

    def __init__(self):
        self.open: dict[tuple[int, int, int], int] = {}

    def push(self, row: int, labels: np.ndarray):
        runs = row_runs(labels)
        closed = []
        for key in list(self.open):
            if key not in runs:
                closed.append((key[0], key[1], key[2], self.open.pop(key), row))
        for key in sorted(runs):
            if key not in self.open:
                self.open[key] = row
        return closed

    def finish(self, height: int):
        closed = [(k[0], k[1], k[2], r0, height) for k, r0 in self.open.items()]
        self.open.clear()
        return closed


def raster_friction_records(lc_path: Path, table: CoefficientTable,
                            grid: ReferenceGrid, block_rows: int,
                            stats: dict) -> Iterator[str]:
    """Stream rectangles from the land-cover raster within the DEM domain."""

    import rasterio

    if not lc_path.is_file():
        raise FrictionExportError(f"Land-cover raster not found: {lc_path}")

    width, height = grid.width, grid.height
    merger = RectangleMerger()
    label_cells = np.zeros(len(table.values) + 1, dtype=np.int64)
    rect_counts = np.zeros(len(table.values) + 1, dtype=np.int64)
    class_cells: dict[int, int] = {}
    unmapped: dict[int, int] = {}
    missing = outside = active_total = 0
    examples: dict[str, list] = {"missing": [], "outside": [], "unmapped": []}
    started = time.perf_counter()

    def note(kind, mask, r0):
        if len(examples[kind]) < 5 and mask.any():
            rr, cc = np.nonzero(mask)
            for r, c in zip(rr[:5 - len(examples[kind])], cc):
                examples[kind].append([int(r + r0), int(c)])

    with rasterio.open(grid.path) as dem, rasterio.open(lc_path) as lc:
        check_raster_alignment(lc, grid, f"Land cover {lc_path}")
        if not np.issubdtype(np.dtype(lc.dtypes[0]), np.integer):
            raise FrictionExportError(
                f"Land cover must be an integer raster, found {lc.dtypes[0]}"
            )
        if lc.nodata is not None and int(lc.nodata) in table.class_label:
            raise FrictionExportError(
                f"Land-cover NoData value {lc.nodata} is also a lookup class"
            )
        stats["landcover_dtype"] = lc.dtypes[0]
        stats["landcover_nodata"] = None if lc.nodata is None else float(lc.nodata)

        failed = False
        for r0, window in row_windows(height, width, block_rows):
            active = dem_active_block(dem, window)
            lc_block = lc.read(1, window=window, masked=True)
            classified = ~np.ma.getmaskarray(lc_block)
            codes = lc_block.data
            labels, mapped = table.label_block(codes, classified)

            miss = active & ~classified
            out = ~active & classified
            unm = active & classified & ~mapped
            missing += int(miss.sum())
            outside += int(out.sum())
            note("missing", miss, r0)
            note("outside", out, r0)
            note("unmapped", unm, r0)
            if unm.any():
                u, n = np.unique(codes[unm], return_counts=True)
                for code, count in zip(u.tolist(), n.tolist()):
                    unmapped[code] = unmapped.get(code, 0) + count
            ok = active & mapped
            u, n = np.unique(codes[ok], return_counts=True)
            for code, count in zip(u.tolist(), n.tolist()):
                class_cells[code] = class_cells.get(code, 0) + count
            active_total += int(active.sum())

            labels[~active] = 0
            label_cells += np.bincount(labels.ravel(),
                                       minlength=label_cells.size)
            failed = failed or bool(miss.any() or out.any() or unm.any())
            if not failed:
                for i in range(labels.shape[0]):
                    for c0, c1, lab, ra, rb in merger.push(r0 + i, labels[i]):
                        rect_counts[lab] += 1
                        yield friction_record(
                            rectangle_coords(grid.transform, c0, c1, ra, rb),
                            table.text(lab))

            done = r0 + labels.shape[0]
            LOG.info("Raster rows %d/%d (%.1f%%), rectangles %d, %.1f s",
                     done, height, 100.0 * done / height, int(rect_counts.sum()),
                     time.perf_counter() - started)

    if not failed:
        for c0, c1, lab, ra, rb in merger.finish(height):
            rect_counts[lab] += 1
            yield friction_record(
                rectangle_coords(grid.transform, c0, c1, ra, rb), table.text(lab))

    stats.update({
        "active_dem_cells": active_total,
        "missing_classification_cells": missing,
        "classified_outside_domain_cells": outside,
        "unmapped_active_cells": int(sum(unmapped.values())),
        "unmapped_classes": {str(k): v for k, v in sorted(unmapped.items())},
        "problem_cell_examples_row_col": examples,
        "active_cells_by_class": {str(k): v for k, v in sorted(class_cells.items())},
        "intended_cells_by_coefficient": {
            table.text(k): int(label_cells[k]) for k in range(1, label_cells.size)},
        "rectangles_by_coefficient": {
            table.text(k): int(rect_counts[k]) for k in range(1, rect_counts.size)},
    })
    problems = []
    if unmapped:
        problems.append(f"unmapped active classes {stats['unmapped_classes']}")
    if missing:
        problems.append(f"{missing} active DEM cells without land-cover class")
    if outside:
        problems.append(f"{outside} classified cells outside the active DEM domain")
    if problems:
        raise FrictionExportError("Raster input rejected: " + "; ".join(problems))


# --------------------------------------------------------------------------
# Independent validation of the written file
# --------------------------------------------------------------------------

@dataclass
class FrictionRecord:
    line: int
    vertices: int
    coefficient: float
    x: np.ndarray
    y: np.ndarray


def scan_friction_file(path: Path,
                       on_record: Callable[[FrictionRecord], None]) -> dict:
    """Parse a FrictionCoeffs.txt, checking structure of every record."""

    def fail(line, message):
        raise FrictionValidationError(f"{path}:{line}: {message}")

    count = max_vertices = 0
    coef_min, coef_max = math.inf, -math.inf
    with path.open() as handle:
        header = handle.readline().split()
        if len(header) != 1:
            fail(1, "header must contain exactly one integer polygon count")
        try:
            declared = int(header[0])
        except ValueError:
            fail(1, f"header is not an integer: {header[0]!r}")
        if declared < 0:
            fail(1, "negative polygon count")
        for line_no, line in enumerate(handle, start=2):
            tokens = line.split()
            if not tokens:
                fail(line_no, "blank line")
            try:
                n = int(tokens[0])
            except ValueError:
                fail(line_no, f"vertex count is not an integer: {tokens[0]!r}")
            if n < 4:
                fail(line_no, f"fewer than 4 vertices: {n}")
            if len(tokens) != 2 + 2 * n:
                fail(line_no, f"expected {2 + 2 * n} tokens, found {len(tokens)}")
            try:
                values = np.array(tokens[1:], dtype=np.float64)
            except ValueError:
                fail(line_no, "non-numeric token")
            if not np.isfinite(values).all():
                fail(line_no, "non-finite coefficient or coordinate")
            coef = float(values[0])
            if coef <= 0:
                fail(line_no, f"non-positive Manning coefficient {coef!r}")
            x, y = values[1:1 + n], values[1 + n:]
            if x[0] != x[-1] or y[0] != y[-1]:
                fail(line_no, "polygon ring is not closed")
            count += 1
            max_vertices = max(max_vertices, n)
            coef_min, coef_max = min(coef_min, coef), max(coef_max, coef)
            on_record(FrictionRecord(line_no, n, coef, x, y))
    if declared != count:
        raise FrictionValidationError(
            f"{path}: header declares {declared} polygons, found {count}"
        )
    return {
        "declared_polygons": declared,
        "parsed_polygons": count,
        "max_vertices_per_polygon": max_vertices,
        "min_manning_n": coef_min if count else None,
        "max_manning_n": coef_max if count else None,
    }


def validate_vector_output(path: Path, expected: dict) -> dict:
    """Reopen the file; check geometry, areas, holes, overlaps, coverage."""

    import shapely

    polys, coefs = [], []

    def on_record(rec: FrictionRecord):
        poly = shapely.Polygon(np.column_stack((rec.x, rec.y)))
        if not poly.is_valid:
            raise FrictionValidationError(
                f"{path}:{rec.line}: invalid polygon "
                f"({shapely.is_valid_reason(poly)})")
        if not poly.area > 0:
            raise FrictionValidationError(f"{path}:{rec.line}: zero-area polygon")
        polys.append(poly)
        coefs.append(rec.coefficient)

    summary = scan_friction_file(path, on_record)
    geoms = np.array(polys, dtype=object)
    values = np.array(coefs, dtype=np.float64)
    areas = shapely.area(geoms) if len(geoms) else np.zeros(0)

    # Area per coefficient.
    out_area: dict[str, float] = {}
    for v, a in zip(values, areas):
        key = format_coefficient(v)
        out_area[key] = out_area.get(key, 0.0) + float(a)
    exp_area = expected["area_by_coefficient"]
    problems = []
    if set(out_area) != set(exp_area):
        problems.append(f"coefficient sets differ: input {sorted(exp_area)} "
                        f"output {sorted(out_area)}")
    per_coef = {}
    for key in sorted(set(out_area) | set(exp_area), key=float):
        a_in, a_out = exp_area.get(key, 0.0), out_area.get(key, 0.0)
        per_coef[key] = {"input_area_m2": a_in, "output_area_m2": a_out,
                         "difference_m2": a_out - a_in}
        if abs(a_out - a_in) > area_tolerance(a_in):
            problems.append(f"area mismatch for n={key}: {a_in!r} vs {a_out!r}")

    # Exact coverage per coefficient (symmetric difference of unions).
    src_geoms = expected["geometries"]
    src_texts = np.array(expected["coefficient_text"])
    out_texts = np.array([format_coefficient(v) for v in values])
    max_symdiff = 0.0
    for key in exp_area:
        a = shapely.union_all(src_geoms[src_texts == key])
        b = shapely.union_all(geoms[out_texts == key])
        sd = float(a.symmetric_difference(b).area)
        per_coef.setdefault(key, {})["coverage_symmetric_difference_m2"] = sd
        max_symdiff = max(max_symdiff, sd)
        if sd > area_tolerance(a.area):
            problems.append(f"coverage differs for n={key}: symdiff {sd:.6g} m2")

    # Interior rings: inside each original hole the output must reproduce the
    # *input* coverage per coefficient. An empty hole must stay empty, but a
    # hole legitimately occupied by another zone (any coefficient) must keep
    # exactly that zone. Accidentally filling a hole adds area for the outer
    # polygon's coefficient and fails here (and in the symmetric difference).
    holes = expected["holes"]
    hole_diff_max = 0.0
    holes_occupied = 0
    if holes:
        src_tree = shapely.STRtree(src_geoms)
        out_tree = shapely.STRtree(geoms) if len(geoms) else None

        def coverage(tree, gs, texts, hole) -> dict[str, float]:
            cov: dict[str, float] = {}
            if tree is None:
                return cov
            idx = tree.query(hole, predicate="intersects")
            if idx.size:
                areas = shapely.area(shapely.intersection(gs[idx], hole))
                for text, a in zip(texts[idx], areas):
                    cov[text] = cov.get(text, 0.0) + float(a)
            return cov

        for number, hole in enumerate(holes):
            tol = area_tolerance(hole.area)
            want = coverage(src_tree, src_geoms, src_texts, hole)
            got = coverage(out_tree, geoms, out_texts, hole)
            if sum(want.values()) > tol:
                holes_occupied += 1
            for key in sorted(set(want) | set(got), key=float):
                diff = abs(got.get(key, 0.0) - want.get(key, 0.0))
                hole_diff_max = max(hole_diff_max, diff)
                if diff > tol:
                    problems.append(
                        f"hole {number} coverage differs for n={key}: expected "
                        f"{want.get(key, 0.0):.6g} m2, found {got.get(key, 0.0):.6g} m2")

    overlaps = find_overlaps(geoms, values) if len(geoms) else {
        "conflicting_pairs": 0, "conflicting_area_m2": 0.0,
        "same_value_pairs": 0, "same_value_area_m2": 0.0}
    if overlaps["conflicting_pairs"]:
        problems.append(f"{overlaps['conflicting_pairs']} conflicting output overlaps")

    in_total, out_total = sum(exp_area.values()), float(areas.sum())
    summary.update({
        "input_area_m2": in_total,
        "output_area_m2": out_total,
        "area_difference_m2": out_total - in_total,
        "area_tolerance_m2": area_tolerance(in_total),
        "area_by_coefficient": per_coef,
        "output_polygons_by_coefficient": {
            k: int((out_texts == k).sum()) for k in sorted(set(out_texts), key=float)},
        "max_coverage_symmetric_difference_m2": max_symdiff,
        "interior_rings_checked": len(holes),
        "interior_rings_occupied_by_other_zones": holes_occupied,
        "max_hole_coverage_difference_m2": hole_diff_max,
        "output_conflicting_overlap_pairs": overlaps["conflicting_pairs"],
        "output_conflicting_overlap_area_m2": overlaps["conflicting_area_m2"],
        "output_same_value_overlap_area_m2": overlaps["same_value_area_m2"],
        "min_polygon_area_m2": float(areas.min()) if len(areas) else None,
    })
    if problems:
        raise FrictionValidationError("; ".join(problems[:20]))
    return summary


def rectangle_extent(x, y) -> tuple[float, float, float, float]:
    """Return (xmin, xmax, ymin, ymax) of a closed axis-aligned rectangle ring.

    Pure arithmetic (no Shapely) so it is cheap for millions of records.
    Raises ValueError unless the ring:
    - has 5 coordinates and is closed;
    - has 4 distinct corners that are exactly the 4 min/max X/Y combinations;
    - has axis-aligned, non-degenerate edges (no diagonal, no back-tracking);
    - has a non-zero shoelace area equal to width x height.
    Clockwise and counter-clockwise rings are both accepted.
    """

    if len(x) != 5 or len(y) != 5:
        raise ValueError(f"expected 5 coordinates, found {len(x)}")
    xs, ys = [float(v) for v in x], [float(v) for v in y]
    if xs[0] != xs[4] or ys[0] != ys[4]:
        raise ValueError("ring is not closed")
    corners = list(zip(xs[:4], ys[:4]))
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
    if not (xmax > xmin and ymax > ymin):
        raise ValueError("zero width or height")
    if len(set(corners)) != 4:
        raise ValueError("repeated corner")
    if set(corners) != {(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)}:
        raise ValueError("corners are not the four bounding-box corners")
    for i in range(4):
        (xa, ya), (xb, yb) = corners[i], corners[(i + 1) % 4]
        if (xa != xb) == (ya != yb):
            raise ValueError(f"edge {i} is not a single axis-aligned step")
    # Shoelace area, shifted to the lower-left corner to avoid cancellation.
    twice = 0.0
    for i in range(4):
        (xa, ya), (xb, yb) = corners[i], corners[(i + 1) % 4]
        twice += (xa - xmin) * (yb - ymin) - (xb - xmin) * (ya - ymin)
    expected = (xmax - xmin) * (ymax - ymin)
    if abs(abs(twice) / 2.0 - expected) > 1e-9 * expected:
        raise ValueError("ring area differs from its bounding box")
    return xmin, xmax, ymin, ymax


def validate_raster_output(path: Path, grid: ReferenceGrid, lc_path: Path,
                           table: CoefficientTable, block_rows: int) -> dict:
    """Rebuild the coefficient grid from the file and compare to the inputs."""

    import rasterio

    t = grid.transform
    height, width = grid.height, grid.width
    rebuilt = np.zeros((height, width), dtype=table.dtype)
    overlap_cells = [0]
    rect_cells = np.zeros(len(table.values) + 1, dtype=np.int64)

    def to_index(value, origin, step, line, axis):
        f = (value - origin) / step
        i = round(f)
        if abs(f - i) * abs(step) > GRID_TOL_M:
            raise FrictionValidationError(
                f"{path}:{line}: {axis}={value!r} is not on a cell edge")
        return int(i)

    def on_record(rec: FrictionRecord):
        try:
            xmin, xmax, ymin, ymax = rectangle_extent(rec.x, rec.y)
        except ValueError as exc:
            raise FrictionValidationError(
                f"{path}:{rec.line}: invalid raster rectangle: {exc}") from None
        c0 = to_index(xmin, t.c, t.a, rec.line, "x")
        c1 = to_index(xmax, t.c, t.a, rec.line, "x")
        r0 = to_index(ymax, t.f, t.e, rec.line, "y")
        r1 = to_index(ymin, t.f, t.e, rec.line, "y")
        if not (0 <= c0 < c1 <= width and 0 <= r0 < r1 <= height):
            raise FrictionValidationError(
                f"{path}:{rec.line}: rectangle outside the reference grid")
        label = table.label_of_value.get(rec.coefficient)
        if label is None:
            raise FrictionValidationError(
                f"{path}:{rec.line}: coefficient {rec.coefficient!r} not in lookup")
        window = rebuilt[r0:r1, c0:c1]
        overlap_cells[0] += int(np.count_nonzero(window))
        window[...] = label
        rect_cells[label] += (r1 - r0) * (c1 - c0)

    summary = scan_friction_file(path, on_record)

    mismatch = missing = inactive_assigned = active_total = 0
    rebuilt_cells = np.zeros_like(rect_cells)
    with rasterio.open(grid.path) as dem, rasterio.open(lc_path) as lc:
        for r0, window in row_windows(height, width, block_rows):
            active = dem_active_block(dem, window)
            lc_block = lc.read(1, window=window, masked=True)
            intended, _ = table.label_block(lc_block.data,
                                            ~np.ma.getmaskarray(lc_block))
            intended[~active] = 0
            got = rebuilt[r0:r0 + active.shape[0]]
            mismatch += int(np.count_nonzero(got != intended))
            missing += int(np.count_nonzero(active & (got == 0)))
            inactive_assigned += int(np.count_nonzero(~active & (got != 0)))
            active_total += int(active.sum())
            rebuilt_cells += np.bincount(got.ravel(), minlength=rebuilt_cells.size)

    cell_area = grid.cell_area
    by_coef = {}
    for k in range(1, rebuilt_cells.size):
        by_coef[table.text(k)] = {
            "classes": table.classes_by_label()[k],
            "cells": int(rebuilt_cells[k]),
            "area_m2": float(rebuilt_cells[k] * cell_area),
            "polygon_cells": int(rect_cells[k]),
        }
    assigned = int(rebuilt_cells[1:].sum())
    summary.update({
        "reconstructed_active_cells": active_total,
        "reconstructed_assigned_cells": assigned,
        "polygon_cell_total": int(rect_cells.sum()),
        "overlapping_cells": overlap_cells[0],
        "missing_active_cells": missing,
        "assigned_inactive_cells": inactive_assigned,
        "mismatched_cells": mismatch,
        "input_area_m2": float(active_total * cell_area),
        "output_area_m2": float(rect_cells.sum() * cell_area),
        "area_difference_m2": float((rect_cells.sum() - active_total) * cell_area),
        "area_tolerance_m2": 0.0,
        "by_coefficient": by_coef,
        "min_polygon_area_m2": None,
    })
    problems = []
    for key in ("overlapping_cells", "missing_active_cells",
                "assigned_inactive_cells", "mismatched_cells"):
        if summary[key]:
            problems.append(f"{key}={summary[key]}")
    if rect_cells.sum() != active_total:
        problems.append(f"polygon cells {int(rect_cells.sum())} != active {active_total}")
    if problems:
        raise FrictionValidationError(
            "Raster reconstruction failed: " + ", ".join(problems))
    return summary


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def software_versions() -> dict:
    import affine
    import geopandas
    import pyogrio
    import pyproj
    import rasterio
    import shapely

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "shapely": shapely.__version__,
        "geos": shapely.geos_version_string,
        "geopandas": geopandas.__version__,
        "pyogrio": pyogrio.__version__,
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
        "affine": affine.__version__,
        "platform": platform.platform(),
    }


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# Files GDAL/OGR may read alongside a dataset. A destination must never be one
# of these, whether or not it exists yet (creating e.g. DEM.tif.aux.xml would
# silently change how the DEM is read).
SIDECAR_SUFFIXES = (".aux.xml", ".aux", ".ovr", ".msk", ".xml", "-wal", "-shm",
                    "-journal")
SHAPEFILE_EXTENSIONS = (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn",
                        ".sbx", ".fbn", ".fbx", ".ain", ".aih", ".atx", ".ixs",
                        ".mxs", ".qmd", ".shp.xml")


@dataclass(frozen=True)
class ExportPaths:
    """Resolved, collision-checked source and destination paths."""

    input: Path
    dem: Path
    mapping: Path | None
    output: Path
    report: Path
    log: Path | None


def protected_source_paths(path: Path) -> set[Path]:
    """A source dataset plus the sidecar files that belong to it."""

    paths = {path}
    paths.update(Path(f"{path}{suffix}") for suffix in SIDECAR_SUFFIXES)
    if path.suffix.lower() == ".shp":
        stem = path.with_suffix("")
        for ext in SHAPEFILE_EXTENSIONS:
            paths.add(Path(f"{stem}{ext}"))
            paths.add(Path(f"{stem}{ext.upper()}"))
    return paths


def same_file(a: Path, b: Path) -> bool:
    """Equal resolved paths, or existing paths with the same inode."""

    if a == b:
        return True
    try:
        return os.path.samefile(a, b)  # symlinks and hard links
    except OSError:
        return False


def resolve_export_paths(input_path, dem_path, output, mapping_path=None,
                         report_path=None, log_path=None) -> ExportPaths:
    """Resolve all paths and reject any destination that aliases a source or
    another destination. Nothing is created or written here."""

    def resolve(p):
        return Path(p).expanduser().resolve()  # follows symlinks

    sources = {"input": resolve(input_path), "DEM": resolve(dem_path)}
    if mapping_path is not None:
        sources["mapping"] = resolve(mapping_path)
    out = resolve(output)
    report = resolve(report_path) if report_path is not None else Path(f"{out}.json")
    dests = {"output": out, "report": report}
    if log_path is not None:
        dests["log"] = resolve(log_path)

    for label, path in sources.items():
        if not path.is_file():
            raise FrictionExportError(f"{label} file not found: {path}")
    for label, path in dests.items():
        if path.exists() and not path.is_file():
            raise FrictionExportError(
                f"{label} path exists but is not a regular file: {path}")
    for dlabel, dest in dests.items():
        for slabel, src in sources.items():
            for protected in protected_source_paths(src):
                if same_file(dest, protected):
                    raise FrictionExportError(
                        f"{dlabel} path {dest} collides with {slabel} source "
                        f"{protected}")
    labels = list(dests)
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if same_file(dests[a], dests[b]):
                raise FrictionExportError(
                    f"{a} and {b} paths refer to the same file: {dests[a]}")
    return ExportPaths(input=sources["input"], dem=sources["DEM"],
                       mapping=sources.get("mapping"), output=out, report=report,
                       log=dests.get("log"))


def apply_umask(path: Path) -> None:
    """mkstemp creates 0600 files; give them the usual umask permissions."""

    umask = os.umask(0)
    os.umask(umask)
    os.chmod(path, 0o666 & ~umask)


def write_report(report: dict, report_path: Path) -> None:
    """Atomically write the JSON report via a uniquely named temporary file."""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=report_path.parent,
                                prefix=f".{report_path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(report, indent=2, default=str) + "\n")
        apply_umask(tmp)
        os.replace(tmp, report_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_records(records: Iterable[str], output: Path) -> tuple[Path, int]:
    """Stream records to a temp body, then write header + body to a staging file."""

    count = 0
    with tempfile.TemporaryFile("w+", dir=output.parent, prefix=".friction_body_") as body:
        for record in records:
            body.write(record)
            count += 1
            if count % 100_000 == 0:
                LOG.info("Records written: %d", count)
        if count == 0:
            raise FrictionExportError("No polygons were exported")
        body.seek(0)
        fd, name = tempfile.mkstemp(dir=output.parent, prefix=".friction_stage_",
                                    suffix=".txt")
        staging = Path(name)
        apply_umask(staging)
        try:
            with os.fdopen(fd, "w") as out:
                out.write(f"{count}\n")
                while chunk := body.read(1 << 22):
                    out.write(chunk)
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    return staging, count


def export_friction(mode: str, input_path: Path, dem_path: Path, output: Path,
                    field: str = "value", layer: str | None = None,
                    mapping_path: Path | None = None,
                    report_path: Path | None = None,
                    block_rows: int = DEFAULT_BLOCK_ROWS,
                    log_path: Path | None = None) -> dict:
    """Run one export; raises FrictionExportError on failure.

    Paths are checked first. If they are unsafe (missing source, or a
    destination aliasing a source or another destination) the error is raised
    before anything is written, including the report. Otherwise the JSON
    report is always written, for PASS and FAIL.
    """

    t0 = time.perf_counter()
    paths = resolve_export_paths(input_path, dem_path, output, mapping_path,
                                 report_path, log_path)
    input_path, dem_path, mapping_path = paths.input, paths.dem, paths.mapping
    output, report_path = paths.output, paths.report

    report: dict[str, Any] = {
        "tool": "export_citycat_friction.py",
        "tool_version": TOOL_VERSION,
        "citycat_format": "Number_of_polygons / N Manning_n X1..XN Y1..YN",
        "mode": mode,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {"input": str(input_path), "dem": str(dem_path),
                    "mapping": str(mapping_path) if mapping_path else None,
                    "layer": layer, "field": field if mode == "vector" else None},
        "output": str(output),
        "report": str(report_path),
        "log": str(paths.log) if paths.log else None,
        "tolerances": {"area_abs_m2": AREA_ABS_TOL_M2, "area_rel": AREA_REL_TOL,
                       "overlap_m2": OVERLAP_TOL_M2, "grid_m": GRID_TOL_M},
        "software": software_versions(),
        "warnings": [],
        "errors": [],
        "validation_status": "FAIL",
    }
    staging: Path | None = None
    try:
        if mode not in ("vector", "raster"):
            raise FrictionExportError(f"Unknown mode {mode!r}")
        if mode == "raster" and mapping_path is None:
            raise FrictionExportError("Raster mode requires --mapping")
        if block_rows < 1:
            raise FrictionExportError("--block-rows must be >= 1")
        output.parent.mkdir(parents=True, exist_ok=True)

        grid = read_reference_grid(dem_path)
        report["crs"] = crs_label(grid.crs)
        report["reference_grid"] = grid.report()
        export_stats: dict[str, Any] = {}
        report["export"] = export_stats

        t_export = time.perf_counter()
        if mode == "vector":
            geoms, vals = load_manning_zones(input_path, layer, field, grid, report)
            expected = vector_expectations(geoms, vals)
            report["input_polygons"] = expected["input_polygons"]
            records = vector_friction_records(geoms, expected["coefficient_text"],
                                              export_stats)
        else:
            mapping = load_lookup(mapping_path)
            table = CoefficientTable(mapping)
            report["lookup"] = {str(k): v for k, v in mapping.items()}
            report["coefficient_groups"] = {
                table.text(k): v for k, v in sorted(table.classes_by_label().items())}
            records = raster_friction_records(input_path, table, grid,
                                              block_rows, export_stats)
        staging, count = write_records(records, output)
        report["output_polygons"] = count
        report["export_seconds"] = round(time.perf_counter() - t_export, 3)
        LOG.info("Wrote %d records to staging file; validating", count)

        t_val = time.perf_counter()
        if mode == "vector":
            validation = validate_vector_output(staging, expected)
        else:
            validation = validate_raster_output(staging, grid, input_path, table,
                                                block_rows)
            report["input_polygons"] = None  # raster input has no polygons
        report["validation"] = validation
        report["validation_seconds"] = round(time.perf_counter() - t_val, 3)
        if validation["parsed_polygons"] != count:
            raise FrictionValidationError("Parsed record count differs from written")

        os.replace(staging, output)
        staging = None
        report["output_size_bytes"] = output.stat().st_size
        report["output_size_MiB"] = round(output.stat().st_size / 1024 ** 2, 3)
        report["output_sha256"] = sha256sum(output)
        report["validation_status"] = "PASS"
        LOG.info("QC PASS: %s (%d polygons, %.2f MiB)", output, count,
                 report["output_size_MiB"])
        return report
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        LOG.error("QC FAIL: %s", exc)
        raise
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
        report["total_seconds"] = round(time.perf_counter() - t0, 3)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            write_report(report, report_path)  # path validated above
        except OSError as exc:  # never mask the original outcome
            LOG.error("Could not write report %s: %s", report_path, exc)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export Manning's n zones to CityCAT FrictionCoeffs.txt")
    p.add_argument("--mode", choices=["vector", "raster"], required=True)
    p.add_argument("--input", type=Path, required=True,
                   help="Polygon layer (vector) or categorical raster (raster)")
    p.add_argument("--dem-path", type=Path, required=True,
                   help="Reference CityCAT DEM (CRS, grid and active domain)")
    p.add_argument("--output", type=Path, required=True,
                   help="Output FrictionCoeffs.txt")
    p.add_argument("--layer", help="Vector layer name (GeoPackage)")
    p.add_argument("--field", default="value",
                   help="Manning coefficient attribute (vector, default: value)")
    p.add_argument("--mapping", type=Path,
                   help='JSON lookup {"class_code": manning_n} (raster)')
    p.add_argument("--report-path", type=Path,
                   help="JSON QC report (default: <output>.json)")
    p.add_argument("--block-rows", type=int, default=DEFAULT_BLOCK_ROWS,
                   help="Raster rows read per block (default: %(default)s)")
    p.add_argument("--log-file", type=Path, help="Also write the log here")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    # Validate every path before any writable file (including the log) is opened.
    try:
        paths = resolve_export_paths(args.input, args.dem_path, args.output,
                                     args.mapping, args.report_path, args.log_file)
    except FrictionExportError as exc:
        print(f"ERROR: invalid paths, nothing was written: {exc}", file=sys.stderr)
        return 2
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if paths.log:
        paths.log.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(paths.log, mode="w"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s %(message)s")
    LOG.info("Command: %s", " ".join([sys.executable, *sys.argv]))
    try:
        report = export_friction(
            mode=args.mode, input_path=args.input, dem_path=args.dem_path,
            output=args.output, field=args.field, layer=args.layer,
            mapping_path=args.mapping, report_path=args.report_path,
            block_rows=args.block_rows, log_path=paths.log)
    except FrictionExportError:
        LOG.error("COMPLETE: QC FAIL (see report)")
        return 1
    LOG.info("QC report:\n%s", json.dumps(
        {k: v for k, v in report.items() if k != "software"}, indent=2, default=str))
    LOG.info("COMPLETE: QC PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
