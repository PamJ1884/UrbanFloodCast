#!/usr/bin/env python3
"""Export vector polygons or categorical raster masks to CityCAT."""

import argparse
import json
import tempfile
import shutil
from pathlib import Path

import numpy as np
import geopandas as gpd
import rasterio
import shapely

from shapely.geometry.polygon import orient


def polygon_parts(geometry):
    """Extract polygon components recursively."""

    if geometry.geom_type == "Polygon":
        yield geometry

    elif geometry.geom_type in (
        "MultiPolygon", "GeometryCollection"
    ):
        for part in geometry.geoms:
            yield from polygon_parts(part)

    else:
        raise ValueError(
            f"Unsupported geometry: {geometry.geom_type}"
        )


def simple_polygons(polygon):
    """Remove holes by area-preserving decomposition."""

    if not polygon.is_valid:
        raise ValueError("Invalid input polygon")

    if not polygon.interiors:
        yield polygon
        return

    result = shapely.constrained_delaunay_triangles(
        polygon
    )

    triangles = list(polygon_parts(result))

    reconstructed = shapely.union_all(triangles)

    difference = polygon.symmetric_difference(
        reconstructed
    ).area

    tolerance = max(1e-6, polygon.area * 1e-8)

    assert difference <= tolerance
    assert abs(
        sum(t.area for t in triangles) - polygon.area
    ) <= tolerance

    for triangle in triangles:
        assert not triangle.interiors
        assert triangle.is_valid
        yield triangle


def polygon_record(coords):
    """CityCAT format: N X1 ... XN Y1 ... YN."""

    coords = np.asarray(coords, dtype=np.float64)

    assert np.isfinite(coords).all()
    assert len(coords) >= 4
    assert np.array_equal(coords[0], coords[-1])

    x = " ".join(
        format(v, ".17g") for v in coords[:, 0]
    )

    y = " ".join(
        format(v, ".17g") for v in coords[:, 1]
    )

    return f"{len(coords)} {x} {y}\n"


def vector_records(path, report):

    gdf = gpd.read_file(path)

    assert gdf.crs is not None
    assert gdf.crs.is_projected
    assert not gdf.empty
    assert gdf.is_valid.all()
    assert not gdf.geometry.is_empty.any()

    report["crs"] = str(gdf.crs)
    report["input_features"] = len(gdf)

    input_area = float(gdf.geometry.area.sum())
    output_area = 0.0
    holes = 0

    for geometry in gdf.geometry:

        for polygon in polygon_parts(geometry):

            holes += len(polygon.interiors)

            for part in simple_polygons(polygon):

                part = orient(part, sign=1.0)

                output_area += part.area

                yield polygon_record(
                    part.exterior.coords
                )

    report["input_area_m2"] = input_area
    report["output_area_m2"] = output_area
    report["interior_rings_preserved"] = holes

    assert abs(output_area-input_area) <= max(
        1e-5, input_area*1e-8
    )


def raster_records(path, codes, report):
    """Merge identical horizontal runs vertically."""

    with rasterio.open(path) as src:

        assert src.crs is not None
        assert src.crs.is_projected

        transform = src.transform

        assert transform.b == 0
        assert transform.d == 0
        assert transform.a > 0
        assert transform.e < 0

        data = src.read(1, masked=True)

        mask = (
            np.isin(data.data, codes)
            & ~np.ma.getmaskarray(data)
        )

        report["crs"] = str(src.crs)
        report["selected_codes"] = codes
        report["resolution"] = list(src.res)

    height, width = mask.shape

    report["selected_cells"] = int(mask.sum())

    assert report["selected_cells"] > 0

    # Independent reconstruction for QC.
    rebuilt = np.zeros(mask.shape, dtype=bool)

    active = {}
    rectangle_cells = 0

    def rectangle(c0, c1, r0, r1):

        nonlocal rectangle_cells

        window = rebuilt[r0:r1, c0:c1]

        assert not window.any(), "Overlapping rectangles"

        window[:] = True

        rectangle_cells += (
            (r1-r0)*(c1-c0)
        )

        x0, y0 = transform * (c0, r1)
        x1, y1 = transform * (c1, r0)

        coords = [
            (x0, y0),
            (x1, y0),
            (x1, y1),
            (x0, y1),
            (x0, y0)
        ]

        return polygon_record(coords)

    for row in range(height):

        padded = np.concatenate((
            [False], mask[row], [False]
        )).astype(np.int8)

        changes = np.diff(padded)

        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)

        runs = set(zip(starts.tolist(), ends.tolist()))

        for key in list(active):

            if key not in runs:

                start_row = active.pop(key)

                yield rectangle(
                    key[0], key[1],
                    start_row, row
                )

        for key in sorted(runs):

            if key not in active:
                active[key] = row

    for key, start_row in active.items():

        yield rectangle(
            key[0], key[1],
            start_row, height
        )

    assert np.array_equal(mask, rebuilt)
    assert rectangle_cells == int(mask.sum())

    cell_area = abs(
        transform.a * transform.e
    )

    report["input_area_m2"] = float(
        mask.sum() * cell_area
    )

    report["output_area_m2"] = float(
        rectangle_cells * cell_area
    )

    report["cell_mask_exact_match"] = True
    report["overlapping_rectangles"] = 0


def validate_text(path, expected_count):

    count = 0
    max_vertices = 0

    with path.open() as handle:

        declared = int(handle.readline())

        for line in handle:

            tokens = line.split()
            n = int(tokens[0])

            assert n >= 4
            assert len(tokens) == 1 + 2*n

            x = tokens[1:1+n]
            y = tokens[1+n:]

            assert x[0] == x[-1]
            assert y[0] == y[-1]

            count += 1
            max_vertices = max(max_vertices, n)

    assert declared == count == expected_count

    return max_vertices


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["vector", "raster"],
        required=True
    )

    parser.add_argument(
        "--input", type=Path, required=True
    )

    parser.add_argument(
        "--output", type=Path, required=True
    )

    parser.add_argument(
        "--codes", nargs="+", type=int
    )

    args = parser.parse_args()

    assert args.input.is_file()
    assert args.input.resolve() != args.output.resolve()

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    report = {
        "mode": args.mode,
        "input": str(args.input),
        "output": str(args.output)
    }

    if args.mode == "vector":

        records = vector_records(
            args.input, report
        )

    else:

        assert args.codes

        records = raster_records(
            args.input,
            args.codes,
            report
        )

    count = 0

    # Temporary file: allows the header count
    # to be written after processing.
    with tempfile.TemporaryFile(mode="w+t") as temp:

        for record in records:

            temp.write(record)
            count += 1

            if count % 10000 == 0:
                print(
                    "Exported polygons:", count,
                    flush=True
                )

        assert count > 0

        temp.seek(0)

        staging = args.output.with_suffix(
            args.output.suffix + ".tmp"
        )

        with staging.open("w") as out:

            out.write(f"{count}\n")
            shutil.copyfileobj(temp, out)

        report["output_polygons"] = count

        report["maximum_vertices"] = validate_text(
            staging, count
        )

        staging.replace(args.output)

    report["area_difference_m2"] = (
        report["output_area_m2"]
        - report["input_area_m2"]
    )

    report["file_size_MiB"] = (
        args.output.stat().st_size / 1024**2
    )

    report["validation_passed"] = True

    report_path = Path(
        str(args.output) + ".json"
    )

    report_path.write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("COMPLETE — QC PASS")


if __name__ == "__main__":
    main()
