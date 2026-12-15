"""Tests for export_citycat_friction.py (synthetic data only).

Run from the repository root in the ``catchgeo`` environment:

    python -m unittest discover -s CityCAT/preprocessing/tests -v

(``python -m pytest CityCAT/preprocessing/tests`` also works if pytest is
installed.)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, Polygon, box

HERE = Path(__file__).resolve().parent
PREPROCESSING = HERE.parent
sys.path.insert(0, str(PREPROCESSING))

import export_citycat_friction as ecf  # noqa: E402
from export_citycat_friction import (  # noqa: E402
    FrictionExportError,
    FrictionValidationError,
    export_friction,
)

CRS = "EPSG:26913"
X0, Y0, RES = 1000.0, 2000.0, 1.0


def write_raster(path, array, nodata, dtype, crs=CRS, transform=None):
    transform = transform or from_origin(X0, Y0, RES, RES)
    with rasterio.open(path, "w", driver="GTiff", height=array.shape[0],
                       width=array.shape[1], count=1, dtype=dtype, crs=crs,
                       transform=transform, nodata=nodata) as dst:
        dst.write(array.astype(dtype), 1)


def write_dem(path, active, crs=CRS, transform=None):
    """DEM with elevation 10 on active cells, -9999 NoData elsewhere."""

    dem = np.where(active, 10.0, -9999.0)
    write_raster(path, dem, -9999.0, "float32", crs=crs, transform=transform)


def write_vector(path, geoms, values, field="value", crs=CRS, layer=None,
                 driver=None):
    data = {} if values is None else {field: values}
    gdf = gpd.GeoDataFrame(data, geometry=list(geoms), crs=crs)
    kwargs = {"layer": layer} if layer else {}
    gdf.to_file(path, driver=driver, **kwargs)


def read_records(path):
    lines = Path(path).read_text().splitlines()
    return int(lines[0]), [line.split() for line in lines[1:]]


class Base(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.dem = self.tmp / "dem.tif"
        write_dem(self.dem, np.ones((20, 30), dtype=bool))
        self.out = self.tmp / "out" / "FrictionCoeffs.txt"

    def tearDown(self):
        self._tmp.cleanup()

    def vector(self, path, **kw):
        return export_friction("vector", path, self.dem, self.out, **kw)

    def report(self):
        return json.loads(Path(f"{self.out}.json").read_text())


# --------------------------------------------------------------------------
# Vector mode
# --------------------------------------------------------------------------

class VectorModeTests(Base):

    def test_01_simple_polygon_shapefile(self):
        shp = self.tmp / "zones.shp"
        write_vector(shp, [box(1002, 1990, 1005, 1994)], [0.04])
        rep = self.vector(shp)
        self.assertEqual(rep["validation_status"], "PASS")
        text = self.out.read_text()
        self.assertEqual(
            text, "1\n5 0.04 1005 1005 1002 1002 1005 1990 1994 1994 1990 1990\n")
        self.assertEqual(rep["output_polygons"], 1)
        self.assertAlmostEqual(rep["validation"]["output_area_m2"], 12.0)
        self.assertEqual(self.report()["validation_status"], "PASS")

    def test_02_multipolygon_geopackage_layer(self):
        gpkg = self.tmp / "zones.gpkg"
        mp = MultiPolygon([box(1001, 1985, 1003, 1987), box(1010, 1985, 1012, 1988)])
        write_vector(gpkg, [mp], [0.03], layer="manning_zones")
        write_vector(gpkg, [box(1001, 1990, 1002, 1991)], [0.05], layer="other")
        with self.assertRaisesRegex(FrictionExportError, "several layers"):
            self.vector(gpkg)
        rep = self.vector(gpkg, layer="manning_zones")
        declared, recs = read_records(self.out)
        self.assertEqual(declared, 2)
        self.assertTrue(all(r[1] == "0.03" for r in recs))
        self.assertEqual(rep["input_polygons"], 2)
        self.assertAlmostEqual(rep["validation"]["output_area_m2"], 10.0)

    def test_03_polygon_with_holes_preserved(self):
        outer = [(1001, 1981), (1019, 1981), (1019, 1999), (1001, 1999)]
        holes = [[(1004, 1984), (1008, 1984), (1008, 1988), (1004, 1988)],
                 [(1012, 1990), (1016, 1990), (1016, 1996), (1012, 1996)]]
        poly = Polygon(outer, holes)
        gpkg = self.tmp / "holes.gpkg"
        write_vector(gpkg, [poly], [0.035])
        rep = self.vector(gpkg)
        self.assertEqual(rep["validation_status"], "PASS")
        val = rep["validation"]
        self.assertEqual(val["interior_rings_checked"], 2)
        self.assertLessEqual(val["max_hole_coverage_difference_m2"], 1e-9)
        self.assertEqual(val["interior_rings_occupied_by_other_zones"], 0)
        self.assertAlmostEqual(val["output_area_m2"], poly.area, places=6)
        self.assertGreater(rep["output_polygons"], 1)
        self.assertEqual(rep["export"]["interior_rings"], 2)
        # Independent check: union of exported pieces equals the holed polygon.
        _, recs = read_records(self.out)
        pieces = []
        for r in recs:
            n = int(r[0])
            xy = np.array(r[2:], float)
            pieces.append(Polygon(zip(xy[:n], xy[n:])))
        self.assertLess(shapely.union_all(pieces).symmetric_difference(poly).area, 1e-6)
        for hole in holes:
            self.assertLess(shapely.union_all(pieces).intersection(Polygon(hole)).area, 1e-9)

    def test_04_multiple_coefficients(self):
        gpkg = self.tmp / "multi.gpkg"
        geoms = [box(1001, 1981, 1005, 1985), box(1005, 1981, 1010, 1985),
                 box(1010, 1981, 1012, 1990)]
        write_vector(gpkg, geoms, [0.02, 0.1, 0.02])
        rep = self.vector(gpkg)
        by = rep["validation"]["area_by_coefficient"]
        self.assertAlmostEqual(by["0.02"]["output_area_m2"], 16 + 18)
        self.assertAlmostEqual(by["0.1"]["output_area_m2"], 20)
        self.assertEqual(rep["validation"]["min_manning_n"], 0.02)
        self.assertEqual(rep["validation"]["max_manning_n"], 0.1)

    def test_05_missing_and_invalid_attributes(self):
        geom = [box(1001, 1981, 1002, 1982), box(1003, 1981, 1004, 1982)]
        cases = {
            "missing_field": (None, "missing"),
            "null": ([0.03, None], "missing value"),
            "zero": ([0.03, 0.0], "non-positive"),
            "negative": ([0.03, -0.01], "non-positive"),
            "nan": ([0.03, float("nan")], "missing value|non-finite"),
            "inf": ([0.03, float("inf")], "non-finite"),
            "text": (["0.03", "abc"], "non-numeric"),
        }
        for name, (values, pattern) in cases.items():
            with self.subTest(name):
                path = self.tmp / f"{name}.gpkg"
                if values is None:
                    write_vector(path, geom, [1, 2], field="other")
                else:
                    write_vector(path, geom, values)
                with self.assertRaisesRegex(FrictionExportError, pattern):
                    self.vector(path)
                self.assertEqual(self.report()["validation_status"], "FAIL")
                self.assertFalse(self.out.exists())

    def test_05b_custom_field_name(self):
        path = self.tmp / "Value.shp"
        write_vector(path, [box(1001, 1981, 1002, 1982)], [0.015], field="Value")
        with self.assertRaisesRegex(FrictionExportError, "'value' missing"):
            self.vector(path)
        self.assertEqual(self.vector(path, field="Value")["validation_status"], "PASS")

    def test_05c_invalid_and_empty_geometry(self):
        bowtie = Polygon([(1001, 1981), (1005, 1985), (1005, 1981), (1001, 1985)])
        path = self.tmp / "bowtie.gpkg"
        write_vector(path, [bowtie], [0.03])
        with self.assertRaisesRegex(FrictionExportError, "invalid geometries"):
            self.vector(path)
        path2 = self.tmp / "empty.gpkg"
        write_vector(path2, [box(1001, 1981, 1002, 1982), Polygon()], [0.03, 0.04])
        with self.assertRaisesRegex(FrictionExportError, "null/empty"):
            self.vector(path2)

    def test_06_crs_checks(self):
        geom = [box(1001, 1981, 1002, 1982)]
        mismatch = self.tmp / "utm12.gpkg"
        write_vector(mismatch, geom, [0.03], crs="EPSG:26912")
        with self.assertRaisesRegex(FrictionExportError, "CRS mismatch"):
            self.vector(mismatch)
        geographic = self.tmp / "wgs84.gpkg"
        write_vector(geographic, [box(-105.3, 40.0, -105.2, 40.1)], [0.03],
                     crs="EPSG:4326")
        with self.assertRaisesRegex(FrictionExportError, "not projected"):
            self.vector(geographic)
        nocrs = self.tmp / "nocrs.shp"
        write_vector(nocrs, geom, [0.03], crs=None)
        with self.assertRaisesRegex(FrictionExportError, "no CRS"):
            self.vector(nocrs)
        feet = self.tmp / "feet.gpkg"
        write_vector(feet, geom, [0.03], crs="EPSG:2232")  # Colorado Central, US ft
        with self.assertRaisesRegex(FrictionExportError, "metre"):
            self.vector(feet)

    def test_07_overlaps(self):
        conflict = self.tmp / "conflict.gpkg"
        write_vector(conflict, [box(1001, 1981, 1005, 1985), box(1004, 1981, 1008, 1985)],
                     [0.02, 0.04])
        with self.assertRaisesRegex(FrictionExportError, "conflicting overlap"):
            self.vector(conflict)
        self.assertEqual(self.report()["input_overlaps"]["conflicting_pairs"], 1)
        # Shared edges are not overlaps.
        touching = self.tmp / "touching.gpkg"
        write_vector(touching, [box(1001, 1981, 1005, 1985), box(1005, 1981, 1008, 1985)],
                     [0.02, 0.04])
        self.assertEqual(self.vector(touching)["validation_status"], "PASS")
        # Same coefficient overlap: allowed, reported as a warning.
        same = self.tmp / "same.gpkg"
        write_vector(same, [box(1001, 1981, 1005, 1985), box(1004, 1981, 1008, 1985)],
                     [0.02, 0.02])
        rep = self.vector(same)
        self.assertEqual(rep["validation_status"], "PASS")
        self.assertTrue(any("identical" in w for w in rep["warnings"]))


# --------------------------------------------------------------------------
# Raster mode
# --------------------------------------------------------------------------

LOOKUP = {"1": 0.02, "2": 0.02, "3": 0.035, "4": 0.04, "5": 0.1}


class RasterModeTests(Base):

    def setUp(self):
        super().setUp()
        rng = np.random.default_rng(42)
        self.shape = (40, 37)
        self.active = np.ones(self.shape, dtype=bool)
        self.active[:5, :8] = False            # inactive corner
        self.active[20:25, 10:20] = False      # inactive interior "building" hole
        self.active[-1, :] = False
        lc = rng.integers(1, 6, size=self.shape)
        lc[10:30, 5:30] = 4                    # large homogeneous patch
        lc[~self.active] = 0
        self.lc = lc
        self.dem = self.tmp / "dem.tif"
        write_dem(self.dem, self.active)
        self.lc_path = self.tmp / "lc.tif"
        write_raster(self.lc_path, lc, 0, "uint8")
        self.lookup = self.tmp / "lookup.json"
        self.lookup.write_text(json.dumps(LOOKUP))

    def raster(self, lc_path=None, lookup=None, **kw):
        return export_friction("raster", lc_path or self.lc_path, self.dem,
                               self.out, mapping_path=lookup or self.lookup, **kw)

    def reconstruct(self, path):
        """Test-local reconstruction of the coefficient grid from the file."""

        grid = np.full(self.shape, np.nan)
        hits = np.zeros(self.shape, dtype=int)
        _, recs = read_records(path)
        for r in recs:
            n, coef = int(r[0]), float(r[1])
            xy = np.array(r[2:], float)
            x, y = xy[:n], xy[n:]
            c0, c1 = int(x.min() - X0), int(x.max() - X0)
            r0, r1 = int(Y0 - y.max()), int(Y0 - y.min())
            grid[r0:r1, c0:c1] = coef
            hits[r0:r1, c0:c1] += 1
        return grid, hits

    def test_08_unmapped_class(self):
        lc = self.lc.copy()
        lc[12, 12] = 7
        path = self.tmp / "unmapped.tif"
        write_raster(path, lc, 0, "uint8")
        with self.assertRaisesRegex(FrictionExportError, "unmapped active classes"):
            self.raster(path)
        rep = self.report()
        self.assertEqual(rep["validation_status"], "FAIL")
        self.assertEqual(rep["export"]["unmapped_classes"], {"7": 1})
        self.assertFalse(self.out.exists())

    def test_09_missing_class_inside_domain(self):
        lc = self.lc.copy()
        lc[15, 3] = 0
        path = self.tmp / "missing.tif"
        write_raster(path, lc, 0, "uint8")
        with self.assertRaisesRegex(FrictionExportError, "without land-cover class"):
            self.raster(path)
        rep = self.report()
        self.assertEqual(rep["export"]["missing_classification_cells"], 1)
        self.assertEqual(rep["export"]["problem_cell_examples_row_col"]["missing"],
                         [[15, 3]])

    def test_10_class_outside_domain(self):
        lc = self.lc.copy()
        lc[22, 15] = 3
        path = self.tmp / "outside.tif"
        write_raster(path, lc, 0, "uint8")
        with self.assertRaisesRegex(FrictionExportError, "outside the active DEM"):
            self.raster(path)
        self.assertEqual(self.report()["export"]["classified_outside_domain_cells"], 1)

    def test_11_exact_reconstruction(self):
        for block_rows in (1, 7, 512):
            with self.subTest(block_rows=block_rows):
                rep = self.raster(block_rows=block_rows)
                self.assertEqual(rep["validation_status"], "PASS")
                grid, hits = self.reconstruct(self.out)
                expected = np.full(self.shape, np.nan)
                for code, n in LOOKUP.items():
                    expected[(self.lc == int(code)) & self.active] = n
                np.testing.assert_array_equal(grid, expected)
                self.assertEqual(hits.max(), 1)
                self.assertEqual(int(hits.sum()), int(self.active.sum()))
                val = rep["validation"]
                self.assertEqual(val["reconstructed_active_cells"], int(self.active.sum()))
                for key in ("overlapping_cells", "missing_active_cells",
                            "assigned_inactive_cells", "mismatched_cells"):
                    self.assertEqual(val[key], 0)
                # Classes 1 and 2 share 0.02 and are grouped.
                self.assertEqual(val["by_coefficient"]["0.02"]["classes"], [1, 2])
                self.assertEqual(val["by_coefficient"]["0.02"]["cells"],
                                 int((np.isin(self.lc, [1, 2]) & self.active).sum()))
                self.assertLess(rep["output_polygons"], int(self.active.sum()))
                self.assertEqual(val["max_vertices_per_polygon"], 5)

    def test_11b_grid_misalignment(self):
        path = self.tmp / "shifted.tif"
        write_raster(path, self.lc, 0, "uint8",
                     transform=from_origin(X0 + 0.5, Y0, RES, RES))
        with self.assertRaisesRegex(FrictionExportError, "transform mismatch"):
            self.raster(path)
        path2 = self.tmp / "crs.tif"
        write_raster(path2, self.lc, 0, "uint8", crs="EPSG:26912")
        with self.assertRaisesRegex(FrictionExportError, "CRS mismatch"):
            self.raster(path2)

    def test_11c_bad_lookup(self):
        cases = {
            "neg": '{"1": -0.02, "2": 0.02, "3": 0.035, "4": 0.04, "5": 0.1}',
            "dup": '{"1": 0.02, "1": 0.03}',
            "key": '{"a": 0.02}',
            "str": '{"1": "0.02"}',
        }
        for name, text in cases.items():
            with self.subTest(name):
                path = self.tmp / f"{name}.json"
                path.write_text(text)
                with self.assertRaises(FrictionExportError):
                    self.raster(lookup=path)

    def test_12_deterministic_output(self):
        self.raster()
        first = self.out.read_bytes()
        rep1 = self.report()
        self.raster(block_rows=3)
        self.assertEqual(first, self.out.read_bytes())
        self.assertEqual(rep1["output_sha256"], self.report()["output_sha256"])

        gpkg = self.tmp / "det.gpkg"
        poly = Polygon([(1001, 1981), (1019, 1981), (1019, 1999), (1001, 1999)],
                       [[(1004, 1984), (1008, 1984), (1008, 1988), (1004, 1988)]])
        write_vector(gpkg, [poly, box(1020, 1981, 1025, 1985)], [0.03, 0.05])
        out_a, out_b = self.tmp / "a.txt", self.tmp / "b.txt"
        export_friction("vector", gpkg, self.dem, out_a)
        export_friction("vector", gpkg, self.dem, out_b)
        self.assertEqual(out_a.read_bytes(), out_b.read_bytes())


# --------------------------------------------------------------------------
# Independent validator
# --------------------------------------------------------------------------

class ValidatorTests(Base):

    GOOD = "5 0.04 100 200 200 100 100 100 100 200 200 100"

    def scan(self, text):
        path = self.tmp / "f.txt"
        path.write_text(text)
        return ecf.scan_friction_file(path, lambda rec: None)

    def test_13_malformed_files(self):
        self.assertEqual(self.scan(f"1\n{self.GOOD}\n")["parsed_polygons"], 1)
        bad = {
            "count": f"2\n{self.GOOD}\n",
            "header": f"x\n{self.GOOD}\n",
            "tokens": "1\n5 0.04 100 200 200 100 100 100 100 200 200\n",
            "open": "1\n5 0.04 100 200 200 100 101 100 100 200 200 100\n",
            "neg": "1\n5 -0.04 100 200 200 100 100 100 100 200 200 100\n",
            "zero": "1\n5 0 100 200 200 100 100 100 100 200 200 100\n",
            "nan": "1\n5 0.04 100 nan 200 100 100 100 100 200 200 100\n",
            "text": "1\n5 0.04 100 abc 200 100 100 100 100 200 200 100\n",
            "blank": f"2\n{self.GOOD}\n\n{self.GOOD}\n",
            "short": "1\n3 0.04 100 200 100 100 100 100\n",
        }
        for name, text in bad.items():
            with self.subTest(name):
                with self.assertRaises(FrictionValidationError):
                    self.scan(text)

    def test_13b_raster_validator_detects_overlap_and_gaps(self):
        active = np.zeros((2, 2), dtype=bool)
        active[0, :] = True
        dem = self.tmp / "d2.tif"
        write_dem(dem, active)
        lc = self.tmp / "lc2.tif"
        write_raster(lc, np.where(active, 1, 0), 0, "uint8")
        grid = ecf.read_reference_grid(dem)
        table = ecf.CoefficientTable({1: 0.02})

        def rect(c0, c1, r0, r1, n="0.02"):
            return ecf.friction_record(
                ecf.rectangle_coords(grid.transform, c0, c1, r0, r1), n)

        def check(lines):
            path = self.tmp / "r.txt"
            path.write_text(f"{len(lines)}\n" + "".join(lines))
            return ecf.validate_raster_output(path, grid, lc, table, 1)

        self.assertEqual(check([rect(0, 2, 0, 1)])["mismatched_cells"], 0)
        cases = {
            "overlap": [rect(0, 2, 0, 1), rect(1, 2, 0, 1)],
            "missing": [rect(0, 1, 0, 1)],
            "inactive": [rect(0, 2, 0, 2)],
            "wrong_coef": [rect(0, 2, 0, 1, "0.03")],
            "outside_grid": [rect(0, 3, 0, 1)],
        }
        for name, lines in cases.items():
            with self.subTest(name):
                with self.assertRaises(FrictionValidationError):
                    check(lines)
        path = self.tmp / "offgrid.txt"
        path.write_text("1\n5 0.02 1000.5 1002 1002 1000.5 1000.5 1999 1999 2000 2000 1999\n")
        with self.assertRaisesRegex(FrictionValidationError, "cell edge"):
            ecf.validate_raster_output(path, grid, lc, table, 1)

    def test_13c_vector_validator_detects_covered_hole(self):
        poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)],
                       [[(4, 4), (6, 4), (6, 6), (4, 6)]])
        expected = ecf.vector_expectations(np.array([poly], dtype=object),
                                           np.array([0.03]))
        path = self.tmp / "v.txt"
        # Outer ring only: area wrong and hole covered.
        path.write_text("1\n" + ecf.friction_record(poly.exterior.coords, "0.03"))
        with self.assertRaisesRegex(FrictionValidationError, "hole 0 coverage differs"):
            ecf.validate_vector_output(path, expected)


# --------------------------------------------------------------------------
# Regression: existing Buildings / GreenAreas exporter is unchanged
# --------------------------------------------------------------------------

class ExistingExporterRegressionTests(Base):

    SCRIPT = PREPROCESSING / "convert_vector_to_citycat.py"

    def run_existing(self, *args):
        out = self.tmp / "existing.txt"
        subprocess.run([sys.executable, str(self.SCRIPT), *args, "--output", str(out)],
                       check=True, capture_output=True, text=True)
        return out.read_text(), json.loads(Path(f"{out}.json").read_text())

    def test_14_existing_vector_output(self):
        gpkg = self.tmp / "buildings.gpkg"
        holed = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)],
                        [[(1, 1), (2, 1), (2, 2), (1, 2)]])
        write_vector(gpkg, [box(10, 10, 12, 13), holed], [1, 2], field="id")
        text, rep = self.run_existing("--mode", "vector", "--input", str(gpkg))
        lines = text.splitlines()
        self.assertEqual(lines[1], "5 12 12 10 10 12 10 13 13 10 10")
        self.assertEqual(int(lines[0]), len(lines) - 1)
        self.assertTrue(all(line.startswith("4 ") for line in lines[2:]))  # triangles
        self.assertEqual(rep["interior_rings_preserved"], 1)
        self.assertAlmostEqual(rep["output_area_m2"], 6 + 15)
        self.assertTrue(rep["validation_passed"])

    def test_14_existing_raster_output(self):
        lc = np.array([[4, 4, 1], [4, 4, 5], [1, 5, 5]])
        path = self.tmp / "green.tif"
        write_raster(path, lc, 0, "uint8", transform=from_origin(0, 3, 1, 1))
        text, rep = self.run_existing("--mode", "raster", "--input", str(path),
                                      "--codes", "4", "5")
        self.assertEqual(text, (
            "3\n"
            "5 0 2 2 0 0 2 2 3 3 2\n"   # row 0, cols 0-1
            "5 0 3 3 0 0 1 1 2 2 1\n"   # row 1, cols 0-2
            "5 1 3 3 1 1 0 0 1 1 0\n"))  # row 2, cols 1-2
        self.assertEqual(rep["selected_cells"], 7)

    def test_14_shared_helpers_unchanged(self):
        import convert_vector_to_citycat as cv
        self.assertEqual(cv.polygon_record([(0, 0), (1, 0), (1, 1), (0, 0)]),
                         "4 0 1 1 0 0 0 1 0\n")
        self.assertEqual(ecf.friction_record([(0, 0), (1, 0), (1, 1), (0, 0)], "0.05"),
                         "4 0.05 0 1 1 0 0 0 1 0\n")


# --------------------------------------------------------------------------
# Review corrections (v1.0.1)
# --------------------------------------------------------------------------

def tree_digest(root: Path) -> dict:
    """Map every file under ``root`` to its SHA-256 (symlinks by target)."""

    import hashlib

    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            out[str(path.relative_to(root))] = "link->" + str(path.readlink())
        elif path.is_file():
            out[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


class CR01PathSafetyTests(Base):
    """Unsafe paths are rejected before any file is created or modified."""

    def setUp(self):
        super().setUp()
        active = np.ones((4, 5), dtype=bool)
        active[0, 0] = False
        write_dem(self.dem, active)
        self.lc = self.tmp / "lc.tif"
        write_raster(self.lc, np.where(active, 1, 0), 0, "uint8")
        self.lookup = self.tmp / "lookup.json"
        self.lookup.write_text('{"1": 0.03}')
        # A previously validated output and its report.
        rep = export_friction("raster", self.lc, self.dem, self.out,
                              mapping_path=self.lookup)
        self.assertEqual(rep["validation_status"], "PASS")
        self.report_path = Path(f"{self.out}.json")

    def cli(self, **overrides):
        args = {"--mode": "raster", "--input": self.lc, "--dem-path": self.dem,
                "--mapping": self.lookup, "--output": self.out}
        args.update(overrides)
        argv = [str(v) for kv in args.items() for v in kv]
        return ecf.main(argv)

    def assert_rejected_unchanged(self, api_kwargs=None, cli_kwargs=None):
        before = tree_digest(self.tmp)
        if api_kwargs is not None:
            kwargs = {"mode": "raster", "input_path": self.lc, "dem_path": self.dem,
                      "output": self.out, "mapping_path": self.lookup}
            kwargs.update(api_kwargs)
            with self.assertRaisesRegex(FrictionExportError,
                                        "collides|same file"):
                export_friction(**kwargs)
        if cli_kwargs is not None:
            self.assertEqual(self.cli(**cli_kwargs), 2)
        self.assertEqual(tree_digest(self.tmp), before)

    def test_cr01_report_equals_dem(self):
        self.assert_rejected_unchanged({"report_path": self.dem},
                                       {"--report-path": self.dem})

    def test_cr01_report_equals_landcover(self):
        self.assert_rejected_unchanged({"report_path": self.lc},
                                       {"--report-path": self.lc})

    def test_cr01_report_equals_lookup(self):
        self.assert_rejected_unchanged({"report_path": self.lookup},
                                       {"--report-path": self.lookup})

    def test_cr01_report_equals_existing_output(self):
        self.assert_rejected_unchanged({"report_path": self.out},
                                       {"--report-path": self.out})

    def test_cr01_output_equals_source(self):
        self.assert_rejected_unchanged({"output": self.dem}, {"--output": self.lc})

    def test_cr01_log_equals_input(self):
        for source in (self.lc, self.dem, self.lookup):
            with self.subTest(source=source.name):
                self.assert_rejected_unchanged(
                    {"log_path": source}, {"--log-file": source})

    def test_cr01_log_equals_existing_output(self):
        self.assert_rejected_unchanged({"log_path": self.out},
                                       {"--log-file": self.out})
        self.assert_rejected_unchanged({"log_path": self.report_path},
                                       {"--log-file": self.report_path})

    def test_cr01_log_equals_report(self):
        log = self.tmp / "run.log"
        self.assert_rejected_unchanged(
            {"log_path": log, "report_path": log},
            {"--log-file": log, "--report-path": log})

    def test_cr01_symlink_and_hardlink_aliases(self):
        link = self.tmp / "dem_link.json"
        link.symlink_to(self.dem)
        hard = self.tmp / "lc_hardlink.json"
        hard.hardlink_to(self.lc)
        out_hard = self.tmp / "out_hardlink.txt"
        out_hard.hardlink_to(self.out)
        self.assert_rejected_unchanged({"report_path": link}, {"--report-path": link})
        self.assert_rejected_unchanged({"report_path": hard}, {"--log-file": hard})
        self.assert_rejected_unchanged({"output": hard}, {"--output": hard})
        self.assert_rejected_unchanged({"report_path": out_hard},
                                       {"--log-file": out_hard})
        dir_link = self.tmp / "alias_dir"
        dir_link.symlink_to(self.tmp, target_is_directory=True)
        self.assert_rejected_unchanged({"report_path": dir_link / "dem.tif"},
                                       {"--report-path": dir_link / "lookup.json"})

    def test_cr01_sidecar_paths_protected(self):
        for name in ("dem.tif.aux.xml", "dem.tif.ovr", "lc.tif.msk"):
            with self.subTest(name):
                target = self.tmp / name
                self.assert_rejected_unchanged({"report_path": target},
                                               {"--log-file": target})
                self.assertFalse(target.exists())
        shp = self.tmp / "zones.shp"
        write_vector(shp, [box(1000, 1996, 1002, 1998)], [0.03])
        before = tree_digest(self.tmp)
        for ext in (".dbf", ".prj", ".cpg", ".shx"):
            with self.assertRaisesRegex(FrictionExportError, "collides"):
                export_friction("vector", shp, self.dem, self.out,
                                report_path=self.tmp / f"zones{ext}")
        self.assertEqual(tree_digest(self.tmp), before)

    def test_cr01_preexisting_temporary_report_path(self):
        stale = Path(f"{self.report_path}.tmp")
        stale.write_text("do not touch")
        rep = export_friction("raster", self.lc, self.dem, self.out,
                              mapping_path=self.lookup)
        self.assertEqual(rep["validation_status"], "PASS")
        self.assertEqual(stale.read_text(), "do not touch")
        self.assertEqual(self.report()["validation_status"], "PASS")
        leftovers = [p.name for p in self.out.parent.iterdir()
                     if p.name.startswith(".")]
        self.assertEqual(leftovers, [])

    def test_cr01_reviewer_reproduction_dem_not_overwritten(self):
        dem2 = self.tmp / "dem2.tif"
        write_dem(dem2, np.ones((2, 2), dtype=bool))
        before = dem2.read_bytes()
        self.assertEqual(self.cli(**{"--dem-path": dem2, "--report-path": dem2}), 2)
        self.assertEqual(dem2.read_bytes(), before)

    def test_cr01_failed_run_keeps_validated_output(self):
        bad = self.tmp / "lc_bad.tif"
        write_raster(bad, np.full((4, 5), 9), 0, "uint8")  # unmapped + outside
        before = self.out.read_bytes()
        with self.assertRaises(FrictionExportError):
            export_friction("raster", bad, self.dem, self.out, mapping_path=self.lookup)
        self.assertEqual(self.out.read_bytes(), before)
        self.assertEqual(self.report()["validation_status"], "FAIL")


class CR02RectangleValidationTests(unittest.TestCase):

    def test_valid_ccw_and_cw(self):
        ccw = ([0, 2, 2, 0, 0], [0, 0, 3, 3, 0])
        cw = ([0, 0, 2, 2, 0], [0, 3, 3, 0, 0])
        start_mid = ([2, 2, 0, 0, 2], [0, 3, 3, 0, 0])
        for x, y in (ccw, cw, start_mid):
            self.assertEqual(ecf.rectangle_extent(np.array(x, float), np.array(y, float)),
                             (0.0, 2.0, 0.0, 3.0))

    def test_malformed_rectangles(self):
        cases = {
            "reviewer_ABAD": ([1000, 1002, 1000, 1000, 1000],
                              [1998, 1998, 1998, 2000, 1998]),
            "repeated_corner": ([0, 2, 2, 2, 0], [0, 0, 3, 3, 0]),
            "zero_area_line": ([0, 2, 0, 2, 0], [0, 0, 0, 0, 0]),
            "all_same": ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
            "bowtie_order": ([0, 2, 0, 2, 0], [0, 3, 3, 0, 0]),
            "diagonal": ([0, 2, 2, 0, 0], [0, 3, 0, 3, 0]),
            "not_bbox_corner": ([0, 2, 2, 1, 0], [0, 0, 3, 3, 0]),
            "open": ([0, 2, 2, 0, 1], [0, 0, 3, 3, 0]),
            "six_vertices": ([0, 1, 2, 2, 0, 0], [0, 0, 0, 3, 3, 0]),
        }
        for name, (x, y) in cases.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    ecf.rectangle_extent(np.array(x, float), np.array(y, float))

    def test_reviewer_example_rejected_by_validator(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dem, lc = tmp / "dem.tif", tmp / "lc.tif"
            active = np.ones((2, 2), dtype=bool)
            write_dem(dem, active)
            write_raster(lc, np.ones((2, 2)), 0, "uint8")
            grid = ecf.read_reference_grid(dem)
            table = ecf.CoefficientTable({1: 0.04})
            path = tmp / "f.txt"
            path.write_text("1\n5 0.04 1000 1002 1000 1000 1000 1998 1998 1998 2000 1998\n")
            with self.assertRaisesRegex(FrictionValidationError, "repeated corner"):
                ecf.validate_raster_output(path, grid, lc, table, 1)
            # The same extent as a proper clockwise rectangle passes.
            path.write_text("1\n5 0.04 1000 1000 1002 1002 1000 1998 2000 2000 1998 1998\n")
            val = ecf.validate_raster_output(path, grid, lc, table, 1)
            self.assertEqual(val["mismatched_cells"], 0)


class CR03HoleCoverageTests(Base):

    OUTER = [(1001, 1981), (1011, 1981), (1011, 1991), (1001, 1991)]
    HOLE = [(1004, 1984), (1006, 1984), (1006, 1986), (1004, 1986)]

    def holed(self):
        return Polygon(self.OUTER, [self.HOLE])

    def run_vector(self, geoms, values):
        path = self.tmp / "zones.gpkg"
        if path.exists():
            path.unlink()
        write_vector(path, geoms, values)
        return self.vector(path)

    def coverage_in_hole(self):
        _, recs = read_records(self.out)
        cov = {}
        for r in recs:
            n = int(r[0])
            xy = np.array(r[2:], float)
            a = Polygon(zip(xy[:n], xy[n:])).intersection(Polygon(self.HOLE)).area
            cov[r[1]] = cov.get(r[1], 0.0) + a
        return {k: round(v, 9) for k, v in cov.items() if v > 1e-9}

    def test_1_empty_hole_remains_empty(self):
        rep = self.run_vector([self.holed()], [0.1])
        self.assertEqual(rep["validation_status"], "PASS")
        self.assertEqual(rep["validation"]["interior_rings_occupied_by_other_zones"], 0)
        self.assertEqual(self.coverage_in_hole(), {})

    def test_2_hole_occupied_by_other_coefficient(self):
        rep = self.run_vector([self.holed(), Polygon(self.HOLE)], [0.1, 0.04])
        self.assertEqual(rep["validation_status"], "PASS")
        self.assertEqual(rep["validation"]["interior_rings_occupied_by_other_zones"], 1)
        self.assertEqual(self.coverage_in_hole(), {"0.04": 4.0})

    def test_3_hole_occupied_by_same_coefficient(self):
        rep = self.run_vector([self.holed(), Polygon(self.HOLE)], [0.1, 0.1])
        self.assertEqual(rep["validation_status"], "PASS")
        self.assertEqual(self.coverage_in_hole(), {"0.1": 4.0})

    def test_4_partially_occupied_hole(self):
        half = box(1004, 1984, 1005, 1986)
        rep = self.run_vector([self.holed(), half], [0.1, 0.04])
        self.assertEqual(rep["validation_status"], "PASS")
        self.assertEqual(self.coverage_in_hole(), {"0.04": 2.0})

    def expected(self, geoms, values):
        return ecf.vector_expectations(np.array(geoms, dtype=object),
                                       np.array(values, dtype=float))

    def write_output(self, polys_and_coefs):
        path = self.tmp / "manual.txt"
        path.write_text(f"{len(polys_and_coefs)}\n" + "".join(
            ecf.friction_record(p.exterior.coords, c) for p, c in polys_and_coefs))
        return path

    def test_5_accidentally_filled_empty_hole_fails(self):
        expected = self.expected([self.holed()], [0.1])
        path = self.write_output([(Polygon(self.OUTER), "0.1")])
        with self.assertRaisesRegex(FrictionValidationError, "hole 0 coverage differs"):
            ecf.validate_vector_output(path, expected)

    def test_5b_filled_hole_over_other_zone_fails(self):
        expected = self.expected([self.holed(), Polygon(self.HOLE)], [0.1, 0.04])
        path = self.write_output([(Polygon(self.OUTER), "0.1"),
                                  (Polygon(self.HOLE), "0.04")])
        with self.assertRaisesRegex(FrictionValidationError,
                                    "hole 0 coverage differs for n=0.1"):
            ecf.validate_vector_output(path, expected)

    def test_6_conflicting_overlaps_still_fail(self):
        conflict = self.tmp / "conflict.gpkg"
        write_vector(conflict, [self.holed(), box(1003, 1983, 1007, 1987)], [0.1, 0.04])
        with self.assertRaisesRegex(FrictionExportError, "conflicting overlap"):
            self.vector(conflict)
        # Validator level: output overlapping with different coefficients.
        a, b = box(1001, 1981, 1005, 1985), box(1005, 1981, 1009, 1985)
        expected = self.expected([a, b], [0.1, 0.04])
        path = self.write_output([(a, "0.1"), (b, "0.04"),
                                  (box(1004, 1981, 1006, 1985), "0.1")])
        with self.assertRaisesRegex(FrictionValidationError, "conflicting output overlaps"):
            ecf.validate_vector_output(path, expected)


class CR04AffineTests(unittest.TestCase):

    def test_rectangle_coords_match_affine_and_emit_no_warning(self):
        import warnings

        t = from_origin(466740.25, 4437140.75, 0.3, 0.7)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ring = ecf.rectangle_coords(t, 3, 11, 5, 17)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x0, y0 = t * (3, 17)
            x1, y1 = t * (11, 5)
        self.assertEqual(ring, [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])

    def test_affine_version_reported(self):
        import affine
        self.assertEqual(ecf.software_versions()["affine"], affine.__version__)


class CR05LabelCapacityTests(unittest.TestCase):

    @staticmethod
    def table(n):
        return ecf.CoefficientTable({i: (i + 1) * 1e-4 for i in range(n)})

    def test_dtype_selection_and_limit(self):
        self.assertEqual(self.table(255).dtype, np.uint8)
        self.assertEqual(self.table(256).dtype, np.uint16)
        self.assertEqual(self.table(65535).dtype, np.uint16)
        with self.assertRaisesRegex(FrictionExportError, "exceed"):
            self.table(65536)

    def test_largest_label_fits(self):
        t = self.table(256)
        codes = np.array([[255]])
        labels, mapped = t.label_block(codes, np.ones_like(codes, dtype=bool))
        self.assertEqual(int(labels[0, 0]), 256)
        self.assertTrue(mapped.all())


if __name__ == "__main__":
    unittest.main()
