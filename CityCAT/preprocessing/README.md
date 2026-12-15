# CityCAT preprocessing

Utilities that convert GIS data into CityCAT text inputs.

| Script | Produces | Purpose |
|---|---|---|
| `convert_vector_to_citycat.py` | `Buildings.txt`, `GreenAreas.txt` | Polygon geometry only (no attribute) |
| `filter_citycat_polygons_by_dem.py` | filtered polygon file | Keep polygons that intersect valid DEM cells |
| `export_citycat_friction.py` | `FrictionCoeffs.txt` | Spatially distributed Manning's *n* |

All scripts run in the `catchgeo` conda environment and write a JSON QC report
beside their output (`<output>.json`).

## CityCAT file formats

**Buildings.txt / GreenAreas.txt** (`convert_vector_to_citycat.py`):

```text
Number_of_polygons
N X1 ... XN Y1 ... YN
```

**FrictionCoeffs.txt** (`export_citycat_friction.py`):

```text
Number_of_polygons
N Manning_n X1 ... XN Y1 ... YN
```

- `N` = number of vertices of the exterior ring, **including** the closing vertex.
- `Manning_n` = strictly positive Manning coefficient (s m^-1/3).
- X and Y are listed separately; first and last vertex are identical.
- Coordinates are in the projected CRS of the CityCAT DEM.

Example:

```text
2
5 0.04 100 200 200 100 100 100 100 200 200 100
5 0.02 200 300 300 200 200 100 100 200 200 100
```

**Format evidence.** The friction layout follows Newcastle University's
reference converter, <https://github.com/nclwater/CityCAT-FrictionCoeffs-Docker>
(commit `4ab1956`, 2024-06-24). Its `script.py`,
`geoseries_with_value_to_string()`, writes `len(geoseries)` and then, for each
polygon, `len(exterior.coords)`, then the value, then all x and then all y.
`model-definition.yml` describes the same layout: "number of rows. then for each
row, number of x-y values, fraction coeff value, then x values and then y
values". Differences from that reference implementation:

| Reference converter | This exporter |
|---|---|
| Writes only `exterior.coords`, so **holes are silently filled** | Holes preserved by area-preserving decomposition |
| Polygons only (asserts) | Polygon and MultiPolygon |
| Attribute hard-coded as `Value` (README says `value`) | `--field`, default `value` |
| Python `str()` float formatting | Coordinates `%.17g`, coefficients shortest round-trip `repr` |
| No CRS or value validation | CRS, value, geometry, overlap and QC checks |

**Not yet verified for our executable.** The reference converter only shows the
file layout CityCAT expects. It does not show that **our** CityCAT build reads
`FrictionCoeffs.txt` the same way. In particular, check how it treats polygon
records against the global friction coefficient in the XML configuration
(precedence, defaults for cells outside all polygons, and point-in-polygon or
cell-centre rule). Run a small smoke test before using the file in production
simulations.

## Spatial roughness vs. GreenAreas vs. infiltration

- **FrictionCoeffs.txt** sets **surface roughness** (Manning's *n*) per zone. It
  affects flow resistance only.
- **GreenAreas.txt** marks **permeable** surfaces where CityCAT applies its
  infiltration model. It has no roughness value. The GreenAreas class selection
  (e.g. DRCOG codes 4, 5, 6, 8, 9) is independent of the Manning lookup.
- **Infiltration/soil parameters** live in the CityCAT configuration and are
  not touched by these tools.

The same land-cover raster can drive both GreenAreas and FrictionCoeffs, but
the two files encode different physics.

## `export_citycat_friction.py`

### CLI

| Argument | Mode | Description |
|---|---|---|
| `--mode {vector,raster}` | both | Input type (required) |
| `--input` | both | Polygon layer (Shapefile/GeoPackage) or categorical raster |
| `--dem-path` | both | Reference CityCAT DEM: CRS, grid and active domain |
| `--output` | both | Output `FrictionCoeffs.txt` |
| `--layer` | vector | Layer name; required if the source has several layers |
| `--field` | vector | Coefficient attribute (default `value`, case-sensitive) |
| `--mapping` | raster | JSON lookup `{"class_code": manning_n}` |
| `--report-path` | both | QC report (default `<output>.json`) |
| `--block-rows` | raster | Rows per raster block (default 512) |
| `--log-file` | both | Copy of the console log |

Exit codes:
- 0: QC PASS.
- 1: the input was rejected or QC failed. The JSON report records the failure.
- 2: the paths are unsafe (see below). **Nothing is written**: no report, no log
  and no output. The reason is printed on stderr.

`--output` is only replaced after validation passes, so a failed run never leaves
a new, unvalidated output file. A previous output at that path is left untouched.
The report at the report path *is* rewritten with `FAIL` on a failed run.

**Path safety** (v1.0.1). Before any writable file is opened, including the log:
1. All paths are resolved, following symbolic links.
2. Every destination (output, report, log) is compared with every source (input,
   DEM, lookup), plus each source's sidecar files:
   - GDAL sidecars: `.aux.xml`, `.aux`, `.ovr`, `.msk`, `.xml`, `-wal`, `-shm`,
     `-journal`;
   - for Shapefiles, every component file such as `.dbf`, `.shx`, `.prj` and
     `.cpg`.
3. Destinations are also compared with each other.

Paths match if they resolve to the same path or, when both exist, the same inode
(this catches hard links). Any match rejects the run. Sidecar names are
protected even if the file does not exist yet. The staging output and the
temporary report use unique `mkstemp` names in the destination folder, so
existing `*.tmp` files are never touched.

```bash
conda activate catchgeo

# Vector zones
python CityCAT/preprocessing/export_citycat_friction.py \
    --mode vector --input ManningZones.gpkg --layer manning_zones --field value \
    --dem-path Domain_DEM.tif --output FrictionCoeffs.txt

# Classified raster + lookup
python CityCAT/preprocessing/export_citycat_friction.py \
    --mode raster --input LandCover.tif --mapping Manning_Lookup.json \
    --dem-path Domain_DEM.tif --output FrictionCoeffs.txt
```

### Mode A: vector zones

1. The layer must have a projected CRS with metre units that matches the DEM CRS
   (pyproj equivalence or the same EPSG code). Missing, geographic, non-metric or
   mismatched CRSs are rejected.
2. Every feature needs a numeric, finite coefficient > 0 in `--field`. Null,
   non-numeric, NaN/Inf, zero and negative values are rejected and listed by
   feature index. No default coefficient is ever assigned.
3. Geometries must be non-empty, valid Polygon/MultiPolygon with positive area.
   Nothing is repaired or silently dropped.
4. **Overlaps**: an STRtree finds intersecting pairs. Intersections with area
   above 1e-6 m² count as overlaps; shared edges and points do not.
   - different coefficients → **rejected** (CityCAT precedence is unknown);
   - same coefficient → accepted with a warning (the overlap is written twice
     with the same value).
5. Zone area outside the DEM bounds is reported as a warning.
6. **Holes**: CityCAT records have no interior rings. Polygons without holes are
   written unchanged. A polygon with holes is split by constrained Delaunay
   triangulation (`shapely.constrained_delaunay_triangles`, GEOS ≥ 3.10). This
   reuses `simple_polygons()` from `convert_vector_to_citycat.py`. The triangles
   tile the polygon exactly and leave the holes empty. Rings are oriented
   counter-clockwise. A hole may still be occupied by **another** input zone
   (e.g. grassland inside a forest polygon's hole). That zone is exported as its
   own polygon with its own coefficient.

### Mode B: categorical raster

1. The land-cover raster must match the DEM exactly: same CRS, width and height,
   and affine transform equal to within 1e-6 m. It must be integer-typed and have
   one band. Nothing is resampled.
2. **Active domain** = DEM cells that are not NoData/masked and are finite. The
   land-cover *classified* mask = cells that are not NoData/masked.
3. The raster is streamed in row blocks. Any of these rejects the run, with
   counts and example cell positions in the report:
   - active cells without a class (missing classification);
   - classified cells outside the active domain;
   - active cells whose class is missing from the lookup.
4. Classes with the **same** coefficient are grouped first (e.g. 1 and 2 → 0.020),
   which merges longer runs.
5. **Rectangles**: in each row, maximal runs of one coefficient are found. A run
   with the same start, end and coefficient as the run on the row above extends
   that rectangle downwards. Otherwise the rectangle is closed and a new one
   starts. This generalises the mask algorithm in
   `convert_vector_to_citycat.raster_records()` from booleans to labels.
   Rectangles are disjoint, aligned to cell edges, and cover each active cell
   exactly once. No polygonisation, union or triangulation is done.

The lookup JSON keys must be integer class codes and the values finite numbers
greater than 0. Duplicate keys are rejected.

### Quality control

Validation **reopens the written file**. It does not reuse the in-memory
geometries. The file is written to a staging path next to the output and only
renamed onto `--output` if every check passes. All failures raise explicit
exceptions (`FrictionExportError` / `FrictionValidationError`), not `assert`.

Checks on every file:
- the declared count equals the number of records, and there are no blank lines;
- each record has exactly `2 + 2N` tokens and N ≥ 4;
- all tokens are finite numbers and Manning *n* > 0;
- the ring is closed (first vertex = last vertex).

Vector mode also checks:
- each polygon is valid (Shapely) with area > 0;
- output area per coefficient equals input area per coefficient;
- symmetric difference between union(input zones) and union(output polygons)
  is within tolerance for each coefficient;
- inside each input interior ring, the output coverage per coefficient equals
  the input coverage. An empty hole must stay empty, and a hole filled by another
  zone must keep exactly that zone. So the outer polygon's coefficient must never
  appear inside its own hole. The report records:
  - `interior_rings_checked`;
  - `interior_rings_occupied_by_other_zones`;
  - `max_hole_coverage_difference_m2`.
- no output overlaps between different coefficients.

Raster mode also checks:
- every record is a proper rectangle (`rectangle_extent()`, plain arithmetic, no
  Shapely):
  - 5 coordinates, closed;
  - 4 distinct corners that are exactly the min/max X/Y combinations;
  - every edge is one axis-aligned step (no diagonal, no back-tracking);
  - shoelace area = width × height > 0;
  - clockwise or counter-clockwise;
  - corners on cell edges inside the reference grid.

  Degenerate rings such as A→B→A→D→A are rejected even when their bounding box
  looks valid;
- the coefficient grid is rebuilt from the records alone and compared cell by
  cell with the grid recomputed from the DEM, land cover and lookup. It reports
  overlapping cells, missing active cells, assigned inactive cells and
  mismatched cells, and all must be 0;
- cells and area per coefficient, and polygon cells = active cells.

This reconstruction checks **our intended assignment**. It does not check how
CityCAT rasterises the polygons internally.

Area tolerance (vector): `max(1e-6 m², 1e-9 × area)`. Raster areas are exact
integer cell counts × cell area.

The report records:
- sources, CRS, grid size, resolution, bounds and transform;
- lookup and coefficient groups;
- input and output polygon counts, and active cell counts;
- area per coefficient and input/output area differences;
- missing, overlapping and outside-domain cells;
- min/max *n* and maximum vertices per polygon;
- export, validation and total seconds;
- output size and SHA-256;
- software versions, warnings, errors and `validation_status` (`PASS`/`FAIL`).

### Performance

- The raster is read in row blocks (`--block-rows`). Only the current block and
  the open-run dictionary are kept in memory. Records stream to a temporary
  body file, and the header count is prepended afterwards.
- The validator keeps one `uint8` label grid (1 byte per cell) and re-streams
  the inputs block by block.
- Output is deterministic: rows are processed in order and new runs are opened
  in sorted order. Byte-identical output was confirmed for different block sizes.
- Boulder 1 m:
  - 15,880 × 5,600 grid with 30.1 M active cells;
  - 1,301,238 rectangles in a 101.4 MiB file;
  - about 18–22 s wall time and 0.8 GB peak RSS on the development workstation.
- Raster labels use `uint8` for up to 255 distinct coefficients and `uint16` for
  up to 65,535. Lookups with more distinct coefficients are rejected.
- Vector mode loads the layer into memory and validates it with per-coefficient
  unions. This suits zone layers of up to ~10⁵ features, not cell-sized polygons.
  For per-cell data, use raster mode.

### Dependencies

| Package | Requirement | Tested (`catchgeo`) |
|---|---|---|
| Python | ≥ 3.10 | 3.12 |
| Shapely | ≥ 2.0 with `constrained_delaunay_triangles` (Shapely ≥ 2.1, GEOS ≥ 3.10) | 2.2.0 / GEOS 3.14.1 |
| GeoPandas, Pyogrio, pyproj | not pinned | GeoPandas 1.2.0; rest in report |
| Rasterio / GDAL | not pinned | see report |
| affine | 2.x or 3.x (only `.a`–`.f` attributes used) | 3.0.1; 2.4.0 not re-run here |
| NumPy | not pinned | see report |

The transform is applied with explicit arithmetic (`col*a + row*b + c`), not
`transform * (c, r)` (deprecated in affine 3.x) or `transform @ (c, r)` (not
available in affine 2.x). The arithmetic order is the same as affine's, so
coordinates are bit-identical. Exact versions, including affine, are recorded
in every QC report.

### Known limitations

- How our CityCAT executable interprets `FrictionCoeffs.txt` (precedence over
  the XML global coefficient, treatment of cells covered by no polygon or by
  more than one polygon, and the cell-in-polygon rule) still needs a smoke test.
- The maximum polygon count or vertex count CityCAT accepts is unknown. The
  report gives both.
- Overlaps with different coefficients are rejected, not resolved. Choose
  priorities in GIS before export.
- Triangulated holes make many small triangles. In polygons with holes, area is
  preserved but triangle edges replace the original exterior vertices.
- Raster mode requires exact alignment and does not resample. Prepare the land
  cover on the DEM grid first.
- Raster mode does not support rotated grids.
- Coefficients for building cells (e.g. DRCOG class 1) are fallbacks for cells
  that may remain active after CityCAT's building handling. They are not
  calibrated.
- CityCAT's actual polygon-processing performance with ~1.3 M friction records
  is unverified.
- Vector mode checks the DEM CRS and warns about zone area outside the DEM's
  rectangular bounds. It does **not** check that every active DEM cell is
  covered by a zone. Uncovered cells fall back to whatever CityCAT uses by
  default, still to be verified.
- Vector overlap detection makes a candidate pair for every intersecting
  bounding box. Datasets with heavy overlap can need a lot of memory.
- Vector validation builds a full union per coefficient, which limits
  scalability for very large or very detailed zone layers.
- Overlaps with the same coefficient are allowed in vector mode and reported as
  warnings. The overlap area is exported twice.
- Path-alias detection covers resolved paths, symlinks, hard links and the
  listed sidecars. It does not cover other GDAL auxiliary files beyond that list
  or files reached through bind mounts.

## Tests

```bash
conda activate catchgeo
python -m unittest discover -s CityCAT/preprocessing/tests -v
```

The tests use only small synthetic datasets, which are created in temporary
directories. They also pin the current output of `convert_vector_to_citycat.py`
(vector, holes, and raster) as regression tests.
