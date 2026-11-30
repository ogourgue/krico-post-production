# Recruitment

Per-particle recruitment post-processing for the KRICO Lagrangian trajectory dataset.

Reads one Parcels trajectory NetCDF per release-day cohort and produces a per-particle NetCDF following the Thorpe et al. (2019) framework: the outcome of each particle, one of nine mutually exclusive states, and the diagnostics the outcome is derived from.

> **State of this branch.** The code is that of dataset **v3.0.0**, in production: [pass 0](#release-cell-extraction-glorys12-sea-ice-and-temperature) (inputs at the release cells) and [pass 1](#dataset-v300-pass-1) (the classification) and [pass 2](#dataset-v300-pass-2-chlorophyll) (chlorophyll) are written and run; [the sets they produced](#dataset-v300-the-runs) are listed below. The published dataset is still v2.0.0, which the tag `v2.0.1` produces; sections that describe it say so.

## Layout

```
recruitment/
├── README.md
├── krico_recruitment/             # Python package
│   ├── __init__.py
│   ├── outcome.py                 # 9-state outcome codes (CF flag), v2.0.0 correspondence
│   ├── development.py             # T-dependent development (Thorpe Eq. 2, Table 1), rate change
│   ├── filters.py                 # M1, M3 and M4 thresholds, runs under sea ice
│   ├── pre_release.py             # Before release: sea ice at spawning, M3 temperatures, from the release cells
│   ├── classify.py                # Diagnostics along the trajectory, outcome from the diagnostics
│   ├── no_transport.py            # The same for a larva held in its release cell (no-transport control)
│   ├── inputs.py                  # Checks of the inputs of one cohort
│   ├── chlorophyll.py             # Pass 2: chlorophyll along the trajectories, two products
│   ├── sea_ice.py                 # Sea-ice at spawning, advance detection, censoring
│   ├── trajectory.py              # Path length, pick-at-day utilities
│   ├── io.py                      # NetCDF read / write, schema of the v3.0.0 files (pass 1 and pass 2)
│   ├── nsidc_grid.py              # NSIDC 25 km polar-stereographic grid geometry
│   ├── nsidc_ice.py               # NSIDC sea ice at spawning and along trajectories
│   ├── release_cells.py           # Release cells on the GLORYS12 grid, particle-to-cell link
│   └── provenance.py              # Commit and version written into the output files
├── scripts/
│   ├── process_cohort.py          # Pass 1: classification of one cohort
│   ├── run_year.sh                # SLURM array driver (1 task per spawning year; any ice source)
│   ├── check_inputs.py / .sh      # Inputs of pass 1, checked for every cohort before submission
│   ├── validate_pass1.py / .sh    # Regression against v2.0.0, report on written files
│   ├── process_cohort_chl.py      # Pass 2: chlorophyll indices of one cohort
│   ├── run_year_chl.sh            # SLURM array driver of pass 2 (1 task per spawning year)
│   ├── check_inputs_chl.py / .sh  # Inputs of pass 2, checked for every cohort before submission
│   ├── validate_pass2.py / .sh    # Tests of the pass 2 files, with an independent recomputation
│   ├── download_nsidc.py / .sh    # Daily NSIDC G02202 v6 files (Python + SLURM array)
│   ├── nsidc_daily_provenance.txt # DOI, URL, access date, sha256 of every daily file
│   ├── download_pisces.py / .sh   # Daily 3D chlorophyll of the PISCES hindcast (Copernicus Marine toolbox)
│   ├── download_globcolour.py / .sh  # Daily chlorophyll climatology of GlobColour (Copernicus Marine toolbox)
│   ├── preprocess_nsidc.py / .sh  # Daily files -> monthly stacks on the native grid
│   ├── preprocess_glorys12_25km.py / .sh  # GLORYS12 ice binned onto the NSIDC grid
│   ├── preprocess_glorys12_release_cells.py / .sh  # GLORYS12 ice and temperature at the release cells
│   ├── glorys12_release_cells.csv # The 35,303 release cells (grid indices, position, depth)
│   ├── validate_glorys12_release_cells.py / .sh  # Acceptance tests of that extraction
│   ├── validate_nsidc.py          # NSIDC vs GLORYS12 ice readings on given cohorts
│   ├── validate_nsidc.csv         # The four-cohort validation behind run_year_nsidc.sh
│   ├── outcome_distribution.py    # Dataset-wide outcome tally
│   ├── outcome_distribution.sh    # SLURM driver for the tally (see Validation)
│   ├── archive_by_year.sh         # Group cohort files into spawning-year tar.gz archives
│   ├── extract_archives.sh        # Extract spawning-year archives back into individual files
│   └── download_from_zenodo.py    # Download archives from Zenodo
├── data/                          # Recruitment outputs, v2.0.0 (gitignored)
├── data_v3.0_glorys12/            # Pass 1 outputs, v3.0.0 (gitignored)
├── data_v3.0_nsidc/               # Same, with NSIDC sea ice (see Ice-source test)
├── data_v3.0_glorys12_25km/       # Same, with GLORYS12 ice on the NSIDC grid
├── data_v3.0_chl/                 # Pass 2 outputs, v3.0.0 (gitignored)
├── data_nsidc/                    # Recruitment outputs with NSIDC sea ice (gitignored)
├── data_glorys12_25km/            # Same, with GLORYS12 ice on the NSIDC grid (gitignored)
└── archives/                      # Spawning-year tar.gz archives (gitignored)
```

## Two workflow paths

There are two ways to obtain the recruitment data:

### Path A — Full pipeline from raw trajectories

For users with access to the raw KRICO simulation outputs. Reproduces the classification of v3.0.0 from scratch.

**Prerequisites:**
- HPC environment (SLURM cluster with Python 3.13.13)
- `KRICO_RUNS` set to the directory containing raw trajectory simulations (see main [README](../README.md))
- `KRICO_GLORYS12_RELEASE_CELLS` set to the directory of the release-cell files, `glorys12_release_cells_YYYY.nc`. These hold the GLORYS12 sea ice and temperature at the release cells and are produced by pass 0 from the GLORYS12 forcing (`KRICO_GLORYS12`), see [Release-cell extraction](#release-cell-extraction-glorys12-sea-ice-and-temperature). Pass 1 itself reads no forcing file.

**Workflow** (from `recruitment/scripts`; details in [Dataset v3.0.0: pass 1](#dataset-v300-pass-1)):
```bash
mkdir -p logs ../data_v3.0_glorys12
sbatch check_inputs.sh                               # every cohort through the checks of the job
sbatch --array=1 run_year.sh data_v3.0_glorys12      # first spawning year (1994)
sbatch --array=2-32 run_year.sh data_v3.0_glorys12   # the rest
```
Outputs go to the folder named on the command line (one NetCDF per cohort, 3,848 files for the full hindcast). There is no default folder. Cohorts whose output already exists are skipped, so a failed task is simply resubmitted.

To classify a single cohort:
```bash
python3 scripts/process_cohort.py \
    $KRICO_RUNS/KRICO_0001/1993_11_15.nc \
    data_v3.0_glorys12/1993_11_15.nc
```

### Path B — Pre-processed data from Zenodo

For users who want to analyze the recruitment outcomes without re-running the pipeline. This path still serves **v2.0.0**, the published dataset; v3.0.0 is not on Zenodo yet.

**Prerequisites:**
- Local machine (no HPC needed)
- ~100 GB peak disk space (42 GB compressed download + 56 GB extracted; archives can be deleted after extraction to reclaim 42 GB)

**Workflow:**
1. Download the dataset from Zenodo ([10.5281/zenodo.22548763](https://doi.org/10.5281/zenodo.22548763)) into `recruitment/archives/`:
   ```bash
   cd recruitment/scripts
   python download_from_zenodo.py
   ```
2. Extract the archives into `recruitment/data/`:
   ```bash
   ./extract_archives.sh
   ```

After extraction, `recruitment/data/` contains 3,848 NetCDF files (one per release date).

## Dataset versions

| Version | M1 evaluated at | DOI |
|---|---|---|
| v1.0.0 | Release date, from the trajectory at day 0 | [10.5281/zenodo.20101159](https://doi.org/10.5281/zenodo.20101159) |
| **v2.0.0** | Spawning date, 24 days earlier, from the GLORYS12 field | [**10.5281/zenodo.22548763**](https://doi.org/10.5281/zenodo.22548763) |

| v3.0.0 (in production) | As v2.0.0; adds M3, recruitment in two classes, the diagnostics | not yet published |

v2.0.0 is what the tag `v2.0.1` produces and what Path B downloads by default. The code of this branch produces v3.0.0, whose outcome codes differ (see [Dataset v3.0.0: pass 1](#dataset-v300-pass-1)). v1.0.0 remains available for anyone who needs the release-date classification; pass `--doi` to `download_from_zenodo.py` to retrieve it.

The two are not interchangeable. Evaluating M1 at release rather than at spawning underestimates early-season spawning suppression: M1 is 5.19 percentage points lower under v1.0.0, and every outcome downstream of it shifts accordingly. Files from the two versions must not be combined in a single analysis.

Output files from v2.0.0 carry the evaluation provenance as global attributes (`m1_spawning_offset_days`, `m1_spawning_date`, `m1_sic_source`); v1.0.0 files have none, which distinguishes them.

## M1 at spawning

M1 represents a constraint acting on the spawning adult: spawning does not occur where sea-ice concentration is at or above 80%. The 23-26 day descent-ascent cycle from spawning to calyptopis I is not simulated, so particles enter the model as calyptopis I and their release date postdates spawning. Reading sea-ice concentration from the trajectory at day 0 therefore evaluates the constraint at the wrong time, and because concentration falls through the early season it systematically underestimates spawning suppression.

M1 is instead evaluated at the release position on the spawning date, sampling the GLORYS12 sea-ice field directly. The release position stands as the spawning position, consistent with the model's neglect of transport during the descent-ascent interval.

The offset is a constant, `SPAWNING_OFFSET_DAYS = 24` in `krico_recruitment/sea_ice.py`, taken from the 23-26 day range given by Thorpe et al. (2019). Varying it across that range changes the domain-wide M1 fraction by 0.72 percentage points, from 28.11% to 28.83%; see `S1_m1_offset_sensitivity/` in the [krico-paper1](https://github.com/ogourgue/krico-paper1) repo.

Sampling is nearest-neighbour on the reanalysis grid. Parcels does not interpolate a tracer in space either: on the C-grid a particle reads the value of the cell that holds it, and for particles within float32 rounding of a cell edge that cell can be the neighbour of the nearest grid point (see [Release-cell extraction](#release-cell-extraction-glorys12-sea-ice-and-temperature)). Compared against the trajectory value at day 0 across the full 32-year record, the two readings agree to a mean absolute difference of 1.2 × 10⁻⁵ in sea-ice concentration, and 1.8 × 10⁻⁵ of particles are classified differently. The largest disagreements are where the field has a sharp gradient.

M1 is the only filter affected. M4 acts from calyptopis I onward, which is the release, and M5 and M6 are triggered by calendar events during tracking.

## Ice-source test (NSIDC sea ice)

GLORYS12 is forced by ERA-Interim up to 31 December 2018 and by ERA5 from 1 January 2019. To test whether that switch leaves a mark in the ice-dependent outcomes, the classification can be rerun on the same trajectories with every sea-ice concentration it reads, M1 at spawning and the along-trajectory series behind M4, the advance detection and censoring, taken from the NOAA/NSIDC Climate Data Record of Passive Microwave Sea Ice Concentration, version 6 (G02202, doi:10.7265/b18j-z797) instead of GLORYS12. The trajectories, and so the circulation behind M5b, are unchanged.

Inputs are built once, into `$KRICO_NSIDC` (e.g. `/scratch/cvan/KRICO/Pre/NSIDC`):

```bash
cd scripts && mkdir -p logs
sbatch download_nsidc.sh                 # daily files, 1993-10-01 to 2025-10-31, ~4 GB
python3 download_nsidc.py --provenance   # when all tasks are done; commit the provenance file
python3 preprocess_nsidc.py --check-grid # grid geometry against the ancillary lat/lon
sbatch preprocess_nsidc.sh               # monthly stacks nsidc_ice_YYYY_MM.nc, 385 files
```

Then the classification is run with that sea ice into its own folder (`run_year.sh` refuses a folder whose name does not end with the ice source):

```bash
mkdir -p ../data_v3.0_nsidc
sbatch check_inputs.sh nsidc                 # also checks that the monthly stacks cover every cohort
sbatch run_year.sh data_v3.0_nsidc nsidc
```

Output files carry `sic_source = "NSIDC G02202 v6 (...)"` and `sic_sampling`; the production files carry `sic_source = "GLORYS12"`. The temperatures behind M3 and development, and the release-cell link, are those of GLORYS12 in every set, and the day-0 check always compares the GLORYS12 sea ice of the trajectory file with the release-cell file. The sets must not be combined. The v2 classifications of this test are in `data_nsidc/` and `data_glorys12_25km/` (v2 code, `run_year_nsidc.sh` and `run_year_glorys12_25km.sh` up to commit `e311ada`); with M3 off, the v3.0.0 classification must reproduce them particle for particle, which `validate_pass1.sh regression_nsidc` and `regression_glorys12_25km` test.

A third classification separates resolution from product in the comparison: `preprocess_glorys12_25km.py` bins the GLORYS12 monthly ice onto the NSIDC grid (plain mean of the ORCA12 cells inside each 25 km cell, NSIDC land/coast/lake as fill) into `$KRICO_GLORYS12_25KM`, and `sbatch run_year.sh data_v3.0_glorys12_25km glorys12_25km` runs the classification on it through the same sampler, with `sic_source = "GLORYS12v1 ice binned onto the NSIDC G02202 25 km grid"`. Native GLORYS12 minus this run is the resolution and sampling effect; this run minus NSIDC is the product difference at equal resolution. On the full record the resolution effect is at or below 0.1 percentage points for every outcome domain-wide, so the whole GLORYS12-versus-NSIDC difference is in the ice values.

Sampling reads the 25 km cell containing each position, with no interpolation (`krico_recruitment/nsidc_ice.py`). Coast and land cells are fill in the CDR and read NaN, which the filters treat as below threshold; a nearest-ocean redirection exists in the sampler (`nearest_ocean`) but is not used and is no longer a command-line option, because on four cohorts spanning the record coast cells hold 0.3-0.4% of positions and move M1 by at most 0.4 points. On those cohorts the two readings agree along trajectories to r = 0.97-0.98 and a mean absolute difference of 0.035-0.044 in concentration, M1 differs by 2-4 points in either direction, and advance detection by under 1 point (`scripts/validate_nsidc.csv`). The 2.2% of release positions north of the NSIDC grid edge (50-51°S, 8°W-7°E, in 48.6N) read NaN and get the same outcome in both products, since neither has ice there.

## Release-cell extraction (GLORYS12 sea ice and temperature)

The rules that act before release, in the 24 days that are not simulated, depend only on the date and on the grid cell of the release position. Their inputs are extracted once, without reading any trajectory: `preprocess_glorys12_release_cells.py` copies the daily GLORYS12 sea-ice concentration and the temperature column at the release cells into one file per spawning year, `$KRICO_GLORYS12_RELEASE_CELLS/glorys12_release_cells_YYYY.nc` (e.g. `/scratch/cvan/KRICO/Pre/GLORYS12_RELEASE_CELLS`). The files are an intermediate product, like the trajectories and the forcing: they are not part of the published dataset. The extraction evaluates no rule.

- **Cells:** the 35,303 cells in which `run.py` of krico-templates releases particles (`scripts/glorys12_release_cells.csv`: sea floor of 1000 to 2000 m, centre inside CCAMLR subareas 48.1 to 48.6 and 88.3) and their eight neighbours, 55,034 cells. A particle is linked to the grid point nearest to its release position, the sampling rule of M1, and that point can be a neighbour of the cell the particle was generated in (`krico_recruitment/release_cells.py`). The table was built in [krico-paper2](https://github.com/ogourgue/krico-paper2) (`local/subarea/raw/spawning_cells.csv`, sha256 `6c4f0e01f954…`) and reproduces the 546,199 particles generated per release day.
- **Period:** 22 October (first spawning date) to 30 September (last tracked day) of each spawning year, daily.
- **Levels:** surface to the sea floor of the deepest release cell, 40 levels; the level bounds (`depthw`) are stored with them.
- **Values:** copied unchanged as float32, with lossless compression; 2.1 GB on disk and 15 minutes for spawning year 1994.
- **Time stamps:** every sea-ice record of the source from 19 December 2018 is stamped 11:52:30 instead of 12:00. It is taken as the mean of its day, and each file summarises such records in `source_stamps_not_at_noon`.

```bash
cd scripts && mkdir -p logs
python3 preprocess_glorys12_release_cells.py --check             # inputs of the 32 years, no output
sbatch validate_glorys12_release_cells.sh coverage ../data       # acceptance test 1, coverage
sbatch --array=1 preprocess_glorys12_release_cells.sh            # spawning year 1994, as a test
sbatch validate_glorys12_release_cells.sh day0 \
    $KRICO_RUNS/KRICO_0001/1993_11_15.nc \
    $KRICO_RUNS/KRICO_0003/1994_01_15.nc \
    $KRICO_RUNS/KRICO_0004/1994_03_14.nc                         # acceptance test 2, day 0
sbatch --array=2-32 preprocess_glorys12_release_cells.sh         # the other years
```

`validate_glorys12_release_cells.py` runs two tests, whose reports are the job outputs `logs/cells_val_<job id>.out`. Coverage (`--releases`): the nearest grid point of every release position of the dataset is among the extracted cells. Day 0 (trajectory files): the sea ice and temperature a trajectory recorded at its release equal the extraction on the release day, at the cell and level of the particle; Parcels samples tracers on the C-grid without spatial interpolation and particles are released at 12:00, the time stamp of the daily means, so the comparison is exact, and comparisons shifted by a day or a level must be worse.

Both tests passed on 25 November 2026. Coverage, over the 2,100,265,336 release positions of the v2.0.0 dataset: none has its nearest grid point outside the extracted cells; 242,288 have it in a cell south of a release cell, 1,955 in a cell west of one and 4 in another neighbour. Day 0, on the cohorts of 15 November 1993, 15 January 1994 and 14 March 1994: at the nearest grid point, temperature is exactly equal for 99.975 to 99.982% of particles and sea ice for 99.987 to 99.997%; one day or one level away, at most 0.007% of temperatures are equal. The particles not reproduced exactly lie within float32 rounding of a cell edge or a level bound, where the stored position cannot tell which cell Parcels used. For cohorts released from 19 December 2018, sea ice at day 0 is close to the extraction but not exactly equal, because Parcels interpolates in time between the shifted stamps.

Every file records the commit that produced it (`code_commit`, `code_version`); the extraction stops if the code is modified, untracked or not pushed.

### No-transport control

The release-cell files hold everything a larva would experience if it stayed where it was released: the daily sea ice of its cell and the daily temperature of every level. `krico_recruitment/no_transport.py` reads those series and passes them through `classify.trajectory_diagnostics` in place of a trajectory, so the held larva is classified by the rules of the dataset, at the baseline or under any variant:

```python
from datetime import date
from krico_recruitment import classify, io, no_transport, pre_release
static = pre_release.open_static("glorys12_release_cells_1994.nc")
series = no_transport.Series(static)
d, coordinates = io.read_diagnostics("data_v3.0_glorys12/1993_11_15.nc")
level = no_transport.levels(static, d["release_depth"])
held, missing = no_transport.diagnostics(series, date(1993, 11, 15), d["release_cell"], level)
code = classify.outcome({**d, **held}, **coordinates)       # the outcome without transport
```

The diagnostics of the 24 days before release (M1, M3) are those of the pass 1 file: they are read at the release cell and do not depend on transport. Without `level`, the larva develops with the mean temperature of the upper 250 m of its cell, as the larvae of Thorpe et al. (2019) do. A held larva never leaves the domain, and its sea floor is that of its cell. The control over the whole dataset, and its comparison with the classification of the trajectories, is in [krico-paper1](https://github.com/ogourgue/krico-paper1) (`S8_no_transport_control/`); it produces counts, not a per-particle file.

## Dataset v3.0.0: pass 1

Pass 1 (`process_cohort.py`) reads one trajectory file and the release-cell file of its spawning year, and writes one file per cohort into `recruitment/data_v3.0_glorys12/`.

### What changed from v2.0.0

- **M3, cold sensitivity, is applied**, after M1 and before M4. Like M1 it acts during the 24 days between spawning and release, which are not simulated, and is evaluated at the release cell.
- **Recruitment has two levels.** A larva that passes M1, M3 and M4 and is at furcilia IV when sea ice advances over it is a recruit, as in Thorpe et al. (2019). Recruits are then split by where they are at that moment: over the shelf or slope (sea floor shallower than 2000 m) or beyond it. The former `killed_M5_not_on_shelf` is the second class of recruits, not a mortality.
- **The outcome codes are renumbered** (table below; `krico_recruitment.outcome.V2_TO_V3` gives the correspondence).
- **One script for every ice source.** `process_cohort.py --ice-source` and a second word to `run_year.sh` replace the two separate drivers of v2 (see [Ice-source test](#ice-source-test-nsidc-sea-ice)).
- **Diagnostics are stored for every particle**, including those removed by M1 or M3, and the outcome is computed from them. Any threshold can therefore be evaluated from the files, without the trajectories, with the function that produced the dataset:
  ```python
  from krico_recruitment import classify, io
  d, coordinates = io.read_diagnostics("data_v3.0_glorys12/1993_11_15.nc")
  code = classify.outcome(d, classify.Parameters(m1_sic=0.70), **coordinates)
  ```
- **Another opening date of the advance detection** is evaluated the same way, from the daily flags the files store:
  ```python
  from krico_recruitment import sea_ice
  opening = sea_ice.find_opening_day_index("1993-11-15", 201, month=3, day=15)
  code = classify.outcome_at_opening(d, opening, 201, **coordinates)
  ```
  The advance stays each particle's own; only the day from which it may be detected changes. The stage is then read from `fiv_day` and the class of the recruit from `shelf2000_daily`, so the stage, the shelf/slope depth and the development rate must stay at their baseline. With the opening on 1 April the function gives back the stored `advance_day` and the stored outcome (checked on four cohorts of the dataset, 2,183,228 particles).
- **A closing date of the advance detection** before the end of tracking is evaluated from the stored `advance_day`:
  ```python
  code = classify.outcome_at_closing(d, 150, **coordinates)   # advances after day 150 do not count
  ```
  A recruit or an M5 whose advance comes after the closing day is M6, as it would have been had tracking stopped there; nothing else changes. Every cohort is tracked for 200 days from its release, so the detection window lengthens through the season: a common closing date removes that difference by taking advances away from the late cohorts (Text S2 of the paper). A closing day at or beyond the last tracked day gives back the stored outcome (checked on two cohorts of the dataset, 1,091,614 particles).
- With M3 switched off, the classification is that of v2.0.0, particle for particle (`validate_pass1.py regression`).

| Code | Outcome | v2.0.0 code |
|---|---|---|
| 0 | `recruit_on_shelf_slope` | 0 `success` |
| 1 | `recruit_off_shelf_slope` | 5 `killed_M5_not_on_shelf` |
| 2 | `M1_spawning_under_ice` | 2 |
| 3 | `M3_cold_sensitivity` | new |
| 4 | `M4_calyptopis_starvation` | 3 |
| 5 | `M5_overwintering_stage` | 4 `killed_M5_no_FIV` |
| 6 | `M6_overwintering_habitat` | 6 |
| 7 | `censored` | 1 |
| 8 | `exited_domain` | 7 |

M5 and M6 are evaluated at each particle's own sea-ice advance, detected from 1 April, not at a fixed date. A particle with no advance is M6 (or censored) without its stage being tested.

### M3

Thorpe et al. (2019) remove embryos and larvae whose mean temperature is −1 °C or colder during either the descent or the ascent. Days are counted from the spawning day, day 0: the descent takes the daily means of days 0 to 4, the ascent those of days 5 to 23, and release is day 24. Their embryo sinks at a density-dependent rate and hatches at 530 to 1000 m; the KRICO forcing has no salinity, so:

- the hatching depth is bracketed by 1000 m (baseline) and 530 m, both stored;
- sinking is steady, so the descent mean is the thickness-weighted mean of the water column from the surface to the hatching depth, over the descent days. The ascent mean is the same column mean over the ascent days.

The column is cut at the sea floor of the cell; a cell with no value removes nothing. M2 (hatching on the sea floor) holds by construction: embryos hatch at 1000 m or shallower and the release cells are 1000 m or deeper. Details in `krico_recruitment/pre_release.py`.

### Variables

All on the `particle` dimension. Days are day indices along the trajectory (0 = release), `uint8`, 255 for none. Development is in thousandths of a stage from the start of calyptopis I, rounded down, `uint16`, 65535 for none (3000 = furcilia I, 6000 = furcilia IV).

| Variable | Type | Serves |
|---|---|---|
| `release_lon`, `release_lat`, `release_depth`, `outcome`, `final_lon`, `final_lat`, `final_depth`, `travel_time`, `trajectory_path_length` | as in v2.0.0 | A particle removed by M3 is recorded like one removed by M1: release position, day 0 |
| `release_cell` | int32 | Index of the particle's cell in the release-cell files |
| `sic_spawning` | float32 | M1 at any threshold |
| `m3_descent_temperature`, `m3_ascent_temperature` (particle, hatching_depth) | float32 | M3 at any threshold, for hatching at 530 or 1000 m |
| `spawning_temperature_surface`, `_mean_100m`, `_mean_200m` | float32 | Warm limit at spawning (a sensitivity, not in `outcome`) |
| `m4_longest_run` (particle, ice_threshold) | uint8 | Longest run under ice above 0.20, 0.30, 0.40, 0.50, 0.60 during the calyptopis stages: M4 at those thresholds, any duration |
| `m4_first_run_day`, `m4_first_run_dev` | day, development | First run of more than 10 days above 0.40 over the whole track: M4 under another development rate |
| `calyptopis_end_day`, `fiv_day` | day | First day at furcilia I, at furcilia IV |
| `advance_day`, `advance_dev`, `advance_bathymetry`, `advance_lon`, `advance_lat` | day, development, float32 | The state at the advance: any stage, any shelf/slope depth, any development rate |
| `alive_at_end`, `sic_rising_at_end` | int8 | M6, censoring, domain exit; not masked by the earlier rules |
| `release_bathymetry` | float32 | Sea floor at release |
| `days_below_fit` | uint8 | Days below −1 °C, the lower limit of the fitted range of the development function |
| `ice15_daily`, `shelf2000_daily` (particle, packed_day) | uint8 | One bit per day, `numpy.unpackbits(x, axis=1)[:, :201]`: sea ice above 0.15, sea floor shallower than 2000 m. Another definition of the advance; history on and off the shelf/slope |

Each diagnostic carries as attributes the parameters baked into it; `outcome` carries the baseline parameters. Global attributes hold the provenance (`code_commit`, `code_version`, `dataset_version`, `trajectory_source`, `release_cells_source`, `history`) and the result of the day-0 check: the share of particles whose sea ice and temperature at day 0 equal the release-cell file exactly, the share within 0.01, and the mean and largest difference.

A development rate other than 1 is evaluated by rescaling the development clock (`development.apply_rate`), which is exact up to the daily step of the integration: against a full re-integration on synthetic cohorts, about 0.05% of particles change outcome. It cannot be combined with another M4 threshold or duration.

### Tests

```bash
cd recruitment/scripts
sbatch check_inputs.sh                                     # before anything else
sbatch validate_pass1.sh regression $KRICO_RUNS/KRICO_0001/1993_11_15.nc
sbatch validate_pass1.sh regression_nsidc $KRICO_RUNS/KRICO_0001/1993_11_15.nc   # another ice source
sbatch validate_pass1.sh cohort $KRICO_RUNS/KRICO_0001/1993_11_15.nc data_v3.0_test
```

- `check_inputs` runs on every cohort the checks the job itself applies, and lists every problem.
- `regression` classifies a cohort in memory with M3 off and requires the v2.0.0 file in `recruitment/data/`: the outcome through the code table, the eight other variables value for value. With `KRICO_GLORYS12` set it also compares the sea ice at spawning with the monthly files. It then reports what M3 removes.
- `cohort` writes one file into a test folder and reports on it: outcome recomputed from the stored diagnostics, cross-checks between diagnostics, bytes on disk per variable, run time and peak memory.

## Dataset v3.0.0: pass 2, chlorophyll

Pass 2 (`process_cohort_chl.py`) reads one trajectory file and two chlorophyll products, and writes one file per cohort into `recruitment/data_v3.0_chl/`. Chlorophyll is a diagnostic of the food a larva had around it: no outcome depends on it, and every particle has its indices, whatever its outcome. The pass 1 files are neither read nor changed.

### Products

| | Satellite climatology | Model hindcast |
|---|---|---|
| Product | Copernicus-GlobColour, `OCEANCOLOUR_GLO_BGC_L4_MY_009_104`, doi:10.48670/moi-00281 | PISCES, `GLOBAL_MULTIYEAR_BGC_001_029`, doi:10.48670/moi-00019 (no data assimilation) |
| Download | `download_globcolour.py`, into `$KRICO_GLOBCOLOUR` | `download_pisces.py`, into `$KRICO_PISCES` |
| Grid | 1/24°, surface | 1/4°, 75 levels |
| Read | by day of the year (366 daily fields) | on the actual date |
| Limits | describes 1999–2018, each day smoothed over 11 days; no value under sea ice or in the dark | its ocean and sea ice are those of its own free run, not GLORYS12 |

Each satellite value comes with the number of observations behind it (`CHL_count`, at most 220). South of 65°S that number is small even in summer, so every satellite index is given twice: with no minimum, and counting only the days whose value rests on at least 10 observations.

### Windows

| Window | Days |
|---|---|
| `calyptopis` | From release (day 0) to the day before `calyptopis_end_day`, the first day at furcilia I: the days M4 looks at. The whole track if furcilia I is not reached |
| `furcilia` | From `calyptopis_end_day` to the day before `advance_day`, the sea-ice advance; to the end of tracking if there is no advance. Empty if the advance comes during the calyptopis stages or if furcilia I is not reached |

The two bounds are computed from the trajectory by `classify.trajectory_diagnostics`, the function that computes them in pass 1, with the sea ice of the trajectory file (GLORYS12). They are written in the pass 2 file, and `validate_pass2.py` compares them with the pass 1 file. Only days on which the particle has a position count.

### Indices

Each index is the arithmetic mean over the days of the window that hold a value, stored with the number of those days.

- **Sampling:** the value of the cell holding the position (the nearest grid point), with no interpolation and no filling from neighbours, as Parcels reads a tracer. A position outside the grid, on a land cell or below the sea floor of the model reads no value.
- **Model levels:** the files carry no level bounds; they are taken midway between the level depths, so the level holding a depth is the nearest one. The mean of the top 200 m is weighted by thickness and cut at the sea floor of the model.
- **Rounding:** means are stored as float32 rounded to 7 significant binary digits, a relative error of at most 0.8%, far below the uncertainty of either product, for about a third of the size (`chlorophyll.round_bits`; attribute `significant_bits`).

### Variables

Dimensions: `particle`; `window` (0 `calyptopis`, 1 `furcilia`); `min_count` (1, 10). Particles are in the order of the trajectory file, which is that of the pass 1 file.

| Variable | Dimensions | Content |
|---|---|---|
| `calyptopis_end_day`, `advance_day` | particle | The two bounds, as in pass 1 (uint8, 255 for none) |
| `window_days` | particle, window | Days of the window on which the particle has a position |
| `chl_satellite_mean`, `chl_satellite_median` | particle, window, min_count | Mean of the climatological mean, and of the climatological median, over the days on which both exist and rest on at least `min_count` observations |
| `chl_satellite_days` | particle, window, min_count | Number of those days |
| `chl_model_surface`, `chl_model_mean_200m` | particle, window | Model at the first level (0.5 m), and mean of the top 200 m |
| `chl_model_days` | particle, window | Days on which the model holds a value at the position |
| `chl_model_at_depth` | particle, window | Model at the level holding the particle's depth |
| `chl_model_at_depth_days` | particle, window | Days on which it holds a value there |
| `chl_model_surface_matched` | particle, window, min_count | Model at the first level on the days counted in `chl_matched_days` |
| `chl_matched_days` | particle, window, min_count | Days on which the satellite and the model both hold a value |

Means are float32 in mg m⁻³, NaN where no day holds a value; numbers of days are uint8.

The matched index is there to compare the two products: the satellite sees a position on some days only, so its mean and the plain model mean do not cover the same days. Where `chl_matched_days` equals `chl_satellite_days`, `chl_model_surface_matched` and the satellite means cover exactly the same days.

Global attributes hold the provenance (`code_commit`, `code_version`, `dataset_version`, `trajectory_source`, `history`) and the two products as downloaded (`satellite_source`, `model_source`: product, DOI, dataset and version, from the provenance files of the download scripts).

### Tests

```bash
cd recruitment/scripts
sbatch check_inputs_chl.sh                                 # before anything else
sbatch validate_pass2.sh cohort $KRICO_RUNS/KRICO_0003/1994_01_15.nc data_v3.0_chl_test
sbatch validate_pass2.sh report ../data_v3.0_chl/1994_01_15.nc
```

- `check_inputs_chl` runs on every cohort the checks the job itself applies: the trajectory file (headers and release time), the 366 days of the climatology, and the model files of the 201 days of the cohort. It lists every problem.
- `cohort` writes one file into a test folder and reports on it; `report` does the same on files already written. The report holds:
  - consistency of the numbers of days and of the means, on every particle;
  - the two window bounds against the pass 1 file in `data_v3.0_glorys12/`, for every particle;
  - every index of a sample of particles, computed again by another route (files decoded by xarray, cell by nearest-coordinate selection, plain loops) and required to equal the stored value after rounding. Particles within 5 × 10⁻⁶ degree of a cell edge are left out and counted, because the float32 coordinates of the files do not decide which cell is the nearest;
  - what the file holds, how the two products compare, and the bytes on disk per variable.

On synthetic files (five cohorts of 88,800 particles, random fields with gaps, land and a sea floor), the stored and recomputed indices agree for every particle compared, and six errors planted in the code (a day, a level, a window bound, the layer depth, the minimum count, the cell) are each detected.

On the trajectories (26 and 27 November 2026):

- **Input check** of every cohort of the 32 spawning years: no problem, no warning.
- **Five cohorts:** two written by the `cohort` test before the run (releases of 15 November 1993 and 15 January 1994) and three taken from the run (15 January 2019, 29 February 1996, 14 March 2025). In each, no count or mean is inconsistent, the two window bounds equal those of the pass 1 file for all 545,807 particles, and every index of the 312 to 353 particles compared equals its recomputation. Between 28 and 48 particles per cohort were left out for lying on a cell edge.
- **Cost:** 249 to 263 s per cohort alone and about 290 s with 30 yearly tasks running together; 4.8 GB of memory; about 20 bytes per particle on disk.

## Dataset v3.0.0: the runs

Each set holds one file per cohort, 3,848 files, with no failed cohort.

| Folder | Content | Code | Size | Goes to Zenodo |
|---|---|---|---|---|
| `data_v3.0_glorys12/` | Pass 1, GLORYS12 sea ice | `v3.0.0-rc1` (`889ad21`) | 82.9 GB | Yes |
| `data_v3.0_nsidc/` | Pass 1, NSIDC sea ice (G02202 v6) | `v3.0.0-rc2` (`a819e06`) | 82.9 GB | No |
| `data_v3.0_glorys12_25km/` | Pass 1, GLORYS12 sea ice on the NSIDC grid | `v3.0.0-rc2` (`a819e06`) | 82.8 GB | No |
| `data_v3.0_chl/` | Pass 2, chlorophyll | `v3.0.0-rc3` (`f92d8e5`) | 41 GB | Yes |

- **Code identity.** Every file records the commit that produced it (`code_commit`) and the output of `git describe` at that commit (`code_version`). The release candidates are tags placed during production on the commit that passed the tests; the commit is the identity of the code. `rc2` adds the other ice sources and leaves the GLORYS12 output unchanged (checked on a file of the run); `rc3` adds pass 2 and leaves the pass 1 output unchanged (checked on synthetic cohorts).
- **What is published.** The dataset v3.0.0 on Zenodo is to hold the GLORYS12 set of pass 1 and the pass 2 set. The two other pass 1 sets serve the ice-source test. The pass 0 files (32 files, 68 GB, commit `779f924`) are an intermediate product, like the trajectories and the forcing: their scripts are published, the files are not. The forcing on its native grid is behind a login at Mercator Ocean, so rebuilding the pass 0 files from the sources is not a one-command download.

Outcome shares over the 3,848 cohorts (2,100,265,336 particles), from `outcome_distribution.sh`:

| Outcome | GLORYS12 | GLORYS12 on the NSIDC grid | NSIDC |
|---|---|---|---|
| `recruit_on_shelf_slope` | 5.25% | 5.24% | 5.03% |
| `recruit_off_shelf_slope` | 13.42% | 13.42% | 12.77% |
| `M1_spawning_under_ice` | 28.35% | 28.28% | 27.00% |
| `M3_cold_sensitivity` | 0.06% | 0.08% | 0.09% |
| `M4_calyptopis_starvation` | 6.38% | 6.26% | 7.67% |
| `M5_overwintering_stage` | 6.24% | 6.38% | 5.74% |
| `M6_overwintering_habitat` | 38.23% | 38.23% | 40.11% |
| `censored` | 1.29% | 1.35% | 0.83% |
| `exited_domain` | 0.76% | 0.77% | 0.77% |

## Archiving (project maintainer)

To re-create the spawning-year tar.gz archives from `recruitment/data/` (e.g., before uploading to Zenodo):

```bash
cd recruitment/scripts
./archive_by_year.sh
```

This produces 32 archives in `recruitment/archives/` (one per spawning year, 1994–2025), each containing 120 cohort files — 121 in the eight leap years, which is how 32 spawning years give 3,848 cohorts.

## Output schema (v2.0.0)

The schema of v3.0.0 is in [Dataset v3.0.0: pass 1](#dataset-v300-pass-1). One row per particle. See the Paper 1 methodology document for full column definitions.

| Variable | Type | Description |
|---|---|---|
| `particle` (coord) | int64 | Particle id from upstream trajectory file |
| `release_lon`, `release_lat`, `release_depth` | float32 | Release position |
| `outcome` | int8 (flag) | 8-state outcome (see below) |
| `final_lon`, `final_lat`, `final_depth` | float32 | Position at moment fate is determined |
| `travel_time` | int32 | Days from release to moment fate is determined |
| `trajectory_path_length` | float32 | Along-track path length (m) up to moment fate is determined |

Outcome flag codes:

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | censored |
| 2 | killed_M1 |
| 3 | killed_M4 |
| 4 | killed_M5_no_FIV |
| 5 | killed_M5_not_on_shelf |
| 6 | killed_M6_no_advance |
| 7 | exited_domain |

`censored` is a subcategory of `killed_M6_no_advance`: both refer to particles that survived the calyptopis window and were alive at end of tracking with no detected sea-ice advance event. The `censored` label additionally marks particles whose classification is provisional because SIC was rising in the last 30 days of tracking, suggesting an advance event might have followed shortly after the cutoff. The two are kept as separate flag codes here so downstream analyses can distinguish them; figures in the Paper 1 repo fold censored into killed_M6 by default.

## End-of-tracking tolerance

A particle is considered alive at end of tracking if its last valid trajectory day is within `END_OF_TRACKING_TOLERANCE = 1` day of the final tracking day. Parcels can produce a NaN position on the very last output step due to time-interpolation precision at the simulation end, even for particles that were never deleted. Without this tolerance, such particles would be misclassified as `exited_domain` with their fate position recorded one day before the end of tracking — which for ACC-drifting particles can place them deep in the domain interior rather than at a model boundary.

For end-of-tracking outcomes (`censored`, `killed_M6_no_advance`), `fate_day` is set to the particle's last valid trajectory day (typically `n_obs - 1`, but `n_obs - 2` for particles affected by the precision artifact). Position lookup at `fate_day` therefore returns valid coordinates in both cases.

The constant lives in `krico_recruitment/sea_ice.py`.

## Dependencies

Python 3.13.13, `numpy`, `xarray`, `pandas`, `netCDF4`; `h5py` for the bytes per variable in `validate_pass1.py report`. Parcels is not required.

## Validation

The numbers of this section are those of v2.0.0 and v1.0.0; those of v3.0.0 follow its full run.

Dataset-wide outcome distribution over the full 32-year run (1994–2025, 3 848 cohorts, ≈ 2.1 × 10⁹ particles). Counts and fractions are for v2.0.0, the current classification with M1 at spawning; the last column gives the v1.0.0 fraction, with M1 at release, for comparison.

| outcome | count (v2.0.0) | fraction (v2.0.0) | fraction (v1.0.0) |
|---|---:|---:|---:|
| success | 110,417,165 | 5.26% | 5.83% |
| censored | 27,221,228 | 1.30% | 1.42% |
| killed_M1 | 595,485,067 | 28.35% | 23.16% |
| killed_M4 | 134,504,220 | 6.40% | 8.46% |
| killed_M5_no_FIV | 131,306,367 | 6.25% | 7.32% |
| killed_M5_not_on_shelf | 282,050,117 | 13.43% | 14.37% |
| killed_M6_no_advance | 803,211,965 | 38.24% | 38.67% |
| exited_domain | 16,069,207 | 0.77% | 0.78% |

Total: 2,100,265,336 particles. `killed_M6_no_advance` and `censored` together account for 39.54%.

Evaluating M1 at spawning rather than at release raises it by 5.19 percentage points, drawn from the categories downstream of it roughly in proportion to their size. `exited_domain` is unchanged, as it must be: domain exit is determined by the trajectory, not by M1.

Regenerate with:
```bash
cd recruitment/scripts
sbatch outcome_distribution.sh          # writes to recruitment/data/
```

Per-cohort qualitative behaviors match Thorpe (2019): success rate peaks in late January; M1 declines as ice retreats through the season; M4 peaks in late summer; M5_no_FIV rises monotonically into March as the time available to reach FIV shrinks. See `F2_phenology_curve` and `F3_outcome_composition` in the [krico-paper1](https://github.com/ogourgue/krico-paper1) repo for the visual breakdown.
