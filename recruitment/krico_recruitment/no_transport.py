"""
The no-transport control: the classification of a larva held where it was
released.

A held larva stays in its release cell for the whole tracking period. It
experiences the daily sea ice of that cell and a daily temperature of that
cell, both read from the release-cell files (pass 0,
scripts/preprocess_glorys12_release_cells.py). The two series go through
classify.trajectory_diagnostics in place of a trajectory, so that every
rule, threshold and convention is that of the classification. With the
diagnostics of the 24 days before release, which are read at the release
cell and are therefore the same with and without transport,
classify.outcome gives the outcome of the held larva, at the baseline or
under any variant.

This is the calculation of a static grid (Thorpe et al. 2019) on the cells
and dates of the KRICO releases; the difference from the classification of
the trajectories is what transport does.

Two temperatures
----------------
    level    the model level that holds the release depth of the particle:
             what the particle would read if it did not move
    column   the thickness-weighted mean from the surface to COLUMN_DEPTH,
             cut at the sea floor of the cell: Thorpe et al. (2019) develop
             their larvae with the mean temperature of the upper 250 m

What holds by construction
--------------------------
A held larva never leaves the domain, so no outcome is exited_domain. Its
sea floor is that of its cell on every day: a release cell is shallower
than 2000 m, so its recruits are all in the on-shelf/slope class, and the
off-shelf/slope class holds only the few particles whose nearest grid
point is a neighbour of their release cell with a deeper sea floor
(release_cells.py explains why such particles exist).

A cell or level with no value (land, or below the sea floor) gives a
missing series: no development and no sea ice, as for a missing value
along a trajectory. diagnostics() flags the larvae without a temperature
on the release day.
"""

from datetime import datetime, timedelta

import netCDF4
import numpy as np
import pandas as pd

from krico_recruitment import classify, inputs, pre_release, release_cells

# Lower limit (m) of the column whose mean temperature is the alternative
# to the level of the particle (Thorpe et al. 2019).
COLUMN_DEPTH = 250.0

# Daily values of a held larva: as many as a trajectory.
N_OBS = inputs.N_OBS


class Series:
    """
    The daily series of one release-cell file, read when first asked for
    and kept: ice() and level(k) are (time, cell) float32 arrays with NaN
    where the file holds no value; column(depth) likewise.

    Parameters
    ----------
    static : dict
        pre_release.open_static of the file.
    """

    def __init__(self, static):
        self.static = static
        self._ice = None
        self._levels = {}
        self._columns = {}
        with netCDF4.Dataset(static["path"]) as nc:
            self.lon = np.asarray(nc["lon"][:], dtype=np.float32)
            self.lat = np.asarray(nc["lat"][:], dtype=np.float32)
            self.depth = np.asarray(nc["depth"][:], dtype=np.float64)
        self.n_levels = static["depth_bounds"].size - 1

    @staticmethod
    def _clean(values):
        values = np.asarray(values, dtype=np.float32)
        values[~(np.abs(values) < pre_release.MISSING_ABOVE)] = np.nan
        return values

    def ice(self):
        """Sea-ice concentration, (time, cell)."""
        if self._ice is None:
            with netCDF4.Dataset(self.static["path"]) as nc:
                var = nc["sea_ice_area_fraction"]
                var.set_auto_maskandscale(False)
                self._ice = self._clean(var[:, :])
        return self._ice

    def level(self, k):
        """Temperature of model level k, (time, cell)."""
        k = int(k)
        if not 0 <= k < self.n_levels:
            raise ValueError(f"level {k} is not in "
                             f"{self.static['path'].name}")
        if k not in self._levels:
            with netCDF4.Dataset(self.static["path"]) as nc:
                var = nc["temperature"]
                var.set_auto_maskandscale(False)
                self._levels[k] = self._clean(var[:, k, :])
        return self._levels[k]

    def column(self, depth=COLUMN_DEPTH):
        """
        Mean temperature from the surface to depth, (time, cell): the
        thickness-weighted mean over the model levels, cut at the sea floor
        of the cell, of the levels that hold a value on that day
        (pre_release.layer_thickness, as the temperatures at spawning).
        """
        depth = float(depth)
        if depth not in self._columns:
            static = self.static
            thickness = pre_release.layer_thickness(
                static["depth_bounds"], static["bathymetry"], depth)
            n_lev = int(np.flatnonzero(thickness.max(axis=1) > 0).max()) + 1
            thickness = thickness[:n_lev]
            out = np.empty((static["n_time"], static["n_cell"]),
                           dtype=np.float32)
            with netCDF4.Dataset(static["path"]) as nc:
                var = nc["temperature"]
                var.set_auto_maskandscale(False)
                for t in range(static["n_time"]):
                    temperature = self._clean(var[t, :n_lev, :])
                    valid = np.isfinite(temperature)
                    weight = np.where(valid, thickness, 0.0)
                    total = (np.where(valid, temperature, 0.0) * weight).sum(axis=0)
                    weight = weight.sum(axis=0)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        out[t] = np.where(weight > 0, total / weight, np.nan)
            self._columns[depth] = out
        return self._columns[depth]


def levels(static, depth):
    """
    Model level holding each release depth (release_cells.locate_levels,
    the level of the day-0 check); -1 outside the levels of the file.
    """
    return release_cells.locate_levels(depth, static["depth_bounds"])


def diagnostics(series, release_day, cell, level=None,
                column_depth=COLUMN_DEPTH, n_obs=N_OBS):
    """
    Diagnostics, in stored form, of larvae held in their release cell.

    Parameters
    ----------
    series : Series
        Of the release-cell file whose period holds the release day and
        the n_obs - 1 days that follow.
    release_day : datetime.date
    cell : ndarray of int
        Index of the cell of each larva along the cell dimension.
    level : ndarray of int, optional
        Model level of each larva (levels()); its temperature is that of
        this level, missing where the level is -1. If None, the
        temperature is the column mean down to column_depth.
    n_obs : int
        Daily values, the release day included.

    Returns
    -------
    diagnostics : dict of arrays over the larvae, the trajectory part of a
        v3.0.0 file (classify.trajectory_diagnostics)
    missing : ndarray of bool
        True for a larva with no temperature on the release day.
    """
    static = series.static
    cell = np.asarray(cell, dtype=np.int64)
    if cell.size and (cell.min() < 0 or cell.max() >= static["n_cell"]):
        raise ValueError(f"cell index outside {static['path'].name}")
    t0 = pre_release.day_index(static, release_day)
    pre_release.day_index(static, release_day + timedelta(days=n_obs - 1))
    days = slice(t0, t0 + n_obs)

    sic = np.ascontiguousarray(series.ice()[days][:, cell].T)
    if level is None:
        temperature = np.ascontiguousarray(
            series.column(column_depth)[days][:, cell].T)
        depth = np.full(cell.size, 0.5 * float(column_depth), dtype=np.float32)
    else:
        level = np.asarray(level, dtype=np.int64)
        if level.shape != cell.shape:
            raise ValueError("cell and level differ in shape")
        temperature = np.full((cell.size, n_obs), np.nan, dtype=np.float32)
        depth = np.zeros(cell.size, dtype=np.float32)
        for k in np.unique(level):
            if k < 0:
                continue
            rows = np.flatnonzero(level == k)
            temperature[rows] = series.level(k)[days][:, cell[rows]].T
            depth[rows] = series.depth[k]

    def held(values):
        values = np.asarray(values, dtype=np.float32)
        return np.broadcast_to(values[:, None], (values.size, n_obs))

    release_date = pd.Timestamp(datetime.combine(release_day, datetime.min.time())
                                + timedelta(hours=12))
    found, _ = classify.trajectory_diagnostics(
        held(series.lon[cell]), held(series.lat[cell]), held(depth),
        temperature, held(static["bathymetry"][cell]), sic, release_date)
    return found, np.isnan(temperature[:, 0])
