import time
import warnings
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd

from SEDataObjects.BaseLayer.constants import SMART_LOCATION_COLUMNS, SMART_LOCATION_JOB_ACCESSIBILITY_COLUMN
from SEDataObjects.constants import GEODESIC_CRS
from SEDataObjects.utils import overlap_and_weight_values
from .utils import split_county_fips


TRANSIT_JOIN_KEYS = ("GEOID10", "GEOID20", "GEOID", "BLKGRPCE")
TRANSIT_TABULAR_SUFFIXES = {".csv", ".txt", ".tsv"}


class SmartLocationWrapper:
    def __init__(self, smartlocation_path: str, local_crs: int, smartlocation_transit_path: str = None) -> None:
        self.smartlocation_path = smartlocation_path
        self.local_crs = local_crs
        self.smartlocation_transit_path = smartlocation_transit_path
        self.loaded_county_fips = []

    def load_data(
        self,
        gdf_bgs_current: gpd.GeoDataFrame,
        county_fips: Iterable[str]
    ):
        # Check that a block group dataframe for the region has been passed
        if gdf_bgs_current is None:
            raise RuntimeError("Need to pass block group GDF")

        # Materialise once: county_fips is used again by _set_is_loaded, so a
        # generator would be exhausted by the time we get there.
        county_fips = list(county_fips)
        if not county_fips:
            raise RuntimeError("Need to pass at least one county fips code")

        state_fips, county_only_fips = split_county_fips(county_fips)

        # Match on the full 5-digit county key rather than on STATEFP and
        # COUNTYFP independently: COUNTYFP alone is only unique within a state.
        bg_county_fips = (
            self._fips_series(gdf_bgs_current["STATEFP"], 2)
            + self._fips_series(gdf_bgs_current["COUNTYFP"], 3)
        )
        gdf_bgs_current_filtered = gdf_bgs_current.loc[
            bg_county_fips.isin(county_fips)
        ].to_crs(
            self.local_crs
        )
        if gdf_bgs_current_filtered.empty:
            raise RuntimeError(f"No block groups found for county fips: {county_fips}")

        # Get the smart location gdf. Note that the Smart Location geometry is 2018 Block Groups
        gdf_smartlocation = self._read_masked(
            self.smartlocation_path, gdf_bgs_current_filtered
        ).to_crs(self.local_crs)
        if gdf_smartlocation.empty:
            raise RuntimeError(f"No Smart Location features found for county fips: {county_fips}")

        union = (
            gdf_bgs_current_filtered.union_all()
            if hasattr(gdf_bgs_current_filtered, "union_all")
            else gdf_bgs_current_filtered.unary_union
        )
        gdf_smartlocation = gdf_smartlocation.loc[gdf_smartlocation.intersects(union)]

        # The transit fields in SMART_LOCATION_COLUMNS live in the separate
        # transit product, not in the main Smart Location file.
        missing_columns = [c for c in SMART_LOCATION_COLUMNS if c not in gdf_smartlocation.columns]
        if missing_columns:
            gdf_smartlocation = self._join_transit(gdf_smartlocation, missing_columns)

        still_missing = [c for c in SMART_LOCATION_COLUMNS if c not in gdf_smartlocation.columns]
        if still_missing:
            raise KeyError(
                f"Columns absent from both the Smart Location file and the transit file: {still_missing}"
            )

        gdf_inferred_values_geographic = overlap_and_weight_values(
            gdf_keep_geometry=gdf_bgs_current_filtered,
            gdf_keep_data=gdf_smartlocation,
            keep_columns=SMART_LOCATION_COLUMNS,
            local_crs=self.local_crs
        )

        # Coerce, then replace negative sentinel values with NaN. Non-numeric
        # columns become NaN instead of raising inside a lambda.
        keep_columns = list(SMART_LOCATION_COLUMNS)
        numeric_block = gdf_inferred_values_geographic[keep_columns].apply(pd.to_numeric, errors="coerce")
        gdf_inferred_values_geographic[keep_columns] = numeric_block.mask(numeric_block < 0)

        # Save the results
        self.gdf = gdf_inferred_values_geographic.to_crs(GEODESIC_CRS).copy()
        self._set_is_loaded(county_fips)

    def get_is_loaded(self, county_fips: Iterable[str]) -> bool:
        for i in county_fips:
            if i not in self.loaded_county_fips:
                return False

        return True

    def _set_is_loaded(self, county_fips: Iterable[str]) -> None:
        self.loaded_county_fips = list(county_fips)

    def _read_masked(self, path: str, mask_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        # The mask is applied by the I/O engine in the file's own CRS, so it
        # must be reprojected to match before being passed in.
        try:
            file_crs = gpd.read_file(path, rows=0).crs
        except Exception:
            file_crs = None
        if file_crs is not None and mask_gdf.crs is not None and file_crs != mask_gdf.crs:
            mask_gdf = mask_gdf.to_crs(file_crs)
        return gpd.read_file(path, mask=mask_gdf)

    def _join_transit(
        self,
        gdf_sld: gpd.GeoDataFrame,
        missing_columns: Iterable[str]
    ) -> gpd.GeoDataFrame:
        if not self.smartlocation_transit_path:
            return gdf_sld

        path = Path(self.smartlocation_transit_path)
        if not path.exists():
            raise FileNotFoundError(f"transit file not found: {path}")

        transit = self._read_transit(path)

        key = next(
            (k for k in TRANSIT_JOIN_KEYS if k in gdf_sld.columns and k in transit.columns),
            None
        )
        if key is None:
            raise KeyError(
                "No shared block group key between the Smart Location file and the transit file. "
                f"Smart Location columns (sample): {list(gdf_sld.columns)[:15]}. "
                f"Transit columns (sample): {list(transit.columns)[:15]}"
            )

        available = [c for c in missing_columns if c in transit.columns]
        if not available:
            raise KeyError(
                f"Transit file contains none of the required columns: {list(missing_columns)}. "
                f"Transit columns: {list(transit.columns)}"
            )

        gdf_sld = gdf_sld.copy()
        gdf_sld[key] = self._fips_series(gdf_sld[key], 12)

        transit = transit.copy()
        transit[key] = self._fips_series(transit[key], 12)
        transit = transit[[key] + available].drop_duplicates(subset=[key])

        out = gdf_sld.merge(transit, on=key, how="left", validate="m:1")

        match_rate = out[available].notna().any(axis=1).mean() if len(out) else 0.0
        if match_rate < 0.99:
            warnings.warn(
                f"Transit join on {key!r} matched {match_rate:.1%} of {len(out)} rows. "
                "Check for a vintage mismatch (GEOID10 vs GEOID20) or missing metro coverage.",
                RuntimeWarning
            )

        return out

    def _read_transit(self, path: Path):
        suffix = path.suffix.lower()
        try:
            if suffix in TRANSIT_TABULAR_SUFFIXES:
                sep = "\t" if suffix == ".tsv" else ","
                return pd.read_csv(path, sep=sep, dtype=str)
            if suffix in {".xlsx", ".xls"}:
                return pd.read_excel(path, dtype=str)
            if suffix == ".gdb":
                # EPA geodatabases ship extra cartographic layers (ZoomInMessage),
                # so name the data layer rather than accepting whichever is first.
                from pyogrio import list_layers

                layers = [str(row[0]) for row in list_layers(path)]
                if "CBG_Trans45" in layers:
                    layer = "CBG_Trans45"
                else:
                    data_layers = [l for l in layers if "zoomin" not in l.lower()]
                    layer = data_layers[0] if data_layers else layers[0]
                return gpd.read_file(path, layer=layer)
            return gpd.read_file(path)
        except Exception:
            if suffix == ".gdb" or path.is_dir():
                raise
            return pd.read_csv(path, dtype=str)

    @staticmethod
    def _fips_series(series: pd.Series, width: int) -> pd.Series:
        return (
            series.astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(width)
        )
