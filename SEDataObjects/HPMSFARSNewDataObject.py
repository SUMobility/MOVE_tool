from __future__ import annotations

import difflib
import pathlib
from typing import Any, Sequence

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPolygon, Polygon


from SEDataObjects import SpatialDataObject
from SEDataObjects.utils import basic_circle_marker


class HPMSFARSNewDataObject(SpatialDataObject):
    """
    Match FARS fatal non-motorist crashes to HPMS road segments and
    calculate fatalities per 100 million motor-vehicle miles traveled.

    The HPMS geodatabase schema varies by release. Configure ``aadt_column``
    and, when needed, ``segment_id_column`` to match the downloaded layer.
    FARS points must already be loaded in ``fars_data_object``.
    """

    _gdf = gpd.GeoDataFrame
    name = "hpms_normalized_fars_crashes"
    _AADT_CANDIDATES = ("AADT", "AADT_TOTAL", "TOTAL_AADT")

    @staticmethod
    def _resolve_column(
        columns,
        requested: str | None,
        candidates: Sequence[str],
        label: str,
    ) -> str:
        """
        Return the actual column name matching ``requested`` case-insensitively.

        Geodatabase and shapefile releases disagree on casing (``AADT`` vs
        ``aadt``), but their schemas also contain lookalikes such as
        ``AADT_SINGLE_UNIT``, so the comparison is an exact casefolded match
        rather than a substring search.
        """
        by_folded: dict[str, list] = {}
        for column in columns:
            by_folded.setdefault(str(column).strip().casefold(), []).append(column)

        if requested is not None:
            matches = by_folded.get(str(requested).strip().casefold(), [])
            if len(matches) == 1:
                return str(matches[0])
            if len(matches) > 1:
                raise KeyError(
                    f"{label} {requested!r} is ambiguous: the layer has "
                    f"{matches}. Pass one of those exact names."
                )
            close = difflib.get_close_matches(
                str(requested).strip().casefold(),
                list(by_folded),
                n=5,
                cutoff=0.6,
            )
            raise KeyError(
                f"{label} {requested!r} was not found (case-insensitive). "
                f"Available columns: {list(columns)}"
                + (f". Did you mean {close}?" if close else "")
            )

        for candidate in candidates:
            matches = by_folded.get(candidate.strip().casefold(), [])
            if len(matches) == 1:
                return str(matches[0])

        raise KeyError(
            f"Could not detect a {label} among {list(candidates)}. "
            f"Available columns: {list(columns)}"
        )

    def __init__(
        self,
        hpms_path: str | pathlib.Path,
        fars_data_object: SpatialDataObject,
        *,
        hpms_layer: str | None = None,
        aadt_column: str = "AADT",
        segment_id_column: str | None = None,
        analysis_crs: int | str,
        search_distance_meters: float = 100.0,
        days_per_year: int = 365,
        rate_multiplier: float = 100_000_000.0,
    ) -> None:
        self._loaded = False
        self._gdf = gpd.GeoDataFrame()
        self.hpms_path = pathlib.Path(hpms_path)
        self.fars_data_object = fars_data_object
        self.hpms_layer = hpms_layer
        self.aadt_column = aadt_column
        self.segment_id_column = segment_id_column
        self.analysis_crs = analysis_crs
        self.search_distance_meters = float(search_distance_meters)
        self.days_per_year = int(days_per_year)
        self.rate_multiplier = float(rate_multiplier)
        self._segments = gpd.GeoDataFrame()

    def load_data(
        self,
        load_area: MultiPolygon | Polygon,
        load_area_crs: int | str,
    ) -> None:
        if load_area is None or load_area.is_empty:
            raise ValueError("load_area must be a non-empty geometry.")

        if not self.fars_data_object.get_is_loaded():
            raise RuntimeError(
                "The FARS data object must be loaded before HPMSFARSDataObject."
            )

        if not self.hpms_path.exists():
            raise FileNotFoundError(
                f"HPMS geodatabase was not found: {self.hpms_path}"
            )

        hpms = gpd.read_file(
            self.hpms_path,
            layer=self.hpms_layer,
        )

        if hpms.empty:
            self._set_empty_gdf()
            self._set_is_loaded()
            return

        if hpms.crs is None:
            raise ValueError("The HPMS layer does not define a CRS.")

        # Resolve the requested names against the layer's actual casing, then
        # persist the resolved string so later code and re-runs use it directly.
        self.aadt_column = self._resolve_column(
            hpms.columns,
            self.aadt_column,
            self._AADT_CANDIDATES,
            "HPMS AADT column",
        )
        print(f"INFO: HPMS AADT column resolved to {self.aadt_column!r}")

        if self.segment_id_column is not None:
            self.segment_id_column = self._resolve_column(
                hpms.columns,
                self.segment_id_column,
                ("ROUTE_ID", "SEGMENT_ID", "OBJECTID"),
                "HPMS segment ID column",
            )
            print(
                f"INFO: HPMS segment ID column resolved to "
                f"{self.segment_id_column!r}"
            )

        hpms = hpms.loc[
            hpms.geometry.notna()
            & ~hpms.geometry.is_empty
            & hpms.geometry.geom_type.isin(
                ["LineString", "MultiLineString"]
            )
        ].copy()

        area = gpd.GeoSeries(
            [load_area],
            crs=load_area_crs,
        ).to_crs(hpms.crs).iloc[0]
        hpms = hpms.loc[hpms.geometry.intersects(area)].copy()

        if hpms.empty:
            self._set_empty_gdf()
            self._set_is_loaded()
            return

        hpms = hpms.to_crs(self.analysis_crs)
        hpms["AADT"] = pd.to_numeric(
            hpms[self.aadt_column],
            errors="coerce",
        )
        hpms = hpms.loc[hpms["AADT"].gt(0)].copy()
        hpms["segment_length_miles"] = (
            hpms.geometry.length / 1609.344
        )
        hpms["annual_vehicle_miles"] = (
            hpms["AADT"]
            * hpms["segment_length_miles"]
            * self.days_per_year
        )

        if self.segment_id_column is None:
            hpms["hpms_segment_id"] = np.arange(len(hpms))
        else:
            hpms["hpms_segment_id"] = hpms[self.segment_id_column].astype(str)
        
        self._segments = hpms[
            ["hpms_segment_id", "AADT", "geometry"]
        ].copy()
        
        fars = self.fars_data_object.gdf.copy()
        if fars.empty:
            self._set_empty_gdf()
            self._set_is_loaded()
            return

        fars = fars.loc[
            fars.geometry.notna() & ~fars.geometry.is_empty
        ].to_crs(self.analysis_crs)

        hpms_match_fields = [
            "hpms_segment_id",
            "AADT",
            "segment_length_miles",
            "annual_vehicle_miles",
            "geometry",
        ]
        matched = gpd.sjoin_nearest(
            fars,
            hpms[hpms_match_fields],
            how="inner",
            max_distance=self.search_distance_meters,
            distance_col="hpms_match_distance_m",
        )

        if matched.empty:
            self._set_empty_gdf()
            self._set_is_loaded()
            return

        # A crash can match multiple HPMS segments when segments are
        # equidistant from the crash point. Keep only the closest match for
        # each crash so its fatalities are not counted more than once.
        crash_key_columns = [
            column
            for column in ("ST_CASE", "CASE_YEAR", "YEAR")
            if column in matched.columns
        ]
        if crash_key_columns:
            matched = (
                matched.sort_values("hpms_match_distance_m")
                .drop_duplicates(
                    subset=crash_key_columns,
                    keep="first",
                )
                .copy()
            )

        fatality_column = self._find_fatality_column(matched)
        matched["nonmotorist_fatalities"] = pd.to_numeric(
            matched[fatality_column],
            errors="coerce",
        ).fillna(0.0)

        segment_totals = (
            matched.groupby("hpms_segment_id", dropna=False)
            .agg(
                segment_nonmotorist_fatalities=(
                    "nonmotorist_fatalities",
                    "sum",
                ),
                segment_annual_vehicle_miles=(
                    "annual_vehicle_miles",
                    "first",
                ),
            )
        )
        segment_totals["fatalities_per_100m_vmt"] = (
            segment_totals["segment_nonmotorist_fatalities"]
            / segment_totals["segment_annual_vehicle_miles"]
            * self.rate_multiplier
        )

        matched = matched.join(
            segment_totals,
            on="hpms_segment_id",
        )
        matched = matched.to_crs("EPSG:4326")
        matched["crash_rate_basis"] = (
            "Non-motorist fatalities per 100 million annual "
            "motor-vehicle miles"
        )
        self._gdf = gpd.GeoDataFrame(
            matched,
            geometry="geometry",
            crs="EPSG:4326",
        )
        self._set_is_loaded()

    def get_folium_plot(self) -> folium.GeoJson:
        fields = [
            field
            for field in [
                "ST_CASE",
                "YEAR",
                "CASE_YEAR",
                "nonmotorist_fatalities",
                "segment_nonmotorist_fatalities",
                "AADT",
                "segment_length_miles",
                "fatalities_per_100m_vmt",
                "hpms_match_distance_m",
            ]
            if field in self._gdf.columns
        ]
        aliases = [
            field.replace("_", " ").title()
            for field in fields
        ]

        return folium.GeoJson(
            self._gdf[fields + ["geometry"]],
            name="HPMS-Normalized FARS Fatalities",
            marker=basic_circle_marker(
                "#7f0000",
                radius=6,
                fillOpacity=0.9,
            ),
            tooltip=folium.GeoJsonTooltip(
                fields=fields,
                aliases=aliases,
                localize=True,
                sticky=False,
                labels=True,
            ),
            popup=folium.GeoJsonPopup(
                fields=fields,
                aliases=aliases,
                localize=True,
                labels=True,
            ),
        )

    @staticmethod
    def _find_fatality_column(gdf: gpd.GeoDataFrame) -> str:
        for column in (
            "NONMOTORIST_FATALITIES",
            "nonmotorist_fatalities",
            "FATALS",
        ):
            if column in gdf.columns:
                return column
        raise KeyError(
            "FARS data must contain NONMOTORIST_FATALITIES, "
            "nonmotorist_fatalities, or FATALS."
        )

    def _set_empty_gdf(self) -> None:
        self._gdf = gpd.GeoDataFrame(
            columns=[
                "hpms_segment_id",
                "AADT",
                "segment_length_miles",
                "annual_vehicle_miles",
                "nonmotorist_fatalities",
                "fatalities_per_100m_vmt",
                "geometry",
            ],
            geometry="geometry",
            crs="EPSG:4326",
        )
    @property
    def segments(self) -> gpd.GeoDataFrame:
        return self._segments
    def exposure_by_polygon(
        self,
        polygons: gpd.GeoDataFrame,
        polygon_id_column: str = "GEOID",
    ) -> pd.Series:
        """Annual VMT per polygon, with each segment clipped to the polygon
        and VMT prorated by the clipped length."""
        if self._segments.empty:
            return pd.Series(dtype=float, name="HPMS Annual Vehicle Miles")

        polys = polygons[[polygon_id_column, "geometry"]].to_crs(
            self.analysis_crs
        )
        pieces = gpd.overlay(
            self._segments,
            polys,
            how="intersection",
            keep_geom_type=True,
        )
        pieces["clipped_length_miles"] = pieces.geometry.length / 1609.344
        pieces["annual_vehicle_miles"] = (
            pieces["AADT"]
            * pieces["clipped_length_miles"]
            * self.days_per_year
        )
        return (
            pieces.groupby(polygon_id_column)["annual_vehicle_miles"]
            .sum()
            .rename("HPMS Annual Vehicle Miles")
        )