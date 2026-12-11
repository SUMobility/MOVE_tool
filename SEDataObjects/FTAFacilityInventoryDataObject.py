import pathlib
import csv
import io
import re
import time

import numpy as np
import pandas as pd
import geopandas as gpd
import pygris
import shapely
import folium
import osmnx as ox
from osmnx import _errors as OsmnxExceptions
import requests

from SEDataObjects.constants import GEODESIC_CRS
from SEDataObjects.utils import (
    basic_circle_marker,
    call_pygris_with_error_handling,
    safe_is_na,
)
from .SpatialDataObject import SpatialDataObject

CENSUS_BATCH_URL = "https://geocoding.geo.census.gov/geocoder/locations/addressbatch"
CENSUS_BATCH_LIMIT = 10_000
NOMINATIM_RETRY_STATUSES = {429, 500, 502, 503, 504}
NOMINATIM_MAX_ATTEMPTS = 4
PARKING_SEARCH_DISTANCE_METERS_ADDRESS = 80
PARKING_SEARCH_DISTANCE_METERS_LAT_LON = 40
LOCAL_CRS_DO_NOT_INCLUDE = 32611
OSM_SURFACE_PARKING_TYPES = ["surface", "carports"]
FTA_SURFACE_PARKING = "Surface Parking Lot"
FTA_PARKING_STRUCTURE = "Parking Structure"
PARKING_QUERY = {"amenity": ["parking"]}
PARKING_FILTER = {
    "Facility Type": [
        "Parking Structure",
        "Surface Parking Lot",
    ],
}
NTD_FIELDS = ["NTD ID", "Agency Name", "Facility Type", "Facility Name", "Notes"]


def _http_status_from_error(exc: Exception) -> int | None:
    """Extract the status code from an osmnx ResponseStatusCodeError message."""
    match = re.search(r"responded:?\s*(\d{3})", str(exc))
    return int(match.group(1)) if match else None


class FTAFacilityInventoryDataObject(SpatialDataObject):
    _gdf = gpd.GeoDataFrame
    name = "ntd_transit_agency_parking"

    def __init__(
        self,
        fta_path: (str | pathlib.Path),
        osm_cache_folder: (str | pathlib.Path),
        fta_sheet_name: (str | None) = None,
    ):
        self.fta_path = pathlib.Path(fta_path)
        self.osm_cache_folder = pathlib.Path(osm_cache_folder)
        self.sheet_name = fta_sheet_name

    # ------------------------------------------------------------------
    # Geocoding
    # ------------------------------------------------------------------

    def _census_batch_geocode(self, addresses: pd.DataFrame) -> pd.DataFrame:
        """
        Geocode US addresses with the Census batch API.

        One request handles up to 10,000 addresses, so the whole facility
        inventory costs a single call instead of one Nominatim request per
        address. Addresses that do not match are absent from the result. The
        returned frame is indexed by the labels of ``addresses`` (not by the
        string ids echoed by the API), so results can be reindexed onto the
        inventory frame directly.
        """
        columns = ["Latitude", "Longitude"]
        if addresses.empty:
            return pd.DataFrame(columns=columns, dtype=float)

        matches: dict = {}
        for start in range(0, len(addresses), CENSUS_BATCH_LIMIT):
            chunk = addresses.iloc[start:start + CENSUS_BATCH_LIMIT]
            labels = {str(label): label for label in chunk.index}
            for string_id, coordinates in self._census_batch_chunk(chunk).items():
                if string_id in labels:
                    matches[labels[string_id]] = coordinates

        return pd.DataFrame.from_dict(matches, orient="index", columns=columns)

    @staticmethod
    def _census_batch_chunk(chunk: pd.DataFrame) -> dict[str, tuple[float, float]]:
        payload = pd.DataFrame({
            "id": chunk.index.astype(str),
            "street": chunk["Street Address"].astype(str).str.strip(),
            "city": chunk["City"].astype(str).str.strip(),
            "state": chunk["State"].astype(str).str.strip(),
            "zip": (
                chunk["ZIP Code"].astype(str)
                .str.extract(r"(\d{5})", expand=False)
                .fillna("")
            ),
        })

        response = requests.post(
            CENSUS_BATCH_URL,
            files={
                "addressFile": (
                    "addresses.csv",
                    payload.to_csv(index=False, header=False).encode("utf-8"),
                    "text/csv",
                )
            },
            data={"benchmark": "Public_AR_Current"},
            timeout=180,
        )
        response.raise_for_status()

        parsed: dict[str, tuple[float, float]] = {}
        for row in csv.reader(io.StringIO(response.text)):
            if len(row) < 6:
                continue
            record_id, _input, match_status, _type, _matched, coords = row[:6]
            if match_status.strip() != "Match" or "," not in coords:
                continue
            lon, lat = coords.split(",", 1)
            parsed[record_id] = (float(lat), float(lon))
        return parsed

    @staticmethod
    def _nominatim_geocode(query_address: str) -> tuple[float, float] | None:
        """Geocode one address via Nominatim, retrying transient server errors."""
        for attempt in range(1, NOMINATIM_MAX_ATTEMPTS + 1):
            try:
                return ox.geocoder.geocode(query_address)
            except Exception as exc:
                status = _http_status_from_error(exc)
                if status not in NOMINATIM_RETRY_STATUSES:
                    print(f"WARN: geocoding failed for {query_address!r}: {exc}")
                    return None
                if attempt == NOMINATIM_MAX_ATTEMPTS:
                    print(
                        f"WARN: Nominatim still returning {status} for "
                        f"{query_address!r} after {attempt} attempts"
                    )
                    return None
                pause = 5 * 2 ** (attempt - 1)
                print(
                    f"INFO: Nominatim returned {status} for {query_address!r}; "
                    f"retrying in {pause}s"
                )
                time.sleep(pause)
        return None

    def _geocode_row(self, row: pd.Series) -> tuple[float, float] | None:
        """Build a single-line address query for one inventory row and geocode it."""
        def field(name: str) -> str:
            value = row.get(name)
            return "" if safe_is_na(value) else str(value).strip()

        street = field("Street Address")
        if not street:
            return None

        zip_match = re.search(r"(\d{5})", field("ZIP Code"))
        zip_code = zip_match.group(1) if zip_match else ""

        query = ", ".join(
            part for part in (street, field("City"), field("State"), "US", zip_code)
            if part
        )
        return self._nominatim_geocode(query)

    # ------------------------------------------------------------------
    # OSM parking lookup
    # ------------------------------------------------------------------

    def _parking_near(
        self,
        latitude: float,
        longitude: float,
        search_distance: int,
        not_filter: dict[str, str | list[str]] | None = None,
        keep_columns: list[str] | None = None,
    ):
        """Nearest-batch OSM parking features around one point, or (nan, nan)."""
        not_filter = not_filter or {}
        keep_columns = list(keep_columns or [])

        if safe_is_na(latitude) or safe_is_na(longitude):
            return np.nan, np.nan

        try:
            output = ox.features_from_point(
                (float(latitude), float(longitude)), PARKING_QUERY, dist=search_distance
            )
        except OsmnxExceptions.InsufficientResponseError:
            print(f"INFO: no parking features near ({latitude}, {longitude})")
            return np.nan, np.nan
        except Exception as exc:
            print(f"WARN: OSM parking query failed for ({latitude}, {longitude}): {exc}")
            return np.nan, np.nan

        for filter_column, excluded in not_filter.items():
            if filter_column not in output.columns:
                continue
            if isinstance(excluded, str):
                output = output.loc[output[filter_column] != excluded]
            elif isinstance(excluded, (list, tuple, set)):
                output = output.loc[~output[filter_column].isin(excluded)]
            else:
                raise TypeError("Filter values must be a string or a list of strings")

        if output.empty:
            print(f"INFO: no parking spaces left for ({latitude}, {longitude})")
            return np.nan, np.nan

        # Present every requested column, even when OSM did not tag it, so the
        # downstream explode sees one consistent schema. Building the missing
        # columns explicitly avoids the sorted/set-differenced column list that
        # np.setxor1d produced.
        output = output.copy()
        for column_name in keep_columns:
            if column_name not in output.columns:
                output[column_name] = np.nan

        return output.geometry, output[keep_columns].copy()

    # ------------------------------------------------------------------
    # Load pipeline
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_gdf() -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame(
            columns=[*NTD_FIELDS, "geometry"],
            geometry="geometry",
            crs=GEODESIC_CRS,
        )

    def load_data(
        self,
        load_area: (shapely.MultiPolygon | shapely.Polygon),
        load_area_crs: int
    ) -> None:
        old_cache_path = ox.settings.cache_folder
        ox.settings.cache_folder = self.osm_cache_folder
        try:
            self._load_data(load_area, load_area_crs)
        finally:
            ox.settings.cache_folder = old_cache_path

    def _read_inventory(
        self,
        load_area: (shapely.MultiPolygon | shapely.Polygon),
        load_area_crs: int,
    ) -> pd.DataFrame:
        if self.sheet_name:
            df_inventory = pd.read_excel(self.fta_path, sheet_name=self.sheet_name)
        else:
            df_inventory = pd.read_excel(self.fta_path)

        for column_name, allowed in PARKING_FILTER.items():
            if column_name not in df_inventory.columns:
                raise KeyError(
                    f"FTA inventory is missing the expected column {column_name!r}"
                )
            values = df_inventory[column_name].astype("string").str.strip()
            df_inventory = df_inventory.loc[values.isin(allowed)].copy()

        # The state lookup is geographic; the load area is in load_area_crs.
        # Comparing them without reprojecting silently yields no intersection.
        gdf_states = call_pygris_with_error_handling(
            pygris.states, cb=False, year=2023, cache=True
        )
        gdf_states = gdf_states.to_crs(load_area_crs)
        relevant_states = gdf_states.loc[gdf_states.intersects(load_area), "STUSPS"]

        df_inventory = df_inventory.loc[
            df_inventory["State"].isin(relevant_states)
        ]
        return df_inventory.reset_index(drop=True)

    def _load_data(
        self,
        load_area: (shapely.MultiPolygon | shapely.Polygon),
        load_area_crs: int,
    ) -> None:
        df_inventory = self._read_inventory(load_area, load_area_crs)
        if df_inventory.empty:
            print("INFO: no FTA parking facilities in the relevant states")
            self._gdf = self._empty_gdf()
            self._set_is_loaded()
            return

        # Rows with no coordinates must be geocoded before any spatial filter,
        # otherwise a point-in-polygon test discards them before they are filled.
        needs_geocode = df_inventory["Latitude"].isna() | df_inventory["Longitude"].isna()
        df_inventory_no_lat_lon = df_inventory.loc[needs_geocode].copy()

        # Census batch API first: one request for the whole inventory, and no
        # per-address rate limit to trip over.
        census_results = self._census_batch_geocode(df_inventory_no_lat_lon)
        print(
            f"INFO: Census batch geocoder matched "
            f"{len(census_results)}/{len(df_inventory_no_lat_lon)} addresses"
        )

        # Fall back to Nominatim only for the addresses Census could not match
        unmatched = df_inventory_no_lat_lon.index.difference(census_results.index)
        nominatim_results = {}
        for record_id in unmatched:
            coordinates = self._geocode_row(df_inventory_no_lat_lon.loc[record_id])
            if coordinates is not None:
                nominatim_results[record_id] = coordinates

        if nominatim_results:
            print(
                f"INFO: Nominatim recovered {len(nominatim_results)} of "
                f"{len(unmatched)} unmatched addresses"
            )
            census_results = pd.concat([
                census_results,
                pd.DataFrame.from_dict(
                    nominatim_results,
                    orient="index",
                    columns=["Latitude", "Longitude"],
                ),
            ])
            census_results = census_results.loc[
                ~census_results.index.duplicated(keep="first")
            ]

        # Column-aligned fill: geocoded coordinates replace missing ones, and
        # from_address records which facilities were located by address.
        df_inventory["filled_latitude"] = df_inventory["Latitude"]
        df_inventory["filled_longitude"] = df_inventory["Longitude"]
        had_coordinates = (
            df_inventory["filled_latitude"].notna()
            & df_inventory["filled_longitude"].notna()
        )

        geocoded = census_results.reindex(df_inventory.index)
        df_inventory["filled_latitude"] = df_inventory["filled_latitude"].fillna(
            geocoded["Latitude"]
        )
        df_inventory["filled_longitude"] = df_inventory["filled_longitude"].fillna(
            geocoded["Longitude"]
        )
        df_inventory["from_address"] = (
            ~had_coordinates & df_inventory["filled_latitude"].notna()
        )

        missing = (
            df_inventory["filled_latitude"].isna()
            | df_inventory["filled_longitude"].isna()
        )
        if missing.any():
            print(
                f"WARN: {int(missing.sum())} facilities could not be geocoded "
                "and were dropped"
            )

        points = gpd.GeoSeries(
            gpd.points_from_xy(
                df_inventory["filled_longitude"], df_inventory["filled_latitude"]
            ),
            crs=GEODESIC_CRS,
            index=df_inventory.index,
        ).to_crs(load_area_crs)
        df_inventory = df_inventory.loc[
            points.within(load_area).fillna(False) & ~missing
        ].copy()

        if df_inventory.empty:
            print("INFO: no FTA parking facilities fall inside the load area")
            self._gdf = self._empty_gdf()
            self._set_is_loaded()
            return

        # Get data about parking from OSM
        parking_response = pd.Series(
            zip(
                df_inventory["filled_latitude"],
                df_inventory["filled_longitude"],
                df_inventory["from_address"].astype(bool),
            ),
            index=df_inventory.index,
        ).map(
            lambda x: self._parking_near(
                latitude=x[0],
                longitude=x[1],
                search_distance=(
                    PARKING_SEARCH_DISTANCE_METERS_ADDRESS
                    if x[2]
                    else PARKING_SEARCH_DISTANCE_METERS_LAT_LON
                ),
                not_filter={"access": ["private"]},
                keep_columns=["parking"],
            )
        ).dropna()

        # Convert the result into a dataframe with one entry per OSM parking response
        df_inventory["parking_geometry"] = parking_response.map(lambda x: x[0])
        df_inventory["parking_type"] = parking_response.map(
            lambda x: [] if not isinstance(x[1], pd.DataFrame) else list(x[1]["parking"])
        )

        df_inventory_exploded = df_inventory.explode(
            ["parking_geometry", "parking_type"]
        ).reset_index(
            names=["original_index"]
        )
        # Filter rows so that the parking type returned by OSM matches the FTA parking type
        df_inventory_exploded = df_inventory_exploded.loc[
            (
                (df_inventory_exploded["parking_type"].map(
                    lambda osm_parking_value: (
                        FTA_SURFACE_PARKING
                        if osm_parking_value in OSM_SURFACE_PARKING_TYPES
                        else FTA_PARKING_STRUCTURE
                    )
                ) == df_inventory_exploded["Facility Type"])
            ) | (
                df_inventory_exploded["parking_type"].isna()
            )
        ]

        # Get a GDF of each parking geometry
        gdf_all_spaces_with_geometry = gpd.GeoDataFrame(
            df_inventory_exploded.dropna(subset=["parking_geometry"]).rename(
                columns={"parking_geometry": "geometry"}
            ),
            crs=GEODESIC_CRS,
        ).to_crs(LOCAL_CRS_DO_NOT_INCLUDE)

        if gdf_all_spaces_with_geometry.empty:
            gdf_inventory_geodesic = gpd.GeoDataFrame(
                columns=[*NTD_FIELDS, "geometry"],
                geometry="geometry",
                crs=GEODESIC_CRS,
            )
        else:
            # Get a Geoseries of each given or geocoded lat/lon
            all_points_projected = gpd.GeoSeries(
                gpd.points_from_xy(
                    df_inventory_exploded["filled_longitude"],
                    df_inventory_exploded["filled_latitude"],
                    crs=GEODESIC_CRS,
                ).to_crs(LOCAL_CRS_DO_NOT_INCLUDE),
                index=df_inventory_exploded.index,
            )
            # Filter the GDF for only the closest points (or the only point if there is only one response)
            gdf_all_spaces_with_geometry["distance_to_point"] = (
                gdf_all_spaces_with_geometry.geometry.distance(all_points_projected)
            )
            gdf_inventory_projected = gdf_all_spaces_with_geometry.sort_values(
                ["original_index", "distance_to_point"], ascending=True
            ).groupby("original_index", sort=False).first()
            # groupby().first() keeps the CRS, so this is only a fallback for
            # the case where a future geopandas release drops it
            if gdf_inventory_projected.crs is None:
                gdf_inventory_projected = gdf_inventory_projected.set_crs(
                    LOCAL_CRS_DO_NOT_INCLUDE
                )
            gdf_inventory_geodesic = gdf_inventory_projected.to_crs(GEODESIC_CRS)

        # Add points to geometry where OSM polygons cannot be found
        df_spaces_no_geometry = df_inventory_exploded.loc[
            df_inventory_exploded["parking_geometry"].isna()
        ]
        gdf_spaces_points = gpd.GeoDataFrame(
            df_spaces_no_geometry,
            geometry=gpd.points_from_xy(
                df_spaces_no_geometry["filled_longitude"],
                df_spaces_no_geometry["filled_latitude"],
            ),
            crs=GEODESIC_CRS,
        )

        gdf_inventory_combined = pd.concat(
            [gdf_inventory_geodesic, gdf_spaces_points], ignore_index=True
        )

        # Both sides must be in load_area_crs before the containment test: the
        # combined frame is geodesic, and comparing geodesic coordinates to a
        # projected polygon matches nothing.
        in_area = gdf_inventory_combined.to_crs(load_area_crs).within(load_area)
        gdf_inventory_combined = (
            gdf_inventory_combined.loc[in_area.fillna(False)]
            .dropna(subset=["geometry"])
            .copy()
        )

        if gdf_inventory_combined.empty:
            print("INFO: no FTA parking facilities fall inside the load area")
            self._gdf = self._empty_gdf()
            self._set_is_loaded()
            return

        self._gdf = gpd.GeoDataFrame(
            gdf_inventory_combined[NTD_FIELDS].copy(),
            geometry=gdf_inventory_combined.geometry,
            crs=GEODESIC_CRS,
        )
        self._set_is_loaded()

    def get_folium_plot(self) -> folium.GeoJson:
        fta_popup = folium.GeoJsonPopup(
            fields=list(np.intersect1d(
                NTD_FIELDS,
                self._gdf.columns
            ))
        )
        light_blue_color = "#12aae6"
        fta_geojson = folium.GeoJson(
            self._gdf,
            marker=basic_circle_marker(light_blue_color),
            style_function=lambda _: {"radius": 6, "fillcolor": light_blue_color},
            popup=fta_popup
        )
        return fta_geojson
