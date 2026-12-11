import pathlib
import time
from typing import Callable, Iterable

import folium
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
from pandas.core.api import Series as Series
import shapely
from shapely import MultiPolygon, Polygon

from SEDataObjects.constants import GEODESIC_CRS
from SEDataObjects.utils import (
    basic_circle_marker,
    filter_two_corresponding_arrays,
    small_geodesic_polygons_to_points,
    transform_shapely_geometry,
)

from .SpatialDataObject import SpatialDataObject

BIKE_PARKING_FIELDS = ["bicycle_parking", "capacity", "covered"]
BIKE_PARKING_ALIASES = ["Facility Type", "Capacity", "Covered?"]

# Overpass rejects request bodies over 1 MiB with HTTP 413. OSMnx repeats the
# whole polygon coordinate string once per tag value per element type, so a
# vertex-dense boundary overflows that limit even with a single tag. These
# constants drive the fallback to bounding-box queries.
OVERPASS_MAX_QUERY_BYTES = 900_000
BYTES_PER_POLYGON_VERTEX = 24
QUERY_COMPONENT_OVERHEAD = 64
MAX_QUERY_CELLS = 6
MIN_BBOX_FILL_FOR_SINGLE_QUERY = 0.25
TILE_REQUEST_PAUSE_SECONDS = 1.5


def _count_query_components(tags) -> int:
    """Number of Overpass statements OSMnx generates for a tag specification."""
    tag_values = 0

    def _count(value):
        if isinstance(value, dict):
            return sum(_count(v) for v in value.values())
        if isinstance(value, (list, tuple, set)):
            return max(len(value), 1)
        return 1

    for value in tags.values():
        tag_values += _count(value)
    # One statement per element type: node, way, relation.
    return 3 * tag_values


def _grid_boxes(bounds, cells: int) -> Iterable[tuple[float, float, float, float]]:
    minx, miny, maxx, maxy = bounds
    xs = np.linspace(minx, maxx, cells + 1)
    ys = np.linspace(miny, maxy, cells + 1)
    for i in range(cells):
        for j in range(cells):
            yield (float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1]))


class OSMBikeParkingDataObject(SpatialDataObject):
    _gdf = gpd.GeoDataFrame
    name = "osm_bike_parking"

    def __init__(
        self,
        cache_path: (str | pathlib.Path),
        tags,
        max_point_size: int = 100,
    ):
        self.cache_path = cache_path
        self.tags = tags
        self.max_point_size = max_point_size

    def load_data(
        self,
        load_area: (MultiPolygon | Polygon),
        load_area_crs: int
    ) -> None:
        old_cache_path = ox.settings.cache_folder
        if self.cache_path is not None:
            ox.settings.cache_folder = self.cache_path
        try:
            load_area_geom = transform_shapely_geometry(load_area_crs, GEODESIC_CRS, load_area)
            if load_area_geom is None or load_area_geom.is_empty:
                print("INFO: load area is empty; no OSM query issued")
                self._set_empty_gdf()
                self._set_is_loaded()
                return

            gdf_osm_result = self._fetch_osm_features(load_area_geom)
            if gdf_osm_result is None or gdf_osm_result.empty:
                print("INFO: no OSM bike parking features found in the load area")
                self._set_empty_gdf()
                self._set_is_loaded()
                return

            gdf_osm_result = gdf_osm_result.copy()
            gdf_osm_result.geometry = gdf_osm_result.geometry.map(
                lambda geom: small_geodesic_polygons_to_points(geom, self.max_point_size)
            )
            keep = np.intersect1d(BIKE_PARKING_FIELDS, gdf_osm_result.columns)
            self._gdf = gpd.GeoDataFrame(
                gdf_osm_result[keep],
                geometry=gdf_osm_result.geometry,
            )
            print(f"Loaded {len(self._gdf)} OSM bike parking features")
            self._set_is_loaded()
        finally:
            ox.settings.cache_folder = old_cache_path

    def get_folium_plot(self):
        fields, aliases = filter_two_corresponding_arrays(
            self._gdf.columns,
            BIKE_PARKING_FIELDS,
            BIKE_PARKING_ALIASES,
        )
        osm_popup = folium.GeoJsonPopup(
            fields=fields,
            aliases=aliases,
            localize=True,
            labels=True,
        )
        osm_geojson = folium.GeoJson(
            self._gdf,
            marker=basic_circle_marker("red"),
            style_function=lambda _: {
                "fillColor": "red",
                "color": "red",
            },
            popup=osm_popup,
        )
        return osm_geojson

    def _set_empty_gdf(self) -> None:
        self._gdf = gpd.GeoDataFrame(
            columns=[*BIKE_PARKING_FIELDS, "geometry"],
            geometry="geometry",
            crs=GEODESIC_CRS,
        )

    # ------------------------------------------------------------------
    # Overpass retrieval
    # ------------------------------------------------------------------

    def _fetch_osm_features(self, load_area_geom) -> gpd.GeoDataFrame | None:
        """
        Retrieve OSM bike parking without exceeding the Overpass request limit.

        A polygon query is attempted first so results keep exact-boundary
        semantics. When the geometry is vertex-dense enough that the request
        body would exceed the server's 1 MiB limit, or when the polygon query
        fails anyway, retrieval falls back to bounding boxes and removes
        out-of-area features locally.
        """
        estimated = self._estimate_query_bytes(load_area_geom)
        if estimated <= OVERPASS_MAX_QUERY_BYTES:
            try:
                return ox.features_from_polygon(load_area_geom, self.tags)
            except Exception as exc:
                print(
                    f"INFO: polygon query failed ({type(exc).__name__}: {exc}); "
                    "retrying with bounding-box queries"
                )
        else:
            print(
                "INFO: polygon query would exceed the Overpass request-size limit "
                f"({estimated:,} bytes estimated); using bounding-box queries"
            )

        return self._fetch_from_bbox(load_area_geom)

    def _estimate_query_bytes(self, load_area_geom) -> int:
        polygons = list(getattr(load_area_geom, "geoms", [load_area_geom]))
        vertices = 0
        for polygon in polygons:
            exterior = getattr(polygon, "exterior", None)
            if exterior is not None:
                vertices += len(exterior.coords)
        vertices = max(vertices, 1)
        return _count_query_components(self.tags) * (
            vertices * BYTES_PER_POLYGON_VERTEX + QUERY_COMPONENT_OVERHEAD
        )

    def _fetch_from_bbox(self, load_area_geom) -> gpd.GeoDataFrame | None:
        minx, miny, maxx, maxy = load_area_geom.bounds
        bbox_area = (maxx - minx) * (maxy - miny)

        fill_ratio = 0.0
        if bbox_area > 0:
            fill_ratio = float(load_area_geom.area) / bbox_area

        if fill_ratio >= MIN_BBOX_FILL_FOR_SINGLE_QUERY:
            cells = 1
        else:
            cells = int(np.clip(
                np.ceil(np.sqrt(MIN_BBOX_FILL_FOR_SINGLE_QUERY / max(fill_ratio, 1e-9))),
                2,
                MAX_QUERY_CELLS,
            ))

        boxes = list(_grid_boxes((minx, miny, maxx, maxy), cells))
        frames = []
        errors = []

        for position, bbox in enumerate(boxes):
            if position:
                time.sleep(TILE_REQUEST_PAUSE_SECONDS)
            try:
                frame = self._query_bbox(bbox)
            except Exception as exc:
                errors.append(exc)
                print(f"WARN: OSM query failed for bbox {bbox}: {exc}")
                continue
            if frame is not None and not frame.empty:
                frames.append(frame)

        if not frames:
            if errors:
                raise RuntimeError(
                    f"All {len(boxes)} OSM requests failed; last error: {errors[-1]}"
                ) from errors[-1]
            return None

        merged = pd.concat(frames)
        merged = merged.loc[~merged.index.duplicated(keep="first")]
        merged = merged.loc[merged.intersects(load_area_geom)]
        return merged if not merged.empty else None

    def _query_bbox(self, bbox) -> gpd.GeoDataFrame | None:
        """Return features for one bounding box, or None when the box is empty."""
        last_error = None
        for attempt in range(2):
            try:
                return ox.features_from_bbox(bbox=bbox, tags=self.tags)
            except Exception as exc:
                last_error = exc
                # Overpass returning no elements raises rather than yielding an
                # empty frame, so an empty tile is not an error.
                if type(exc).__name__ == "InsufficientResponseError":
                    return None
                if "no data elements" in str(exc).lower():
                    return None
                if attempt == 0:
                    time.sleep(5.0)
        raise last_error
