from __future__ import annotations

import pathlib
import time
from typing import Iterable, Sequence

import folium
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import shapely
from folium.features import GeoJson
from shapely import MultiPolygon, Polygon

from SEDataObjects import SpatialDataObject
from SEDataObjects.constants import GEODESIC_CRS
from SEDataObjects.utils import transform_shapely_geometry


PAINT_BIKE_LANE_TYPES = ["lane", "share_busway"]
PROTECTED_BIKE_LANE_TYPES = ["track"]
BIKE_EXCLUDE = ["no", "discouraged"]
BIKE_INCLUDE = ["yes", "designated", "permissive"]
PATH_BIKE_NOT_ALLOWED_USUALLY = ["footway", "bridleway", "ramp"]
PATH_BIKE_ALLOWED_USUALLY = ["cycleway", "path"]
CYCLEWAY_TAG_TYPES = ["cycleway", "cycleway:left", "cycleway:right", "cycleway:both"]
#TODO: handle bicycle_road, cyclestreet, bike routes, not sure how to do this though

BIKE_FIELDS = ["cycleway", "highway", "paint_only", "maxspeed"]
BIKE_ALIASES = ["Cycleway Type", "Road Type", "Paint Only?", "OSM Speed Limit"]

BIKE_SEARCH_TAGS = {
    "cycleway": PAINT_BIKE_LANE_TYPES + PROTECTED_BIKE_LANE_TYPES,
    "highway": PATH_BIKE_ALLOWED_USUALLY + PATH_BIKE_NOT_ALLOWED_USUALLY,
    "cycleway:left": PAINT_BIKE_LANE_TYPES + PROTECTED_BIKE_LANE_TYPES,
    "cycleway:right": PAINT_BIKE_LANE_TYPES + PROTECTED_BIKE_LANE_TYPES,
    "cycleway:both": PAINT_BIKE_LANE_TYPES + PROTECTED_BIKE_LANE_TYPES,
    "ramp:bicycle": True,
}
BIKE_COLORS = {
    "paint_only": "#1cff03",
    "not_paint_only": "#21c90e"
}
DEFAULT_REFERENCE_DISTANCE = 4829 # 3 miles in meters

# Overpass rejects request bodies larger than 1 MiB with HTTP 413. OSMnx repeats
# the entire polygon coordinate string once per tag value per element type, so a
# vertex-dense boundary (any county) overflows that limit long before the number
# of tags becomes a problem. These constants drive the fallback to bounding-box
# queries, which cost a constant few kilobytes.
OVERPASS_MAX_QUERY_BYTES = 900_000
BYTES_PER_POLYGON_VERTEX = 24
QUERY_COMPONENT_OVERHEAD = 64
MAX_QUERY_CELLS = 6
MIN_BBOX_FILL_FOR_SINGLE_QUERY = 0.25
TILE_REQUEST_PAUSE_SECONDS = 1.5


def _first_value(value):
    """Return a single tag value when OSMnx supplies a list of them."""
    if isinstance(value, (list, tuple, set)):
        return next(iter(sorted(value, key=str)), np.nan) if value else np.nan
    return value


def _count_query_components(tags: dict) -> int:
    """Number of Overpass statements OSMnx generates for a tag dict."""
    tag_values = 0
    for tag_value in tags.values():
        if isinstance(tag_value, (list, tuple, set)):
            tag_values += max(len(tag_value), 1)
        else:
            tag_values += 1
    # One statement per element type: node, way, relation.
    return 3 * tag_values


def _grid_boxes(bounds, cells: int) -> Iterable[tuple[float, float, float, float]]:
    minx, miny, maxx, maxy = bounds
    xs = np.linspace(minx, maxx, cells + 1)
    ys = np.linspace(miny, maxy, cells + 1)
    for i in range(cells):
        for j in range(cells):
            yield (float(xs[i]), float(ys[j]), float(xs[i + 1]), float(ys[j + 1]))


def _union_all(geometries):
    geometries = [g for g in geometries if g is not None]
    if not geometries:
        return None
    if hasattr(shapely, "union_all"):
        return shapely.union_all(geometries)
    return gpd.GeoSeries(geometries).unary_union


class OSMBikeStreetsDataObject(SpatialDataObject):
    _gdf = gpd.GeoDataFrame
    name = "osm_bike_infrastructure"

    def __init__(
            self,
            cache_path: (str | pathlib.Path),
            max_distance_from_reference: int | None = DEFAULT_REFERENCE_DISTANCE,
            reference: SpatialDataObject | None = None,
            local_crs: int | None = None
        ):
        self.cache_path = cache_path
        self.max_distance_from_reference = max_distance_from_reference
        self.reference = reference
        self.local_crs = local_crs
        if reference is not None and (max_distance_from_reference is None or local_crs is None):
            raise RuntimeError("Reference provided but CRS and/or max_distance_from_reference not provided. All three parameters must be provided together if reference is provided")

    def load_data(self, load_area: MultiPolygon | Polygon, load_area_crs: int) -> None:
        old_cache_path = ox.settings.cache_folder
        if self.cache_path is not None:
            ox.settings.cache_folder = self.cache_path
        try:
            load_area_geom = self._resolve_load_area(load_area, load_area_crs)
            if load_area_geom is None or load_area_geom.is_empty:
                print("INFO: load area is empty after applying the reference buffer; no OSM query issued")
                self._set_empty_gdf()
                self._set_is_loaded()
                return

            gdf_osm_result = self._fetch_osm_features(load_area_geom)
            if gdf_osm_result is None or gdf_osm_result.empty:
                print("INFO: no OSM bike features found in the load area")
                self._set_empty_gdf()
                self._set_is_loaded()
                return

            self._gdf = self._classify_bike_features(gdf_osm_result)
            print(f"Loaded {len(self._gdf)} OSM bike features")
            self._set_is_loaded()
        finally:
            ox.settings.cache_folder = old_cache_path

    def get_folium_plot(self) -> GeoJson:
        bike_lane_popup = folium.GeoJsonPopup(
            fields=BIKE_FIELDS,
            aliases=BIKE_ALIASES
        )
        return folium.GeoJson(
            data=self._gdf,
            popup=bike_lane_popup,
            style_function=lambda x: {
                "color": BIKE_COLORS["paint_only"] if x["properties"]["paint_only"] else BIKE_COLORS["not_paint_only"],
                "weight": 4,
            }
        )

    def _set_empty_gdf(self) -> None:
        self._gdf = gpd.GeoDataFrame(
            columns=[*BIKE_FIELDS, "geometry"],
            geometry="geometry",
            crs=GEODESIC_CRS,
        )

    # ------------------------------------------------------------------
    # Load area
    # ------------------------------------------------------------------

    def _resolve_load_area(self, load_area, load_area_crs) -> MultiPolygon | Polygon | None:
        if self.reference is None:
            return transform_shapely_geometry(load_area_crs, GEODESIC_CRS, load_area)

        if not self.reference.get_is_loaded():
            raise RuntimeError(
                "Reference data object must be loaded before it can be used to bound the OSM query"
            )

        reference_geom = _union_all(
            self.reference._gdf.geometry.to_crs(self.local_crs).buffer(self.max_distance_from_reference)
        )
        if reference_geom is None:
            return None

        load_area_local = transform_shapely_geometry(load_area_crs, self.local_crs, load_area)
        clipped = shapely.intersection(load_area_local, reference_geom)
        return transform_shapely_geometry(self.local_crs, GEODESIC_CRS, clipped)

    # ------------------------------------------------------------------
    # Overpass retrieval
    # ------------------------------------------------------------------

    def _fetch_osm_features(self, load_area_geom) -> gpd.GeoDataFrame | None:
        """
        Retrieve OSM bike features without exceeding the Overpass request limit.

        A polygon query is attempted first so that results keep exact-boundary
        semantics. When the geometry is vertex-dense enough that the query would
        exceed the server's 1 MiB body limit, or when the polygon query fails
        anyway, retrieval falls back to bounding boxes: features outside the load
        area are removed locally, which is cheap and has no size ceiling.
        """
        if self._estimate_query_bytes(load_area_geom) <= OVERPASS_MAX_QUERY_BYTES:
            try:
                return ox.features_from_polygon(load_area_geom, BIKE_SEARCH_TAGS)
            except Exception as exc:
                print(
                    "INFO: polygon query failed "
                    f"({type(exc).__name__}: {exc}); retrying with bounding-box queries"
                )
        else:
            print(
                "INFO: polygon query would exceed the Overpass request-size limit "
                f"({self._estimate_query_bytes(load_area_geom):,} bytes estimated); "
                "using bounding-box queries"
            )

        return self._fetch_from_bbox(load_area_geom)

    @staticmethod
    def _estimate_query_bytes(load_area_geom) -> int:
        polygons = list(getattr(load_area_geom, "geoms", [load_area_geom]))
        vertices = 0
        for polygon in polygons:
            exterior = getattr(polygon, "exterior", None)
            if exterior is not None:
                vertices += len(exterior.coords)
        vertices = max(vertices, 1)
        return _count_query_components(BIKE_SEARCH_TAGS) * (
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

    @staticmethod
    def _query_bbox(bbox) -> gpd.GeoDataFrame | None:
        """Return features for one bounding box, or None when the box is empty."""
        last_error = None
        for attempt in range(2):
            try:
                return ox.features_from_bbox(bbox, BIKE_SEARCH_TAGS)
            except Exception as exc:
                # An empty tile raises rather than returning an empty frame.
                if type(exc).__name__ == "InsufficientResponseError":
                    return None
                if "no data elements" in str(exc).lower():
                    return None
                last_error = exc
                if attempt == 0:
                    time.sleep(5.0)
        raise last_error

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def _classify_bike_features(self, gdf_osm_result: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        osm_crs = gdf_osm_result.crs
        gdf = gdf_osm_result.copy()

        for tag in BIKE_SEARCH_TAGS.keys():
            if tag not in gdf.columns:
                gdf[tag] = np.nan
        for column in ("maxspeed", "bicycle"):
            if column not in gdf.columns:
                gdf[column] = np.nan

        gdf["bicycle"] = gdf["bicycle"].map(_first_value)

        protected = pd.Series(False, index=gdf.index)
        paint_only = pd.Series(False, index=gdf.index)
        for cycleway_type in CYCLEWAY_TAG_TYPES:
            values = gdf[cycleway_type].map(_first_value)
            protected = protected | values.isin(PROTECTED_BIKE_LANE_TYPES)
            paint_only = paint_only | values.isin(PAINT_BIKE_LANE_TYPES)

        highway = gdf["highway"].map(_first_value)
        bicycle = gdf["bicycle"]

        on_bike_friendly_path = (
            highway.isin(PATH_BIKE_ALLOWED_USUALLY)
            & ~bicycle.isin(BIKE_EXCLUDE)
        )
        bike_permitted_on_other_path = (
            highway.isin(PATH_BIKE_NOT_ALLOWED_USUALLY)
            & bicycle.isin(BIKE_INCLUDE)
        )
        bicycle_ramp = gdf["ramp:bicycle"].map(_first_value).eq("yes")

        selected = (
            protected | paint_only
            | on_bike_friendly_path | bike_permitted_on_other_path
            | bicycle_ramp
        )

        result = gdf.loc[selected].copy()
        # A way carrying a protected lane on either side is not paint-only, even
        # if the other side is merely painted.
        result["paint_only"] = (paint_only & ~protected).loc[selected]

        result = result.reset_index()
        result = gpd.GeoDataFrame(
            result[[*BIKE_FIELDS, "geometry"]],
            geometry="geometry",
            crs=osm_crs,
        )
        return result.sort_values(["paint_only", "highway"], ascending=False, kind="stable")
