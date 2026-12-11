from abc import ABC, abstractmethod
from typing import Iterable
import os
import pandas as pd
import geopandas as gpd
from pygris.data import get_census
from SEDataObjects.BaseLayer import SmartLocationWrapper
from .utils import split_county_fips
from .constants import GEOID_COLUMN
import re
from pathlib import Path


_CENSUS_KEY_PATTERN = re.compile(r"\A[0-9a-fA-F]{40}\Z")


def _read_text_file(path: Path) -> str:
    # PowerShell `echo >` writes UTF-16 LE with a BOM; try common encodings
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def get_census_api_key() -> str:
    value = (os.environ.get("CENSUS_API_KEY") or "").strip()

    if value and not _CENSUS_KEY_PATTERN.match(value):
        candidate = Path(value).expanduser()
        if candidate.is_file():
            value = _read_text_file(candidate).strip()

    value = value.strip().strip("'\"").strip()

    if not _CENSUS_KEY_PATTERN.match(value):
        raise RuntimeError(
            "CENSUS_API_KEY must be a 40-character hex key or a path to a file "
            f"containing one; got {len(value)} characters: {value!r}"
        )
    return value


class BaseLayerMetric(ABC):
    df = pd.DataFrame()
    census_id_column = ""
    metric_column = ""
    name = ""
    _loaded = False

    def get_is_loaded(self):
        return self._loaded
    def _set_is_loaded(self):
        self._loaded = True

    @abstractmethod
    def load_data(
        self,
        county_fips: Iterable[str]
    ) -> None:
        pass

    def get_data_for_ids(self, ids: pd.Series) -> pd.DataFrame | pd.Series:
        return self.df.loc[ids].rename(self.name)
    
    def should_send_block_group_gdf(self) -> bool:
        return False
    def send_block_group_gdf(self, gdf: gpd.GeoDataFrame) -> None:
        raise NotImplementedError("This layer does not have a block group gdf configured")
    

class BaseLayerCensus(BaseLayerMetric, ABC):
    @property
    @abstractmethod
    def variable_dict(cls) -> dict[str, str]:
        pass

    def __init__(self):
        self.census_id_column = GEOID_COLUMN
    
    def load_data(self, county_id: Iterable[str]):
        state_id, county_id = split_county_fips(county_id)
        state = state_id[0]
        api_key = get_census_api_key()

        data = get_census(
            dataset="2024/acs/acs5",
            variables=list(self.variable_dict.values()),
            params={
                "for": "block group: *",
                "in": f"state: {state} county: {','.join(county_id)}",
                "key": api_key,
            },
            return_geoid=True,
            guess_dtypes=True,
        ).set_index(self.census_id_column)


        self.df = data
        self._set_is_loaded()
    
    @abstractmethod
    def get_data_for_ids(self, ids: pd.Series) -> pd.Series:
        pass

class BaseLayerSmartLocation(BaseLayerMetric, ABC):
    gdf_block_groups = None

    @property
    @abstractmethod
    def metric_field_id(cls) -> str | Iterable[str]:
        pass

    @property
    @abstractmethod
    def metric_alias(cls) -> str:
        pass

    def __init__(self, smartLocationWrapper: SmartLocationWrapper) -> None:
        self.smartlocation_wrapper = smartLocationWrapper

    def load_data(self, county_fips: Iterable[str]):
        if not self.smartlocation_wrapper.get_is_loaded(county_fips):
            self.smartlocation_wrapper.load_data(self.gdf_block_groups, county_fips)
        self._set_is_loaded()
        
    def get_data_for_ids(self, ids):
        out = self.smartlocation_wrapper.gdf.loc[ids, self.metric_field_id]
        if type(self.metric_field_id) is not str:
            out = out.sum(axis=1)
        return out.rename(self.metric_alias, copy=True)

    
    def should_send_block_group_gdf(self) -> bool:
        return True
    def send_block_group_gdf(self, gdf: gpd.GeoDataFrame) -> None:
        self.gdf_block_groups = gdf