import os

import geopandas as gpd
import numpy as np
from cartopy.io import shapereader
from shapely.geometry import Point
import os
import sys

from ..config import GRID_RESOLUTION, LAT_MAX, LON_MIN, LON_MAX, LAT_MIN
BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)

def get_natural_earth_geoms(name, category='physical', resolution='10m'):
    shp = shapereader.natural_earth(resolution=resolution, category=category, name=name)
    reader = shapereader.Reader(shp)
    geoms = [rec.geometry for rec in reader.records()]
    return geoms

def build_land_mask_natural_earth(A_coords, resolution='10m', bbox=None):
       
    # Load as GeoDataFrame 
    land_gdf = gpd.read_file(shapereader.natural_earth(
        resolution=resolution, category='physical', name='land'))
    
    # Create GeoDataFrame
    points_gdf = gpd.GeoDataFrame(
        geometry=[Point(lon, lat) for lat, lon in A_coords],
        crs='EPSG:4326'
    )
    
    # Vectorized spatial join
    result = gpd.sjoin(points_gdf, land_gdf, how='left', predicate='within')
    mask = ~result.index_right.isna().values

    # Save the computed land mask 
    sys.path.append("..")
    np.save("data/land_mask.npy", mask)
    
    return mask

