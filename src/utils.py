"""
Utility functions for the Air Quality Monitoring project
"""
import yaml
import os
import json
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, Polygon, LineString
from typing import Dict, List, Tuple, Any
import matplotlib.pyplot as plt

def load_config(config_path: str = "config.yaml") -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_geodataframe(gdf: gpd.GeoDataFrame, filepath: str) -> None:
    """Save GeoDataFrame to file"""
    if filepath.endswith('.geojson'):
        gdf.to_file(filepath, driver='GeoJSON')
    elif filepath.endswith('.shp'):
        gdf.to_file(filepath)
    print(f"Saved GeoDataFrame to {filepath}")

def create_output_directory(path: str) -> None:
    """Create directory if it doesn't exist"""
    os.makedirs(path, exist_ok=True)

def calculate_distance_matrix(points: List[Point]) -> np.ndarray:
    """Calculate distance matrix between points"""
    coords = np.array([[p.x, p.y] for p in points])
    from scipy.spatial import distance_matrix
    return distance_matrix(coords, coords)

def normalize_array(arr: np.ndarray) -> np.ndarray:
    """Normalize array to 0-1 range"""
    if arr.max() == arr.min():
        return np.zeros_like(arr)
    return (arr - arr.min()) / (arr.max() - arr.min())

def print_progress(step: int, total: int, message: str) -> None:
    """Print progress message"""
    print(f"[{step}/{total}] {message}")