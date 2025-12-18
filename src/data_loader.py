"""
Data loading and preprocessing module
"""
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point, Polygon, LineString
import warnings
warnings.filterwarnings('ignore')
from .utils import load_config

class DataLoader:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.crs = self.config['project']['crs']
        self.data = {}
        
    def create_simulated_stations(self) -> gpd.GeoDataFrame:
        """Create simulated monitoring stations"""
        stations_config = self.config['data']['existing_stations']
        
        stations_data = []
        for station in stations_config:
            stations_data.append({
                'name': station['name'],
                'type': station['type'],
                'geometry': Point(station['lon'], station['lat']),
                'year': station['year']
            })
        
        gdf = gpd.GeoDataFrame(stations_data, crs="EPSG:4326")
        gdf = gdf.to_crs(self.crs)
        self.data['existing_stations'] = gdf
        return gdf
    
    def create_simulated_road_network(self) -> gpd.GeoDataFrame:
        """Create simulated road network with traffic data"""
        # Define major roads in Colombo area
        roads_data = [
            {
                'name': 'Galle Road',
                'type': 'primary',
                'geometry': LineString([
                    (79.84, 6.85), (79.86, 6.87), (79.88, 6.89), (79.90, 6.91)
                ]),
                'traffic_volume': 8000
            },
            {
                'name': 'Colombo-Kandy Road',
                'type': 'primary',
                'geometry': LineString([
                    (79.85, 6.92), (79.87, 6.94), (79.89, 6.96)
                ]),
                'traffic_volume': 6000
            },
            {
                'name': 'Marine Drive',
                'type': 'secondary',
                'geometry': LineString([
                    (79.83, 6.92), (79.85, 6.90), (79.87, 6.88)
                ]),
                'traffic_volume': 5000
            },
            {
                'name': 'Baseline Road',
                'type': 'secondary',
                'geometry': LineString([
                    (79.88, 6.89), (79.90, 6.87), (79.92, 6.85)
                ]),
                'traffic_volume': 4500
            }
        ]
        
        roads_gdf = gpd.GeoDataFrame(roads_data, crs="EPSG:4326")
        roads_gdf = roads_gdf.to_crs(self.crs)
        self.data['roads'] = roads_gdf
        return roads_gdf
    
    def create_simulated_industrial_zones(self) -> gpd.GeoDataFrame:
        """Create simulated industrial zones"""
        industrial_data = [
            {
                'name': 'Kolonnawa Industrial Zone',
                'type': 'Heavy',
                'geometry': Polygon([
                    (79.89, 6.93), (79.91, 6.93),
                    (79.91, 6.95), (79.89, 6.95)
                ]),
                'emission_factor': 1.0
            },
            {
                'name': 'Ratmalana Industrial Area',
                'type': 'Medium',
                'geometry': Polygon([
                    (79.88, 6.82), (79.90, 6.82),
                    (79.90, 6.84), (79.88, 6.84)
                ]),
                'emission_factor': 0.7
            },
            {
                'name': 'Biyagama Industrial Zone',
                'type': 'Heavy',
                'geometry': Polygon([
                    (79.95, 6.96), (79.97, 6.96),
                    (79.97, 6.98), (79.95, 6.98)
                ]),
                'emission_factor': 0.9
            }
        ]
        
        industrial_gdf = gpd.GeoDataFrame(industrial_data, crs="EPSG:4326")
        industrial_gdf = industrial_gdf.to_crs(self.crs)
        self.data['industrial_zones'] = industrial_gdf
        return industrial_gdf
    
    def create_population_density_grid(self, bounds: Tuple) -> Tuple[np.ndarray, Dict]:
        """Create simulated population density grid"""
        minx, miny, maxx, maxy = bounds
        
        # Create grid
        cell_size = self.config['analysis']['grid_cell_size']
        x_cells = int((maxx - minx) / cell_size)
        y_cells = int((maxy - miny) / cell_size)
        
        # Create population hotspots
        population = np.zeros((y_cells, x_cells))
        
        # Define population centers (simulated)
        centers = [
            {'x': 79.86, 'y': 6.92, 'radius': 0.015, 'density': 15000},  # Colombo Fort
            {'x': 79.87, 'y': 6.89, 'radius': 0.012, 'density': 12000},  # Borella
            {'x': 79.86, 'y': 6.85, 'radius': 0.014, 'density': 10000},  # Dehiwala
            {'x': 79.88, 'y': 6.90, 'radius': 0.010, 'density': 8000},   # Nugegoda
        ]
        
        x_coords = np.linspace(minx, maxx, x_cells)
        y_coords = np.linspace(miny, maxy, y_cells)
        
        for center in centers:
            for i in range(y_cells):
                for j in range(x_cells):
                    dist = np.sqrt((x_coords[j] - center['x'])**2 + 
                                  (y_coords[i] - center['y'])**2)
                    if dist < center['radius']:
                        weight = 1 - (dist / center['radius'])
                        population[i, j] += center['density'] * weight
        
        # Add noise
        population += np.random.randn(y_cells, x_cells) * 500
        population = np.maximum(population, 0)
        
        grid_info = {
            'bounds': bounds,
            'shape': (y_cells, x_cells),
            'x_coords': x_coords,
            'y_coords': y_coords
        }
        
        self.data['population_grid'] = population
        self.data['grid_info'] = grid_info
        
        return population, grid_info
    
    def load_all_data(self) -> Dict:
        """Load all simulated datasets"""
        print("Loading and creating simulated datasets...")
        
        # Create existing stations
        stations = self.create_simulated_stations()
        print(f"Created {len(stations)} simulated monitoring stations")
        
        # Get study area bounds (extend from stations)
        bounds = stations.total_bounds
        bounds = (bounds[0] - 5000, bounds[1] - 5000,
                  bounds[2] + 5000, bounds[3] + 5000)
        
        # Create road network
        roads = self.create_simulated_road_network()
        print(f"Created {len(roads)} simulated road segments")
        
        # Create industrial zones
        industrial = self.create_simulated_industrial_zones()
        print(f"Created {len(industrial)} simulated industrial zones")
        
        # Create population grid
        population, grid_info = self.create_population_density_grid(bounds)
        print(f"Created population grid with shape {population.shape}")
        
        # Store all data
        self.data.update({
            'bounds': bounds,
            'study_area': self._create_study_area(bounds)
        })
        
        return self.data
    
    def _create_study_area(self, bounds: Tuple) -> Polygon:
        """Create study area polygon from bounds"""
        minx, miny, maxx, maxy = bounds
        return Polygon([
            (minx, miny), (maxx, miny),
            (maxx, maxy), (minx, maxy)
        ])