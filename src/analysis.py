"""
Core GIS analysis module
"""
import numpy as np
from scipy.spatial import distance_matrix
from scipy.ndimage import gaussian_filter
from sklearn.neighbors import KernelDensity
import geopandas as gpd
from shapely.geometry import Point, Polygon
from .utils import normalize_array

class AirQualityAnalyzer:
    def __init__(self, data: Dict):
        self.data = data
        self.results = {}
        
    def calculate_pollution_potential(self) -> np.ndarray:
        """Calculate pollution potential from traffic and industrial sources"""
        print("Calculating pollution potential...")
        
        roads = self.data['roads']
        industrial = self.data['industrial_zones']
        grid_info = self.data['grid_info']
        
        x_cells, y_cells = grid_info['shape'][1], grid_info['shape'][0]
        pollution = np.zeros((y_cells, x_cells))
        
        # 1. Traffic pollution (kernel density along roads)
        road_points = []
        road_weights = []
        
        for _, road in roads.iterrows():
            # Sample points along road
            if hasattr(road.geometry, 'length') and road.geometry.length > 0:
                num_points = max(2, int(road.geometry.length / 50))
                distances = np.linspace(0, road.geometry.length, num_points)
                
                for dist in distances:
                    point = road.geometry.interpolate(dist)
                    road_points.append([point.x, point.y])
                    road_weights.append(road['traffic_volume'])
        
        if road_points:
            road_points = np.array(road_points)
            road_weights = np.array(road_weights)
            
            # Create grid coordinates
            x_coords = grid_info['x_coords']
            y_coords = grid_info['y_coords']
            X, Y = np.meshgrid(x_coords, y_coords)
            grid_points = np.vstack([X.ravel(), Y.ravel()]).T
            
            # KDE for traffic pollution
            kde = KernelDensity(bandwidth=100, kernel='gaussian')
            kde.fit(road_points, sample_weight=road_weights)
            traffic_density = np.exp(kde.score_samples(grid_points))
            traffic_density = traffic_density.reshape(y_cells, x_cells)
            pollution += normalize_array(traffic_density) * 0.6
        
        # 2. Industrial pollution (distance decay)
        for _, zone in industrial.iterrows():
            center = zone.geometry.centroid
            emission = zone['emission_factor']
            
            X, Y = np.meshgrid(grid_info['x_coords'], grid_info['y_coords'])
            distances = np.sqrt((X - center.x)**2 + (Y - center.y)**2)
            
            # Exponential decay with 1km influence radius
            industrial_impact = emission * np.exp(-distances / 1000)
            pollution += normalize_array(industrial_impact) * 0.4
        
        # Normalize final pollution potential
        pollution = normalize_array(pollution)
        self.results['pollution_potential'] = pollution
        
        return pollution
    
    def analyze_coverage_gaps(self, buffer_radius: float = 2000) -> Dict:
        """Analyze coverage gaps in existing monitoring network"""
        print("Analyzing coverage gaps...")
        
        stations = self.data['existing_stations']
        
        # Create buffers around existing stations
        station_buffers = stations.copy()
        station_buffers['geometry'] = station_buffers.geometry.buffer(buffer_radius)
        
        # Union of all buffers
        if len(station_buffers) > 0:
            covered_area = station_buffers.unary_union
        else:
            covered_area = Polygon()
        
        # Study area
        study_area = self.data['study_area']
        
        # Find uncovered areas
        if covered_area.is_empty:
            uncovered_area = study_area
        else:
            uncovered_area = study_area.difference(covered_area)
        
        # Calculate coverage statistics
        total_area = study_area.area
        covered = covered_area.area if not covered_area.is_empty else 0
        coverage_percentage = (covered / total_area) * 100
        
        self.results.update({
            'covered_area': covered_area,
            'uncovered_area': uncovered_area,
            'coverage_percentage': coverage_percentage,
            'study_area': study_area
        })
        
        print(f"Coverage analysis: {coverage_percentage:.1f}% of study area covered")
        
        return {
            'covered_area': covered_area,
            'uncovered_area': uncovered_area,
            'coverage_percentage': coverage_percentage
        }
    
    def calculate_site_suitability(self, weights: Dict = None) -> np.ndarray:
        """Calculate site suitability using multi-criteria analysis"""
        print("Calculating site suitability...")
        
        # Default weights
        if weights is None:
            weights = {
                'pollution': 0.35,
                'population': 0.30,
                'distance': 0.20,
                'greenspace': 0.15
            }
        
        # Get required data
        pollution = self.results.get('pollution_potential')
        if pollution is None:
            pollution = self.calculate_pollution_potential()
        
        population = self.data['population_grid']
        stations = self.data['existing_stations']
        grid_info = self.data['grid_info']
        
        # Normalize population
        population_norm = normalize_array(population)
        
        # Distance from existing stations (inverse suitability)
        x_coords = grid_info['x_coords']
        y_coords = grid_info['y_coords']
        X, Y = np.meshgrid(x_coords, y_coords)
        
        distance_grid = np.ones((len(y_coords), len(x_coords))) * 5000  # Max distance
        
        if len(stations) > 0:
            for _, station in stations.iterrows():
                distances = np.sqrt((X - station.geometry.x)**2 + 
                                   (Y - station.geometry.y)**2)
                distance_grid = np.minimum(distance_grid, distances)
        
        # Normalize and invert (closer to existing = less suitable)
        distance_suitability = 1 - normalize_array(distance_grid)
        
        # Greenspace proxy (areas with low pollution and population)
        greenspace_suitability = 1 - (pollution * 0.5 + population_norm * 0.5)
        greenspace_suitability = normalize_array(greenspace_suitability)
        
        # Weighted overlay
        suitability = (
            weights['pollution'] * pollution +
            weights['population'] * population_norm +
            weights['distance'] * distance_suitability +
            weights['greenspace'] * greenspace_suitability
        )
        
        # Normalize final suitability
        suitability = normalize_array(suitability)
        self.results['suitability'] = suitability
        
        return suitability
    
    def generate_candidate_sites(self, num_sites: int = 100, min_distance: float = 200) -> gpd.GeoDataFrame:
        """Generate candidate sites from suitability grid"""
        print(f"Generating {num_sites} candidate sites...")
        
        suitability = self.results['suitability']
        grid_info = self.data['grid_info']
        
        # Flatten and get top candidates
        flat_suitability = suitability.flatten()
        top_indices = np.argsort(flat_suitability)[-num_sites*2:]  # Get extra for filtering
        
        # Convert to 2D indices
        y_idx, x_idx = np.unravel_index(top_indices, suitability.shape)
        
        candidates = []
        added_points = []
        
        for i in range(len(y_idx)):
            x = grid_info['x_coords'][x_idx[i]]
            y = grid_info['y_coords'][y_idx[i]]
            score = suitability[y_idx[i], x_idx[i]]
            
            point = Point(x, y)
            
            # Check minimum distance from already added points
            too_close = False
            for added_point in added_points:
                if point.distance(added_point) < min_distance:
                    too_close = True
                    break
            
            if not too_close:
                candidates.append({
                    'geometry': point,
                    'suitability': float(score),
                    'id': len(candidates)
                })
                added_points.append(point)
                
                if len(candidates) >= num_sites:
                    break
        
        gdf = gpd.GeoDataFrame(candidates, crs=self.data['existing_stations'].crs)
        self.results['candidate_sites'] = gdf
        
        print(f"Generated {len(gdf)} candidate sites")
        return gdf