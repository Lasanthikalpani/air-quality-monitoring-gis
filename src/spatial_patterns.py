"""
Advanced Spatial Pattern Analysis Module
Simplified version for immediate integration
"""
import numpy as np
import geopandas as gpd
from scipy.spatial import distance_matrix, KDTree
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt

class SpatialPatternAnalyzer:
    def __init__(self, stations_gdf):
        self.stations = stations_gdf
    
    def analyze_point_distribution(self):
        """Analyze spatial distribution of monitoring stations"""
        print("  Analyzing point distribution patterns...")
        
        coords = np.array([[p.x, p.y] for p in self.stations.geometry])
        
        if len(coords) < 2:
            return {"error": "Need at least 2 points"}
        
        # Nearest Neighbor Analysis
        tree = KDTree(coords)
        distances, _ = tree.query(coords, k=2)
        nearest_distances = distances[:, 1]
        
        avg_nearest_dist = np.mean(nearest_distances)
        
        # Clark-Evans R-index
        area = 0.06  # Approximate study area
        density = len(coords) / area
        expected_random_dist = 1 / (2 * np.sqrt(density))
        R_index = avg_nearest_dist / expected_random_dist
        
        pattern = "Clustered" if R_index < 0.8 else "Dispersed" if R_index > 1.2 else "Random"
        
        # Quadrant Analysis
        bounds = self.stations.total_bounds
        midx = (bounds[0] + bounds[2]) / 2
        midy = (bounds[1] + bounds[3]) / 2
        
        quadrants = {'NW': 0, 'NE': 0, 'SW': 0, 'SE': 0}
        
        for point in self.stations.geometry:
            if point.x < midx and point.y > midy:
                quadrants['NW'] += 1
            elif point.x >= midx and point.y > midy:
                quadrants['NE'] += 1
            elif point.x < midx and point.y <= midy:
                quadrants['SW'] += 1
            else:
                quadrants['SE'] += 1
        
        results = {
            'point_count': len(coords),
            'avg_nearest_distance_km': avg_nearest_dist * 111,
            'clark_evans_R': float(R_index),
            'distribution_pattern': pattern,
            'quadrant_distribution': quadrants
        }
        
        print(f"    • Distribution: {pattern} (R={R_index:.3f})")
        print(f"    • Avg nearest distance: {avg_nearest_dist*111:.1f} km")
        
        return results
    
    def identify_hotspots(self):
        """Identify hotspots using DBSCAN clustering"""
        print("  Identifying spatial hotspots...")
        
        coords = np.array([[p.x, p.y] for p in self.stations.geometry])
        
        if len(coords) < 3:
            return {"n_clusters": 0}
        
        # DBSCAN clustering
        dbscan = DBSCAN(eps=0.02, min_samples=2)
        clusters = dbscan.fit_predict(coords)
        
        # Count clusters (excluding noise = -1)
        unique_clusters = set(clusters)
        n_clusters = len([c for c in unique_clusters if c != -1])
        
        results = {
            'n_clusters': n_clusters,
            'cluster_labels': clusters.tolist()
        }
        
        print(f"    • Hotspot clusters detected: {n_clusters}")
        
        return results
    
    def create_pattern_visualization(self, output_path='results/maps/spatial_patterns.png'):
        """Create visualization of spatial patterns"""
        print("  Creating pattern visualization...")
        
        coords = np.array([[p.x, p.y] for p in self.stations.geometry])
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Point distribution with quadrants
        ax1 = axes[0]
        ax1.scatter(coords[:, 0], coords[:, 1], c='blue', s=100, alpha=0.7)
        
        # Add quadrant divisions
        bounds = self.stations.total_bounds
        midx = (bounds[0] + bounds[2]) / 2
        midy = (bounds[1] + bounds[3]) / 2
        ax1.axvline(midx, color='gray', linestyle='--', alpha=0.5)
        ax1.axhline(midy, color='gray', linestyle='--', alpha=0.5)
        
        # Add quadrant labels
        ax1.text(bounds[0]+0.001, midy+0.001, 'NW', fontsize=10, fontweight='bold')
        ax1.text(midx+0.001, midy+0.001, 'NE', fontsize=10, fontweight='bold')
        ax1.text(bounds[0]+0.001, bounds[1]+0.001, 'SW', fontsize=10, fontweight='bold')
        ax1.text(midx+0.001, bounds[1]+0.001, 'SE', fontsize=10, fontweight='bold')
        
        ax1.set_title('Point Distribution with Quadrant Analysis')
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Voronoi diagram
        ax2 = axes[1]
        from scipy.spatial import Voronoi, voronoi_plot_2d
        
        try:
            vor = Voronoi(coords)
            voronoi_plot_2d(vor, ax=ax2, show_points=True, show_vertices=False, 
                           line_colors='orange', line_width=1, line_alpha=0.6)
            ax2.scatter(coords[:, 0], coords[:, 1], c='red', s=50, zorder=10)
        except:
            ax2.scatter(coords[:, 0], coords[:, 1], c='red', s=100)
            ax2.set_title('Station Locations (Voronoi failed)')
        
        ax2.set_title('Voronoi Tessellation - Influence Areas')
        ax2.set_xlabel('Longitude')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"    • Saved to: {output_path}")
        
        return fig
    