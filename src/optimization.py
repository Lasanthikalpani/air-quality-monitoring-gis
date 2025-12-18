"""
Station location optimization module
"""
import numpy as np
from scipy.spatial import distance_matrix
import geopandas as gpd
from typing import List

class StationOptimizer:
    def __init__(self, candidate_sites: gpd.GeoDataFrame, 
                 existing_stations: gpd.GeoDataFrame):
        self.candidates = candidate_sites
        self.existing = existing_stations
        
    def p_median_optimization(self, num_new: int = 5) -> gpd.GeoDataFrame:
        """
        Implement p-median optimization algorithm
        
        The p-median problem aims to locate p facilities (stations) 
        to minimize the average distance between demand points and 
        their nearest facility.
        """
        print(f"Running p-median optimization for {num_new} new stations...")
        
        # Get coordinates
        candidate_coords = np.array([
            [p.x, p.y] for p in self.candidates.geometry
        ])
        
        existing_coords = np.array([
            [p.x, p.y] for p in self.existing.geometry
        ]) if len(self.existing) > 0 else np.array([])
        
        # Combine all coordinates for distance calculation
        if len(existing_coords) > 0:
            all_coords = np.vstack([existing_coords, candidate_coords])
        else:
            all_coords = candidate_coords
        
        # Get suitability scores
        suitability_scores = self.candidates['suitability'].values
        
        # Calculate distance matrix
        dist_matrix = distance_matrix(candidate_coords, all_coords)
        
        # Greedy algorithm for p-median (simplified)
        selected_indices = []
        remaining_indices = list(range(len(candidate_coords)))
        
        # Start with highest suitability
        first_idx = np.argmax(suitability_scores)
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        # Select remaining stations
        while len(selected_indices) < num_new and remaining_indices:
            best_idx = None
            best_value = -np.inf
            
            for cand_idx in remaining_indices:
                # Calculate total weighted distance for this candidate
                temp_selected = selected_indices + [cand_idx]
                temp_coords = candidate_coords[temp_selected]
                
                # For each existing+selected point, find distance to nearest temp station
                min_distances = []
                for i in range(len(all_coords)):
                    distances = np.sqrt(
                        np.sum((all_coords[i] - temp_coords)**2, axis=1)
                    )
                    min_distances.append(np.min(distances))
                
                # Weight by suitability and inverse distance
                candidate_value = (
                    suitability_scores[cand_idx] * 
                    (1 / (1 + np.mean(min_distances)))
                )
                
                if candidate_value > best_value:
                    best_value = candidate_value
                    best_idx = cand_idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
        
        # Get selected sites
        selected_sites = self.candidates.iloc[selected_indices].copy()
        selected_sites['station_id'] = [f"P{i+1}" for i in range(len(selected_sites))]
        
        return selected_sites
    
    def maximize_coverage(self, num_new: int = 5, 
                         coverage_radius: float = 2000) -> gpd.GeoDataFrame:
        """
        Greedy algorithm to maximize coverage area
        """
        print(f"Maximizing coverage with {num_new} new stations...")
        
        candidate_points = list(self.candidates.geometry)
        suitability_scores = self.candidates['suitability'].values
        
        selected_indices = []
        covered_area = set()
        
        # Function to calculate coverage
        def calculate_coverage(selected_points):
            total_coverage = 0
            for point in selected_points:
                # Simplified: count candidate points within radius
                for i, cand_point in enumerate(candidate_points):
                    if point.distance(cand_point) <= coverage_radius:
                        total_coverage += suitability_scores[i]
            return total_coverage
        
        # Greedy selection
        while len(selected_indices) < num_new:
            best_idx = None
            best_coverage = -1
            
            for i in range(len(candidate_points)):
                if i not in selected_indices:
                    temp_selected = selected_indices + [i]
                    temp_points = [candidate_points[idx] for idx in temp_selected]
                    coverage = calculate_coverage(temp_points)
                    
                    if coverage > best_coverage:
                        best_coverage = coverage
                        best_idx = i
            
            if best_idx is not None:
                selected_indices.append(best_idx)
        
        # Get selected sites
        selected_sites = self.candidates.iloc[selected_indices].copy()
        selected_sites['station_id'] = [f"P{i+1}" for i in range(len(selected_sites))]
        
        return selected_sites
    
    def cluster_based_selection(self, num_new: int = 5) -> gpd.GeoDataFrame:
        """
        Use k-means clustering to ensure geographic distribution
        """
        print(f"Performing cluster-based selection for {num_new} stations...")
        
        from sklearn.cluster import KMeans
        
        # Get coordinates
        coords = np.array([[p.x, p.y] for p in self.candidates.geometry])
        suitability_scores = self.candidates['suitability'].values
        
        # Perform k-means clustering
        kmeans = KMeans(n_clusters=num_new, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(coords)
        
        # Select highest suitability point from each cluster
        selected_indices = []
        
        for cluster_id in range(num_new):
            cluster_mask = cluster_labels == cluster_id
            if np.any(cluster_mask):
                cluster_indices = np.where(cluster_mask)[0]
                best_idx = cluster_indices[np.argmax(suitability_scores[cluster_indices])]
                selected_indices.append(best_idx)
        
        # Get selected sites
        selected_sites = self.candidates.iloc[selected_indices].copy()
        selected_sites['station_id'] = [f"P{i+1}" for i in range(len(selected_sites))]
        selected_sites['cluster'] = cluster_labels[selected_indices]
        
        return selected_sites