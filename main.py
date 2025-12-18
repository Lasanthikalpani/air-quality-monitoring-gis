"""
Main script for Air Quality Monitoring Network Optimization
Updated for your installed packages
"""
import sys
import os
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import folium
from shapely.geometry import Point, Polygon
from scipy.spatial import distance_matrix
import warnings
warnings.filterwarnings('ignore')

from src.spatial_patterns import SpatialPatternAnalyzer

def create_simulated_data():
    """Create simulated data for analysis"""
    print("Creating simulated data...")
    
    # Create existing stations
    stations_data = [
        {"name": "Fort Station", "type": "Urban Background", 
         "lon": 79.8444, "lat": 6.9271, "year": 2010},
        {"name": "Borella Station", "type": "Traffic", 
         "lon": 79.8775, "lat": 6.9214, "year": 2015},
        {"name": "Dehiwala Station", "type": "Industrial", 
         "lon": 79.8628, "lat": 6.8567, "year": 2018},
        {"name": "Kolonnawa Station", "type": "Industrial", 
         "lon": 79.8950, "lat": 6.9333, "year": 2020},
        {"name": "Kotte Station", "type": "Suburban", 
         "lon": 79.9089, "lat": 6.8919, "year": 2012},
    ]
    
    stations_df = pd.DataFrame(stations_data)
    stations_gdf = gpd.GeoDataFrame(
        stations_df, 
        geometry=gpd.points_from_xy(stations_df.lon, stations_df.lat),
        crs="EPSG:4326"
    )
    
    # Create study area bounds
    bounds = stations_gdf.total_bounds
    study_area = Polygon([
        (bounds[0]-0.02, bounds[1]-0.02),
        (bounds[2]+0.02, bounds[1]-0.02),
        (bounds[2]+0.02, bounds[3]+0.02),
        (bounds[0]-0.02, bounds[3]+0.02)
    ])
    
    return {
        'stations': stations_gdf,
        'study_area': study_area,
        'bounds': bounds
    }

def analyze_coverage_gaps(stations_gdf, buffer_km=2):
    """Analyze coverage gaps in existing network"""
    print("Analyzing coverage gaps...")
    
    # Convert buffer to degrees (approx)
    buffer_deg = buffer_km / 111  # 1 degree ≈ 111 km
    
    # Create buffers
    stations_buffered = stations_gdf.copy()
    stations_buffered['geometry'] = stations_gdf.geometry.buffer(buffer_deg)
    
    # Union of all buffers
    covered_area = stations_buffered.unary_union
    
    # Create study area polygon
    bounds = stations_gdf.total_bounds
    study_area = Polygon([
        (bounds[0]-0.03, bounds[1]-0.03),
        (bounds[2]+0.03, bounds[1]-0.03),
        (bounds[2]+0.03, bounds[3]+0.03),
        (bounds[0]-0.03, bounds[3]+0.03)
    ])
    
    # Find uncovered areas
    if covered_area.is_empty:
        uncovered_area = study_area
    else:
        uncovered_area = study_area.difference(covered_area)
    
    # Calculate coverage percentage
    total_area = study_area.area
    covered = covered_area.area if not covered_area.is_empty else 0
    coverage_pct = (covered / total_area) * 100
    
    print(f"  Coverage: {coverage_pct:.1f}% of study area")
    
    return {
        'covered_area': covered_area,
        'uncovered_area': uncovered_area,
        'study_area': study_area,
        'coverage_pct': coverage_pct
    }

def generate_candidate_sites(study_area, bounds, num_sites=50):
    """Generate candidate sites for new stations"""
    print(f"Generating {num_sites} candidate sites...")
    
    # Create grid of points within bounds
    minx, miny, maxx, maxy = bounds
    x_coords = np.linspace(minx, maxx, 20)
    y_coords = np.linspace(miny, maxy, 20)
    
    candidates = []
    for x in x_coords:
        for y in y_coords:
            point = Point(x, y)
            if study_area.contains(point):
                # Random suitability score
                suitability = np.random.uniform(0.3, 0.9)
                candidates.append({
                    'geometry': point,
                    'suitability': suitability
                })
    
    # Select random subset
    if len(candidates) > num_sites:
        import random
        candidates = random.sample(candidates, num_sites)
    
    gdf = gpd.GeoDataFrame(candidates, crs="EPSG:4326")
    return gdf

def optimize_station_locations(candidates, existing_stations, num_new=5):
    """Select optimal locations for new stations"""
    print(f"Selecting {num_new} optimal locations...")
    
    # Get coordinates
    candidate_coords = np.array([[p.x, p.y] for p in candidates.geometry])
    existing_coords = np.array([[p.x, p.y] for p in existing_stations.geometry])
    
    # Combine for distance calculation
    if len(existing_coords) > 0:
        all_coords = np.vstack([existing_coords, candidate_coords])
    else:
        all_coords = candidate_coords
    
    # Get suitability scores
    suitability_scores = candidates['suitability'].values
    
    # Calculate distance matrix
    dist_matrix = distance_matrix(candidate_coords, all_coords)
    
    # Greedy selection: maximize suitability and distance from existing
    selected_indices = []
    remaining_indices = list(range(len(candidate_coords)))
    
    # Start with highest suitability
    first_idx = np.argmax(suitability_scores)
    selected_indices.append(first_idx)
    remaining_indices.remove(first_idx)
    
    # Select remaining stations
    while len(selected_indices) < num_new and remaining_indices:
        best_idx = None
        best_score = -np.inf
        
        for cand_idx in remaining_indices:
            # Calculate min distance to existing or already selected
            if len(selected_indices) > 0:
                selected_coords = candidate_coords[selected_indices]
                min_dist = np.min(np.sqrt(
                    np.sum((candidate_coords[cand_idx] - selected_coords)**2, axis=1)
                ))
            else:
                min_dist = 0.01  # Small value to avoid division by zero
            
            # Score: suitability * distance (encourage spreading out)
            score = suitability_scores[cand_idx] * min_dist
            
            if score > best_score:
                best_score = score
                best_idx = cand_idx
        
        if best_idx is not None:
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
    
    # Get selected sites
    selected_sites = candidates.iloc[selected_indices].copy()
    selected_sites['station_id'] = [f"P{i+1}" for i in range(len(selected_sites))]
    
    return selected_sites

def create_visualizations(stations, coverage_results, candidates, proposed_stations):
    """Create visualizations"""
    print("Creating visualizations...")
    
    # Ensure output directories exist
    os.makedirs('results/maps', exist_ok=True)
    os.makedirs('results/interactive', exist_ok=True)
    os.makedirs('results/reports', exist_ok=True)
    
    # 1. Static Map
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Existing stations
    ax1 = axes[0, 0]
    stations.plot(ax=ax1, color='blue', markersize=100, edgecolor='black')
    for idx, row in stations.iterrows():
        ax1.annotate(row['name'], xy=(row.geometry.x, row.geometry.y),
                    xytext=(5, 5), textcoords='offset points', fontsize=8)
    ax1.set_title('Existing Monitoring Stations')
    ax1.set_xlabel('Longitude')
    ax1.set_ylabel('Latitude')
    
    # Plot 2: Coverage analysis
    ax2 = axes[0, 1]
    # Convert to GeoDataFrame for plotting
    study_gdf = gpd.GeoDataFrame(geometry=[coverage_results['study_area']], crs=stations.crs)
    covered_gdf = gpd.GeoDataFrame(geometry=[coverage_results['covered_area']], crs=stations.crs)
    
    study_gdf.plot(ax=ax2, color='lightgray', alpha=0.3)
    if not coverage_results['covered_area'].is_empty:
        covered_gdf.plot(ax=ax2, color='green', alpha=0.5, label='Covered')
    stations.plot(ax=ax2, color='blue', markersize=80)
    ax2.set_title(f'Coverage Analysis ({coverage_results["coverage_pct"]:.1f}% covered)')
    ax2.legend()
    
    # Plot 3: Candidate sites
    ax3 = axes[1, 0]
    candidates.plot(ax=ax3, c=candidates['suitability'], cmap='viridis', 
                   markersize=50, alpha=0.7, legend=True)
    stations.plot(ax=ax3, color='blue', markersize=80)
    ax3.set_title('Candidate Sites (color = suitability)')
    
    # Plot 4: Proposed stations
    ax4 = axes[1, 1]
    study_gdf.plot(ax=ax4, color='lightgray', alpha=0.2)
    stations.plot(ax=ax4, color='blue', markersize=80, label='Existing')
    proposed_stations.plot(ax=ax4, color='red', markersize=150, 
                          marker='*', label='Proposed')
    for idx, row in proposed_stations.iterrows():
        ax4.annotate(row['station_id'], xy=(row.geometry.x, row.geometry.y),
                    xytext=(8, 8), textcoords='offset points',
                    fontsize=9, fontweight='bold')
    ax4.set_title('Proposed New Stations')
    ax4.legend()
    
    plt.suptitle('Air Quality Monitoring Network Optimization - Colombo', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/maps/air_quality_analysis.png', dpi=300, bbox_inches='tight')
    print("  Saved: results/maps/air_quality_analysis.png")
    
    # 2. Interactive Map
    center_lat = stations.geometry.y.mean()
    center_lon = stations.geometry.x.mean()
    
    m = folium.Map(location=[center_lat, center_lon], zoom_start=12)
    
    # Add existing stations
    for idx, station in stations.iterrows():
        folium.Marker(
            location=[station.geometry.y, station.geometry.x],
            popup=f"<b>{station['name']}</b><br>Type: {station['type']}<br>Year: {station['year']}",
            icon=folium.Icon(color='blue', icon='info-sign')
        ).add_to(m)
    
    # Add proposed stations
    for idx, station in proposed_stations.iterrows():
        folium.Marker(
            location=[station.geometry.y, station.geometry.x],
            popup=f"<b>{station['station_id']}</b><br>Suitability: {station['suitability']:.3f}",
            icon=folium.Icon(color='red', icon='star')
        ).add_to(m)
        
        # Add coverage buffer
        folium.Circle(
            location=[station.geometry.y, station.geometry.x],
            radius=2000,  # 2km in meters
            color='red',
            fill=True,
            fill_opacity=0.1,
            popup=f"{station['station_id']} Coverage Area"
        ).add_to(m)
    
    m.save('results/interactive/air_quality_map.html')
    print("  Saved: results/interactive/air_quality_map.html")
    
    return fig, m

def generate_report(stations, proposed_stations, coverage_pct):
    """Generate analysis report"""
    print("Generating analysis report...")
    
    # Create report data
    report_data = {
        'analysis_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'existing_stations': len(stations),
        'proposed_stations': len(proposed_stations),
        'total_stations_after': len(stations) + len(proposed_stations),
        'current_coverage_pct': coverage_pct,
        'estimated_new_coverage_per_station': 12.6,  # km² per 2km radius
        'avg_suitability': proposed_stations['suitability'].mean(),
        'min_suitability': proposed_stations['suitability'].min(),
        'max_suitability': proposed_stations['suitability'].max()
    }
    
    # Save as JSON
    import json
    with open('results/reports/analysis_report.json', 'w') as f:
        json.dump(report_data, f, indent=2)
    
    # Save station details as CSV
    station_details = []
    
    # Existing stations
    for idx, station in stations.iterrows():
        station_details.append({
            'station_id': f"E{idx+1}",
            'name': station['name'],
            'type': station['type'],
            'status': 'Existing',
            'year': station['year'],
            'longitude': station.geometry.x,
            'latitude': station.geometry.y,
            'suitability': 'N/A'
        })
    
    # Proposed stations
    for idx, station in proposed_stations.iterrows():
        station_details.append({
            'station_id': station['station_id'],
            'name': f"Proposed {station['station_id']}",
            'type': 'To be determined',
            'status': 'Proposed',
            'year': 'N/A',
            'longitude': station.geometry.x,
            'latitude': station.geometry.y,
            'suitability': f"{station['suitability']:.3f}"
        })
    
    details_df = pd.DataFrame(station_details)
    details_df.to_csv('results/reports/station_details.csv', index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("AIR QUALITY MONITORING NETWORK ANALYSIS - SUMMARY")
    print("="*60)
    print(f"\n📊 STATION COUNT:")
    print(f"   • Existing stations: {report_data['existing_stations']}")
    print(f"   • Proposed new stations: {report_data['proposed_stations']}")
    print(f"   • Total stations after: {report_data['total_stations_after']}")
    
    print(f"\n📍 COVERAGE:")
    print(f"   • Current coverage: {report_data['current_coverage_pct']:.1f}%")
    
    print(f"\n⭐ PROPOSED STATION QUALITY:")
    print(f"   • Average suitability: {report_data['avg_suitability']:.3f}")
    print(f"   • Range: {report_data['min_suitability']:.3f} - {report_data['max_suitability']:.3f}")
    
    print("\n📁 OUTPUT FILES CREATED:")
    print("   • Static maps: results/maps/air_quality_analysis.png")
    print("   • Interactive map: results/interactive/air_quality_map.html")
    print("   • Analysis report: results/reports/analysis_report.json")
    print("   • Station details: results/reports/station_details.csv")
    
    print("\n" + "="*60)
    
    return report_data

def analyze_spatial_patterns(stations, pollution_values=None):
    """Perform advanced spatial pattern analysis"""
    print("\n🔬 STEP 8: Analyzing spatial patterns...")
    
    analyzer = SpatialPatternAnalyzer(stations)
    
    # 1. Point distribution analysis
    dist_analysis = analyzer.analyze_point_distribution()
    
    # 2. Hotspot detection
    # Create simulated pollution values if not provided
    if pollution_values is None:
        pollution_values = np.random.uniform(10, 100, len(stations))
    
    # For the simplified version, we'll use the basic hotspot detection
    hotspot_analysis = analyzer.identify_hotspots()
    
    # 3. Create visualization
    analyzer.create_pattern_visualization(
        output_path='results/maps/spatial_patterns_analysis.png'
    )
    
    # Combine results
    combined_results = {
        'distribution': dist_analysis,
        'hotspots': hotspot_analysis,
    }
    
    # Save analysis results
    import json
    os.makedirs('results/reports', exist_ok=True)
    with open('results/reports/spatial_patterns_analysis.json', 'w') as f:
        json.dump(combined_results, f, indent=2)
    
    print("\n📊 SPATIAL PATTERN ANALYSIS RESULTS:")
    print(f"  • Distribution: {dist_analysis.get('distribution_pattern', 'N/A')}")
    print(f"  • Hotspots detected: {hotspot_analysis.get('n_clusters', 0)}")
    print(f"  • Avg nearest distance: {dist_analysis.get('avg_nearest_distance_km', 'N/A'):.1f} km")
    
    return combined_results

def main():
    """Main execution function"""
    print("="*70)
    print("AIR QUALITY MONITORING NETWORK OPTIMIZATION - COLOMBO")
    print("="*70)
    
    # Ensure output directories exist
    os.makedirs('data/output', exist_ok=True)
    os.makedirs('results/maps', exist_ok=True)
    os.makedirs('results/interactive', exist_ok=True)
    os.makedirs('results/reports', exist_ok=True)
    
    # Step 1: Create simulated data
    print("\n📥 STEP 1: Creating simulated data...")
    data = create_simulated_data()
    stations = data['stations']
    
    # Step 2: Analyze coverage gaps
    print("\n🔍 STEP 2: Analyzing coverage gaps...")
    coverage_results = analyze_coverage_gaps(stations, buffer_km=2)
    
    # Step 3: Generate candidate sites
    print("\n📍 STEP 3: Generating candidate sites...")
    candidates = generate_candidate_sites(
        coverage_results['study_area'], 
        data['bounds'],
        num_sites=30
    )
    
    # Step 4: Optimize station locations
    print("\n⚡ STEP 4: Optimizing station locations...")
    proposed_stations = optimize_station_locations(
        candidates, stations, num_new=5
    )
    
    # Step 5: Create visualizations
    print("\n🎨 STEP 5: Creating visualizations...")
    fig, interactive_map = create_visualizations(
        stations, coverage_results, candidates, proposed_stations
    )
    
    # Step 6: Generate report
    print("\n📄 STEP 6: Generating analysis report...")
    report = generate_report(stations, proposed_stations, coverage_results['coverage_pct'])
    
    # Step 7: Spatial pattern analysis
    pattern_results = analyze_spatial_patterns(stations)
    
    # Step 8: Save outputs
    print("\n💾 STEP 8: Saving outputs...")
    stations.to_file('data/output/existing_stations.geojson', driver='GeoJSON')
    proposed_stations.to_file('data/output/proposed_stations.geojson', driver='GeoJSON')
    candidates.to_file('data/output/candidate_sites.geojson', driver='GeoJSON')
    
    print("\n" + "="*70)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\n🔍 TO VIEW RESULTS:")
    print("   • Open 'results/interactive/air_quality_map.html' in a web browser")
    print("   • View 'results/maps/air_quality_analysis.png' for static maps")
    print("   • View 'results/maps/spatial_patterns_analysis.png' for spatial patterns")
    print("   • Check 'results/reports/' for analysis data")
    
    return {
        'stations': stations,
        'proposed_stations': proposed_stations,
        'pattern_analysis': pattern_results,
        'report': report
    }

if __name__ == "__main__":
    # Run the project
    results = main()