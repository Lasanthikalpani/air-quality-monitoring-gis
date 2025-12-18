"""
Main script for Air Quality Monitoring Network Optimization
"""
import sys
import os
sys.path.append('src')

from data_loader import DataLoader
from analysis import AirQualityAnalyzer
from optimization import StationOptimizer
from visualization import GISVisualizer
from utils import load_config

def main():
    """Main execution function"""
    print("="*70)
    print("AIR QUALITY MONITORING NETWORK OPTIMIZATION")
    print("="*70)
    
    # Load configuration
    config = load_config("config.yaml")
    
    # Step 1: Load data
    print("\n📥 STEP 1: Loading data...")
    loader = DataLoader()
    data = loader.load_all_data()
    
    # Step 2: Perform analysis
    print("\n🔍 STEP 2: Performing GIS analysis...")
    analyzer = AirQualityAnalyzer(data)
    
    # Calculate pollution potential
    pollution = analyzer.calculate_pollution_potential()
    
    # Analyze coverage gaps
    coverage = analyzer.analyze_coverage_gaps(
        buffer_radius=config['analysis']['station_buffer_radius']
    )
    
    # Calculate site suitability
    suitability = analyzer.calculate_site_suitability(
        weights=config['weights']
    )
    
    # Generate candidate sites
    candidates = analyzer.generate_candidate_sites(
        num_sites=config['analysis']['num_candidate_sites']
    )
    
    # Step 3: Optimize station locations
    print("\n⚡ STEP 3: Optimizing station locations...")
    optimizer = StationOptimizer(candidates, data['existing_stations'])
    
    # Choose optimization method
    method = "p_median"  # Options: "p_median", "coverage", "cluster"
    
    if method == "p_median":
        proposed_stations = optimizer.p_median_optimization(
            num_new=config['analysis']['num_new_stations']
        )
    elif method == "coverage":
        proposed_stations = optimizer.maximize_coverage(
            num_new=config['analysis']['num_new_stations']
        )
    else:  # cluster
        proposed_stations = optimizer.cluster_based_selection(
            num_new=config['analysis']['num_new_stations']
        )
    
    # Step 4: Create visualizations
    print("\n🎨 STEP 4: Creating visualizations...")
    visualizer = GISVisualizer(data, analyzer.results)
    
    # Create static map
    static_map = visualizer.create_comprehensive_map(proposed_stations)
    
    # Create interactive map
    interactive_map = visualizer.create_interactive_map(proposed_stations)
    
    # Step 5: Generate report
    print("\n📄 STEP 5: Generating analysis report...")
    report = visualizer.generate_report(proposed_stations)
    
    # Step 6: Save outputs
    print("\n💾 STEP 6: Saving outputs...")
    
    # Save proposed stations
    if config['output']['save_results']:
        os.makedirs('data/output', exist_ok=True)
        
        # Save as GeoJSON
        proposed_stations.to_file('data/output/proposed_stations.geojson', driver='GeoJSON')
        print("   • Saved proposed stations: data/output/proposed_stations.geojson")
        
        # Save candidate sites
        candidates.to_file('data/output/candidate_sites.geojson', driver='GeoJSON')
        print("   • Saved candidate sites: data/output/candidate_sites.geojson")
    
    print("\n" + "="*70)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("="*70)
    
    print("\n📁 OUTPUT FILES CREATED:")
    print("   1. Static maps: results/maps/air_quality_analysis.png")
    print("   2. Interactive map: results/interactive/air_quality_map.html")
    print("   3. Analysis report: results/reports/analysis_report.json")
    print("   4. Station details: results/reports/station_details.csv")
    print("   5. Proposed stations: data/output/proposed_stations.geojson")
    print("   6. Candidate sites: data/output/candidate_sites.geojson")
    
    print("\n🔍 TO VIEW RESULTS:")
    print("   • Open 'results/interactive/air_quality_map.html' in a web browser")
    print("   • Check 'results/reports/' for analysis data")
    print("   • View 'results/maps/' for visualization images")
    
    return {
        'data': data,
        'analysis_results': analyzer.results,
        'proposed_stations': proposed_stations,
        'report': report
    }

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('data/output', exist_ok=True)
    os.makedirs('results/maps', exist_ok=True)
    os.makedirs('results/interactive', exist_ok=True)
    os.makedirs('results/reports', exist_ok=True)
    
    # Run the project
    results = main()