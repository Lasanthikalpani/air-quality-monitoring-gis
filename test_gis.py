import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import folium
import rasterio
from shapely.geometry import Point, Polygon

print("✅ Testing GIS environment...")

# Test 1: Basic imports
print("1. Basic imports: SUCCESS")

# Test 2: Create a simple GeoDataFrame
data = {
    'City': ['Colombo', 'Kandy', 'Galle'],
    'Latitude': [6.9271, 7.2906, 6.0535],
    'Longitude': [79.8612, 80.6337, 80.2210]
}

df = pd.DataFrame(data)
geometry = [Point(lon, lat) for lon, lat in zip(df['Longitude'], df['Latitude'])]
gdf = gpd.GeoDataFrame(df, geometry=geometry, crs='EPSG:4326')

print(f"2. Created GeoDataFrame with {len(gdf)} points: SUCCESS")

# Test 3: Create a simple map
m = folium.Map(location=[6.9271, 79.8612], zoom_start=8)
for idx, row in gdf.iterrows():
    folium.Marker(
        location=[row['Latitude'], row['Longitude']],
        popup=row['City']
    ).add_to(m)

m.save('test_map.html')
print("3. Created interactive map (test_map.html): SUCCESS")

# Test 4: Create a plot
fig, ax = plt.subplots(figsize=(10, 6))
gdf.plot(ax=ax, color='red', markersize=50)
ax.set_title('Test GIS Visualization')
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
plt.savefig('test_plot.png', dpi=300, bbox_inches='tight')
plt.close()

print("4. Created static plot (test_plot.png): SUCCESS")

print("\n🎉 All tests passed! Your GIS environment is ready.")
print("\nNext: Run your main project script:")
print("python main.py")