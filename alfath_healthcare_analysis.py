!pip install -q geopandas osmnx networkx shapely matplotlib pandas

import osmnx as ox
import geopandas as gpd
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

place_name = "Al-Fath, Assiut Governorate, Egypt"
METRIC_CRS = "EPSG:32636"

print("1) Loading boundaries and road network for Al-Fath district, Assiut...")
try:
    G = ox.graph_from_place(place_name, network_type="drive")
    boundary = ox.geocode_to_gdf(place_name).to_crs(METRIC_CRS)
except Exception:
    # Fallback in case of naming mismatch on OSM (10 km radius around Al-Fath center)
    center = (27.1856, 31.2392)
    G = ox.graph_from_point(center, dist=10000, network_type="drive")
    boundary = None

G_proj = ox.project_graph(G, to_crs=METRIC_CRS)

print("2) Extracting healthcare facilities and units registered on OpenStreetMap...")
tags = {"amenity": ["clinic", "hospital", "doctors"], "healthcare": True}
try:
    facilities = ox.features_from_place(place_name, tags)
except Exception:
    facilities = ox.features_from_point((27.1856, 31.2392), tags, dist=10000)

# Convert polygons to points (Centroid) and clean the data
facilities = facilities.copy()
facilities["geometry"] = facilities.geometry.centroid
facilities = facilities.to_crs(METRIC_CRS)
if "name" in facilities.columns:
    facilities["unit_name"] = facilities["name"].fillna("Health Facility")
else:
    facilities["unit_name"] = [f"Unit {i+1}" for i in range(len(facilities))]

# Extract residential settlements (cities/towns/villages/hamlets/suburbs) from OSM
place_tags = {"place": ["city", "town", "village", "hamlet", "suburb"]}
try:
    settlements = ox.features_from_place(place_name, place_tags)
except Exception:
    settlements = ox.features_from_point((27.1856, 31.2392), place_tags, dist=10000)

settlements = settlements.copy()
settlements["geometry"] = settlements.geometry.centroid
settlements = settlements.to_crs(METRIC_CRS)
if "name" in settlements.columns:
    settlements["settlement_name"] = settlements["name"].fillna("Settlement")
else:
    settlements["settlement_name"] = [f"Cluster {i+1}" for i in range(len(settlements))]

print(f"Found {len(facilities)} healthcare facilities and {len(settlements)} residential settlements.")

# 3) Calculate service coverage buffers (1.5 km and 3.0 km)
buf_1_5 = facilities.geometry.buffer(1500)
buf_3 = facilities.geometry.buffer(3000)
union_1_5 = buf_1_5.unary_union
union_3 = buf_3.unary_union

def classify(pt):
    if pt.within(union_1_5):
        return "High (<= 1.5 km)"
    elif pt.within(union_3):
        return "Moderate (1.5-3 km)"
    return "Gap (> 3 km)"

settlements["coverage_status"] = settlements.geometry.apply(classify)

# 4) Compute actual road-network distance and travel time (30 km/h)
unit_nodes = [ox.distance.nearest_nodes(G_proj, pt.x, pt.y) for pt in facilities.geometry]
speed_mpm = (30.0 * 1000) / 60.0

dists, times, nearest_names = [], [], []
for _, row in settlements.iterrows():
    s_node = ox.distance.nearest_nodes(G_proj, row.geometry.x, row.geometry.y)
    min_d = float("inf")
    best_u = "N/A"
    for i, u_node in enumerate(unit_nodes):
        try:
            d = nx.shortest_path_length(G_proj, s_node, u_node, weight="length")
            if d < min_d:
                min_d = d
                best_u = facilities.iloc[i]["unit_name"]
        except nx.NetworkXNoPath:
            continue
    dists.append(round(min_d / 1000, 2) if min_d != float("inf") else None)
    times.append(round(min_d / speed_mpm, 1) if min_d != float("inf") else None)
    nearest_names.append(best_u)

settlements["nearest_unit"] = nearest_names
settlements["road_dist_km"] = dists
settlements["travel_time_min"] = times

# Save results table to CSV
results = settlements[["settlement_name", "coverage_status", "nearest_unit", "road_dist_km", "travel_time_min"]]
results.to_csv("alfath_results.csv", index=False, encoding="utf-8-sig")

cov_pct = (settlements["coverage_status"] != "Gap (> 3 km)").mean() * 100
print(f"\nSpatial coverage rate within 3 km: {cov_pct:.1f}%")
print(f"Average road distance: {settlements['road_dist_km'].mean():.2f} km")
print(f"Average travel time: {settlements['travel_time_min'].mean():.1f} min")
print("\nTable saved to: alfath_results.csv")
print(results.head(15).to_string(index=False))

# 5) Plot and save the spatial accessibility map
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
edges = ox.graph_to_gdfs(G_proj, nodes=False)
edges.plot(ax=ax, linewidth=0.4, color="#cbd5e1", zorder=1)
if boundary is not None:
    boundary.boundary.plot(ax=ax, color="#334155", linewidth=1.2, zorder=2)

buf_3.plot(ax=ax, color="#3b82f6", alpha=0.10, edgecolor="#2563eb", linewidth=0.6, linestyle="--", zorder=2)
buf_1_5.plot(ax=ax, color="#10b981", alpha=0.15, edgecolor="#059669", linewidth=0.8, zorder=3)

colors = {"High (<= 1.5 km)": "#15803d", "Moderate (1.5-3 km)": "#d97706", "Gap (> 3 km)": "#dc2626"}
for status, c in colors.items():
    sub = settlements[settlements["coverage_status"] == status]
    if not sub.empty:
        sub.plot(ax=ax, color=c, markersize=70, edgecolor="white", linewidth=0.8, zorder=4)

facilities.plot(ax=ax, color="#1e3a8a", marker="^", markersize=110, edgecolor="white", linewidth=0.8, zorder=5)

ax.set_title(f"Spatial Accessibility of Healthcare Units - Al-Fath, Assiut\n3 km Coverage: {cov_pct:.1f}%", fontsize=12, fontweight="bold")
ax.set_xlabel("Easting (m) - UTM 36N (EPSG:32636)", fontsize=9)
ax.set_ylabel("Northing (m)", fontsize=9)

legend_el = [
    Line2D([0], [0], marker="^", color="w", label="Healthcare Unit (OSM)", markerfacecolor="#1e3a8a", markersize=10),
    Line2D([0], [0], marker="o", color="w", label="High (<= 1.5 km)", markerfacecolor="#15803d", markersize=8),
    Line2D([0], [0], marker="o", color="w", label="Moderate (1.5-3 km)", markerfacecolor="#d97706", markersize=8),
    Line2D([0], [0], marker="o", color="w", label="Gap (> 3 km)", markerfacecolor="#dc2626", markersize=8),
    mpatches.Patch(facecolor="#10b981", alpha=0.2, edgecolor="#059669", label="1.5 km Buffer"),
    mpatches.Patch(facecolor="#3b82f6", alpha=0.15, edgecolor="#2563eb", linestyle="--", label="3.0 km Buffer"),
]
ax.legend(handles=legend_el, loc="lower right", fontsize=8, frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig("alfath_accessibility_map.png", dpi=300, bbox_inches="tight")
plt.show()
