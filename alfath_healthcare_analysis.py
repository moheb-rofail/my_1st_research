!pip install -q geopandas osmnx networkx shapely matplotlib pandas scikit-learn

import osmnx as ox
import geopandas as gpd
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans

# ==========================================================
# PART 1: Data Extraction & Baseline Accessibility Analysis
# ==========================================================
place_name = "Al-Fath, Assiut Governorate, Egypt"
METRIC_CRS = "EPSG:32636"
center = (27.1856, 31.2392)

print("1) Loading boundaries and road network for Al-Fath district, Assiut...")
try:
    G = ox.graph_from_place(place_name, network_type="drive")
    boundary = ox.geocode_to_gdf(place_name).to_crs(METRIC_CRS)
except Exception:
    # Fallback in case of naming mismatch on OSM (10 km radius around Al-Fath center)
    G = ox.graph_from_point(center, dist=10000, network_type="drive")
    boundary = None

G_proj = ox.project_graph(G, to_crs=METRIC_CRS)

print("2) Extracting healthcare facilities from OpenStreetMap...")
tags = {"amenity": ["clinic", "hospital", "doctors"], "healthcare": True}
try:
    facilities = ox.features_from_place(place_name, tags)
except Exception:
    facilities = ox.features_from_point(center, tags, dist=10000)

facilities = facilities.copy()
facilities["geometry"] = facilities.geometry.centroid
facilities = facilities.to_crs(METRIC_CRS)
if "name" in facilities.columns:
    facilities["unit_name"] = facilities["name"].fillna("Health Facility")
else:
    facilities["unit_name"] = [f"Unit {i+1}" for i in range(len(facilities))]

print("3) Extracting residential settlements from OpenStreetMap...")
place_tags = {"place": ["city", "town", "village", "hamlet", "suburb"]}
try:
    settlements = ox.features_from_place(place_name, place_tags)
except Exception:
    settlements = ox.features_from_point(center, place_tags, dist=10000)

settlements = settlements.copy()
settlements["geometry"] = settlements.geometry.centroid
settlements = settlements.to_crs(METRIC_CRS)
if "name" in settlements.columns:
    settlements["settlement_name"] = settlements["name"].fillna("Settlement")
else:
    settlements["settlement_name"] = [f"Cluster {i+1}" for i in range(len(settlements))]

print(f"Found {len(facilities)} healthcare facilities and {len(settlements)} residential settlements.")

# Baseline buffers (1.5 km and 3.0 km)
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

# Baseline road-network distance & travel time (30 km/h)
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

results = settlements[["settlement_name", "coverage_status", "nearest_unit", "road_dist_km", "travel_time_min"]]
results.to_csv("alfath_results.csv", index=False, encoding="utf-8-sig")

# ==========================================================
# PART 2: Greedy P-Median Optimization & Benchmarking
# ==========================================================
print("\n4) Running Greedy P-Median optimization to select the top 2 sites...")

s_nodes = [ox.distance.nearest_nodes(G_proj, pt.x, pt.y) for pt in settlements.geometry]
f_nodes = unit_nodes

baseline_dists = np.array(settlements["road_dist_km"].fillna(np.nan).values, dtype=float)
valid_mask = ~np.isnan(baseline_dists)
baseline_avg = baseline_dists[valid_mask].mean()
baseline_cov = (settlements["coverage_status"] != "Gap (> 3 km)").mean() * 100

gap_indices = settlements.index[settlements["coverage_status"] == "Gap (> 3 km)"].tolist()
gap_positions = [settlements.index.get_loc(idx) for idx in gap_indices]

k_new = 2
selected_positions = []
current_dists = baseline_dists.copy()

for step in range(k_new):
    best_pos = None
    best_avg = current_dists[valid_mask].mean()
    best_new_dists = None

    for cand_pos in gap_positions:
        if cand_pos in selected_positions:
            continue
        cand_node = s_nodes[cand_pos]
        trial_dists = current_dists.copy()
        for i, s_node in enumerate(s_nodes):
            if not valid_mask[i]:
                continue
            try:
                d_km = nx.shortest_path_length(G_proj, s_node, cand_node, weight="length") / 1000.0
                if d_km < trial_dists[i]:
                    trial_dists[i] = d_km
            except nx.NetworkXNoPath:
                continue

        trial_avg = trial_dists[valid_mask].mean()
        if trial_avg < best_avg:
            best_avg = trial_avg
            best_pos = cand_pos
            best_new_dists = trial_dists

    if best_pos is not None:
        selected_positions.append(best_pos)
        current_dists = best_new_dists

opt_avg_dist = current_dists[valid_mask].mean()
opt_avg_time = (opt_avg_dist * 1000) / speed_mpm
base_avg_time = (baseline_avg * 1000) / speed_mpm

proposed_geoms = settlements.iloc[selected_positions].geometry
new_buf_3 = pd.concat([facilities.geometry, proposed_geoms]).buffer(3000).union_all()
opt_cov = settlements.geometry.apply(lambda pt: pt.within(new_buf_3)).mean() * 100

print("\n=== Proposed Sites for 2 New Primary Healthcare Units ===")
for i, pos in enumerate(selected_positions, 1):
    name = settlements.iloc[pos]["settlement_name"]
    print(f"Proposed Site {i}: {name}")

comparison_df = pd.DataFrame({
    "Metric": ["3 km Spatial Coverage (%)", "Average Road Distance (km)", "Estimated Travel Time (min)"],
    "Baseline (Current)": [round(baseline_cov, 1), round(baseline_avg, 2), round(base_avg_time, 1)],
    "After Optimization (+2 Units)": [round(opt_cov, 1), round(opt_avg_dist, 2), round(opt_avg_time, 1)],
    "Improvement": [
        f"+{opt_cov - baseline_cov:.1f}%",
        f"-{baseline_avg - opt_avg_dist:.2f} km ({((baseline_avg - opt_avg_dist)/baseline_avg)*100:.1f}%)",
        f"-{base_avg_time - opt_avg_time:.1f} min"
    ]
})

print("\n=== Before vs. After Optimization Summary ===")
print(comparison_df.to_string(index=False))
comparison_df.to_csv("optimization_comparison.csv", index=False, encoding="utf-8-sig")

def evaluate_sites(site_positions):
    dists = baseline_dists.copy()
    for pos in site_positions:
        cand_node = s_nodes[pos]
        for i, s_node in enumerate(s_nodes):
            if not valid_mask[i]:
                continue
            try:
                d_km = nx.shortest_path_length(G_proj, s_node, cand_node, weight="length") / 1000.0
                if d_km < dists[i]:
                    dists[i] = d_km
            except nx.NetworkXNoPath:
                continue
    avg_dist = dists[valid_mask].mean()
    avg_time = (avg_dist * 1000) / speed_mpm
    new_geoms = settlements.iloc[site_positions].geometry
    buf_3_eval = pd.concat([facilities.geometry, new_geoms]).buffer(3000).union_all()
    cov = settlements.geometry.apply(lambda pt: pt.within(buf_3_eval)).mean() * 100
    return cov, avg_dist, avg_time

print("\n5) Running benchmark comparison (Random vs. Euclidean K-Means vs. Proposed Greedy P-Median)...")
rng = np.random.default_rng(42)
rand_covs, rand_dists, rand_times = [], [], []
for _ in range(20):
    rand_pos = rng.choice(gap_positions, size=k_new, replace=False).tolist()
    c, d, t = evaluate_sites(rand_pos)
    rand_covs.append(c)
    rand_dists.append(d)
    rand_times.append(t)

rand_cov = np.mean(rand_covs)
rand_dist = np.mean(rand_dists)
rand_time = np.mean(rand_times)

gap_coords = np.array([[settlements.iloc[p].geometry.x, settlements.iloc[p].geometry.y] for p in gap_positions])
kmeans = KMeans(n_clusters=k_new, random_state=42, n_init=10).fit(gap_coords)
kmeans_positions = []
for center_pt in kmeans.cluster_centers_:
    dists_to_center = np.linalg.norm(gap_coords - center_pt, axis=1)
    sorted_idx = np.argsort(dists_to_center)
    for idx in sorted_idx:
        cand_pos = gap_positions[idx]
        if cand_pos not in kmeans_positions:
            kmeans_positions.append(cand_pos)
            break

km_cov, km_dist, km_time = evaluate_sites(kmeans_positions)
km_names = [settlements.iloc[p]["settlement_name"] for p in kmeans_positions]
opt_names = [settlements.iloc[p]["settlement_name"] for p in selected_positions]

print(f"Sites selected by Euclidean K-Means: {km_names}")
print(f"Sites selected by Proposed Greedy P-Median: {opt_names}")

benchmark_df = pd.DataFrame({
    "Method": [
        "Baseline (No New Units)",
        "Random Placement (Avg. 20 runs)",
        "Euclidean K-Means (+2 Units)",
        "Proposed: Greedy P-Median (+2 Units)"
    ],
    "3 km Coverage (%)": [
        round(baseline_cov, 1),
        round(rand_cov, 1),
        round(km_cov, 1),
        round(opt_cov, 1)
    ],
    "Avg Road Distance (km)": [
        round(baseline_avg, 2),
        round(rand_dist, 2),
        round(km_dist, 2),
        round(opt_avg_dist, 2)
    ],
    "Est. Travel Time (min)": [
        round(base_avg_time, 1),
        round(rand_time, 1),
        round(km_time, 1),
        round(opt_avg_time, 1)
    ]
})

print("\n=== Benchmark Comparison Table ===")
print(benchmark_df.to_string(index=False))
benchmark_df.to_csv("benchmark_comparison.csv", index=False, encoding="utf-8-sig")

# ==========================================================
# PART 3: Plot Optimized Map (Figure 2)
# ==========================================================
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
edges = ox.graph_to_gdfs(G_proj, nodes=False)
edges.plot(ax=ax, linewidth=0.4, color="#cbd5e1", zorder=1)

proposed_geoms.buffer(3000).plot(
    ax=ax, color="#9333ea", alpha=0.14, edgecolor="#7e22ce",
    linewidth=1.2, linestyle="--", zorder=2
)

settlements_opt_cov = settlements.geometry.apply(lambda pt: pt.within(new_buf_3))
settlements[settlements_opt_cov].plot(ax=ax, color="#15803d", markersize=65, edgecolor="white", linewidth=0.7, zorder=3)
settlements[~settlements_opt_cov].plot(ax=ax, color="#dc2626", markersize=65, edgecolor="white", linewidth=0.7, zorder=3)

facilities.plot(ax=ax, color="#1e3a8a", marker="^", markersize=90, edgecolor="white", linewidth=0.7, zorder=4)
proposed_geoms.plot(ax=ax, color="#9333ea", marker="*", markersize=260, edgecolor="white", linewidth=1.0, zorder=5)

for pos in selected_positions:
    row = settlements.iloc[pos]
    ax.annotate(
        f"Proposed:\n{row['settlement_name']}",
        (row.geometry.x, row.geometry.y),
        xytext=(8, 8), textcoords="offset points",
        fontsize=8, fontweight="bold", color="#6b21a8", zorder=6
    )

ax.set_title(
    f"Optimized Healthcare Accessibility (+2 Proposed Units)\n"
    f"Coverage Improved: {baseline_cov:.1f}% → {opt_cov:.1f}% | Avg Dist: {baseline_avg:.2f} → {opt_avg_dist:.2f} km",
    fontsize=11.5, fontweight="bold"
)
ax.set_xlabel("Easting (m) - UTM 36N (EPSG:32636)", fontsize=9)
ax.set_ylabel("Northing (m)", fontsize=9)

legend_el = [
    Line2D([0], [0], marker="*", color="w", label="Proposed New Unit (P-Median)", markerfacecolor="#9333ea", markersize=13),
    Line2D([0], [0], marker="^", color="w", label="Existing Facility (OSM)", markerfacecolor="#1e3a8a", markersize=9),
    Line2D([0], [0], marker="o", color="w", label="Covered (≤ 3 km)", markerfacecolor="#15803d", markersize=8),
    Line2D([0], [0], marker="o", color="w", label="Remaining Gap (> 3 km)", markerfacecolor="#dc2626", markersize=8),
    mpatches.Patch(facecolor="#9333ea", alpha=0.2, edgecolor="#7e22ce", linestyle="--", label="New 3.0 km Buffer"),
]
ax.legend(handles=legend_el, loc="lower right", fontsize=8, frameon=True, facecolor="white")
plt.tight_layout()
plt.savefig("alfath_optimized_map.png", dpi=300, bbox_inches="tight")
plt.show()
