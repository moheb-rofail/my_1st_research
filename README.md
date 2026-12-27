# my_1st_research
# Spatial Analysis and Geographic Accessibility Assessment of Primary Healthcare Units in Al-Fath District, Assiut

An open-source, reproducible Python geospatial pipeline for evaluating primary healthcare accessibility and optimizing new facility locations using **OpenStreetMap**, **Dijkstra's shortest-path algorithm**, and **Greedy P-Median location-allocation optimization**.

This repository accompanies the research manuscript:
> **Moheb Rofail Hakim Bakhit**, *"Spatial Analysis and Geographic Accessibility Assessment of Primary Healthcare Units in Al-Fath District, Assiut Governorate Using GIS and Location-Allocation Optimization"*, 2026.

---

## Key Features
- **Fully Automated Data Extraction:** Retrieves road networks, residential settlements, and healthcare facilities directly from OpenStreetMap via `OSMnx`.
- **Metric Projection:** Reprojects all spatial layers to Egypt's local metric coordinate system (**UTM Zone 36N / `EPSG:32636`**) for accurate distance and buffer calculations.
- **Network Accessibility Analysis:** Computes baseline 1.5 km and 3.0 km spatial coverage buffers, actual road-network distances (Dijkstra's algorithm), and estimated travel times assuming local rural transit speeds (**30 km/h**).
- **Location-Allocation Optimization:** Implements a **Greedy P-Median** model ($k = 2$) to select optimal candidate sites from underserved settlements (`Gap > 3.0 km`).
- **Benchmarking:** Compares the proposed model head-to-head against **Random Placement** (20-run average) and **Euclidean K-Means** clustering on the same road network.
- **Publication-Ready Visualizations:** Exports high-resolution (300 DPI) accessibility maps, a baseline coverage donut chart, and a multi-panel benchmark bar chart.

---

## Repository Structure
```text
├── alfath_healthcare_analysis.py   # Complete unified Python script (or .ipynb notebook)
├── alfath_results.csv              # Baseline accessibility metrics per settlement
├── optimization_comparison.csv     # Before vs. after Greedy P-Median summary
├── benchmark_comparison.csv        # Head-to-head benchmark comparison table
├── alfath_accessibility_map.png    # Figure 1: Baseline spatial accessibility map
├── alfath_optimized_map.png        # Figure 2: Optimized map (+2 proposed units)
├── fig3_baseline_coverage_pie.png  # Figure 3: Baseline coverage donut chart
├── fig4_benchmark_comparison_bars.png # Figure 4: Multi-panel benchmark bar chart
└── README.md
