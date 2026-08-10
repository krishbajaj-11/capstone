# DBSCAN CUDA Project: One-Stop Report and Code Walkthrough

## 1) Project Summary

This repository implements DBSCAN clustering for 2D points in two variants:

- CPU version in C++
- GPU version in CUDA

It also contains a React + Leaflet visualization app that reads the latest DBSCAN CSV output and plots clusters on a map.

## 2) Current Repository Layout (After Cleanup)

Main active paths:

- dataset/dataset.txt
- dbscan_cpu.cpp
- dbscan_gpu.cu
- dbscan_cpu (compiled binary)
- dbscan_gpu (compiled binary)
- out/
- pothole-map/
- .vscode/settings.json

The workflow is simple: read dataset -> cluster -> write outputs in out/ -> visualize in pothole-map.

## 3) DBSCAN Basics Used Here

DBSCAN groups points by density using two parameters:

- epsilon (EPS): neighborhood radius
- minPts (MINPTS): minimum neighbors to form a dense core point

Point status convention in this codebase:

- positive value: assigned cluster ID
- 0 in final exported files: noise/unclustered point
- internal temporary states differ between CPU and GPU implementations

## 4) CPU Code Deep Dive (dbscan_cpu.cpp)

### 4.1 Compile-Time Parameters

Key macros at top of file:

- DATASET_CAPACITY: max rows read from input file
- DIMENTION: fixed at 2 (x and y)
- ELIPSON: epsilon radius
- MIN_POINTS: minPts threshold

Note: names are intentionally kept as in source even if misspelled (DIMENTION, ELIPSON).

### 4.2 Input Parsing

Function: importDataset

- Opens the dataset file.
- Reads line by line up to DATASET_CAPACITY.
- Parses two floating-point numbers per line.
- Supports separators with spaces, commas, or tabs.
- Returns actual row count loaded.

### 4.3 Class Structure

Class: DBSCAN

Core members:

- dataset: in-memory 2D array copy
- dataSize: number of points actually loaded
- clusters: output labels per point
- elipson, minPoints: active algorithm thresholds
- cluster: running cluster index

### 4.4 Distance and Neighbor Query

Functions:

- getDistance(center, neighbor)
  - returns squared Euclidean distance in 2D
- findNeighbors(pos)
  - scans entire dataset and returns indices whose distance is below EPS squared

This is O(n) per query, so overall CPU complexity is near O(n^2) for large datasets.

### 4.5 Cluster Expansion Logic

Function: run

State usage:

- 0: unprocessed
- -1: noise (temporary internal state)
- >0: assigned cluster ID

Algorithm behavior:

1. For each unprocessed point, compute neighbors.
2. If neighbors < MIN_POINTS, mark as noise.
3. Else start a new cluster.
4. Expand cluster by iterating neighbor list.
5. For each neighbor:
   - noise becomes cluster member
   - unprocessed points join cluster
   - if neighbor is core (enough neighbors), append its neighbors to expansion list

This is standard DBSCAN expansion using a dynamic frontier list.

### 4.6 Output Generation

Function: results

- Prints number of clusters and noise count.
- Converts internal noise state (-1) to exported value 0.
- Writes:
  - out/cpu_dbscan_output.txt (single label per line)
  - out/cpu_dbscan_points.csv with header x,y,cluster

## 5) GPU Code Deep Dive (dbscan_gpu.cu)

### 5.1 Compile-Time Parameters

Important macros:

- DATASET_CAPACITY
- DIMENSION = 2
- THREAD_BLOCKS = 512
- THREAD_COUNT = 1024
- MAX_SEEDS = 1024
- EXTRA_COLLISION_SIZE = 128
- MINPTS = 20
- EPS = 0.0025
- UNPROCESSED = -1
- NOISE = -2

GPU run behavior is tuned by these constants. They are the first place to tune performance and cluster sensitivity.

### 5.2 Main Flow in main

High-level steps:

1. Read dataset from file into host array.
2. Allocate device buffers:
   - d_dataset
   - d_cluster
   - d_seedList
   - d_seedLength
   - d_collisionMatrix
   - d_extraCollision
3. Initialize state with cudaMemcpy/cudaMemset.
4. Run loop:
   - MonitorSeedPoints on CPU side orchestrates block seeds and merges collisions.
   - DBSCAN kernel expands current seeds in parallel.
5. Finalize with GetDbscanResult and write output files.

Timing is measured using CUDA events around the loop.

### 5.3 Why MonitorSeedPoints Exists

The kernel expands local block chains, but global cluster consistency requires merge logic. MonitorSeedPoints does that on host side:

- If any block still has seed points, continue GPU expansion.
- If all seed lists are empty, inspect collision matrices.
- Build connected components of collided chains.
- Merge compatible chains into unified clusters.
- Refill seeds from remaining UNPROCESSED points.
- Return completion status when all points are consumed.

This function is the bridge between local parallel expansion and global cluster reconciliation.

### 5.4 Kernel Logic (DBSCAN)

Kernel: DBSCAN(...)

Per block behavior:

- Pop one seed point from block-local seed list.
- Every thread checks subset of points for distance to that seed.
- Shared counter neighborCount tracks total neighbors.
- If dense enough (>= MINPTS):
  - seed becomes cluster member
  - neighbors are marked via MarkAsCandidate
- Else mark seed as NOISE.

Shared memory is used for seed metadata and a small neighbor buffer for first MINPTS neighbors.

### 5.5 Atomic State Transitions (MarkAsCandidate)

Device function: MarkAsCandidate

Uses atomicCAS to safely update point ownership:

- UNPROCESSED -> chainID: point newly claimed by current chain
- oldState >= THREAD_BLOCKS: record extra collision
- oldState within [0, THREAD_BLOCKS): record direct chain collision in matrix
- oldState == NOISE: try promoting noise point into cluster

This is where race-safe cluster growth and collision logging happen.

### 5.6 Final Result Packaging

Function: GetDbscanResult

- Copies cluster labels and dataset back to host.
- Collapsed chain IDs are remapped into compact cluster IDs 1..K.
- Noise is exported as 0.
- Writes:
  - out/gpu_dbscan_output.txt
  - out/gpu_dbscan_points.csv

## 6) Frontend Code Deep Dive (pothole-map)

### 6.1 API Source Selection

File: pothole-map/vite.config.js

Custom dev middleware route /api/dbscan-points:

- Checks for ../out/gpu_dbscan_points.csv and ../out/cpu_dbscan_points.csv.
- Picks the most recently modified file.
- Returns CSV to the browser with header X-Dbscan-File.

This means frontend automatically follows your latest run (CPU or GPU).

### 6.2 Data Parsing and Rendering

File: pothole-map/src/App.jsx

Important pieces:

- parseClusterCsv: parses x,y,cluster CSV rows
- parseDataset: fallback parser for raw dataset file
- colorForCluster: deterministic color mapping per cluster ID
- samplePoints: caps rendered points for performance
- FitToPoints: auto-zooms map bounds to loaded points

Load sequence in app:

1. Try /api/dbscan-points first.
2. If unavailable, load /dataset.txt fallback.
3. Show stats: total points, rendered points, cluster count, noise count, source file.

### 6.3 App Bootstrapping

File: pothole-map/src/main.jsx

- Initializes React root and mounts App component.

File: pothole-map/src/styles.css

- Page card layout, control styling, map sizing, and responsive behavior.

## 7) Output Files and Meaning

- out/cpu_dbscan_output.txt
  - Cluster label per input row from CPU run

- out/gpu_dbscan_output.txt
  - Cluster label per input row from GPU run

- out/cpu_dbscan_points.csv
  - CPU points and labels (x,y,cluster)

- out/gpu_dbscan_points.csv
  - GPU points and labels (x,y,cluster)

- out/cpu_cls_out.txt, out/gpu_cls_out.txt
  - Cluster membership index listings from a prior transformation pass

## 8) How To Run

Run all commands from repository root unless specified otherwise.

### 8.1 CPU Version

If already compiled:

~~~bash
./dbscan_cpu ./dataset/dataset.txt
~~~

Build then run:

~~~bash
g++ -O2 -std=c++17 dbscan_cpu.cpp -o dbscan_cpu
./dbscan_cpu ./dataset/dataset.txt
~~~

### 8.2 GPU Version

If already compiled:

~~~bash
./dbscan_gpu ./dataset/dataset.txt
~~~

Build then run:

~~~bash
nvcc -O2 -std=c++14 dbscan_gpu.cu -o dbscan_gpu
./dbscan_gpu ./dataset/dataset.txt
~~~

### 8.3 Frontend Map

~~~bash
cd pothole-map
npm install
npm run dev
~~~

Then open the local URL printed by Vite.

## 9) One Command Sequence (Typical Session)

~~~bash
# 1) CPU output
./dbscan_cpu ./dataset/dataset.txt

# 2) GPU output
./dbscan_gpu ./dataset/dataset.txt

# 3) Visualize latest output in UI
cd pothole-map
npm run dev
~~~

## 10) Parameter Tuning Guide

If you want different clustering behavior:

- CPU file: edit ELIPSON and MIN_POINTS in dbscan_cpu.cpp
- GPU file: edit EPS and MINPTS in dbscan_gpu.cu

General effect:

- Increase epsilon: larger neighborhoods, fewer/larger clusters, less noise
- Decrease epsilon: smaller neighborhoods, more/smaller clusters, more noise
- Increase minPts: stricter density requirement, more noise
- Decrease minPts: easier cluster formation

After changes, rebuild corresponding binary and rerun.

## 11) Troubleshooting

- GPU binary fails:
  - verify NVIDIA driver and CUDA runtime
  - rebuild with nvcc

- Empty or stale map view:
  - ensure out/gpu_dbscan_points.csv or out/cpu_dbscan_points.csv exists
  - rerun clustering, then refresh map
  - restart dev server if needed

- Output files do not update:
  - verify dataset path
  - verify current directory is repository root when running binaries

## 12) Quick Cheat Sheet

~~~bash
# CPU
./dbscan_cpu ./dataset/dataset.txt

# GPU
./dbscan_gpu ./dataset/dataset.txt

# UI
cd pothole-map && npm run dev
~~~

