# DBSCAN — Density-Based Clustering

## 1. Introduction

DBSCAN stands for **Density-Based Spatial Clustering of Applications with Noise**.

It is an unsupervised machine learning algorithm that groups closely packed data points into clusters and identifies isolated points as noise.

Unlike K-Means, DBSCAN does not require the number of clusters to be specified beforehand.

## 2. Important Concepts

### Core Point
A point having at least `min_samples` points in its `eps` neighborhood, including itself.

### Border Point
A point that does not satisfy the core-point requirement but lies within the neighborhood of a core point.

### Noise Point
A point that is neither a core point nor density-reachable from a core point. DBSCAN labels noise as `-1`.

## 3. Important Parameters

### eps (Epsilon)
Defines the maximum distance between two points for them to be considered neighbors.

- Small eps: fewer neighbors and potentially more noise.
- Large eps: more neighbors and potentially merged clusters.

### min_samples
Minimum number of points required in an eps neighborhood to form a core point.

- Small value: clusters form more easily.
- Large value: denser regions are required.

Both parameters influence the clustering result.

## 4. How DBSCAN Works

1. Select an unvisited point.
2. Find its neighbors within eps.
3. If it has enough neighbors, identify it as a core point.
4. Expand the cluster using density-connected points.
5. Otherwise, initially mark it as noise.
6. Continue until all points have been visited.

A point initially marked as noise can later become a border point.

## 5. K-Distance Graph

A k-distance graph helps estimate a suitable eps value.

Steps:
1. Find the distance to each point's kth nearest neighbor.
2. Sort the distances.
3. Plot the sorted distances.
4. Identify the elbow where distances begin increasing sharply.
5. Use that region as a candidate eps and validate experimentally.

The elbow is an estimate, not a guaranteed optimal value.

## 6. Silhouette Score

Measures how well-separated clusters are.

- Close to +1: well-separated clusters.
- Around 0: overlapping clusters.
- Negative: potentially incorrect assignments.

For this project, silhouette score was calculated after excluding noise points.

Silhouette score should be interpreted alongside visual inspection, especially for irregularly shaped clusters.

## 7. DBSCAN vs K-Means

| K-Means | DBSCAN |
|---|---|
| Centroid-based | Density-based |
| Requires K beforehand | Does not require K |
| Assigns every point to a cluster | Identifies noise |
| Struggles with irregular shapes | Handles irregular shapes |
| Sensitive to outliers | Can identify outliers |
| Requires feature scaling for distance-based clustering | Requires feature scaling for distance-based clustering |

## 8. Advantages

- Does not require the number of clusters beforehand.
- Identifies noise and outliers.
- Detects irregularly shaped clusters.
- Useful for spatial and geographic clustering.

## 9. Limitations

- Choosing eps and min_samples can be difficult.
- Struggles with clusters having significantly different densities.
- Can struggle with high-dimensional data.
- Sensitive to distance metric and feature scaling.

## 10. Hands-on Project

**Dataset:** Synthetic Make Moons dataset.

Generated using:
- 500 samples
- 2 features
- Noise = 0.08
- Random state = 42

### Initial DBSCAN Results

Parameters:
- eps = 0.3
- min_samples = 5

Results:
- Number of clusters = 2
- Noise points = 0

### Parameter Experiments

| eps | Clusters | Noise |
|---:|---:|---:|
| 0.15 | 5 | 28 |
| 0.17 | 4 | 18 |
| 0.20 | 4 | 7 |
| 0.25 | 2 | 0 |
| 0.30 | 2 | 0 |

### Silhouette Comparison

| eps | Silhouette Score |
|---:|---:|
| 0.25 | 0.3833 |
| 0.30 | 0.3869 |

Both settings identified two clusters without noise. The slightly higher silhouette score at 0.30 does not alone establish that it is the better clustering.

### min_samples Experiments

With eps = 0.3:

| min_samples | Clusters | Noise |
|---:|---:|---:|
| 3 | 1 | 0 |
| 5 | 2 | 0 |
| 10 | 2 | 1 |
| 15 | 2 | 2 |
| 20 | 4 | 9 |
| 30 | 2 | 201 |

These experiments demonstrate how density requirements affect cluster formation and noise detection.

## 11. Important Interview Questions

1. What is DBSCAN?
2. What are core, border, and noise points?
3. What is eps?
4. What is min_samples?
5. How does DBSCAN differ from K-Means?
6. How do you choose eps?
7. What is a k-distance graph?
8. Can DBSCAN identify irregularly shaped clusters?
9. What happens when eps is too large?
10. What are the limitations of DBSCAN?

## Key Takeaway

DBSCAN is a density-based clustering algorithm that identifies dense regions as clusters and sparse regions as noise. Its ability to discover irregularly shaped clusters makes it useful for many real-world clustering problems.