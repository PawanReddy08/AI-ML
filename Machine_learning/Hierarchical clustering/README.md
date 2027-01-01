# Hierarchical Clustering

## 1. Introduction
Hierarchical Clustering is an **unsupervised machine learning algorithm** that groups similar data points into clusters by building a tree-like structure called a hierarchy.

Unlike K-Means, it does not require the number of clusters during the initial hierarchy-building process. We can inspect a dendrogram and choose the number of clusters by cutting the hierarchy.

## 2. Types of Hierarchical Clustering

### Agglomerative Clustering (Bottom-Up)
- Starts with every data point as an individual cluster.
- Repeatedly merges the closest clusters.
- Continues until all points form one cluster or the desired number of clusters is reached.
- Most commonly used hierarchical clustering approach.

### Divisive Clustering (Top-Down)
- Starts with all data points in one cluster.
- Repeatedly splits clusters into smaller clusters.
- Continues until the stopping condition is reached.

## 3. Dendrogram
A dendrogram is a tree-like diagram that represents how clusters are merged during hierarchical clustering.

Important components:
- **Leaves:** Individual data points.
- **Branches:** Cluster merging operations.
- **Height:** Distance at which two clusters are merged.
- **Horizontal Cut:** A cut across the dendrogram determines the number of clusters.

A large vertical gap between merges can indicate a useful place to cut the dendrogram.

## 4. Linkage Methods

Linkage determines how the distance between two clusters is calculated.

### Single Linkage
- Uses the minimum distance between any two points from different clusters.
- Can create long, chain-like clusters.
- Sensitive to noise and chaining effects.

### Complete Linkage
- Uses the maximum distance between any two points from different clusters.
- Usually produces compact clusters.
- Can be sensitive to outliers.

### Average Linkage
- Uses the average distance between all pairs of points from different clusters.
- Provides a compromise between single and complete linkage.

### Ward Linkage
- Merges clusters by minimizing the increase in within-cluster variance.
- Generally produces compact clusters.
- Commonly used with Euclidean distance.

**Note:** Ward linkage is based on squared Euclidean distance and should be used with Euclidean geometry.

## 5. Agglomerative Clustering Workflow

1. Generate or collect the dataset.
2. Explore and visualize the data.
3. Scale features when they have different ranges.
4. Calculate hierarchical relationships using linkage.
5. Plot a dendrogram.
6. Select the number of clusters.
7. Train Agglomerative Clustering.
8. Visualize the resulting clusters.
9. Evaluate using Silhouette Score.

## 6. Important Parameters

| Parameter | Description |
|---|---|
| `n_clusters` | Number of clusters to generate |
| `linkage` | Method used to calculate cluster distances |
| `metric` | Distance metric used to calculate distances |
| `distance_threshold` | Distance threshold used to determine cluster formation |

`n_clusters` and `distance_threshold` cannot both be set to a non-None value.

## 7. Silhouette Score

Silhouette Score evaluates how well-separated the generated clusters are.

Range: -1 to +1.

- Close to +1: Well-separated clusters.
- Close to 0: Overlapping clusters.
- Negative: Some points may be assigned to the wrong clusters.

Formula:

Silhouette Score = (b - a) / max(a, b)

Where:
- `a` = Average distance between a point and other points in its own cluster.
- `b` = Minimum average distance between a point and points in another cluster.

## 8. Project Results

**Dataset:** Synthetic dataset generated using `make_blobs()`.

- Samples: 300
- Features: 2
- Generated centers: 3
- Cluster standard deviation: 1.5
- Random state: 42
- Scaling: StandardScaler
- Algorithm: Agglomerative Clustering
- Number of clusters: 3
- Linkage method: Ward

**Silhouette Score:** 0.50446

Interpretation: The score indicates reasonably separated clusters, with some possible overlap.

## 9. Advantages

- Does not require choosing the number of clusters to build the full hierarchy.
- Dendrogram provides a visual representation of cluster relationships.
- Can reveal nested cluster structures.
- Supports different linkage methods.

## 10. Limitations

- Computationally expensive for large datasets.
- Sensitive to feature scaling and distance measurements.
- Early merging decisions generally cannot be reversed.
- Different linkage methods can produce different results.
- Noise and outliers can affect cluster formation.

## 11. K-Means vs Hierarchical Clustering vs DBSCAN

| Feature | K-Means | Hierarchical | DBSCAN |
|---|---|---|---|
| Approach | Centroid-based | Tree-based | Density-based |
| Requires K | Yes | For a fixed final cluster count | No |
| Detects noise | No | No | Yes |
| Cluster shape | Mostly spherical | Depends on linkage | Arbitrary shapes |
| Main parameters | K | K, linkage | eps, min_samples |

## 12. Important Interview Questions

1. What is Hierarchical Clustering?
2. What is the difference between Agglomerative and Divisive Clustering?
3. What is a dendrogram?
4. Explain Single, Complete, Average and Ward linkage.
5. Why is feature scaling important?
6. How do you select the number of clusters using a dendrogram?
7. What is the difference between K-Means and Hierarchical Clustering?
8. What are the advantages and limitations of Hierarchical Clustering?
9. What is the Silhouette Score?
10. Why is Ward linkage commonly used?

## 13. Key Takeaways

- Hierarchical Clustering builds a hierarchy of clusters.
- Agglomerative is the commonly used bottom-up approach.
- A dendrogram helps visualize cluster merging.
- Linkage determines how distances between clusters are calculated.
- Ward linkage minimizes the increase in within-cluster variance.
- Silhouette Score helps evaluate cluster separation.
- Feature scaling is important when features have different ranges.

---

**Project Status:** Completed