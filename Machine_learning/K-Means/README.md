# K-Means Clustering

## 1. What is K-Means?

K-Means is an **unsupervised machine learning algorithm** used for clustering.

It divides data points into K groups based on similarity.

The objective is to group similar data points together and keep different groups separated.

### Real-world applications
- Customer segmentation.
- Grouping products.
- Document clustering.
- Image segmentation.
- Market research.

---

## 2. What is Clustering?

Clustering is an unsupervised learning technique that groups similar data points together.

Unlike classification, clustering doesn't require predefined target labels.

Example: A shopping company groups customers based on:
- Annual income.
- Spending score.

The algorithm discovers customer segments automatically.

---

## 3. Important K-Means Concepts

### K
The number of clusters we want the algorithm to create.

Example: K = 4 means the algorithm attempts to create four clusters.

### Centroid
The center of a cluster.

A centroid is calculated by taking the mean of all data points assigned to that cluster.

For two-dimensional data:

Centroid X = Average of all X coordinates.

Centroid Y = Average of all Y coordinates.

### Euclidean Distance
Measures the straight-line distance between two data points.

Formula:

d = sqrt((x2 - x1)² + (y2 - y1)²)

K-Means assigns each data point to its nearest centroid.

### Inertia
Measures how close data points are to their assigned centroids.

It is the sum of squared distances between each data point and its assigned centroid.

Lower inertia generally means points are closer to their centroids.

However, inertia naturally decreases as K increases, so it should not be used alone to select K.

---

## 4. How K-Means Works

1. Choose the number of clusters K.
2. Initialize K centroids.
3. Calculate the distance between every point and every centroid.
4. Assign each point to its nearest centroid.
5. Recalculate the centroid using the mean of assigned points.
6. Repeat assignment and centroid updates until convergence.

This process is iterative.

---

## 5. How to Choose K?

### Elbow Method

The Elbow Method helps identify a reasonable number of clusters.

Steps:
1. Train K-Means using different K values.
2. Calculate inertia for every K.
3. Plot K against inertia.
4. Identify the elbow where inertia reduction starts slowing down.

The elbow is a candidate for the optimal K.

It is a heuristic and does not guarantee the best clustering.

### Silhouette Score

Measures how well a data point fits within its assigned cluster compared with the nearest alternative cluster.

Formula:

S = (b - a) / max(a, b)

Where:
- a = Average distance to points in the same cluster.
- b = Average distance to points in the nearest other cluster.

Interpretation:

| Score | Meaning |
|---|---|
| Close to +1 | Good cluster separation |
| Around 0 | Clusters overlap |
| Close to -1 | Possible incorrect assignment |

---

## 6. Feature Scaling in K-Means

K-Means uses distance calculations.

Features with large numerical scales can dominate the distance calculation.

Example:
- Age: 18–60.
- Annual income: 20,000–200,000.

Income can dominate because its numerical scale is much larger.

### StandardScaler

Transforms features to have approximately:
- Mean = 0.
- Standard deviation = 1.

Scaling helps features contribute on comparable scales.

---

## 7. K-Means++

K-Means++ improves initial centroid selection.

Instead of selecting all initial centroids randomly, it chooses them with a preference for points farther away from already selected centroids.

Advantages:
- Better initial centroid placement.
- Often improves convergence.
- Helps avoid poor random initialization.

Scikit-learn uses K-Means++ by default.

---

## 8. K-Means Project — Customer Segmentation

### Dataset

Used Scikit-learn's make_blobs() to generate synthetic data.

Configuration:
- Samples: 500.
- Features: 2.
- Centers: 4.
- Cluster standard deviation: 1.2.
- Random state: 42.

The original generated labels were not used to train K-Means.

### Project Workflow

1. Import libraries.
2. Generate synthetic data.
3. Visualize the original data.
4. Apply the Elbow Method.
5. Choose K.
6. Train K-Means.
7. Obtain cluster labels.
8. Extract cluster centroids.
9. Calculate inertia.
10. Evaluate using Silhouette Score.
11. Visualize final clusters.

### Final Results

| Metric | Result |
|---|---:|
| Number of clusters | 4 |
| Inertia | 1324.6782 |
| Silhouette Score | 0.7726 |

### Observations

- The Elbow Method indicated K = 4 as a reasonable choice.
- K-Means successfully identified four clusters.
- Four unique cluster labels were generated: 0, 1, 2 and 3.
- The Silhouette Score of approximately 0.773 indicated good cluster separation.

---

## 9. Limitations of K-Means

- Requires specifying K beforehand.
- Sensitive to outliers.
- Sensitive to feature scaling.
- Can converge to a local optimum.
- Different initializations can produce different results.
- Works best with roughly spherical clusters.
- Can struggle with clusters having different densities, sizes or irregular shapes.

---

## 10. K-Means vs DBSCAN

| K-Means | DBSCAN |
|---|---|
| Centroid-based | Density-based |
| Requires K | Doesn't require K |
| Sensitive to outliers | Can identify noise |
| Best for roughly spherical clusters | Can identify irregularly shaped clusters |
| Assigns points to clusters | Can leave points as noise |

---

## 11. Important Interview Questions

**1. What is K-Means?**

An unsupervised clustering algorithm that groups similar data points into K clusters using centroids.

**2. What is a centroid?**

The mean position of all data points assigned to a cluster.

**3. What is inertia?**

The sum of squared distances between data points and their assigned centroids.

**4. What is the Elbow Method?**

A technique for selecting a reasonable K by observing where inertia reduction starts slowing down.

**5. What is Silhouette Score?**

A clustering evaluation metric that measures how well points fit within their own clusters compared with neighbouring clusters.

**6. Why is feature scaling important?**

Because K-Means uses distance calculations, features with larger scales can dominate.

**7. What is K-Means++?**

An improved centroid initialization technique that selects spread-out initial centroids.

**8. Does K-Means require labelled data?**

No. It is an unsupervised learning algorithm.

**9. Can K-Means detect outliers?**

Not inherently. It assigns points to the nearest cluster and is sensitive to outliers.

**10. Why does K-Means struggle with irregularly shaped clusters?**

Because it assigns points based on distance to centroids rather than density connectivity.

---

## 12. Key Takeaways

- K-Means is an unsupervised clustering algorithm.
- K represents the number of clusters.
- Centroids represent cluster centers.
- Euclidean distance determines cluster assignment.
- Inertia measures within-cluster squared distances.
- Elbow Method helps select K.
- Silhouette Score evaluates cluster separation.
- Feature scaling is important.
- K-Means++ improves centroid initialization.
- K-Means works best for roughly spherical clusters.