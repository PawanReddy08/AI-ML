# Principal Component Analysis (PCA)

## 1. What is PCA?

PCA (Principal Component Analysis) is an **unsupervised dimensionality reduction algorithm** that transforms a dataset with many features into a smaller set of new features called principal components.

Its goal is to retain as much information (variance) as possible while reducing the number of dimensions.

### Why do we use PCA?
- Reduce the number of features.
- Reduce computational cost.
- Remove redundancy caused by correlated features.
- Help visualize high-dimensional datasets.
- Sometimes improve generalization by removing noise.

---

## 2. Important Concepts

### Dimensionality Reduction
Reducing the number of input features while preserving useful information.

Example:
- Original features: 30
- Reduced features: 7

### Variance
Variance measures how much data values spread out.

PCA searches for directions in which the data has maximum variance.

### Principal Components
Principal components are new features created as linear combinations of original features.

- PC1: Direction of maximum variance.
- PC2: Direction of the next highest variance.
- PC3: Direction of the third highest variance.

Each component is orthogonal to the previous components.

### Orthogonality
Principal components are perpendicular to each other and uncorrelated in the transformed dataset.

---

## 3. How PCA Works

1. Standardize the features.
2. Calculate the covariance structure of the data.
3. Calculate eigenvalues and eigenvectors.
4. Rank components by eigenvalues.
5. Select the required number of components.
6. Project the original data onto the selected components.

### Eigenvalues
Represent the amount of variance captured by each principal component.

Higher eigenvalue = more variance captured.

### Eigenvectors
Represent the directions of the principal components.

---

## 4. Explained Variance

Explained variance tells us how much information each principal component captures in terms of variance.

**Explained Variance Ratio:**

The proportion of total variance represented by a principal component.

**Cumulative Explained Variance:**

The total variance captured by the first several components.

Example:

If the first 7 components retain 91.39% variance, they preserve most of the dataset's total variance.

The remaining 8.61% is discarded.

---

## 5. Choosing the Number of Components

Common approaches:

- Explained variance threshold (e.g., 90%, 95%, 99%).
- Cumulative explained variance.
- Scree plot / Elbow method.
- Evaluating downstream model performance.

The number of components should balance information retention and dimensionality reduction.

---

## 6. Why Feature Scaling Is Important

PCA is variance-based.

Features with larger numerical scales can dominate the principal components.

StandardScaler is commonly applied before PCA so features contribute on comparable scales.

---

## 7. PCA Visualization

PCA can reduce high-dimensional data to:
- 2 components for 2D visualization.
- 3 components for 3D visualization.

This helps us understand patterns and possible clusters in the dataset.

However, reducing to 2 or 3 dimensions may discard useful information.

---

## 8. PCA Project — Breast Cancer Dataset

### Dataset
Scikit-learn Breast Cancer Wisconsin dataset.

- Samples: 569
- Original features: 30
- Target classes:
  - 0: Malignant
  - 1: Benign

### Workflow
1. Load the dataset.
2. Separate features and target.
3. Perform stratified train-test split.
4. Build a baseline Logistic Regression model.
5. Standardize the features.
6. Apply PCA.
7. Select components based on explained variance.
8. Train Logistic Regression using reduced features.
9. Compare baseline and PCA performance.
10. Visualize the first two principal components.

### Results

| Metric | Original Features | PCA |
|---|---:|---:|
| Number of features | 30 | 7 |
| Accuracy | 96.49% | 96.49% |
| Explained variance retained | — | 91.39% |

### Observation

PCA reduced the number of features from 30 to 7 while retaining approximately 91.39% of the variance.

The Logistic Regression model achieved the same test accuracy of 96.49% before and after dimensionality reduction.

This demonstrates that substantial dimensionality reduction was possible without reducing accuracy on this particular test split.

---

## 9. Limitations of PCA

- Some information is lost when components are discarded.
- Principal components are difficult to interpret.
- Feature scaling is important.
- Standard PCA captures linear relationships.
- Maximum variance does not necessarily mean maximum predictive power.
- PCA does not guarantee improved model accuracy.

---

## 10. PCA vs Feature Selection

| PCA | Feature Selection |
|---|---|
| Creates new features | Selects existing features |
| Combines original features | Retains original feature meanings |
| Reduces dimensionality through transformation | Removes irrelevant or redundant features |
| Less interpretable | Usually more interpretable |

---

## 11. Important Interview Questions

**1. What is PCA?**

An unsupervised dimensionality reduction technique that transforms original features into fewer principal components while retaining maximum variance.

**2. Why is scaling important in PCA?**

Because PCA is variance-based, features with larger scales can dominate the results.

**3. What is the first principal component?**

The direction that captures the maximum variance in the dataset.

**4. What are eigenvalues and eigenvectors?**

Eigenvalues represent the variance captured by components, while eigenvectors represent their directions.

**5. What is explained variance ratio?**

The proportion of total variance captured by a principal component.

**6. Is PCA supervised or unsupervised?**

Unsupervised, because it does not use target labels to find principal components.

**7. Can PCA improve accuracy?**

Sometimes,