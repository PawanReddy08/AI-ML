# K-Nearest Neighbors (KNN) — Complete Revision Notes

## 1. Introduction

K-Nearest Neighbors (KNN) is a supervised machine learning algorithm used for:

- Classification
- Regression

### Core Intuition

Similar data points tend to have similar outputs.

KNN predicts the output of a new data point by identifying its nearest training samples.

For example, to classify a tumor as malignant or benign, KNN finds similar tumor samples in the training dataset and uses their labels to predict the new sample.

---

## 2. How KNN Works

KNN follows these steps:

1. Store the training dataset.
2. Select the number of neighbors (K).
3. Calculate the distance between the new sample and training samples.
4. Find the K nearest neighbors.
5. For classification, use majority voting.
6. For regression, calculate the average of neighboring target values.

### What is K?

K represents the number of nearest neighbors considered during prediction.

- K = 1: Consider the closest sample.
- K = 3: Consider the closest three samples.
- K = 5: Consider the closest five samples.

For classification, the most frequent class among the neighbors becomes the prediction.

---

## 3. Mathematical Foundation

### Euclidean Distance

Measures straight-line distance between two points.

**Formula:**

d(x,y) = √Σ(xᵢ − yᵢ)²

Example:

A = (2,3), B = (5,7)

Distance = √[(5−2)² + (7−3)²]

Distance = √(9 + 16) = **5**

### Manhattan Distance

Measures the sum of absolute differences between coordinates.

**Formula:**

d(x,y) = Σ|xᵢ − yᵢ|

Example:

A = (2,3), B = (5,7)

Distance = |5−2| + |7−3| = **7**

### Minkowski Distance

A generalized distance metric.

**Formula:**

d(x,y) = (Σ|xᵢ − yᵢ|ᵖ)^(1/p)

- p = 1: Manhattan distance.
- p = 2: Euclidean distance.

### Hamming Distance

Counts the number of positions where corresponding values differ.

Useful for categorical and binary representations.

---

## 4. Feature Scaling in KNN

Feature scaling is essential because KNN relies on distance calculations.

### Why is scaling necessary?

Consider two features:

- Age: ranges from 18 to 80.
- Income: ranges from 10,000 to 1,000,000.

Income can dominate the distance calculation because it has a much larger numerical range.

Scaling puts features on comparable scales.

### StandardScaler

Transforms features to approximately:

- Mean = 0
- Standard deviation = 1

### MinMaxScaler

Usually transforms values into the range [0,1].

### Why use a Pipeline?

A Pipeline combines preprocessing and model training.

Benefits:

- Prevents data leakage when used correctly with cross-validation.
- Applies consistent preprocessing during training and prediction.
- Keeps the machine learning workflow organized.

---

## 5. Choosing the Right K

The value of K strongly affects model performance.

### Small K

- Creates a more complex decision boundary.
- Sensitive to noise and outliers.
- Can cause overfitting.

### Large K

- Creates a smoother decision boundary.
- May ignore local patterns.
- Can cause underfitting.

### Bias-Variance Relationship

- Small K: Generally lower bias and higher variance.
- Large K: Generally higher bias and lower variance.

The best K is selected using validation or cross-validation.

### Our Experiment

We tested K values from 1 to 25 using 5-fold cross-validation.

**Results:**

- Best K = 7
- Best average CV accuracy = 96.26%

---

## 6. Voting Strategies

### Uniform Voting

Every neighbor receives equal importance.

Example:

Among five neighbors:
- 3 benign
- 2 malignant

Prediction = Benign.

### Distance-Weighted Voting

Closer neighbors receive greater importance than farther neighbors.

This allows the nearest samples to have more influence on the prediction.

### Our Experiment

| Voting Strategy | CV Accuracy |
|---|---:|
| Uniform | 96.26% |
| Distance | 96.26% |

Both performed equally in our experiment.

---

## 7. Distance Metric Comparison

We compared Euclidean and Manhattan distances.

| Distance Metric | CV Accuracy |
|---|---:|
| Euclidean | 96.26% |
| Manhattan | 95.16% |

Euclidean performed better in this particular experiment.

**Important:** The best distance metric depends on the dataset.

---

## 8. Important Characteristics of KNN

### Lazy Learner

KNN does not explicitly learn a model during training. It stores training samples and performs most computation when predictions are requested.

### Instance-Based Learning

Predictions are made using stored training examples.

### Non-Parametric Algorithm

KNN does not assume a fixed mathematical distribution or functional form for the relationship between features and target.

### Computational Complexity

For n training samples and d features:

- Storage: Approximately O(nd).
- Straightforward prediction: Approximately O(nd) per query.
- Training: Mostly storing the dataset.

Prediction can become expensive with large datasets.

---

## 9. Curse of Dimensionality

As the number of dimensions increases, data points become increasingly sparse.

### Consequences

- Distances become less discriminative.
- Finding meaningful neighbors becomes harder.
- KNN performance may decrease.

### Possible Solutions

- Feature selection.
- Principal Component Analysis (PCA).
- Removing irrelevant features.
- Collecting more representative data.

---

## 10. Advantages of KNN

1. Simple and easy to understand.
2. No complex training process.
3. Can model nonlinear decision boundaries.
4. Supports classification and regression.
5. Useful for similarity-based problems.

## 11. Disadvantages of KNN

1. Prediction can be slow for large datasets.
2. Sensitive to feature scaling.
3. Sensitive to irrelevant features.
4. Performance depends on K and distance metric.
5. Affected by the curse of dimensionality.
6. Can be sensitive to noisy observations.

---

## 12. Real-World Applications

- Recommendation systems.
- Pattern recognition.
- Similarity-based classification.
- Image recognition.
- Basic anomaly detection.
- Medical research datasets.

---

# 13. Hands-on Project: Breast Cancer Classification

## Dataset

Used the Breast Cancer Wisconsin dataset available through Scikit-learn.

### Dataset Information

- Total samples: 569
- Features: 30
- Target classes: 2
- Class 0: Malignant
- Class 1: Benign

### Train-Test Split

Used an 80:20 stratified train-test split.

- Training samples: 455
- Testing samples: 114

### Initial KNN Model

Used a KNN classifier with:

- K = 5
- StandardScaler for feature scaling.
- Euclidean distance (default).
- Uniform voting (default).

### Initial Test Accuracy

**98.25%**

### Confusion Matrix

| Actual / Predicted | Malignant (0) | Benign (1) |
|---|---:|---:|
| Malignant (0) | 40 | 2 |
| Benign (1) | 0 | 72 |

### Interpretation

- 40 malignant samples correctly classified.
- 2 malignant samples classified as benign.
- 0 benign samples classified as malignant.
- 72 benign samples correctly classified.

In a medical screening context, missing malignant cases is particularly concerning.

**Disclaimer:** This is an educational machine learning project, not a clinically validated diagnostic model.

---

## 14. Hyperparameter Tuning Using Cross-Validation

Tested K values from 1 to 25.

Used 5-fold cross-validation to compare their average validation accuracy.

### Final Results

- Best K: 7
- Best CV accuracy: 96.26%

Cross-validation helps estimate how consistently a model performs across different training and validation splits.

### Important Note

The initial 98.25% test accuracy and the 96.26% cross-validation accuracy measure different evaluations.

They should not be directly treated as competing scores.

---

# 15. Interview Questions and Answers

### 1. What is KNN?

A supervised, instance-based algorithm that predicts using the nearest training samples.

### 2. Why is KNN called a lazy learner?

Because it stores training data and delays most computation until prediction time.

### 3. Why is scaling important?

Because KNN uses distances, and large-scale features can dominate distance calculations.

### 4. What happens when K is too small?

The algorithm becomes sensitive to noise and may overfit.

### 5. What happens when K is too large?

The model may underfit by considering too many distant neighbors.

### 6. What is the difference between Euclidean and Manhattan distance?

Euclidean measures straight-line distance; Manhattan sums absolute coordinate differences.

### 7. What is weighted KNN?

A KNN variant where closer neighbors have more influence on the prediction.

### 8. What is the curse of dimensionality?

As feature dimensions increase, data becomes sparse and distance-based similarity becomes less useful.

### 9. Is KNN parametric or non-parametric?

Non-parametric.

### 10. Can KNN perform regression?

Yes. It predicts numerical values, commonly by averaging neighboring target values.

### 11. Can KNN handle nonlinear boundaries?

Yes. Its local neighbor-based decisions can create nonlinear decision boundaries.

### 12. What is the computational cost of KNN prediction?

A straightforward implementation takes approximately O(nd) per query, where n is the number of training samples and d is the number of features.

---

# 16. Final Revision Checklist

- [ ] Understand KNN intuition.
- [ ] Understand classification and regression.
- [ ] Understand Euclidean distance.
- [ ] Understand Manhattan distance.
- [ ] Understand Minkowski and Hamming distance.
- [ ] Understand feature scaling.
- [ ] Understand StandardScaler and Pipelines.
- [ ] Understand the effect of K.
- [ ] Understand overfitting and underfitting.
- [ ] Understand the bias-variance relationship.
- [ ] Understand uniform and distance-weighted voting.
- [ ] Understand cross-validation.
- [ ] Understand lazy learning.
- [ ] Understand computational complexity.
- [ ] Understand the curse of dimensionality.
- [ ] Understand advantages and disadvantages.
- [ ] Understand the Breast Cancer classification experiment.
- [ ] Revise all interview questions.

---

## Conclusion

KNN is a simple but useful distance-based supervised learning algorithm.

Its performance depends heavily on feature scaling, the number of neighbors, distance metrics, and feature dimensionality.

**Next Algorithm: Support Vector Machines (SVM).**