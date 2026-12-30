# Support Vector Machine (SVM)

## 1. What is SVM?

Support Vector Machine (SVM) is a supervised machine learning algorithm mainly used for classification and also for regression.

Its main objective is to find the best decision boundary that separates different classes.

SVM tries to maximize the margin between the classes.

### Real-world applications
- Cancer classification
- Spam detection
- Face recognition
- Text classification
- Image classification

---

## 2. Important SVM Terminology

### Decision Boundary
The line or surface that separates different classes.

In two-dimensional data, it is a line. In higher dimensions, it is called a hyperplane.

### Hyperplane
A decision boundary that separates classes in a feature space.

Mathematical representation:

wᵀx + b = 0

Where:
- w = Weight vector
- x = Input features
- b = Bias

### Margin
The distance between the decision boundary and the closest data points from each class.

SVM tries to maximize this margin.

### Support Vectors
The data points closest to the decision boundary.

These points determine the position and orientation of the optimal boundary.

---

## 3. Maximum Margin Classification

Multiple decision boundaries might separate two classes.

SVM selects the boundary with the maximum margin.

Why?

A larger margin generally helps the model generalize better to unseen data.

For a linearly separable dataset, the margin boundaries can be represented as:

wᵀx + b = +1

wᵀx + b = -1

The margin width is:

2 / ||w||

SVM maximizes this margin.

---

## 4. Hard Margin and Soft Margin SVM

### Hard Margin SVM

- Does not allow classification errors or margin violations.
- Requires perfectly linearly separable data.
- Sensitive to outliers.
- Often impractical for real-world datasets.

### Soft Margin SVM

- Allows some margin violations and classification errors.
- More practical for real-world datasets.
- Controlled by the C hyperparameter.

Soft margin SVM balances a large margin with classification accuracy.

---

## 5. C Hyperparameter

C controls how strongly SVM penalizes classification errors and margin violations.

### Low C

- Allows more margin violations.
- Stronger regularization.
- Generally prefers a wider margin.
- May lead to underfitting if too low.

### High C

- Penalizes errors more strongly.
- Tries harder to classify training samples correctly.
- Can produce a narrower margin.
- May lead to overfitting if too high.

Important:

Low C = More tolerance for errors.

High C = Less tolerance for errors.

C is used with different SVM kernels.

---

## 6. Kernel Trick

Sometimes data cannot be separated using a straight line.

The kernel trick helps SVM create nonlinear decision boundaries.

It calculates relationships between samples as if they were mapped into a higher-dimensional feature space, without explicitly constructing that transformation.

### Types of Kernels

#### Linear Kernel
- Creates a linear decision boundary.
- Suitable when data is approximately linearly separable.
- Simple and computationally efficient.

#### Polynomial Kernel
- Creates nonlinear decision boundaries.
- Uses polynomial relationships between features.
- Controlled partly by the degree parameter.

#### RBF Kernel
- Radial Basis Function kernel.
- Commonly used for nonlinear classification.
- Can create flexible decision boundaries.
- Controlled by C and gamma.

#### Sigmoid Kernel
- Uses a sigmoid-shaped kernel function.
- Less commonly used than linear and RBF kernels.

---

## 7. Gamma Hyperparameter

Gamma is important for nonlinear kernels, particularly RBF.

It controls how far the influence of an individual training point extends.

### Low Gamma

- Each point has broader influence.
- Produces smoother decision boundaries.
- May underfit if too low.

### High Gamma

- Each point has more localized influence.
- Can produce complicated decision boundaries.
- May overfit if too high.

Important:

Low gamma = Broad influence.

High gamma = Localized influence.

### C vs Gamma

| C | Gamma |
|---|---|
| Controls penalty for violations | Controls influence of training points |
| Low C allows more violations | Low gamma gives broader influence |
| High C penalizes violations strongly | High gamma gives localized influence |

Both parameters can interact, so they should be tuned together when using an RBF kernel.

---

## 8. Feature Scaling in SVM

Feature scaling is important because SVM is sensitive to feature magnitudes.

Suppose one feature has values between 0 and 1, while another has values between 0 and 100000.

The larger-scale feature can disproportionately influence distance and kernel calculations.

### StandardScaler

Transforms features approximately to:

- Mean = 0
- Standard deviation = 1

Formula:

z = (x - mean) / standard deviation

### MinMaxScaler

Transforms features into a specified range, commonly 0 to 1.

### RobustScaler

Uses median and interquartile range (IQR).

It is less sensitive to outliers.

### Why did we use StandardScaler?

It is a good starting point for SVM because it puts numerical features on comparable scales.

---

## 9. Cross-Validation

Cross-validation estimates how well a model generalizes to unseen data.

### 5-Fold Cross-Validation

1. Divide training data into five folds.
2. Train using four folds.
3. Validate using the remaining fold.
4. Repeat until each fold has been used for validation.
5. Calculate the average validation score.

Why use it?

- More reliable model evaluation.
- Helps compare hyperparameters.
- Reduces dependence on a single validation split.

---

## 10. Pipeline

A Pipeline combines preprocessing and model training into a single workflow.

Our SVM pipeline:

1. StandardScaler
2. SVC

Why use a Pipeline?

- Keeps preprocessing and training together.
- Prevents data leakage during cross-validation.
- Makes hyperparameter tuning easier.
- Ensures the same preprocessing is applied during prediction.

---

## 11. GridSearchCV

GridSearchCV automatically tests different hyperparameter combinations using cross-validation.

We used it to tune:

- C
- Gamma

It evaluated 25 combinations using 5-fold cross-validation, resulting in 125 model fits.

### Best hyperparameters from our experiment

- C = 100
- Gamma = 0.001
- Kernel = RBF

Best mean cross-validation accuracy:

98.24%

Important:

The best individual C and gamma values from separate experiments do not necessarily produce the best combination when tested together.

---

## 12. Practical Project: Breast Cancer Classification

### Dataset

We used the Breast Cancer Wisconsin dataset available through scikit-learn.

Dataset details:

- Total samples: 569
- Features: 30
- Classes: 2
- Class 0: Malignant
- Class 1: Benign

### Train-Test Split

- Training samples: 455
- Testing samples: 114
- Test size: 20%
- Random state: 42
- Stratified splitting was used to preserve class proportions.

### Preprocessing

- Loaded the dataset.
- Created feature and target variables.
- Split into training and testing sets.
- Applied StandardScaler.
- Trained different SVM kernels.

### Models Implemented

1. Linear SVM
2. Polynomial SVM
3. RBF SVM
4. Tuned RBF SVM using GridSearchCV

---

## 13. Model Results

### Kernel Comparison

| Kernel | Test Accuracy |
|---|---:|
| Linear | 96.49% |
| Polynomial | 92.98% |
| RBF | 95.61% |

Linear SVM performed best among these initial kernel experiments on our test split.

### Hyperparameter Tuning

Best combination:

- C = 100
- Gamma = 0.001

Cross-validation accuracy:

98.24%

### Final Test Results

Test accuracy:

95.61%

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 40 | 2 |
| Actual 1 | 3 | 69 |

Classification report:

| Metric | Class 0 | Class 1 |
|---|---:|---:|
| Precision | 0.93 | 0.97 |
| Recall | 0.95 | 0.96 |
| F1-score | 0.94 | 0.97 |

Interpretation:

- 40 malignant samples correctly classified.
- 2 malignant samples incorrectly classified as benign.
- 3 benign samples incorrectly classified as malignant.
- 69 benign samples correctly classified.

The model achieved 109 correct predictions out of 114.

These results are educational and do not establish clinical suitability.

---

## 14. KNN vs SVM

| Aspect | KNN | SVM |
|---|---|---|
| Learning type | Supervised | Supervised |
| Main idea | Uses nearest neighbours | Finds maximum-margin boundary |
| Training | Minimal computation | Model optimization |
| Prediction | Calculates distances | Uses learned decision function |
| Scaling | Important | Important |
| Nonlinear patterns | Naturally supported through neighbours | Supported through kernels |

### Our Experimental Comparison

| Metric | KNN (K=5) | Tuned SVM |
|---|---:|---:|
| Accuracy | 98.25% | 95.61% |
| Class 0 Recall | 95% | 95% |
| Class 1 Recall | 100% | 96% |

KNN performed better in overall test accuracy on our particular split.

This does not mean KNN is always better than SVM.

---

## 15. Advantages of SVM

- Effective in high-dimensional feature spaces.
- Supports nonlinear classification through kernels.
- Can perform well with limited training samples.
- Uses support vectors to define the decision boundary.
- Offers flexibility through different kernels.

## 16. Limitations of SVM

- Can be slow on large datasets.
- Requires careful hyperparameter tuning.
- Sensitive to feature scaling.
- Kernel selection can be difficult.
- Less interpretable than simple linear models.
- Performance can be affected by noisy and overlapping data.

---

## 17. Important Interview Questions

### Q1. What is SVM?

A supervised machine learning algorithm that finds an optimal decision boundary by maximizing the margin between classes.

### Q2. What are support vectors?

Training samples closest to the decision boundary that determine the optimal separating hyperplane.

### Q3. What is the margin?

The distance between the decision boundary and the closest samples from each class.

### Q4. What is the kernel trick?

A technique that enables SVM to model nonlinear relationships by computing similarities as if data were mapped into a higher-dimensional space.

### Q5. What is the difference between hard margin and soft margin?

Hard margin does not allow classification errors or margin violations, whereas soft margin allows some violations.

### Q6. What does C control?

C controls the penalty for classification errors and margin violations.

### Q7. What does gamma control?

Gamma controls the influence of individual training points in nonlinear kernels such as RBF.

### Q8. Why is feature scaling important in SVM?

Because feature magnitudes affect distance and kernel calculations.

### Q9. Why use RBF kernel?

It can capture complex nonlinear relationships without manually creating nonlinear features.

### Q10. Why use GridSearchCV?

To systematically find good hyperparameter combinations using cross-validation.

### Q11. Can SVM be used for regression?

Yes. Support Vector Regression (SVR) is used for regression tasks.

### Q12. What is the difference between Linear SVM and RBF SVM?

Linear SVM creates a linear decision boundary, while RBF SVM can create nonlinear boundaries.

---

## 18. Key Takeaways

- SVM is based on maximum-margin classification.
- Support vectors determine the decision boundary.
- C controls the penalty for margin violations.
- Gamma controls the influence of individual samples in nonlinear kernels.
- Kernel trick enables nonlinear classification.
- Feature scaling is important.
- Cross-validation helps evaluate generalization.
- Pipeline helps prevent preprocessing leakage.
- GridSearchCV tunes hyperparameters systematically.
- Always evaluate the final model on unseen test data.

**SVM practical project completed!**