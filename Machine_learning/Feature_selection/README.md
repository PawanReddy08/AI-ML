# Feature Selection in Machine Learning

## 1. What is Feature Selection?

Feature Selection is the process of selecting the most relevant and useful features from a dataset while removing irrelevant or redundant features.

**Example:** A dataset contains 30 features, but only 10 features may be sufficient to make accurate predictions.

The goal is to reduce unnecessary complexity while retaining useful information.

## 2. Why Feature Selection?

- Reduces overfitting.
- Improves model generalization.
- Reduces training and inference time.
- Removes irrelevant and redundant features.
- Improves model interpretability.
- Reduces computational complexity.

## 3. Types of Feature Selection

There are three major types:

1. Filter Methods
2. Wrapper Methods
3. Embedded Methods

---

## 4. Filter Methods

Filter methods select features using statistical measurements without repeatedly training a predictive model.

### A. Correlation

Correlation measures the strength and direction of a linear relationship between two numerical variables.

Range: -1 to +1.

- +1: Perfect positive correlation.
- 0: No linear correlation.
- -1: Perfect negative correlation.

**Use:** Identify highly correlated and potentially redundant features.

**Limitation:** Low correlation does not necessarily mean a feature is useless. It may have a nonlinear relationship.

### B. Chi-Square Test

Chi-square measures the association between categorical features and a categorical target.

**Use:** Feature selection for categorical data.

In Scikit-learn, Chi-square generally requires non-negative feature values.

### C. ANOVA (Analysis of Variance)

ANOVA checks whether a numerical feature has significantly different mean values across target classes.

It calculates an F-score.

- Higher F-score: Stronger evidence of differences between class means.
- Lower F-score: Weaker evidence of differences.

**Use:** Selecting numerical features for classification.

### D. Mutual Information

Mutual Information measures how much information a feature provides about the target.

- Higher score: More information about the target.
- Lower score: Less information about the target.

Unlike simple correlation, it can detect nonlinear relationships.

**Important:** High individual feature scores do not guarantee the best combination of features.

---

## 5. Wrapper Methods

Wrapper methods use an ML model to evaluate different feature subsets.

### A. RFE (Recursive Feature Elimination)

RFE repeatedly trains a model and removes the least important features.

Working:

1. Train a model using all features.
2. Calculate feature importance.
3. Remove the least important feature(s).
4. Train again.
5. Repeat until the required number of features remains.

**Important parameters:**

- estimator: Model used for feature ranking.
- n_features_to_select: Number of features to retain.
- step: Number or proportion of features removed per iteration.

### B. Forward Selection

Starts with zero features.

1. Add the most useful feature.
2. Evaluate model performance.
3. Add the next feature that improves performance.
4. Continue until the stopping condition.

### C. Backward Elimination

Starts with all features.

1. Train the model.
2. Remove the least useful feature.
3. Evaluate performance again.
4. Repeat until the stopping condition.

**Difference:**

- Forward Selection starts with no features.
- Backward Elimination starts with all features.

**Limitation of Wrapper Methods:** They can be computationally expensive because they train models repeatedly.

---

## 6. Embedded Methods

Embedded methods perform feature selection during model training.

### A. L1 Regularization (Lasso)

L1 regularization adds a penalty based on the absolute values of model coefficients.

**Formula:**

Loss = Original Loss + α × Σ|wᵢ|

- Some coefficients can become exactly zero.
- Features with zero coefficients are effectively removed.
- Features with nonzero coefficients remain in the model.

**Important parameter: Alpha / C**

In Lasso, higher alpha means stronger regularization.

In Logistic Regression, C is the inverse of regularization strength:

- Smaller C: Stronger regularization.
- Larger C: Weaker regularization.

### B. Tree-Based Feature Importance

Decision Trees and Random Forests calculate feature importance based on their contribution to reducing impurity during tree splits.

- Higher importance: Greater contribution to the model's splits.
- Lower importance: Smaller contribution.

**Limitation:** Impurity-based importance can favor certain types of features. Permutation importance is another useful alternative.

---

## 7. Comparison of Feature Selection Methods

| Method | Approach | Examples |
|---|---|---|
| Filter | Statistical measurements | Correlation, ANOVA, Chi-square, MI |
| Wrapper | Model-based evaluation | RFE, Forward Selection, Backward Elimination |
| Embedded | Selection during training | L1, Random Forest |

---

## 8. Practical Project: Breast Cancer Classification

### Dataset

Breast Cancer Wisconsin dataset from Scikit-learn.

- Total samples: 569
- Total features: 30
- Target: Malignant or Benign
- Training samples: 455
- Testing samples: 114

### Project Workflow

1. Loaded the Breast Cancer dataset.
2. Separated input features and target.
3. Performed stratified train-test split.
4. Built a baseline Logistic Regression model using all 30 features.
5. Applied ANOVA to select the top 10 features.
6. Applied Mutual Information to select the top 10 features.
7. Applied RFE to select the top 10 features.
8. Applied L1 regularization for automatic feature selection.
9. Used Random Forest feature importance to select the top 10 features.
10. Compared classification performance.

### Important Concepts Practiced

- Statistical feature selection.
- ANOVA F-score.
- Mutual Information.
- Recursive Feature Elimination.
- L1 regularization.
- Random Forest feature importance.
- StandardScaler.
- Scikit-learn Pipeline.
- Data leakage prevention.
- Classification metrics.

---

## 9. Experimental Results

All models were evaluated using the same train-test split.

| Model | Features Used | Accuracy |
|---|---:|---:|
| Baseline Logistic Regression | 30 | 96.49% |
| ANOVA + Logistic Regression | 10 | 96.49% |
| Mutual Information + Logistic Regression | 10 | 93.86% |
| RFE + Logistic Regression | 10 | 96.49% |
| L1 Logistic Regression | 15 | 95.61% |
| Random Forest Selection + Logistic Regression | 10 | 92.98% |

### Observations

- ANOVA retained 10 features without reducing test accuracy.
- RFE also achieved the baseline test accuracy with 10 features.
- Mutual Information achieved lower accuracy than ANOVA on this split.
- L1 automatically retained 15 features.
- Random Forest feature selection achieved 92.98% accuracy.

**Important:** These results are from one train-test split. They do not establish which method is universally best. Cross-validation is needed for a more reliable comparison.

---

## 10. Data Leakage Prevention

Feature selection must be fitted only on training data.

Correct workflow:

1. Split the dataset into training and testing sets.
2. Fit the feature selector using training data.
3. Transform training data.
4. Transform testing data using the already-fitted selector.
5. Train and evaluate the model.

Never use test data to decide which features to select.

Using test data during feature selection introduces data leakage and makes evaluation unreliable.

---

## 11. Advantages

- Reduces unnecessary features.
- Can reduce overfitting.
- Improves interpretability.
- Reduces computation.
- Can improve generalization.

## 12. Limitations

- Selecting too few features can remove useful information.
- Different methods may select different features.
- Wrapper methods can be computationally expensive.
- Statistical scores do not guarantee predictive performance.
- Selected features depend on the dataset and model.

---

## 13. Important Interview Questions

**1. What is Feature Selection?**

Selecting the most relevant features while removing irrelevant or redundant features.

**2. What are the three types of Feature Selection?**

Filter, Wrapper and Embedded methods.

**3. What is the difference between Filter and Wrapper methods?**

Filter methods use statistical measurements, while Wrapper methods evaluate feature subsets using an ML model.

**4. What is RFE?**

Recursive Feature Elimination repeatedly trains a model and removes the least important features.

**5. How does L1 perform Feature Selection?**

L1 regularization can shrink some coefficients exactly to zero.

**6. What is Mutual Information?**

It measures how much information a feature provides about the target.

**7. What is ANOVA?**

ANOVA evaluates whether feature means differ across target classes.

**8. What is the difference between Forward Selection and Backward Elimination?**

Forward Selection starts with zero features; Backward Elimination starts with all features.

**9. Does selecting fewer features always improve accuracy?**

No. Removing useful features can reduce model performance.

**10. Why should feature selection be performed only on training data?**

To prevent data leakage and ensure reliable evaluation on unseen data.

---

## 14. Key Takeaways

- Feature Selection helps identify useful input variables.
- Filter methods use statistical scores.
- Wrapper methods use model-based evaluation.
- Embedded methods select features during model training.
- L1 regularization can automatically eliminate features.
- RFE selects a specified number of features.
- Random Forest can estimate feature importance.
- Fewer features do not always mean better accuracy.
- Always prevent data leakage.
- Use cross-validation for reliable model comparison.

**Project Status:** Completed — Feature Selection techniques implemented and compared.