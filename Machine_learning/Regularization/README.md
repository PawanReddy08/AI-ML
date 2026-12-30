# Regularization — L1 and L2

## 1. What is Regularization?

Regularization is a technique used to prevent overfitting by adding a penalty to large model coefficients (weights).

**Main objective:** Improve generalization by controlling model complexity.

## 2. Why Do We Need It?

- Prevents overfitting.
- Controls excessively large coefficients.
- Improves generalization on unseen data.
- Helps build simpler, more stable models.

## 3. L1 Regularization (Lasso)

L1 adds the absolute values of coefficients to the original loss.

**Formula:**

Loss = Original Loss + α × Σ|wᵢ|

**How it works:**
- Penalizes large coefficients.
- Can make some coefficients exactly zero.
- Performs automatic feature selection.
- Produces sparse models.

## 4. L2 Regularization (Ridge)

L2 adds the squared values of coefficients to the original loss.

**Formula:**

Loss = Original Loss + α × Σwᵢ²

**How it works:**
- Penalizes large coefficients.
- Shrinks coefficients toward zero.
- Usually does not make coefficients exactly zero.
- Keeps most or all features.

## 5. L1 vs L2

| L1 (Lasso) | L2 (Ridge) |
|---|---|
| Absolute coefficient penalty | Squared coefficient penalty |
| Can make weights zero | Usually retains weights |
| Performs feature selection | Shrinks weights |
| Produces sparse models | Produces smaller coefficients |

## 6. Alpha Parameter

Alpha controls regularization strength.

- Small alpha: Weak regularization.
- Large alpha: Strong regularization.
- Excessively large alpha: Can cause underfitting.
- Appropriate alpha: Helps balance model complexity and generalization.

In Scikit-learn:
- `Ridge(alpha=1.0)` uses L2.
- `Lasso(alpha=1.0)` uses L1.

For Logistic Regression and SVM, the parameter `C` is commonly used as the inverse of regularization strength.

- Small C = Stronger regularization.
- Large C = Weaker regularization.

## 7. Feature Scaling

Scaling is important for regularized models because coefficient penalties can be affected by differences in feature scales.

Common methods:
- StandardScaler
- MinMaxScaler
- RobustScaler

Always fit the scaler on training data and transform the test data separately to prevent data leakage.

## 8. Practical Project

**Project:** L1 and L2 Regularization using Diabetes Dataset.

**Dataset:** Scikit-learn Diabetes Dataset.

**Models implemented:**
1. Linear Regression
2. Ridge Regression (L2)
3. Lasso Regression (L1)

**Experiments performed:**
- Compared model performance.
- Compared model coefficients.
- Tested different alpha values.
- Observed coefficient shrinkage.
- Observed zero coefficients in Lasso.

**Evaluation metrics:**
- Mean Squared Error (MSE)
- R² Score

## 9. Important Takeaways

- Regularization controls model complexity.
- L1 can perform feature selection.
- L2 reduces coefficient magnitudes.
- Alpha controls regularization strength.
- Too much regularization can cause underfitting.
- Feature scaling is important.
- Cross-validation can help select the best alpha.

## 10. Interview Questions

**1. What is regularization?**

A technique that adds a penalty to the loss function to control model complexity and reduce overfitting.

**2. Difference between L1 and L2?**

L1 can make coefficients zero, whereas L2 generally shrinks coefficients without eliminating them.

**3. What is alpha?**

The parameter controlling regularization strength.

**4. Which regularization performs feature selection?**

L1 (Lasso).

**5. Why is feature scaling important?**

It ensures features are on comparable scales so regularization penalties are not unfairly influenced by feature magnitudes.

**6. What happens when alpha becomes very large?**

The model may become too simple and underfit.

---

**Key takeaway:** L1 can eliminate less useful features, while L2 shrinks coefficients to control overfitting.