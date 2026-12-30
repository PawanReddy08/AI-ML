# Naive Bayes — Complete Revision Notes

## 1. What is Naive Bayes?

Naive Bayes is a **supervised machine learning algorithm** based on Bayes' theorem.

It is mainly used for classification problems.

It calculates the probability that an input belongs to a particular class and predicts the class with the highest probability.

### Real-world applications

- Email spam detection.
- SMS spam detection.
- Sentiment analysis.
- News categorization.
- Document classification.
- Text classification.

### Why is it called Naive Bayes?

- **Bayes:** It uses Bayes' theorem to calculate probabilities.
- **Naive:** It assumes features are conditionally independent given the target class.

For example, when classifying an SMS, it treats words such as "free", "win", and "prize" as separate pieces of evidence, given the class.

In real language, words can be related, so this assumption is not always realistic.

However, it simplifies probability calculations and makes the algorithm efficient.

---

## 2. Bayes' Theorem

Bayes' theorem calculates the probability of an event based on previously known information.

Formula:

P(A | B) = [P(B | A) × P(A)] / P(B)

### Components

- **P(A | B) — Posterior:** Probability of A given B.
- **P(B | A) — Likelihood:** Probability of observing B when A is true.
- **P(A) — Prior:** Initial probability of A.
- **P(B) — Evidence:** Overall probability of B.

### Example: SMS Spam Detection

Suppose:

- A = SMS is spam.
- B = SMS contains the word "free".

We want to calculate:

P(Spam | Free)

This means the probability that an SMS is spam, given that it contains the word "free".

Naive Bayes uses this probability to help classify messages.

### Prior probability

Prior is the probability of a class before considering the message's words.

For example:

If 80% of training messages are ham and 20% are spam:

- P(Ham) = 0.80
- P(Spam) = 0.20

The model learns these class probabilities from training data.

### Likelihood

Likelihood measures how frequently a particular feature appears within a class.

For example:

- How frequently does "free" appear in spam messages?
- How frequently does "free" appear in ham messages?

### Posterior probability

Posterior is the final probability after considering the evidence.

The model compares the probability of the message being spam against the probability of it being ham.

It predicts the class with the higher posterior probability.

---

## 3. Naive Independence Assumption

Naive Bayes assumes that features are conditionally independent given the class.

In simple terms, when calculating the probability of a message being spam, it treats each word as separate evidence once the class is known.

Example:

"Congratulations! You won a free prize."

The model considers:

- Congratulations
- Won
- Free
- Prize

Each word contributes evidence towards the classification.

### Is this assumption realistic?

Not always.

Words such as "free" and "prize" can be related in real language.

However, Naive Bayes makes this simplifying assumption to make probability calculations easier and faster.

### Important interview point

Naive Bayes assumes conditional independence between features given the target class, not necessarily unconditional independence.

---

## 4. Types of Naive Bayes

### 4.1 Gaussian Naive Bayes

Used when input features are continuous numerical values.

Examples:

- Height.
- Weight.
- Temperature.
- Age.

It assumes that feature values within each class follow a Gaussian (normal) distribution.

### 4.2 Multinomial Naive Bayes

Commonly used for text classification.

Works with word counts or frequency-based features.

Examples:

- SMS spam detection.
- Email spam detection.
- Document classification.

This is the algorithm used in our project.

### 4.3 Bernoulli Naive Bayes

Used when features are binary.

Features represent whether something is present or absent.

Example:

| Word | Present |
|---|---|
| Free | 1 |
| Prize | 1 |
| Meeting | 0 |

Here:

- 1 = Word is present.
- 0 = Word is absent.

### 4.4 Complement Naive Bayes

A variation of Multinomial Naive Bayes.

It uses statistics from the complement of each class and can be useful for imbalanced text-classification datasets.

---

## 5. Project: SMS Spam Detection

### Objective

Build a machine learning model that classifies SMS messages into:

- Ham — Legitimate messages.
- Spam — Unwanted or fraudulent messages.

### Dataset

SMS Spam Collection dataset.

Dataset contains 5,572 messages.

| Class | Number of messages |
|---|---:|
| Ham | 4,825 |
| Spam | 747 |
| Total | 5,572 |

Class distribution:

- Ham: approximately 86.60%.
- Spam: approximately 13.40%.

### Dataset columns

- label: Target variable (ham or spam).
- message: SMS text used as input.

### Missing values

No missing values were found in either column.

### Train-test split

Used an 80:20 split with stratification.

| Dataset | Messages |
|---|---:|
| Training | 4,457 |
| Testing | 1,115 |

**Stratify:** Maintains approximately the same class distribution in both training and testing datasets.

---

## 6. Text Preprocessing

Machine learning algorithms generally need numerical input.

Naive Bayes cannot directly understand raw SMS text.

We must convert text into numerical features.

### Bag of Words (BoW)

Bag of Words converts text into numerical vectors by counting word occurrences.

Example:

Messages:

1. Win free money
2. Get free prize
3. Win money now

Vocabulary:

Win, free, money, get, prize, now

Document-term matrix:

| Message | Win | Free | Money | Get | Prize | Now |
|---|---:|---:|---:|---:|---:|---:|
| Win free money | 1 | 1 | 1 | 0 | 0 | 0 |
| Get free prize | 0 | 1 | 0 | 1 | 1 | 0 |
| Win money now | 1 | 0 | 1 | 0 | 0 | 1 |

Each row represents a message.

Each column represents a vocabulary word.

Each value represents the number of times that word appears in the message.

### CountVectorizer

CountVectorizer converts text into numerical word-count features.

Its responsibilities:

1. Learn vocabulary from training text.
2. Assign an index to each vocabulary word.
3. Count word occurrences.
4. Generate a document-term matrix.

### Fit and Transform

**fit_transform():**

- Learns the vocabulary.
- Converts training messages into numerical features.

**transform():**

- Uses the already learned vocabulary.
- Converts test or new messages into numerical features.

Important:

We must not fit the vectorizer separately on test data.

Doing so can produce a different vocabulary and inconsistent feature columns. It also allows information from the test set to influence preprocessing.

This is one form of data leakage.

Correct workflow:

- Training data: fit_transform().
- Testing data: transform().
- New messages: transform().

---

## 7. Sparse Matrix

A sparse matrix is a matrix containing mostly zero values.

Example:

A message contains:

"Win free money"

Suppose the vocabulary contains eight words.

| Word | Count |
|---|---:|
| Free | 1 |
| Win | 1 |
| Money | 1 |
| Hello | 0 |
| Good | 0 |
| Morning | 0 |
| Prize | 0 |
| Call | 0 |

Most values are zero.

Storing every zero wastes memory.

A sparse matrix efficiently stores non-zero values and their positions instead of explicitly storing all zeros.

### CSR — Compressed Sparse Row

CountVectorizer produces a sparse matrix using CSR format by default.

CSR stores sparse data efficiently row by row.

### Our project output

Training matrix: (4457, 7780)

Testing matrix: (1115, 7780)

Vocabulary size: 7,780

Interpretation:

- 4,457 training messages.
- 1,115 testing messages.
- 7,780 unique vocabulary words learned from training messages.
- Each message is represented by 7,780 numerical features.

One inspected training message had 22 non-zero stored elements.

---

## 8. Multinomial Naive Bayes

MultinomialNB is suitable for discrete count-based features.

It learns:

1. Prior probabilities of classes.
2. Word probabilities within each class.
3. How likely a message belongs to each class based on its word counts.

For example, it learns how frequently words such as "free", "win", and "prize" occur in spam and ham messages.

It then uses these learned probabilities to classify new messages.

### Why MultinomialNB for our project?

Because CountVectorizer produces word-count features.

MultinomialNB is specifically designed to work with this type of data.

---

## 9. Laplace Smoothing

Laplace smoothing prevents zero probabilities.

Imagine the word "lottery" never appeared in any ham message during training.

Without smoothing, its estimated probability for ham would be zero.

This can cause problems when calculating the probability of a new message.

Laplace smoothing solves this by adding a small count to every feature.

Formula:

P(wᵢ | C) = [count(wᵢ, C) + α] / [Nᶜ + αV]

Where:

- count(wᵢ, C): Number of occurrences of the word in class C.
- Nᶜ: Total word counts in class C.
- V: Vocabulary size.
- α: Smoothing parameter.

Default alpha in MultinomialNB is 1.

This is called Laplace smoothing or additive smoothing.

### Why is it important?

- Prevents zero probabilities.
- Helps handle previously unseen word-class combinations.
- Makes probability estimation more robust.

---

## 10. Model Evaluation

After training, we predict labels for unseen test messages.

We evaluate the model using:

### Accuracy

Measures the proportion of all predictions that are correct.

Accuracy = Correct Predictions / Total Predictions

### Precision

Measures how many predicted positive cases are actually positive.

Precision = TP / (TP + FP)

For spam detection:

Of all messages predicted as spam, how many were actually spam?

High precision means fewer legitimate messages are incorrectly marked as spam.

### Recall

Measures how many actual positive cases were correctly identified.

Recall = TP / (TP + FN)

For spam detection:

Of all actual spam messages, how many did the model detect?

High recall means fewer spam messages are missed.

### F1-score

Harmonic mean of precision and recall.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Useful when both precision and recall matter.

### Support

Number of actual samples belonging to each class in the test dataset.

### Macro average

Calculates the metric independently for each class and then takes the unweighted average.

### Weighted average

Calculates the average while accounting for the number of samples in each class.

---

## 11. Confusion Matrix

A confusion matrix shows correct and incorrect predictions.

For binary classification:

| | Predicted Negative | Predicted Positive |
|---|---|---|
| Actual Negative | True Negative | False Positive |
| Actual Positive | False Negative | True Positive |

### Four components

**True Positive (TP):**

Actual positive correctly predicted as positive.

**True Negative (TN):**

Actual negative correctly predicted as negative.

**False Positive (FP):**

Actual negative incorrectly predicted as positive.

**False Negative (FN):**

Actual positive incorrectly predicted as negative.

### Our project confusion matrix

Class order: Ham, Spam.

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 963 | 3 |
| Spam | 10 | 139 |

Interpretation:

- 963 ham messages correctly identified.
- 3 ham messages incorrectly classified as spam.
- 10 spam messages incorrectly classified as ham.
- 139 spam messages correctly identified.

Total correct predictions:

963 + 139 = 1,102

Total test messages: 1,115.

Accuracy:

1,102 / 1,115 = 98.83%

---

## 12. Final Project Results

### Classification report

| Metric | Ham | Spam |
|---|---:|---:|
| Precision | 0.99 | 0.98 |
| Recall | 1.00 | 0.93 |
| F1-score | 0.99 | 0.96 |
| Support | 966 | 149 |

### Overall performance

| Metric | Result |
|---|---:|
| Accuracy | 98.83% |
| Macro F1-score | 97% |
| Weighted F1-score | 99% |
| Spam precision | 98% |
| Spam recall | 93% |
| Spam F1-score | 96% |

### Interpretation

Our model achieved 98.83% accuracy.

Spam precision of 98% means approximately 98 out of every 100 messages predicted as spam were actually spam.

Spam recall of 93% means approximately 93 out of every 100 actual spam messages were successfully detected.

The model performed well on this test split.

Note: These results represent this particular dataset and split. They do not guarantee the same performance on real-world SMS traffic.

---

## 13. Advantages of Naive Bayes

1. Simple and easy to implement.
2. Fast training and prediction.
3. Works well with text classification.
4. Requires relatively little training data.
5. Handles high-dimensional text features efficiently.
6. Works naturally with sparse word-count matrices.
7. Supports multiclass classification.

## 14. Limitations of Naive Bayes

1. Conditional independence assumption is often unrealistic.
2. Correlated features can affect its predictions.
3. Zero probabilities require smoothing.
4. Probability estimates may not always be well calibrated.
5. It may struggle when relationships between features are important.

---

## 15. Important Interview Questions

**Q1. What is Naive Bayes?**

A supervised classification algorithm based on Bayes' theorem that assumes conditional independence between features given the class.

**Q2. Why is it called Naive Bayes?**

Because it makes the simplifying assumption that features are conditionally independent given the target class.

**Q3. What is Bayes' theorem?**

A mathematical formula used to calculate the probability of an event based on prior information and observed evidence.

**Q4. What are prior and posterior probabilities?**

Prior is the initial probability of a class. Posterior is the updated probability after considering evidence.

**Q5. What are the types of Naive Bayes?**

GaussianNB, MultinomialNB, BernoulliNB and ComplementNB.

**Q6. Which Naive Bayes algorithm is suitable for text classification?**

MultinomialNB is commonly used with word counts and frequency-based features.

**Q7. What is Bag of Words?**

A text representation technique that converts documents into numerical word-count vectors.

**Q8. What is CountVectorizer?**

A Scikit-learn tool that learns a vocabulary and converts text into word-count features.

**Q9. What is a sparse matrix?**

A matrix containing mostly zero values, stored efficiently by representing non-zero values and their positions.

**Q10. What is Laplace smoothing?**

A technique that adds a small count to feature frequencies to prevent zero probabilities.

**Q11. Why do we use fit_transform on training data and transform on testing data?**

To learn the vocabulary only from training data and maintain consistent features without test-data leakage.

**Q12. What is the difference between precision and recall?**

Precision measures how many predicted positives are correct. Recall measures how many actual positives are detected.

**Q13. When is recall important?**

When missing actual positive cases is costly, such as missing spam or detecting certain diseases.

**Q14. What is the difference between MultinomialNB and BernoulliNB?**

MultinomialNB works with feature counts, while BernoulliNB works with binary presence/absence features.

**Q15. Can Naive Bayes be used for multiclass classification?**

Yes. It can classify inputs into more than two classes.

---

## 16. Key Takeaways

- Naive Bayes is based on Bayes' theorem.
- Its naive assumption is conditional independence given the class.
- MultinomialNB is suitable for word-count features.
- Bag of Words converts text into numerical representations.
- CountVectorizer creates the vocabulary and document-term matrix.
- Sparse matrices save memory.
- Laplace smoothing prevents zero probabilities.
- Precision, recall and F1-score are important evaluation metrics.
- The confusion matrix helps identify false positives and false negatives.
- Always fit preprocessing steps on training data only.

**Project completed: SMS Spam Detection using Multinomial Naive Bayes.**