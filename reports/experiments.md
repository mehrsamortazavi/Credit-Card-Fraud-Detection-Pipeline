# Experiments and Results

## 1. Dataset Analysis

I started by checking the dataset to understand its structure.

The dataset contains 284,807 transactions and 30 features.

| Class | Number of Transactions |
|---|---:|
| Legitimate (0) | 284,315 |
| Fraud (1) | 492 |

There were no missing values in the dataset.

One important thing I noticed was that fraudulent transactions represent only around 0.17% of all transactions.

This means that the dataset is highly imbalanced.

## 2. Initial Hypotheses

Before training the models, I had a few expectations:

- Logistic Regression could be a good starting model.
- KNN might be affected by feature scaling.
- Decision Tree could learn more complex patterns.
- Accuracy might not be a good metric for this dataset.
- Recall would be important because we do not want to miss fraudulent transactions.

After running the experiments, I compared these expectations with the actual results.

## 3. Comparing the Models

I trained four different models:

- Logistic Regression
- KNN
- Decision Tree
- MLP

Here are the test results:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.8267 | 0.6327 | 0.7168 |
| KNN | 0.9995 | 0.9186 | 0.8061 | 0.8587 |
| Decision Tree | 0.9991 | 0.7474 | 0.7245 | 0.7358 |
| MLP | 0.9983 | 0.0000 | 0.0000 | 0.0000 |

KNN had the best F1-score.

The MLP result was interesting because its Accuracy was still very high, but its Precision, Recall, and F1-score were all zero.

This happened because it predicted every transaction as legitimate.

This experiment helped me understand why Accuracy alone is not enough for fraud detection.

## 4. Confusion Matrix

I also checked the confusion matrix for each model.

| Model | True Negative | False Positive | False Negative | True Positive |
|---|---:|---:|---:|---:|
| Logistic Regression | 56851 | 13 | 36 | 62 |
| KNN | 56857 | 7 | 19 | 79 |
| Decision Tree | 56840 | 24 | 27 | 71 |
| MLP | 56864 | 0 | 98 | 0 |

For KNN:

- 56,857 normal transactions were correctly classified.
- 7 normal transactions were incorrectly classified as fraud.
- 19 fraudulent transactions were missed.
- 79 fraudulent transactions were correctly detected.

I think this is an important result because it shows what the model is actually doing, not just its overall Accuracy.

## 5. Cross-Validation

To get a better idea of model performance, I used 5-Fold Stratified Cross-Validation.

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 87.60% | 62.94% | 73.16% |
| KNN | 93.23% | 75.38% | 83.30% |
| Decision Tree | 77.57% | 76.90% | 77.13% |

KNN had the highest mean F1-score.

The results were also fairly close to the test results, so KNN looked like a good choice among the three models.

## 6. Experiment: Feature Scaling

I wanted to see how much scaling affects KNN.

I trained KNN once without scaling and once with StandardScaler.

| Scaling | Precision | Recall | F1 |
|---|---:|---:|---:|
| Without Scaling | 1.0000 | 0.0306 | 0.0594 |
| With Scaling | 0.9186 | 0.8061 | 0.8587 |

The difference was much bigger than I expected.

Without scaling, the model detected only around 3% of fraudulent transactions.

After scaling, Recall increased to around 80.61%.

This makes sense because KNN uses distances to find the nearest neighbors. If features have very different scales, some features can have much more influence on the distance calculation.

**My conclusion:** Scaling made a huge difference for KNN, so I kept StandardScaler in the final pipeline.

## 7. Experiment: Different K Values

Next, I tested KNN with three different values of K: 1, 5, and 20.

| K | Training F1 | Test Precision | Test Recall | Test F1 |
|---:|---:|---:|---:|---:|
| 1 | 1.0000 | 0.8696 | 0.8163 | 0.8421 |
| 5 | 0.8667 | 0.9186 | 0.8061 | 0.8587 |
| 20 | 0.8169 | 0.8452 | 0.7245 | 0.7802 |

K=1 had a perfect training F1-score, but its test F1-score was lower. This could be a sign of overfitting.

K=5 gave the best test F1-score.

K=20 had lower results than the other two values.

**My conclusion:** K=5 was the best choice among the values I tested.

## 8. Experiment: Classification Threshold

I also tested three different classification thresholds: 0.3, 0.5, and 0.7.

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.3 | 0.8646 | 0.8469 | 0.8557 |
| 0.5 | 0.9186 | 0.8061 | 0.8587 |
| 0.7 | 0.9595 | 0.7245 | 0.8256 |

When I used 0.3, Recall was higher. This means the model detected more fraudulent transactions, but Precision was lower.

With 0.7, Precision increased, but Recall decreased. In other words, the model made fewer false alarms but missed more fraud cases.

The threshold of 0.5 gave the highest F1-score.

**My conclusion:** I selected 0.5 because it gave the best balance between Precision and Recall in my experiment.

## 9. Final Model Selection

After all these experiments, I selected:

- Model: KNN
- K value: 5
- Scaling: StandardScaler
- Threshold: 0.5

The final test results were:

| Metric | Result |
|---|---:|
| Precision | 0.9186 |
| Recall | 0.8061 |
| F1-score | 0.8587 |

I selected this model because it had the highest test F1-score and also performed well in cross-validation.

## 10. What Could Be Improved?

There are some things I would like to improve if I had more time.

First, I would work more on the MLP model. It did not detect any fraudulent transactions in this experiment, so I would try different methods to handle the imbalanced dataset.

I would also test more K values and other model parameters.

Another improvement would be using a separate validation set for threshold selection instead of using the test set. This would make the final evaluation more reliable.

I could also try methods such as class weighting or resampling to help the models learn from the minority class.

## 11. Final Thoughts

This project helped me understand the basic steps of a machine learning pipeline.

I learned that training a model is only one part of the work. Preparing the data, choosing the right evaluation metrics, testing different parameters, and understanding the results are also very important.

One of the most important things I learned was that a model can have very high Accuracy and still fail at the actual task.

For this dataset, I found KNN with K=5 and a threshold of 0.5 to be the best option among the models and settings I tested.