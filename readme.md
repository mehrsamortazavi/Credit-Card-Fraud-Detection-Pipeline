# Credit Card Fraud Detection

## About the Project

This is my first Machine Learning project. The goal is to build a simple machine learning pipeline to detect fraudulent credit card transactions.

The dataset contains normal and fraudulent transactions. Since the number of fraudulent transactions is very small compared to normal ones, detecting fraud is not an easy task.

In this project, I tried different machine learning models and compared their results to find the best one.

## Dataset

I used the Credit Card Fraud Detection dataset.

Some information about the dataset:

- Total transactions: 284,807
- Number of features: 30
- Fraudulent transactions: 492
- Normal transactions: 284,315
- Missing values: 0

The target column is called `Class`:

- 0 means Legitimate
- 1 means Fraud

The dataset is highly imbalanced because only around 0.17% of transactions are fraudulent.

## Data Preparation

First, I loaded the dataset using Pandas and checked its basic information.

Then I separated the features and target column.

I used an 80/20 train-test split. I also used stratification to keep the class distribution similar in both sets.

After splitting the data, I applied StandardScaler.

I fitted the scaler only on the training data and used the same scaler to transform the test data. This was done to avoid data leakage.

## Models

I tested the following models:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Multi-Layer Perceptron (MLP)

I also used PyTorch to build and train the MLP model.

## Model Results

Here are the results from the test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9991 | 0.8267 | 0.6327 | 0.7168 |
| KNN (K=5) | 0.9995 | 0.9186 | 0.8061 | 0.8587 |
| Decision Tree | 0.9991 | 0.7474 | 0.7245 | 0.7358 |
| MLP | 0.9983 | 0.0000 | 0.0000 | 0.0000 |

KNN gave the best F1-score among these models.

The MLP results were not good. It predicted all transactions as legitimate and could not detect any fraud in the test set.

One thing I learned from this experiment is that high Accuracy does not always mean a model is good, especially when the dataset is imbalanced.

## Cross-Validation

I also used 5-Fold Stratified Cross-Validation to compare the three main machine learning models.

| Model | Mean Precision | Mean Recall | Mean F1 |
|---|---:|---:|---:|
| Logistic Regression | 87.60% | 62.94% | 73.16% |
| KNN | 93.23% | 75.38% | 83.30% |
| Decision Tree | 77.57% | 76.90% | 77.13% |

KNN also had the highest mean F1-score in this experiment.

## Final Model

After comparing the results, I selected KNN with K=5 as my final model.

I also selected 0.5 as the classification threshold because it gave the highest F1-score among the thresholds I tested.

Final results:

- Precision: 91.86%
- Recall: 80.61%
- F1-score: 85.87%

The model and scaler are saved in the `models` folder.

## How to Run the Project

First, install the required packages:

```bash
pip install -r requirements.txt
```

To train the models and run the experiments:

```bash
python src/train.py
```

To run the prediction script:

```bash
python src/predict.py
```

The prediction script receives transaction data in JSON format and returns the predicted class and fraud probability.

## Project Structure

```text
fraud_detection_project/
│
├── data/
│   └── credit.csv
│
├── models/
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── threshold.pkl
│
├── results/
│   ├── model_comparison.csv
│   ├── cross_validation_results.csv
│   ├── knn_hyperparameter_analysis.csv
│   ├── knn_scaling_comparison.csv
│   └── threshold_analysis.csv
│
├── src/
│   ├── data_prep.py
│   ├── train.py
│   └── predict.py
│
├── reports/
│   └── experiments.md
│
├── requirements.txt
└── README.md
```

## What I Learned

During this project, I learned how to prepare a dataset, split it into training and testing sets, scale features, train different models, and compare their performance.

I also learned why Precision, Recall, and F1-score are important when working with imbalanced datasets.

There are still things I would like to improve, especially the MLP model and the way class imbalance is handled.