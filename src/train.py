
from data_prep import data_prep
from sklearn import linear_model
from pathlib import Path
import pandas as pd

X_test_scaled, X_train_scaled, Y_test, Y_train, X_train, X_test, scaler = data_prep()

#Create results folder
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = BASE_DIR / "results"
RESULTS_PATH.mkdir(exist_ok=True)

#checking metrics
def evaluate_model(model,X_test,Y_test,model_type="sklearn"):
    if model_type=="sklearn":
        Y_pred=model.predict(X_test)
    elif model_type=="pytorch":
        model.eval()
        with torch.no_grad():
            logits=model(X_test)
            probabilities = torch.sigmoid(logits)
            Y_pred=(probabilities>= 0.5).int().numpy()

    #metrics
    from sklearn.metrics import(
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    f1_score)
    accuracy=accuracy_score(Y_test, Y_pred)
    precision = precision_score(Y_test, Y_pred, zero_division=0)
    recall = recall_score(Y_test, Y_pred, zero_division=0)
    f1=f1_score(Y_test,Y_pred,zero_division=0)
    cm=confusion_matrix(Y_test, Y_pred)
    print("model: ", model)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Confusion Matrix:")
    print(cm)
    return accuracy, precision, recall, f1, cm


#logistic regression model
model=linear_model.LogisticRegression()
model.fit(X_train_scaled, Y_train)
evaluate_model(model, X_test_scaled, Y_test, model_type="sklearn")


#KNN model
from sklearn.neighbors import KNeighborsClassifier
KNN=KNeighborsClassifier(n_neighbors=5)
model2=KNN.fit(X_train_scaled,Y_train)
evaluate_model(model2, X_test_scaled, Y_test, model_type="sklearn")


#Descion tree classifier 
from sklearn.tree import DecisionTreeClassifier
Descion_tree=DecisionTreeClassifier(random_state=42)
model3=Descion_tree.fit(X_train_scaled,Y_train)
evaluate_model(model3, X_test_scaled, Y_test, model_type="sklearn")


#-----------------11---------------
#KNN hyperparameter analysis

knn_results = []
for k in [1, 5, 20]:

    print(f" KNN with K = {k}")

    #Create model
    knn_model = KNeighborsClassifier(n_neighbors=k)

    #Train model
    knn_model.fit(X_train_scaled, Y_train)

    #evaluate on training data
    print("\ntraining results:")
    train_result=evaluate_model(
        knn_model,
        X_train_scaled,
        Y_train
    )

    #evaluate on testing data
    print("\ntesting results:")
    test_result=evaluate_model(
        knn_model,
        X_test_scaled,
        Y_test
    )

    #save results
    knn_results.append({
        "K": k,
        "train F1": train_result[3],
        "test precision": test_result[1],
        "test recall": test_result[2],
        "test f1": test_result[3]
    })


#NN model
#changing to tensor
import torch

X_train_tensor=torch.tensor(
    X_train_scaled,
    dtype=torch.float32)

X_test_tensor=torch.tensor(
    X_test_scaled,
    dtype=torch.float32
)

Y_train_tensor= torch.tensor(
    Y_train.to_numpy(),
    dtype=torch.float32
)

Y_test_tensor= torch.tensor(
    Y_test.to_numpy(),
    dtype=torch.float32
)


#architecture of neural network
import torch.nn as nn

class mlp(nn.Module):
##nn.module class asli pytorch baraye sakht model deep learning
    def __init__(self, input_size):
        super().__init__()
        self.network=nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32,16),
            nn.ReLU(),
            nn.Linear(16,1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


#create the model
input_size=X_train_tensor.shape[1]
mlp_model=mlp(input_size)


#optimizer and loss function
criterion=nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(mlp_model.parameters(),lr=0.001)


#training loop
epochs=20
for epoch in range(epochs):
    mlp_model.train()

    #forward pass
    predictions=mlp_model(X_train_tensor)

    #calculate loss
    loss=criterion(predictions,Y_train_tensor)

    #clear gradients
    optimizer.zero_grad()

    #Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    print(f"epoch {epoch+1}/{epochs}, loss: {loss.item():.4f}")


evaluate_model(mlp_model,X_test_tensor,Y_test_tensor.numpy(),model_type="pytorch")


#Model comparison
results=[]

logistic_result=evaluate_model(
    model,
    X_test_scaled,
    Y_test,
    model_type="sklearn"
)

results.append({
    "model": "logistic regression",
    "accuracy":logistic_result[0],
    "precision":logistic_result[1],
    "recall":logistic_result[2],
    "f1 Score":logistic_result[3]
})

knn_result= evaluate_model(
    model2,
    X_test_scaled,
    Y_test,
    model_type="sklearn"
)

results.append({
    "model": "knn",
    "accuracy":knn_result[0],
    "precision":knn_result[1],
    "recall":knn_result[2],
    "f1 Score":knn_result[3]
})

mlp_result= evaluate_model(
    mlp_model,
    X_test_tensor,
    Y_test_tensor.numpy(),
    model_type="pytorch"
)

results.append({
    "model":"mlp",
    "accuracy":mlp_result[0],
    "precision":mlp_result[1],
    "recall":mlp_result[2],
    "f1 Score":mlp_result[3]
})

dt_result = evaluate_model(
    model3,
    X_test_scaled,
    Y_test,
    model_type="sklearn"
)

results.append({
    "model": "decision tree",
    "accuracy":dt_result[0],
    "precision":dt_result[1],
    "recall":dt_result[2],
    "f1 Score":dt_result[3]
})


results_df=pd.DataFrame(results)
print("\nModel comparison:")
print(results_df)

#save results
results_df.to_csv(
    RESULTS_PATH / "model_comparison.csv",
    index=False
)


#Save KNN hyperparameter results
knn_results_df = pd.DataFrame(knn_results)
print("\nKNN hyperparameter comparison:")
print(knn_results_df)

knn_results_df.to_csv(
    RESULTS_PATH / "knn_hyperparameter_analysis.csv",
    index=False
)


#----------------------9-----------------------
#5-Fold Stratified Cross Validation

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

#create cross validation
cv= StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

#Create models
models = {
    "Logistic Regression": linear_model.LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

cv_results = []

for model_name, model in models.items():

    print("\nCross Validation for:", model_name)

    #Create pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    #cross validation
    scores = cross_validate(
        pipeline,
        X_train,
        Y_train,
        cv=cv,
        scoring=["precision", "recall", "f1"]
    )

    #Save results
    cv_results.append({
        "model": model_name,
        "mean precision": scores["test_precision"].mean(),
        "mean recall": scores["test_recall"].mean(),
        "mean f1": scores["test_f1"].mean()
    })


#show results
cv_results_df = pd.DataFrame(cv_results)
print("\n5-Fold Stratified Cross Validation Results:")
print(cv_results_df)

#Save results
cv_results_df.to_csv(
    RESULTS_PATH / "cross_validation_results.csv",
    index=False
)


#----------------------10-----------------------
#Effect of Scaling

#KNN without scaling
KNN_without_scaling=KNeighborsClassifier(n_neighbors=5)
KNN_without_scaling.fit(X_train, Y_train)

print("\nKNN without scaling:")
result_without_scaling=evaluate_model(
    KNN_without_scaling,
    X_test,
    Y_test
)


#KNN with scaling
KNN_with_scaling=KNeighborsClassifier(n_neighbors=5)
KNN_with_scaling.fit(X_train_scaled, Y_train)

print("\nKNN with scaling:")
result_with_scaling=evaluate_model(
    KNN_with_scaling,
    X_test_scaled,
    Y_test
)


#save results
scaling_results = []

scaling_results.append({
    "scaling": "without scaling",
    "precision": result_without_scaling[1],
    "recall": result_without_scaling[2],
    "f1": result_without_scaling[3]
})

scaling_results.append({
    "scaling": "with scaling",
    "precision": result_with_scaling[1],
    "recall": result_with_scaling[2],
    "f1": result_with_scaling[3]
})

scaling_results_df = pd.DataFrame(scaling_results)

print("\nKNN scaling comparison:")
print(scaling_results_df)

scaling_results_df.to_csv(
    RESULTS_PATH / "knn_scaling_comparison.csv",
    index=False
)


#----------------------12-----------------------
#Impact of Classification Threshold

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

#Get prediction probabilities
probabilities = model2.predict_proba(X_test_scaled)[:, 1]

threshold_results = []

for threshold in [0.3, 0.5, 0.7]:

    print(f"\nThreshold = {threshold}")

    #Change classification threshold
    Y_pred = (probabilities >= threshold).astype(int)

    #Calculate metrics
    precision = precision_score(Y_test, Y_pred, zero_division=0)
    recall = recall_score(Y_test, Y_pred, zero_division=0)
    f1 = f1_score(Y_test, Y_pred, zero_division=0)
    cm = confusion_matrix(Y_test, Y_pred)

    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Confusion Matrix:")
    print(cm)

    #Save results
    threshold_results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })


#Show results
threshold_results_df = pd.DataFrame(threshold_results)

print("\nThreshold comparison:")
print(threshold_results_df)

#Save results
threshold_results_df.to_csv(
    RESULTS_PATH / "threshold_analysis.csv",
    index=False
)


#----------------------13-----------------------
#Final Model Selection

#Temporary final threshold
final_threshold = 0.5

print("\nFinal model: KNN")
print("K value: 5")
print("Final threshold:", final_threshold)


#----------------------15-----------------------
#Save Final Model

import joblib

#Create models folder
MODELS_PATH = BASE_DIR / "models"
MODELS_PATH.mkdir(exist_ok=True)

#Save model
joblib.dump(model2, MODELS_PATH / "model.pkl")

#Save scaler
joblib.dump(scaler, MODELS_PATH / "scaler.pkl")

#Save feature names
joblib.dump(list(X_train.columns), MODELS_PATH / "feature_names.pkl")

#Save threshold
joblib.dump(final_threshold, MODELS_PATH / "threshold.pkl")

print("\nModel and scaler saved successfully!")
