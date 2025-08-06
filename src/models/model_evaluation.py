from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import pickle
import pandas as pd
import json

# Load the trained Random Forest model from file
with open("models/random_forest_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

# Load test data
test_data = pd.read_csv("data/interim/test_bow.csv")

# Separate features and labels
X_test = test_data.drop(columns=['label']).values
y_test = test_data['label'].values

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)

# Try computing ROC-AUC (works only if labels are numeric & multiclass is handled properly)
try:
    roc_auc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class='ovr')
except Exception as e:
    roc_auc = None  # or you could log the error
    print(f"ROC-AUC computation skipped due to: {e}")

# Prepare metrics dictionary
metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "roc_auc": roc_auc
}

# Save evaluation metrics to a JSON file
with open("reports/evaluation_metrics.json", "w") as metrics_file:
    json.dump(metrics, metrics_file, indent=4)

print("Evaluation metrics saved to models/evaluation_metrics.json")

