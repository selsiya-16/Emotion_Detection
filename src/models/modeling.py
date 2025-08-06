import numpy as np
import pandas as pd
import pickle  # Used to save the trained model

from sklearn.ensemble import RandomForestClassifier  # Random Forest model

# Load the training data (generated from BoW)
train_data = pd.read_csv("data/interim/train_bow.csv")

# Separate the features (X) and labels (y)
x_train = train_data.drop(columns=['label']).values  # All columns except 'label'
y_train = train_data['label'].values                # Target column

# Initialize the Random Forest Classifier
# n_estimators = number of trees, random_state = for reproducibility
model = RandomForestClassifier(
    n_estimators=50,  # Fewer trees
    max_depth=15,     # Shallow trees
    random_state=42
)
# Train the model on the training data
model.fit(x_train, y_train)

# Save the trained model to a .pkl file using pickle
# This allows you to reuse the model later without retraining
with open("models/random_forest_model.pkl", "wb") as model_file:
    pickle.dump(model, model_file)
