import numpy as np
import pandas as pd
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
import os

# Load the training and test datasets
# Drop rows where 'content' is missing (NaN)
train_data = pd.read_csv("data/processed/train.csv").dropna(subset=['content'])
test_data = pd.read_csv("data/processed/train.csv").dropna(subset=['content'])  # <-- You are loading same file for test; consider fixing if this is unintended

# Extract input features (X) and labels (y)
# NOTE: Here both X and y are taken from 'content' column (unusual – possibly incorrect if labels are different)
X_train = train_data['content'].values
y_train = train_data['content'].values

X_test = test_data['content'].values
y_test = test_data['content'].values

# Initialize the Bag of Words (CountVectorizer)
vectorizer = CountVectorizer(max_features=1000)  # Try 1000 or 2000

# Fit the vectorizer on the training data and transform it into BoW vectors
X_train_bow = vectorizer.fit_transform(X_train)

# Transform the test data using the same vocabulary (do not fit again)
X_test_bow = vectorizer.transform(X_test)

# Convert the sparse matrix to dense DataFrame for training data
train_df = pd.DataFrame(X_train_bow.toarray())

# Add the label column to the DataFrame
train_df['label'] = y_train

# Convert the sparse matrix to dense DataFrame for test data
test_df = pd.DataFrame(X_test_bow.toarray())
test_df['label'] = y_test

# Save the training and test data in interim CSV format
train_df.to_csv("data/interim/train_bow.csv", index=False)  # Save training data
test_df.to_csv("data/interim/test_bow.csv", index=False)    # Save test data (corrected filename)
