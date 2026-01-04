"""
**********************************************

        MACHINE LEARNING AI ASSESSMENT 
          ML1 - Logistic Regression 

**********************************************
"""

# The preprocessing of data (handling ratings, eliminating neutral reviews, binary labeling) was created
# with the help of ChatGPT to enhance the clarity and the correctness of the logic.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.feature_extraction.text import CountVectorizer

df = pd.read_csv("Restaurant reviews.csv")

# Removes any missing values and convert ratings to numbers
df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
df = df.dropna(subset=['Review', 'Rating'])

# Gets rid of reviews that are neutral
df = df[df['Rating'] != 3]

# Creates binary labels with 0 being negative and 1 being positive
df['Result'] = df['Rating'].apply(lambda r: 1 if r >= 4 else 0)

# Turn text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['Review']) 
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train with L1 regularisation
lr = LogisticRegression(penalty='l1', solver='liblinear', max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

accuracy = accuracy_score(y_test, y_pred_lr)
precision = precision_score(y_test, y_pred_lr)
recall = recall_score(y_test, y_pred_lr)
f1 = f1_score(y_test, y_pred_lr)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
