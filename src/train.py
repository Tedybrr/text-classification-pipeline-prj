import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression

train_df = pd.read_csv("data/processed/ag_news_train_clean.csv")
test_df = pd.read_csv("data/processed/ag_news_test_clean.csv")

x = train_df["clean_text"]
y = train_df["label"]

x_train, x_val, y_train, y_val = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

baseline_model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", MultinomialNB()),
])

baseline_model.fit(x_train, y_train)

val_predictions = baseline_model.predict(x_val)

print("Baseline Topic Model: TF-IDF +  Naive Bayes")
print("Validation Accuracy:", accuracy_score(y_val, val_predictions))
print("\nClassification Report:")
print(classification_report(y_val, val_predictions))

joblib.dump(baseline_model, "models/topic_baseline_model.joblib")

print("\nBaseline topic model saved successfully")


improved_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2)
    )),
    ("model", LogisticRegression(max_iter=1000)),
])

improved_model.fit(x_train, y_train)

improved_predictions = improved_model.predict(x_val)

print("\nImproved Topic Model: TF-IDF + Logistic Regression")
print("Validation Accuracy:", accuracy_score(y_val, improved_predictions))
print("\nClassification Report:")
print(classification_report(y_val, improved_predictions))

joblib.dump(improved_model, "models/topic_improved_model.joblib")

print("\nImproved topic model saved successfully")


baseline_accuracy = accuracy_score(y_val, val_predictions)
improved_accuracy = accuracy_score(y_val, improved_predictions)

print("\nModel Comparison:")
print("Baseline Naive Bayes:", baseline_accuracy)
print("Improved Logistic Regression:", improved_accuracy)

if improved_accuracy > baseline_accuracy:
    joblib.dump(improved_model, "models/topic_model.joblib")
    print("\nBest topic model is Logistic Regression")
else:
    joblib.dump(baseline_model, "models/topic_model.joblib")
    print("\nBest topic model is Naive Bayes")