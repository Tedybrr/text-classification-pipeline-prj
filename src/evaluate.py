import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


label_names = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

test_df = pd.read_csv("data/processed/ag_news_test_clean.csv")

x_test = test_df["clean_text"]
y_test = test_df["label"]

topic_model = joblib.load("models/topic_model.joblib")

test_predictions = topic_model.predict(x_test)

test_accuracy = accuracy_score(y_test, test_predictions)

print("Final Topic Model Evaluation")
print("Test Accuracy:", test_accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=list(label_names.values())
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

results_df = pd.DataFrame({
    "text": test_df["text"],
    "actual_label": y_test,
    "predicted_label": test_predictions,
})

results_df["actual_topic"] = results_df["actual_label"].map(label_names)
results_df["predicted_topic"] = results_df["predicted_label"].map(label_names)

results_df.to_csv("reports/topic_test_predictions.csv", index=False)

print("\nTopic test predictions saved to reports/topic_test_predictions.csv")