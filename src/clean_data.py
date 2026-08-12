import pandas as pd
import re

train_df = pd.read_csv("data/raw/ag_news_train.csv")
test_df = pd.read_csv("data/raw/ag_news_test.csv")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

train_df["clean_text"] = train_df["text"].apply(clean_text)
test_df["clean_text"] = test_df["text"].apply(clean_text)

train_df = train_df.drop_duplicates(subset=["clean_text"])
test_df = test_df.drop_duplicates(subset=["clean_text"])

train_df.to_csv("data/processed/ag_news_train_clean.csv", index=False)
test_df.to_csv("data/processed/ag_news_test_clean.csv", index=False)

print("Cleaned training data:")
print(train_df.head())

print("\nCleaned test data:")
print(test_df.head())

print("\nFiles saved successfully")