import pandas as pd

train_path = "data/raw/train.csv"
test_path = "data/raw/test.csv"

#loading datasets
train_df = pd.read_csv(
    train_path,
    header = None,
    names = ["label", "title", "description"]
)

test_df = pd.read_csv(
    test_path,
    header = None,
    names = ["label", "title", "description"]
)

#title+description into one text column
train_df["text"] = (train_df["title"] + " " + train_df["description"])

test_df["text"] = (test_df["title"] + " " + test_df["description"])

train_df = train_df[["text", "label"]]
test_df = test_df[["text", "label"]]

#converting Labels from 1-4 to 0-3
train_df["label"] = train_df["label"] - 1
test_df["label"] = test_df["label"] - 1

print("Training data:")
print(train_df.head())

print("\nTest data:")
print(test_df.head())

print("\nTraining shape:")
print(train_df.shape)

print("\nTest shape:")
print(test_df.shape)

print("\nLabel distribution:")
print(train_df["label"].value_counts().sort_index())

#label mapping
label_names = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

print("\nLabels:")
for label, name in label_names.items():
    print(f'{label}: {name}')

#save clean raw represent
train_df.to_csv("data/raw/ag_news_train.csv", index=False)
test_df.to_csv("data/raw/ag_news_test.csv", index=False)

print("\nDatasets saved successfully")