import joblib

label_names = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}

model = joblib.load("models/topic_model.joblib")

def predict_topic(text):
    prediction = model.predict([text])[0]
    topic = label_names[prediction]

    return {
        "text": text,
        "predicted_label": int(prediction),
        "predicted_topic": topic,
    }

if __name__ == "__main__":
    sample_text = "The stock market increased today after strong company earnings."
    result = predict_topic(sample_text)

    print("Prediction result:")
    print(result)