import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample data (for demo, 20 reviews: 10 positive, 10 negative)
data = {
    "review": [
        "This movie was fantastic! I loved it.",
        "Absolutely brilliant. Would watch again.",
        "A masterpiece, truly touching story.",
        "The acting was great and plot was engaging.",
        "Loved every minute of this film.",
        "What an amazing experience. Highly recommended.",
        "Beautiful cinematography and superb cast.",
        "Excellent movie, kept me on the edge of my seat.",
        "A wonderful film with great performances.",
        "One of the best movies I've seen this year.",
        "Terrible movie. Waste of time.",
        "Boring and predictable plot.",
        "Awful acting and poor script.",
        "Not worth watching at all.",
        "It was painful to sit through.",
        "The story made no sense. Disappointing.",
        "I regret watching this movie.",
        "Bad direction and terrible editing.",
        "Worst movie ever. Do not recommend.",
        "It was a complete disaster and very dull."
    ],
    "sentiment": [
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,  # Positive (1)
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0   # Negative (0)
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z']", " ", text)
    return text

df['clean_review'] = df['review'].apply(preprocess_text)

# Vectorize text
vectorizer = CountVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['clean_review'])
y = df['sentiment']

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Train model
clf = LogisticRegression()
clf.fit(X_train, y_train)

# Test accuracy
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc * 100:.2f}%")

# Predict function
def predict_sentiment(review):
    clean = preprocess_text(review)
    vec = vectorizer.transform([clean])
    pred = clf.predict(vec)[0]
    return "Positive" if pred == 1 else "Negative"

# Try custom review
custom_review = "The movie was thrilling and full of suspense."
result = predict_sentiment(custom_review)
print(f"Custom Review Prediction: {result}")

# Try another
custom_review2 = "I didn't enjoy the movie at all, it was boring."
result2 = predict_sentiment(custom_review2)
print(f"Custom Review Prediction: {result2}")