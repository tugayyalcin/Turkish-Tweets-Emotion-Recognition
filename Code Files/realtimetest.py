import joblib
import re
import string

# Preprocessing function (same as in training)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.strip()
    return text

# Load saved model and TF-IDF vectorizer
model = joblib.load("data.h5")
vectorizer = joblib.load("data1.h5")

# Turkish to English sentiment mapping
sentiment_map = {
    "kızgın": "angry",
    "mutlu": "happy",
    "üzgün": "sad",
    "korku": "fear",
    "sevgi": "love",
    "şaşkın": "surprised",
    # Add other emotion mappings as needed
}

print("Real-time sentiment prediction started. Type 0 to exit.\n")

while True:
    tweet = input("Enter a Turkish tweet: ")
    if tweet.strip() == "0":
        print("Program terminated.")
        break

    clean_tweet = clean_text(tweet)
    tfidf_input = vectorizer.transform([clean_tweet])
    prediction = model.predict(tfidf_input)
    
    # Get original Turkish sentiment
    turkish_sentiment = prediction[0]
    
    # Map to English sentiment if available, otherwise keep the original
    english_sentiment = sentiment_map.get(turkish_sentiment, turkish_sentiment)

    print("Predicted sentiment: 💬", english_sentiment)
    print("-" * 40)