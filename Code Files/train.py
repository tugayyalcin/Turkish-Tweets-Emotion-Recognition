import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.svm import LinearSVC, SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load data
df = pd.read_excel("data2.xlsx")
df = df[['Tweet', 'Label']]

# 2. Preprocessing
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\d+", "", text)
    return text.strip()

df['Tweet'] = df['Tweet'].apply(clean_text)

# 3. TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['Tweet'])
y = df['Label']

# 4. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Models (updated with class_weight and min_samples_leaf)
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        C=0.1                # stricter regularization
    ),
    "MultinomialNB": MultinomialNB(alpha=1.0),
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42
    ),
    "LinearSVC": LinearSVC(
        max_iter=10000,
        class_weight='balanced',
        C=0.1                # to reduce overfitting
    ),
    "KNeighbors": KNeighborsClassifier(
        n_neighbors=5,
        weights='distance'
    ),
    "SVC_RBF": SVC(
        kernel='rbf',
        C=1.0,
        gamma=0.01,          # smoother decision boundary
        class_weight='balanced',
        probability=True,    # for precision/recall curve
        random_state=42
    )
}

results = {}

for name, model in models.items():
    print(f"\n=== {name} Training and Evaluation ===")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

    # 1) Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # 2) Classification Report Heatmap
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).iloc[:-1, :-1]
    plt.figure(figsize=(6, 5))
    sns.heatmap(report_df, annot=True, cmap="YlGnBu", fmt=".2f")
    plt.title(f"{name} Classification Report Heatmap")
    plt.ylabel("Classes / Metrics")
    plt.xlabel("Metrics / Classes")
    plt.tight_layout()
    plt.show()

    results[name] = acc
    joblib.dump(model, f"{name}_model.h5")

# 6. Save the vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.h5")

# 7. Comparison of models
plt.figure(figsize=(8, 5))
plt.bar(results.keys(), [v*100 for v in results.values()])
plt.ylabel("Accuracy (%)")
plt.title("Test Accuracy Comparison of Models")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# 8. Label distribution visualization
plt.figure(figsize=(6, 4))
df['Label'].value_counts().plot(kind='bar')
plt.title('Label Distribution')
plt.xlabel('Label')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()