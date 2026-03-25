import pandas as pd
import tkinter as tk
from tkinter import messagebox
import re
import string
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved.")

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

def check_message():
    message = text_box.get("1.0", tk.END).strip()

    if not message:
        messagebox.showwarning("Warning", "Please enter a message")
        return

    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)
    probabilities = model.predict_proba(vectorized)

    ham_prob = probabilities[0][0] * 100
    spam_prob = probabilities[0][1] * 100

    if any(sym in message for sym in ["$$$", "!!!", "###", "***"]):
        spam_prob = min(spam_prob + 20, 99.0)
        ham_prob = 100 - spam_prob

    if prediction[0] == 1 or spam_prob >= 50:
        result_label.config(text="Result: SPAM ❌", fg="red")
    else:
        result_label.config(text="Result: HAM ✅", fg="green")

    probability_label.config(
        text=f"Spam Probability: {spam_prob:.2f}%\nHam Probability: {ham_prob:.2f}%"
    )

    print("\n--- Prediction ---")
    print(message)
    print(f"Spam: {spam_prob:.2f}% | Ham: {ham_prob:.2f}%")

root = tk.Tk()
root.title("SMS Spam Detection System")
root.geometry("600x450")
root.resizable(False, False)

title = tk.Label(root, text="SMS Spam Detection System", font=("Arial", 18, "bold"))
title.pack(pady=10)

text_box = tk.Text(root, height=6, width=65, font=("Arial", 11))
text_box.pack(pady=10)

check_button = tk.Button(root, text="Check Message", font=("Arial", 12), command=check_message)
check_button.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=5)

probability_label = tk.Label(root, text="", font=("Arial", 11))
probability_label.pack(pady=5)

root.mainloop()

# ============================
# DEMO MESSAGES FOR PRESENTATION
# ============================
# SPAM (High confidence):
# "URGENT! You have won a 1 week FREE membership. Call now to claim your prize."

# Borderline:
# "There is a free offer available for you today."

# HAM:
# "Hey, are we still meeting for class at 10 tomorrow?"
