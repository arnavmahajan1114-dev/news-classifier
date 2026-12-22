import os
import pickle
from pathlib import Path

import nltk
from flask import Flask, render_template, request
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

BASE = Path(__file__).parent
NLTK_DIR = str(BASE / "nltk_data")
nltk.data.path.insert(0, NLTK_DIR)
for path, name in [("tokenizers/punkt_tab", "punkt_tab"), ("corpora/wordnet.zip", "wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(name, download_dir=NLTK_DIR)

def load(name):
    with open(BASE / name, "rb") as f:
        return pickle.load(f)

model = load("news_model.pkl")
vectorizer = load("tfidf_vectorizer.pkl")
label_encoder = load("label_encoder.pkl")
lemmatizer = WordNetLemmatizer()
CATEGORIES = {0: "World / Politics", 1: "Sports", 2: "Business", 3: "Science / Technology"}

app = Flask(__name__)

def preprocess(text):
    return " ".join(lemmatizer.lemmatize(w.lower()) for w in word_tokenize(text) if w.isalpha())

@app.route("/", methods=["GET", "POST"])
def home():
    text, result, confidence, error = "", None, None, None
    if request.method == "POST":
        text = request.form.get("news", "")
        vector = vectorizer.transform([preprocess(text)])
        if vector.nnz == 0:
            error = "Paste an English news article or headline, then try again."
        else:
            probs = model.predict_proba(vector)[0]
            best = probs.argmax()
            label = label_encoder.inverse_transform([model.classes_[best]])[0]
            result, confidence = CATEGORIES[int(label)], round(probs[best] * 100, 1)
    return render_template("index.html", text=text, result=result, confidence=confidence, error=error)

if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 5000)))
