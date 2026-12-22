# News Category Classifier

A Flask web app that sorts news text into World/Politics, Sports, Business or Science/Technology.

- Model: Logistic Regression on TF-IDF features
- Test accuracy: 90.6% on 7,600 articles
- Training code: `training.ipynb`

## Run locally
    pip install -r requirements.txt
    python app.py
Open http://127.0.0.1:5000

## Live demo
https://news-classifier-v5op.onrender.com/
