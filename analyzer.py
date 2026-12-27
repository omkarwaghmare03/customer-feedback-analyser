import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

TOPICS = {
    "Delivery": r"deliver|late|shipping|parcel|courier",
    "Product quality": r"quality|fabric|broke|stopped working|fit\b|size",
    "Packaging": r"packag|box|damaged",
    "Customer support": r"support|staff|replied|service",
    "Price": r"price|expensive|cheap|value|money",
    "App and payment": r"\bapp\b|payment|crash|website",
    "Refunds": r"refund|return",
}
ACTIONS = {
    "Delivery": "Improve delivery timelines and send delay alerts.",
    "Product quality": "Check quality and size guides for affected items.",
    "Packaging": "Use stronger packaging and inspect before dispatch.",
    "Customer support": "Set a reply-time target and track open tickets.",
    "Price": "Compare prices with competitors and explain the value.",
    "App and payment": "Fix crashes and test the payment flow.",
    "Refunds": "Speed up refunds and show their status.",
}

train = pd.read_csv("training_data.csv")
model = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10, max_iter=1000))
model.fit(train.text, train.label)

def analyse(review):
    parts = re.split(r"[.!?;,]|\bbut\b|\bhowever\b|\band\b", review.lower())
    found = []
    for part in (p.strip() for p in parts):
        if not part:
            continue
        label = model.predict([part])[0]
        topics = [t for t, rx in TOPICS.items() if re.search(rx, part)]
        found.append((part, label, topics))
    labels = {label for _, label, _ in found}
    if {"positive", "negative"} <= labels:
        overall = "Mixed"
    elif "positive" in labels:
        overall = "Positive"
    elif "negative" in labels:
        overall = "Negative"
    else:
        overall = "Neutral"
    pick = lambda s: sorted({t for _, l, ts in found if l == s for t in ts})
    return {"review": review, "sentiment": overall,
            "positive_points": pick("positive"),
            "negative_points": pick("negative")}

def summarise(results):
    complaints = pd.Series([t for r in results for t in r["negative_points"]]).value_counts()
    topics = pd.Series([t for r in results
                        for t in set(r["positive_points"] + r["negative_points"])]).value_counts()
    return complaints, topics, [ACTIONS[t] for t in complaints.index[:3]]
