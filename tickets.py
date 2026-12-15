# AI-assisted (Gemini), checked by me
import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_text_model():
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model().fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 3),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    feature_names = tfidf.get_feature_names_out()
    class_idx = list(nb.classes_).index(category)
    log_probs = nb.feature_log_prob_[class_idx]
    ranked = sorted(
        zip(log_probs, feature_names),
        key=lambda item: (-item[0], item[1]),
    )
    return [word for _, word in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    probs = model.predict_proba([text])[0]
    best_idx = int(probs.argmax())
    best_prob = round(float(probs[best_idx]), 2)
    best_cat = str(model.classes_[best_idx])
    if best_prob < min_confidence:
        return "needs_human", best_prob
    return best_cat, best_prob


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args or not args[0].strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])
    category, prob = predict_ticket(model, args[0])

    if category == "needs_human":
        print(f"needs_human ({prob:.2f}) - send to a support agent")
    else:
        print(f"{category} ({prob:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())