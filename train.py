import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

def train_model(data):
    X = data["text_clean"]
    y = data["Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("vectorizer", CountVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ("classifier", MultinomialNB(
            alpha=0.5
        ))
    ])

    model.fit(X_train, y_train)

    joblib.dump(model, "model.pkl")

    return model, X_test, y_test