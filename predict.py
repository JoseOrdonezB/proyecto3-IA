import joblib
from preprocessing import preprocess_text


def load_model(model_path="model.pkl"):
    return joblib.load(model_path)


def predict_message(model, message):
    clean_message = preprocess_text(message)

    prediction = model.predict([clean_message])[0]
    probabilities = model.predict_proba([clean_message])[0]

    label = "spam" if prediction == 1 else "ham"
    spam_probability = probabilities[1]

    top_words = get_top_spam_words(model, clean_message)

    return label, spam_probability, top_words


def get_top_spam_words(model, clean_message):
    vectorizer = model.named_steps["vectorizer"]
    classifier = model.named_steps["classifier"]

    vocabulary = vectorizer.vocabulary_
    spam_word_probs = classifier.feature_log_prob_[1]

    words = clean_message.split()
    word_scores = []

    for word in words:
        if word in vocabulary:
            index = vocabulary[word]
            score = spam_word_probs[index]
            word_scores.append((word, score))

    word_scores.sort(key=lambda x: x[1], reverse=True)

    top_words = []
    used_words = set()

    for word, score in word_scores:
        if word not in used_words:
            top_words.append(word)
            used_words.add(word)

        if len(top_words) == 3:
            break

    return top_words