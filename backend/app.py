"""Small NLP service for BrainTrail's Quizzy assistant."""

from __future__ import annotations

import os
import re
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS
from nltk.stem import PorterStemmer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://127.0.0.1:5173"]}})

TOKENIZER = TreebankWordTokenizer()
STEMMER = PorterStemmer()
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "please",
    "the", "this", "to", "was", "what", "when", "where", "which", "who", "why", "would",
}


def preprocess(text: str) -> str:
    """Tokenize with NLTK, lowercase, remove common stop words, and stem."""
    words = TOKENIZER.tokenize(text.lower())
    words = [re.sub(r"[^a-z0-9₹]+", "", word) for word in words]
    return " ".join(STEMMER.stem(word) for word in words if word and word not in STOP_WORDS)


TRAINING_EXAMPLES = {
    "greeting": ["hello", "hi Quizzy", "hey there", "good morning", "how are you", "hello bot", "hi there"],
    "hint": ["give me a hint", "I need help with this question", "can you help me", "hint please", "help me solve it", "give a clue", "I am stuck"],
    "explanation": ["explain the answer", "why is that correct", "tell me more about this", "how does this work", "I want an explanation", "why is this the answer", "teach me this"],
    "rules": ["what are the rules", "how do you play", "explain the game rules", "how does Snake and Ladder work", "what happens when I land on a snake", "how can I win", "what does a question square do"],
    "score": ["what is my score", "where am I on the board", "check my progress", "what square am I on", "who is winning", "show the score", "how many squares have I moved", "which player is ahead", "am I winning the game", "show player positions", "how far ahead am I"],
    "thanks": ["thank you", "thanks Quizzy", "that helped", "great thanks", "I understand now", "appreciate it", "thanks for explaining"],
}


def train_intent_model() -> tuple[TfidfVectorizer, LogisticRegression]:
    texts, labels = [], []
    for label, examples in TRAINING_EXAMPLES.items():
        texts.extend(preprocess(example) for example in examples)
        labels.extend([label] * len(examples))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    features = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(features, labels)
    return vectorizer, classifier


INTENT_VECTORIZER, INTENT_CLASSIFIER = train_intent_model()
RESPONSES = {
    "greeting": "Hi! I’m Quizzy, your Question Master. Roll the dice and let’s learn as we play!",
    "hint": "I can help! On a question square, tap “Get a hint” for a clue. You can also tell me which part is tricky.",
    "explanation": "I’d be happy to explain. Choose an answer on the question card and I’ll show why it’s correct.",
    "rules": "Roll the dice and move along the board. Snakes take you down, ladders take you up, and question squares test your knowledge. Reach square 100 with an exact roll to win!",
    "score": "Your current position and whose turn it is are shown on the game board. Answer questions correctly to earn reward cards!",
    "thanks": "You’re welcome! Keep playing and learning. ✨",
    "fallback": "I’m still learning how to answer that. Try asking for a hint, an explanation, the game rules, or your progress.",
}


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "braintrail-nlp", "intent_model": "TF-IDF + Logistic Regression", "preprocessing": "NLTK tokenize, stop-word removal, Porter stemming"})


@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    message = body.get("message", "")
    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "message must be a non-empty string"}), 400
    features = INTENT_VECTORIZER.transform([preprocess(message)])
    probabilities = INTENT_CLASSIFIER.predict_proba(features)[0]
    best = int(probabilities.argmax())
    intent = INTENT_CLASSIFIER.classes_[best]
    confidence = float(probabilities[best])
    if confidence < 0.25:
        intent = "fallback"
    return jsonify({"intent": intent, "confidence": round(confidence, 4), "reply": RESPONSES[intent]})


@app.post("/api/evaluate")
def evaluate():
    body = request.get_json(silent=True) or {}
    student_answer = body.get("student_answer", "")
    expected_answer = body.get("expected_answer", "")
    if not isinstance(student_answer, str) or not student_answer.strip():
        return jsonify({"error": "student_answer must be a non-empty string"}), 400
    if not isinstance(expected_answer, str) or not expected_answer.strip():
        return jsonify({"error": "expected_answer must be a non-empty string"}), 400
    answers = [preprocess(student_answer), preprocess(expected_answer)]
    if not all(answers):
        return jsonify({"error": "answers must contain meaningful words"}), 400
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(answers)
    score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    threshold = 0.35
    return jsonify({"similarity": round(score, 4), "threshold": threshold, "correct": score >= threshold, "method": "NLTK preprocessing + TF-IDF + cosine similarity"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
