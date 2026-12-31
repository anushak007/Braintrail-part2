# BrainTrail — Educational Gaming Chatbot

A React + Vite two-player Snakes and Ladders game with Quizzy, a Flask-backed NLP Question Master.

## Features
- 100-square board with snakes, ladders, question squares and player tokens.
- Two-player local turn-based play and dice rolls.
- Exact roll required to reach square 100.
- Questions from Math, Science, Computers, English and General Knowledge.
- Question-and-answer interaction inside the chatbot panel, including free-text answers.
- Hint button, answer checking and explanations.
- Correct answers draw random reward cards; incorrect answers draw random penalty cards.
- Restart game, turn indicators and winner announcement.
- Quizzy intent classification using NLTK preprocessing and TF-IDF + Logistic Regression.
- Free-text answer evaluation using NLTK preprocessing and TF-IDF + cosine similarity.
- Responsive dark interface.

## Run the project
Install Node.js, then run:

```bash
npm install
npm run dev
```

Open the local URL shown in the terminal (usually http://localhost:5173).

In a second terminal, start the NLP backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Keep both terminals running. The frontend uses `http://127.0.0.1:5000` by default. To use a different backend address, set `VITE_NLP_API_URL` before starting Vite.

To create a production build, run `npm run build`.

## Customize
Edit `src/data/gameData.js` to change questions, question squares, snakes, ladders, reward cards and penalty cards. Edit `src/logic/gameEngine.js` to change movement rules.

## NLP models
The intent classifier trains from the example utterances in `backend/app.py` when the Flask service starts. It uses a TF-IDF vectorizer and Logistic Regression. Text is tokenized with NLTK, lowercased, filtered with a small built-in stop-word list and stemmed with NLTK's Porter stemmer; no corpus download is needed.

Answer evaluation compares the student's text with the expected answer using TF-IDF and cosine similarity. The current acceptance threshold is 0.35 and can be adjusted in `backend/app.py`. The score measures word overlap, so it does not understand synonyms or meaning the way a large language model would.

The service is local and does not use an external AI service or database. Game scores are not saved after refreshing the page.
