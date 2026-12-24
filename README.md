# AI-Powered Fake News Detection System


A full-stack, multi-dimensional **Machine Learning & Natural Language Processing (NLP)** web application built with Python and Flask to evaluate news credibility. Going beyond binary `REAL` / `FAKE` classification, the platform combines a TF-IDF + Logistic Regression classifier with affective sentiment analysis, clickbait/sensationalism scoring, source attribution scanning, readability stylometrics, extractive summarization, Explainable AI (XAI) phrase highlighting, fact-check search links, live URL article extraction, and downloadable HTML analysis reports.

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Composite Trust Score Formula](#composite-trust-score-formula)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Running the Application](#running-the-application)
- [Dataset & Model Training](#dataset--model-training)
- [REST API Reference](#rest-api-reference)
- [Verification & Diagnostic Tests](#verification--diagnostic-tests)
- [Troubleshooting](#troubleshooting)
- [Known Issues & Recommended Fixes](#known-issues--recommended-fixes)
- [Future Enhancements](#future-enhancements)
- [Disclaimer](#disclaimer)

---

## Key Features

### Core Machine Learning & NLP Pipeline
- **Binary News Classification:** Trained TF-IDF (`5,000` unigram + bigram features with sublinear TF scaling) and Logistic Regression (`class_weight='balanced'`, `liblinear` solver) classifier predicting `REAL` (`0`) vs. `FAKE` (`1`) with probability-based confidence scores.
- **Publisher-Agnostic Preprocessing:** Strips publisher datelines (e.g., `WASHINGTON (Reuters) -`), URLs, HTML tags, email addresses, `@mentions`/`#hashtags`, punctuation, and digits, followed by stopword removal (including common wire-service terms) and Porter stemming.
- **Top TF-IDF Feature Extraction:** Surfaces the highest-weighted keywords influencing the model input for transparency.

### Multi-Dimensional AI Analysis Engine (`ai_features.py`)
1. **Affective Sentiment & Emotional Outrage Analysis** — VADER polarity scoring (`Positive`, `Neutral / Balanced`, `Negative`), emotional outrage risk score (`0–100`), detected provocation keywords, and subjectivity proxy.
2. **Sensationalism & Clickbait Detector** — Weighted lexicon matching for shock/conspiracy phrases, excessive punctuation detection (`!!`, `??`, `?!`), and all-caps shouting word ratio (excluding common acronyms).
3. **Stylometrics & Readability Analyzer** — Flesch Reading Ease score, Flesch-Kincaid Grade Level, lexical diversity (Type-Token Ratio), average sentence length, and syllables per word.
4. **Source Attribution & Citation Scanner** — Distinguishes authoritative citation patterns (e.g., *according to*, *published in*, *data released by*) and direct quotes from vague/anonymous phrasing (*anonymous source*, *people are saying*).
5. **Extractive AI Summarizer (TL;DR)** — Frequency-weighted sentence ranking with opening-sentence bonuses to return up to 3 chronologically ordered summary sentences.
6. **Explainable AI (XAI) Phrase Highlighting** — Returns non-overlapping character-offset annotations for sensational, outrage, and vague-source spans for interactive UI highlighting.
7. **Entity & Topic Extraction** — Regex-based entity/topic keyword extraction used by `/analyze`, alongside optional spaCy (`en_core_web_sm`) NER (`extract_entities`) and scikit-learn LDA topic modeling (`perform_topic_modeling`).
8. **Multilingual Language Detection** — ISO 639-1 language detection via `langdetect` (`detect_language`) with graceful fallback to `'unknown'`.
9. **One-Click Fact-Check Query Generator** — Builds pre-filled search links for **Google Fact Check Explorer**, **Snopes**, **PolitiFact**, and **Reuters Fact Check**.
10. **Live Web URL Article Extractor** — Fetches and parses article bodies with `requests` and `BeautifulSoup4` while checking domains against a suspicious/satire watch-list.
11. **Exportable HTML Analysis Report** — Generates a timestamped standalone HTML report inside `reports/` and serves it as a file download (`/report`).
12. **Incremental Analysis Endpoint** — Exposes `/incremental` for step-based live-demo analysis responses.

### Interactive Web Interface
- Dual input modes: **Paste Article Text** and **Scan News by URL**
- One-click **Real** and **Fake** sample news loaders
- **Composite Trust Index** radial gauge with 4 factor breakdown bars
- Executive **AI Extractive Summary (TL;DR)** card
- Interactive **XAI Highlighted Text Viewer** with category counters and legend
- Detailed cards for Sentiment, Sensationalism, Source Attribution, Readability, Entities/Topics, TF-IDF Keywords, Text Statistics, and Processed Model Input Preview
- **One-Click Fact-Check Launcher** buttons
- Client-side **Session Statistics** modal tracking analyzed count, real/fake split, and average confidence

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────┐
│                 Web Frontend (HTML / CSS / JS)               │
│  Text Input │ URL Scanner │ Sample Loader │ XAI & Dashboards │
└──────────────────────────────┬───────────────────────────────┘
                               │ HTTP / JSON (fetch)
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                    Flask Backend (app.py)                    │
│  /  │  /predict*  │  /analyze  │  /extract-url               │
│     │  /incremental  │  /report  │  /health                  │
└──────────────┬───────────────────────────────┬───────────────┘
               │                               │
               ▼                               ▼
┌──────────────────────────────┐ ┌─────────────────────────────┐
│   ML Classification Layer    │ │   AI Suite (ai_features.py) │
│  • preprocess_text()         │ │  • VADER Sentiment/Outrage  │
│  • tfidf_vectorizer.pkl      │ │  • Clickbait & Sensational  │
│  • fake_news_model.pkl       │ │  • Readability & Style      │
└──────────────────────────────┘ │  • Source Attribution       │
                                 │  • Summarizer & XAI Spans   │
                                 │  • NER / LDA / langdetect   │
                                 │  • URL Scraper & Fact-Check │
                                 │  • HTML Report Exporter     │
                                 └─────────────────────────────┘
```

*\*See [Known Issues & Recommended Fixes](#known-issues--recommended-fixes) regarding `/predict`.*

---

## Composite Trust Score Formula

The **Composite AI Trust Index (`0–100%`)** combines the ML classifier with linguistic credibility signals:

$$\text{Trust Score} = (0.45 \times \text{ML Authenticity}) + (0.25 \times (100 - \text{Sensationalism})) + (0.15 \times \text{Source Attribution}) + (0.15 \times (100 - \text{Outrage}))$$

| Weight | Component | Notes |
|-------:|-----------|-------|
| **45%** | ML Authenticity | Uses `confidence` (capped at 98) if predicted `REAL`; `100 - confidence` (floored at 5) if predicted `FAKE` |
| **25%** | Anti-Sensationalism | `100 - sensationalism_score` |
| **15%** | Source Credibility | `attribution_score` (authoritative patterns + quotes − vague claims) |
| **15%** | Emotional Balance | `100 - outrage_score` |

| Score Range | Verdict Label |
|-------------|---------------|
| `75 – 100%` | `HIGH CREDIBILITY (AUTHENTIC)` |
| `55 – 74.9%` | `MODERATE CREDIBILITY (PARTIALLY RELIABLE)` |
| `40 – 54.9%` | `QUESTIONABLE / UNVERIFIED` |
| `0 – 39.9%` | `HIGH RISK / LIKELY MISINFORMATION` |

---

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| **Backend** | Python, Flask `2.3.3`, Werkzeug `2.3.7`, joblib `1.3.1` |
| **Machine Learning** | scikit-learn `1.3.0`, NumPy `1.24.3`, pandas `2.0.3` |
| **NLP & AI** | NLTK `3.8.1` (VADER, stopwords, PorterStemmer, punkt), spaCy `>=3.5.0`, `langdetect` |
| **Web Scraping** | BeautifulSoup4 `>=4.12.0`, `requests` |
| **Visualization / EDA** | Matplotlib `3.7.1`, Seaborn `0.12.2`, Jupyter `1.0.0` |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript, Font Awesome `6.4.0` (CDN) |

---

## Project Structure

```text
fake-news-detection/
├── app.py                     # Flask server and REST API routes
├── ai_features.py             # Multi-dimensional NLP, XAI, scraping & report engine
├── model_training.py          # Full training & multi-model comparison pipeline + EDA
├── train_improved_model.py    # Streamlined balanced TF-IDF + Logistic Regression trainer
├── check_dataset.py           # Dataset merger (Fake.csv + True.csv) & CSV validator
├── test_system.py             # 8-step environment, file, model & AI diagnostic script
├── test_app.py                # Flask test-client smoke test for /analyze
├── requirements.txt           # Python dependencies
├── run.bat                    # Windows CMD launcher script
├── run.ps1                    # Windows PowerShell launcher script
├── run_fixed.bat              # Windows CMD launcher opening server in a new window
├── run_inline.bat             # Windows CMD background inline launcher
├── data/
│   ├── Fake.csv               # Kaggle fake news dataset (~59.9 MB)
│   ├── True.csv               # Kaggle real news dataset (~51.1 MB)
│   ├── news.csv               # Combined labeled dataset (~111.1 MB; Fake=1, Real=0)
│   └── news_clean.csv         # Preprocessed dataset (~106.3 MB)
├── models/
│   ├── fake_news_model.pkl    # Serialized trained classifier
│   ├── tfidf_vectorizer.pkl   # Serialized TF-IDF vectorizer
│   ├── eda_label_distribution.png
│   └── eda_text_stats.png
├── templates/
│   └── index.html             # Single-page web UI template
└── static/
    ├── css/style.css          # Responsive stylesheet & glassmorphism UI
    └── js/script.js           # Client-side API integration & rendering logic
```

*(A `reports/` directory is created automatically when `/report` generates downloadable HTML files.)*

---

## Prerequisites

- **Python 3.9 – 3.11** installed and accessible on `PATH`
- **Windows**, macOS, or Linux (Windows helper scripts `.bat` / `.ps1` are included)
- Internet access on first setup to download pip packages, NLTK corpora (`stopwords`, `punkt`, `vader_lexicon`), and optionally the spaCy model (`en_core_web_sm`)

---

## Installation & Setup

### 1. Navigate to the Project Directory

```powershell
cd C:\project\fake-news-detection
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install requests
```

> `requests` is imported directly by `ai_features.py` for URL extraction; installing it explicitly guarantees it is available even in minimal environments.

### 4. Download NLP Models & Corpora

```bash
python -m spacy download en_core_web_sm
python -c "import nltk; [nltk.download(p) for p in ('stopwords','punkt','vader_lexicon','wordnet','averaged_perceptron_tagger')]"
```

*(If `en_core_web_sm` is skipped, `extract_entities()` falls back to a regex pattern for capitalized sequences.)*

---

## Running the Application

### Option 1: Direct Start (Recommended)

With your virtual environment activated:

```bash
python app.py
```

### Option 2: Windows Launcher Scripts

- **PowerShell:** `.\run.ps1`
- **Command Prompt:** `run_fixed.bat` (starts Flask in a separate console window, waits briefly, and opens the browser)

### Access the Web Interface

Once you see:

```text
* Running on http://127.0.0.1:5000
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

> **Note:** To enable Flask debug mode during local development, set `FLASK_DEBUG=true` before running `python app.py`. Keep debug mode disabled in any shared or deployed environment.

---

## Dataset & Model Training

The repository uses the **Kaggle Fake and Real News Dataset** (`Fake.csv` with label `1`, `True.csv` with label `0`). Pre-trained artifacts (`models/fake_news_model.pkl` and `models/tfidf_vectorizer.pkl`) are already present in `models/`. To validate data or retrain:

### 1. Validate or Combine the Dataset

```bash
python check_dataset.py
```

Automatically merges `data/Fake.csv` and `data/True.csv` into `data/news.csv` if needed and validates CSV encoding and structure.

### 2. Retrain the Classifier

**Streamlined balanced trainer (recommended for reproducing the deployed pipeline):**
```bash
python train_improved_model.py
```
- Balances up to `12,000` `REAL` and `12,000` `FAKE` articles (`24,000` total)
- Parallel preprocessing using `joblib.Parallel`
- TF-IDF (`max_features=5000`, `ngram_range=(1, 2)`, `min_df=5`, `max_df=0.7`, `sublinear_tf=True`)
- Trains `LogisticRegression(max_iter=1000, C=1.0, solver='liblinear', class_weight='balanced')`
- Prints accuracy, F1 score, classification report, confusion matrix, and runs 8 sample verification cases
- Saves `models/fake_news_model.pkl` and `models/tfidf_vectorizer.pkl`

**Full EDA & multi-model comparison script:**
```bash
python model_training.py
```
Includes Logistic Regression, Multinomial Naive Bayes, Random Forest, Gradient Boosting, and SVM utilities plus EDA plot generation (`models/eda_label_distribution.png`, `models/eda_text_stats.png`).

---

## REST API Reference

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/` | Serves the main web interface (`templates/index.html`) |
| `GET` | `/health` | Returns server status and model/vectorizer load flags |
| `POST` | `/analyze` | Full ML + multi-dimensional AI analysis (summary, XAI, sentiment, sensationalism, readability, attribution, entities, topics, fact-check links, TF-IDF keywords) |
| `POST` | `/extract-url` | Fetches an article URL, strips boilerplate HTML, checks suspicious domains, and returns extracted text |
| `POST` | `/incremental` | Step-based analysis endpoint accepting `{ "text": "...", "step": 0 }` |
| `POST` | `/report` | Generates and downloads a standalone `report.html` analysis report |
| `POST` | `/predict` | Intended fast prediction + quick AI metrics endpoint *(see [Known Issues](#known-issues--recommended-fixes))* |

### Example Requests

**Health Check (`GET /health`):**
```bash
curl http://127.0.0.1:5000/health
```
```json
{
  "status": "healthy",
  "model_loaded": true,
  "vectorizer_loaded": true
}
```

**Comprehensive Analysis (`POST /analyze`):**
```bash
curl -X POST http://127.0.0.1:5000/analyze \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Scientists at MIT published a study confirming improved solar cell efficiency.\"}"
```

**Response keys returned by `/analyze`:**
`prediction`, `confidence`, `label`, `text_length`, `word_count`, `composite_trust`, `ai_summary`, `sentiment`, `sensationalism`, `readability`, `attribution`, `entities`, `topics`, `highlights`, `fact_check`, `statistics`, `top_features`, `cleaned_text`.

**URL Extraction (`POST /extract-url`):**
```bash
curl -X POST http://127.0.0.1:5000/extract-url \
  -H "Content-Type: application/json" \
  -d "{\"url\": \"https://www.reuters.com/...\"}"
```

**Download HTML Report (`POST /report`):**
```bash
curl -X POST http://127.0.0.1:5000/report \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Article text to export.\"}" \
  --output report.html
```

---

## Verification & Diagnostic Tests

Run the built-in diagnostic check:
```bash
python test_system.py
```
Verifies Python version, required files, core packages, `data/` and `models/` directories, `.pkl` loading, Flask import, and `ai_features.py` engines.

Run the Flask test-client smoke test against `/analyze`:
```bash
python test_app.py
```

---

## Troubleshooting

| Issue | Likely Cause | Fix |
|-------|--------------|-----|
| `ModuleNotFoundError: No module named 'flask'` (or `spacy`) | System Python is being used instead of `.venv` | Activate `.venv` first (`.\.venv\Scripts\Activate.ps1`) and reinstall with `pip install -r requirements.txt` |
| `No Python at '...pythoncore-3.11-64\python.exe'` | `.venv` references a Python binary that moved or was uninstalled | Delete `.venv` and recreate it with your installed Python (`python -m venv .venv`) |
| `Port 5000 already in use` | Another server process is bound to port `5000` | Windows CMD: `netstat -ano \| findstr :5000` then `taskkill /PID <PID> /F` |
| Browser doesn't open automatically | Launcher script timing or default browser association | Run `python app.py` directly and open `http://127.0.0.1:5000` manually |
| URL extraction fails | Target site uses JS rendering, paywall, bot protection, or times out (8s) | Copy and paste the article text manually into the **Paste Article Text** tab |

---

## Known Issues & Recommended Fixes

During codebase inspection, the following issues were identified:

1. **Missing `/predict` route decorator (`app.py`, lines 136–192):** When `/report` was added, the `@app.route('/predict', methods=['POST'])` decorator and `def predict():` header were overwritten, leaving the prediction handler unreachable after `return send_file(...)` inside `export_report()`. Restoring the route decorator fixes the **Fast Analysis** button in the UI.
2. **Duplicate `get_incremental_result` definition (`ai_features.py`, lines 761 & 832):** The second definition overrides the step-by-step implementation and returns a placeholder for any `step != 0`.
3. **`requests` omitted from `requirements.txt`:** `ai_features.py` imports `requests` directly, so `requests>=2.31.0` should be listed explicitly in `requirements.txt`.
4. **Placeholder ML values in `analyze_text()` (`ai_features.py`, lines 877–883):** `analyze_text()` passes `ml_confidence=0` and `is_fake_label=0` to `calculate_composite_trust_score()`, which affects `/report` output unless the caller injects the actual prediction from `predict_news()`.

---

## Future Enhancements

- Restore `/predict` routing and integrate true ML predictions into `/report` and `/incremental`
- Upgrade HTML report export to styled PDF/HTML templates with visual charts
- Add transformer-based classification (e.g., BERT / RoBERTa / DistilBERT) alongside TF-IDF baseline
- Add live streaming / Server-Sent Events (SSE) for real-time incremental analysis in the UI
- Add user feedback storage for human-in-the-loop retraining
- Add automated `pytest` unit test suite and Docker/CI configuration
- Extend sentiment and sensationalism lexicons for true multilingual evaluation

---

## Disclaimer

This application is designed for **educational and research purposes** as a Computer Science & Engineering project. Automated predictions combine statistical machine learning patterns with heuristic NLP signals and should **not** be treated as definitive proof of truth or falsehood. Always cross-verify important claims using multiple authoritative sources and independent fact-checking organizations.
