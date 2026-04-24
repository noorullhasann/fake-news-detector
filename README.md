# Fake News Detection System

This project is a lightweight end-to-end fake news classifier built with Flask and scikit-learn. It trains a TF-IDF + Logistic Regression model on a local CSV dataset, saves the model to disk, and serves predictions through a simple web UI and JSON API.

## Features

- Offline-friendly training and inference
- Saved model artifacts under `models/`
- Browser UI at `/`
- JSON prediction endpoint at `/predict`
- Health endpoint at `/health`
- Confidence-based routing to `AUTO_DECISION` or `HUMAN_REVIEW`

## Project structure

- `app.py`: Flask app and routes
- `src/model.py`: training, persistence, and model loading
- `src/predict.py`: inference helpers
- `src/preprocess.py`: text normalization
- `src/train_baseline.py`: train and save the production baseline model
- `data/train.csv`: local training dataset
- `tests/test_app.py`: smoke tests

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the classifier:

```bash
python src/train_baseline.py
```

4. Start the Flask app:

```bash
python app.py
```

5. Open `http://127.0.0.1:5000/`

## API

### `POST /predict`

Request body:

```json
{
  "text": "The Reserve Bank of India increased interest rates to control inflation."
}
```

Response body:

```json
{
  "prediction": "REAL",
  "confidence": 0.8732,
  "route": "AUTO_DECISION",
  "model": "tfidf_logistic_regression"
}
```

### `GET /health`

Returns app status and model metadata.

## Testing

Run:

```bash
python -m unittest discover -s tests
```

## Notes

- The included dataset is a starter dataset for local experimentation. For production-grade accuracy, replace `data/train.csv` with a larger, better-curated dataset.
- `src/train_bert.py` and `src/ner.py` are optional experiments and require extra packages that are not part of the core app.
