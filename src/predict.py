AUTO_DECISION_THRESHOLD = 0.6


def predict_news(text):
    cleaned_text = (text or "").strip()

    if not cleaned_text:
        raise ValueError("Text cannot be empty.")

    from src.model import load_metadata, load_model

    model = load_model()
    metadata = load_metadata()
    probabilities = model.predict_proba([cleaned_text])[0]
    classes = list(model.classes_)
    winning_index = int(probabilities.argmax())
    prediction = classes[winning_index]
    confidence = float(probabilities[winning_index])
    route = route_prediction(prediction, confidence)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "route": route,
        "model": metadata.get("model_type", "unknown"),
    }


def route_prediction(pred, confidence):
    if confidence >= AUTO_DECISION_THRESHOLD:
        return "AUTO_DECISION"
    return "HUMAN_REVIEW"
