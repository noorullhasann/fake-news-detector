from flask import Flask, jsonify, render_template, request
from src.model import load_metadata
from src.predict import predict_news

app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_metadata=load_metadata())


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": load_metadata(),
    })


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "").strip()

    if not text:
        return jsonify({
            "error": "Please provide article text in the 'text' field."
        }), 400

    try:
        result = predict_news(text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
