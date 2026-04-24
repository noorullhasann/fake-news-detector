try:
    import spacy
except ImportError as exc:
    raise SystemExit(
        "spaCy is not installed. Install spacy and the en_core_web_sm model to use NER."
    ) from exc


nlp = spacy.load("en_core_web_sm")


def extract_entities(text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]
