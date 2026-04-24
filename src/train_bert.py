try:
    from transformers import DistilBertTokenizerFast, TFDistilBertForSequenceClassification
    from datasets import Dataset
    import pandas as pd
except ImportError as exc:
    raise SystemExit(
        "Optional BERT training dependencies are not installed. "
        "Install transformers, datasets, and tensorflow to use this script."
    ) from exc


df = pd.read_csv("data/train.csv")
label_map = {"FAKE": 0, "REAL": 1}
df["label_id"] = df["label"].map(label_map)

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
dataset = Dataset.from_pandas(df[["text", "label_id"]])


def tokenize(example):
    return tokenizer(example["text"], truncation=True, padding="max_length", max_length=256)


dataset = dataset.map(tokenize, batched=True)
model = TFDistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(dataset["input_ids"], df["label_id"], epochs=1)
