# ----Importing necessary libraries for Transformer-based model------
import pandas as pd
import re
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, set_seed
)
from sklearn.model_selection import train_test_split   # ✅ fixed import
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)                     # URLs
    text = re.sub(r"@\w+", "", text)                        # mentions
    text = re.sub(r"#", "", text)                           # hashtag symbol only (keep word)
    text = re.sub(r"[^\w\s\u0900-\u097F]", "", text)        # keep words/spaces/Devanagari
    text = re.sub(r"\s+", " ", text).strip()
    return text

df = pd.read_excel("unique_tweets1.xlsx")
df = df.rename(columns={"text": "tweet"}) if "text" in df.columns else df
df = df.dropna(subset=["tweet", "label"]).copy()

df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"]).copy()
df["label"] = df["label"].astype(int)

df = df[~df["label"].isin([3, 11])].copy()

df["tweet"] = df["tweet"].apply(clean_text)
df = df[df["tweet"].str.strip() != ""].reset_index(drop=True)

print("Labels kept:", sorted(df["label"].unique()))
print("Label distribution (after exclusion):")
print(df["label"].value_counts().sort_index())

le = LabelEncoder()
df["label_encoded"] = le.fit_transform(df["label"])
num_labels = len(le.classes_)

majority_class_size = df["label"].value_counts().max()
balanced = []
for lbl, g in df.groupby("label", sort=False):
    balanced.append(resample(g, replace=True, n_samples=majority_class_size, random_state=42))
balanced_df = pd.concat(balanced).sample(frac=1, random_state=42).reset_index(drop=True)

train_df, val_df = train_test_split(
    balanced_df, test_size=0.2, random_state=42, stratify=balanced_df["label"]
)
train_df = train_df[["tweet", "label_encoded"]].reset_index(drop=True)
val_df   = val_df[["tweet", "label_encoded"]].reset_index(drop=True)

base_train_ds = Dataset.from_pandas(train_df)
base_val_ds   = Dataset.from_pandas(val_df)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    return {
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average='weighted', zero_division=0),
        "recall":    recall_score(labels, preds, average='weighted', zero_division=0),
        "f1":        f1_score(labels, preds, average='weighted', zero_division=0),
    }

def train_and_eval(model_name: str, out_dir: str):
    print(f"\n==============================")
    print(f"Training model: {model_name}")
    print(f"==============================")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tok_fn(batch):
        return tokenizer(
            batch["tweet"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    train_ds = base_train_ds.map(tok_fn, batched=True)
    val_ds   = base_val_ds.map(tok_fn, batched=True)

    if "label_encoded" in train_ds.column_names:
        train_ds = train_ds.rename_column("label_encoded", "labels")
    if "label_encoded" in val_ds.column_names:
        val_ds = val_ds.rename_column("label_encoded", "labels")

    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    args = TrainingArguments(
        output_dir=out_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        logging_dir=f"{out_dir}/logs",
        logging_steps=25,
        report_to="none",
        seed=42
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()
    final_metrics = trainer.evaluate()

    print("\n✅ Final Evaluation Metrics:")
    print(f"Accuracy     : {final_metrics['eval_accuracy']:.4f}")
    print(f"Precision    : {final_metrics['eval_precision']:.4f}")
    print(f"Recall       : {final_metrics['eval_recall']:.4f}")
    print(f"F1 Score     : {final_metrics['eval_f1']:.4f}")
    print(f"Eval Loss    : {final_metrics['eval_loss']:.4f}")

    preds = trainer.predict(val_ds)
    y_pred = np.argmax(preds.predictions, axis=1)
    y_true = preds.label_ids
    label_names = [str(l) for l in le.classes_]
    print("\n📊 Classification Report (Per Class):")
    print(classification_report(y_true, y_pred, target_names=label_names))

    return final_metrics

set_seed(42)

xlmr_metrics = train_and_eval("xlm-roberta-base", out_dir="./results_xlmr")

print("\n==============================")
print("Summary:")
print("==============================")
print(f"XLM-R  -> Acc: {xlmr_metrics['eval_accuracy']:.4f} | F1: {xlmr_metrics['eval_f1']:.4f}")