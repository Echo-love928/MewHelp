"""Fine-tune all parameters of Chinese RoBERTa and calibrate its decision threshold."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from filelock import FileLock
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    EarlyStoppingCallback, Trainer, TrainingArguments, set_seed,
)

from app.core.taxonomy import ID2LABEL, LABEL2ID, TOPIC_CLASSES
from app.core.topic_artifacts import (
    DATA, MAX_LENGTH, MODEL, dataset_dir, dataset_source, now, publish_directory, read_dataset, split_digest, write_json,
)
from scripts.ch10.inference_lib import apply_threshold, label_matrix, sigmoid, threshold_scan
from scripts.ch10.modeling import load_model, torch_logits

BASE_MODEL = "hfl/chinese-roberta-wwm-ext"


class Samples(torch.utils.data.Dataset):
    def __init__(self, rows, tokenizer):
        self.tokens = tokenizer([row["text"] for row in rows], truncation=True, max_length=MAX_LENGTH)
        self.labels = label_matrix(rows).astype("float32").tolist()

    def __getitem__(self, index):
        return {**{key: values[index] for key, values in self.tokens.items()}, "labels": self.labels[index]}

    def __len__(self):
        return len(self.labels)


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def metrics(result) -> dict:
    predicted = apply_threshold(sigmoid(result.predictions), 0.5)
    return {f"{average}_f1": f1_score(result.label_ids, predicted, average=average, zero_division=0)
            for average in ("micro", "macro")}


def unique_training(rows: list[dict]) -> list[dict]:
    unique = {}
    for row in rows:
        previous = unique.setdefault(row["text"], row)
        if set(previous["labels"]) != set(row["labels"]):
            raise ValueError(f"训练集同一句有不同标签：{row['text']}")
    return list(unique.values())


def train(base_model: str, epochs: int, batch_size: int) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with FileLock(DATA / ".training.lock", timeout=0), TemporaryDirectory(dir=DATA, prefix="training-") as tmp:
        stage = Path(tmp)
        dataset = read_dataset()
        train_rows = unique_training(dataset["train"])
        val_rows = dataset["val"]
        selected = device()
        print(f"设备 {selected}，训练 {len(train_rows)} 条，验证 {len(val_rows)} 条，来源 {dataset_dir()}", flush=True)
        if selected == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        set_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=len(TOPIC_CLASSES), label2id=LABEL2ID, id2label=ID2LABEL,
            problem_type="multi_label_classification", attn_implementation="eager",
        )
        training = TrainingArguments(
            output_dir=str(stage / "checkpoints"), learning_rate=2e-5, weight_decay=0.01,
            per_device_train_batch_size=batch_size, per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs, eval_strategy="epoch", save_strategy="epoch",
            logging_strategy="epoch", save_total_limit=2, save_only_model=True,
            load_best_model_at_end=True, metric_for_best_model="micro_f1", greater_is_better=True,
            use_cpu=selected == "cpu", dataloader_pin_memory=selected == "cuda",
            bf16=selected == "cuda" and torch.cuda.is_bf16_supported(),
            report_to=[], disable_tqdm=True,
        )
        validation = Samples(val_rows, tokenizer)
        trainer = Trainer(
            model=model, args=training, train_dataset=Samples(train_rows, tokenizer), eval_dataset=validation,
            processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        trainer.train()
        output = stage / "model"
        trainer.save_model(output)
        calibrated, saved_tokenizer = load_model(output)
        scores = sigmoid(torch_logits(calibrated, saved_tokenizer, [row["text"] for row in val_rows]))
        scan = threshold_scan(scores, label_matrix(val_rows))
        best = max(scan, key=lambda row: row["micro_f1"])
        run_id = uuid4().hex
        write_json(output / "threshold.json", {
            "threshold": best["threshold"], "val_micro_f1": best["micro_f1"],
            "max_length": MAX_LENGTH, "labels": list(TOPIC_CLASSES), "model_id": run_id,
        })
        write_json(output / "training_report.json", {
            "ran_at": now(), "model_id": run_id, "base_model": base_model, "device": selected,
            "dataset_source": dataset_source(dataset_dir()),
            "dataset_digests": {name: split_digest(rows) for name, rows in dataset.items()},
            "train_size": len(train_rows), "val_size": len(val_rows),
            "epochs_requested": epochs, "epochs_completed": trainer.state.epoch,
            "early_stopped": trainer.state.epoch < epochs, "history": trainer.state.log_history, "scan": scan,
        })
        publish_directory(output, MODEL)
        print(f"最佳阈值 {best['threshold']:.2f}，验证 micro-F1 {best['micro_f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须大于 0")
    train(args.base_model, args.epochs, args.batch_size)
