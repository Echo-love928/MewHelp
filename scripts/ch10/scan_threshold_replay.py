"""Replay the validation scan with one fixed score table from the ONNX service."""

import asyncio

import numpy as np

from app.core.classifier_client import classify, client
from app.core.taxonomy import TOPIC_CLASSES
from app.core.topic_artifacts import MAX_BATCH, MODEL, REPORTS, now, read_dataset, read_json, split_digest, write_json
from scripts.ch10.inference_lib import label_matrix, threshold_scan


async def main() -> bool:
    samples = read_dataset()["val"]
    digest = split_digest(samples)
    training = read_json(MODEL / "training_report.json")
    if training["dataset_digests"]["val"] != digest:
        raise ValueError("验证集已经变化，请重新训练后再复算")
    config = read_json(MODEL / "threshold.json")
    scores = []
    async with client() as connection:
        for offset in range(0, len(samples), MAX_BATCH):
            batch = [row["text"] for row in samples[offset:offset + MAX_BATCH]]
            response = await classify(connection, batch)
            if response.model_id != config["model_id"] or response.threshold != config["threshold"]:
                raise ValueError("分类器使用的模型或阈值与训练产物不同，请重新导出并启动服务")
            scores.extend([row.scores[label] for label in TOPIC_CLASSES] for row in response.results)
    scan = threshold_scan(np.asarray(scores, dtype=np.float32), label_matrix(samples))
    best = max(scan, key=lambda row: row["micro_f1"])
    consistent = best["threshold"] == config["threshold"]
    report = {
        "ran_at": now(), "val_size": len(samples), "model_id": config["model_id"], "val_digest": digest,
        "scan": scan, "best_threshold": best["threshold"], "best_micro_f1": best["micro_f1"],
        "in_use_threshold": config["threshold"], "consistent": consistent,
    }
    write_json(REPORTS / "threshold_scan.json", report)
    print(f"复算最优阈值 {best['threshold']:.2f}，在用阈值 {config['threshold']:.2f}，验证 micro-F1 {best['micro_f1']:.4f}")
    return consistent


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(main()) else 1)
