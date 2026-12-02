"""Export dynamic batches to ONNX and publish only if validation agrees with PyTorch."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from filelock import FileLock

from app.core.topic_artifacts import (
    DATA, MAX_LENGTH, MODEL, ONNX, REPORTS, now, publish_directory, read_dataset, read_json, write_json,
)
from scripts.ch10.inference_lib import apply_threshold, sigmoid
from scripts.ch10.modeling import load_model, torch_logits
from scripts.ch10.serve import Inference

OPSET = 17
ATOL = 2e-4
RTOL = 1e-4


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask,
                          token_type_ids=token_type_ids).logits


def main() -> None:
    config = read_json(MODEL / "threshold.json")
    report = {
        "ran_at": now(), "model_id": config["model_id"], "checked": 0, "mismatch": 0, "passed": False,
        "onnx_path": "data/ch10/onnx/model.onnx", "onnx_bytes": 0, "opset": OPSET,
    }
    try:
        with FileLock(DATA / ".training.lock", timeout=0), TemporaryDirectory(dir=DATA, prefix="export-") as tmp:
            stage = Path(tmp) / "onnx"
            stage.mkdir()
            model, tokenizer = load_model(MODEL)
            config = read_json(MODEL / "threshold.json")
            report["model_id"] = config["model_id"]
            texts = [row["text"] for row in read_dataset()["val"]] + ["买大了想退"]
            sample = tokenizer(texts[:3], padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
            input_names = ["input_ids", "attention_mask", "token_type_ids"]
            wrapper = Logits(model).eval()
            output = stage / "model.onnx"
            with torch.no_grad():
                torch.onnx.export(
                    wrapper, tuple(sample[name] for name in input_names), str(output),
                    input_names=input_names, output_names=["logits"], opset_version=OPSET, dynamo=False,
                    dynamic_axes={**{name: {0: "batch", 1: "sequence"} for name in input_names}, "logits": {0: "batch"}},
                )
            for filename in ("tokenizer.json", "threshold.json"):
                shutil.copyfile(MODEL / filename, stage / filename)
            runtime = Inference(stage)
            expected = torch_logits(model, tokenizer, texts)
            actual = np.concatenate([runtime.logits(texts[i:i + 16]) for i in range(0, len(texts), 16)])
            threshold = config["threshold"]
            logit_mismatch = ~np.isclose(expected, actual, atol=ATOL, rtol=RTOL).all(axis=1)
            label_mismatch = (apply_threshold(sigmoid(expected), threshold)
                              != apply_threshold(sigmoid(actual), threshold)).any(axis=1)
            report.update(checked=len(texts), mismatch=int((logit_mismatch | label_mismatch).sum()),
                          max_abs_error=float(np.abs(expected - actual).max()), onnx_bytes=output.stat().st_size)
            del runtime
            if report["mismatch"]:
                raise ValueError(f"ONNX 和 PyTorch 有 {report['mismatch']} 条验证样本不一致")
            publish_directory(stage, ONNX)
            report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        write_json(REPORTS / "export_report.json", report)
    print(f"ONNX 一致性通过，核验 {report['checked']} 条，最大 logits 误差 {report['max_abs_error']:.2g}")


if __name__ == "__main__":
    main()
