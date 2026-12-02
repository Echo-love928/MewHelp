"""Loopback FastAPI service running only the exported ONNX classifier."""

from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

from app.core.classifier_client import ClassifierResponse, QuestionText
from app.core.taxonomy import TOPIC_CLASSES
from app.core.topic_artifacts import MAX_BATCH, ONNX, read_json
from scripts.ch10.inference_lib import apply_threshold, names, sigmoid


class Inference:
    def __init__(self, directory: Path):
        self.config = read_json(directory / "threshold.json")
        if self.config["labels"] != list(TOPIC_CLASSES):
            raise ValueError("ONNX 模型的标签顺序与权威类目表不同")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        padding = self.tokenizer.token_to_id("[PAD]")
        if padding is None:
            raise ValueError("ONNX tokenizer 缺少 [PAD]")
        self.tokenizer.enable_truncation(max_length=self.config["max_length"])
        self.tokenizer.enable_padding(pad_id=padding)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(directory / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}

    def logits(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(texts)
        feeds = {
            "input_ids": [row.ids for row in encoded],
            "attention_mask": [row.attention_mask for row in encoded],
            "token_type_ids": [row.type_ids for row in encoded],
        }
        return self.session.run(["logits"], {key: np.asarray(feeds[key], dtype=np.int64)
                                             for key in self.inputs})[0]

    def classify(self, texts: list[str]) -> dict:
        threshold = self.config["threshold"]
        scores = sigmoid(self.logits(texts))
        selected = apply_threshold(scores, threshold)
        results = [{
            "labels": names(mask), "scores": dict(zip(TOPIC_CLASSES, row.tolist(), strict=True)),
            "fallback": bool((row < threshold).all()),
        } for row, mask in zip(scores, selected, strict=True)]
        return {"results": results, "threshold": threshold, "model_id": self.config["model_id"]}


class Request(BaseModel):
    texts: list[QuestionText] = Field(min_length=1, max_length=MAX_BATCH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.inference = Inference(ONNX)
    yield


app = FastAPI(title="MewHelp 主题分类器", lifespan=lifespan)


@app.get("/healthz")
def health():
    config = app.state.inference.config
    return {"status": "ok", "model_id": config["model_id"], "threshold": config["threshold"]}


@app.post("/classify", response_model=ClassifierResponse)
def classify(body: Request):
    return app.state.inference.classify(body.texts)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8110)
