"""PyTorch model helpers used by training, offline evaluation and export."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.core.taxonomy import ID2LABEL
from app.core.topic_artifacts import MAX_LENGTH


def load_model(directory):
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, attn_implementation="eager",
    ).eval()
    if model.config.id2label != ID2LABEL:
        raise ValueError("训练模型的标签顺序与权威类目表不同")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    return model, tokenizer


@torch.inference_mode()
def torch_logits(model, tokenizer, texts: list[str], batch_size: int = 16) -> np.ndarray:
    batches = []
    for offset in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[offset:offset + batch_size], padding=True, truncation=True,
                           max_length=MAX_LENGTH, return_tensors="pt")
        batches.append(model(**tokens).logits.float().cpu().numpy())
    return np.concatenate(batches)
