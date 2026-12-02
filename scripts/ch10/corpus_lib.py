"""Deterministic data preparation helpers."""

import random
import re
from collections import Counter, defaultdict

from app.core.taxonomy import LABEL2ID, TOPIC_CLASSES
from app.core.topic_artifacts import SPLITS, validate_splits

_PRIVATE_PATTERNS = (
    (r"(?<!\w)[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}(?![\w.])", "[邮箱]"),
    (r"(?<!\d)(?:\+?86[\s-]?)?1[3-9]\d(?:[\s-]?\d){8}(?!\d)", "[手机号]"),
    (r"((?:订单编号|订单号|单号|运单号)\s*[:：#为是]?\s*)[A-Za-z0-9-]{6,}", r"\g<1>[单号]"),
    (r"((?:微信号?|WeChat|QQ号?)\s*[:：#为是]?\s*)[A-Za-z0-9_-]{5,}", r"\g<1>[账号]"),
    (r"(?<![A-Za-z0-9_-])\d{12,}(?![A-Za-z0-9_-])", "[编号]"),
)


def batches[T](rows: list[T], size: int = 12) -> list[list[T]]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def redact(text: str) -> str:
    for pattern, replacement in _PRIVATE_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text.strip()


def dedupe(rows: list[dict]) -> list[dict]:
    deduped: dict[str, dict] = {}
    for row in rows:
        text = row["text"].strip()
        if not text:
            continue
        retained = deduped.setdefault(text, {**row, "text": text})
        if "labels" in row and set(row["labels"]) != set(retained["labels"]):
            raise ValueError(f"同一文本有不同标签：{text}")
        source_ids = row.get("question_ids", [row["question_id"]] if "question_id" in row else [])
        if source_ids:
            retained["question_ids"] = list(dict.fromkeys([*retained.get("question_ids", []), *source_ids]))
    return list(deduped.values())


def stratified_split(rows: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    rows = dedupe(rows)
    totals = Counter(label for row in rows for label in row["labels"])
    rare = [label for label in TOPIC_CLASSES if totals[label] < 3]
    if rare:
        raise ValueError(f"每类至少三条才能覆盖三份数据：{'、'.join(rare)}")
    holdout = round(len(rows) / 10)
    targets = dict(zip(SPLITS, (len(rows) - 2 * holdout, holdout, holdout), strict=True))
    combinations = [tuple(sorted(row["labels"], key=LABEL2ID.__getitem__)) for row in rows]
    frequencies = Counter(combinations)
    bins = [combo if frequencies[combo] >= 10 else (combo[0],) for combo in combinations]
    strata = defaultdict(list)
    for index, key in enumerate(bins):
        strata[key].append(index)

    rng = random.Random(seed)
    splits = {name: [] for name in SPLITS}
    assigned = set()
    counts = {name: Counter() for name in SPLITS}
    covered = {name: set() for name in SPLITS}
    order = list(range(len(rows)))
    rng.shuffle(order)

    def assign(index: int, name: str) -> None:
        splits[name].append(rows[index])
        counts[name][bins[index]] += 1
        covered[name].update(rows[index]["labels"])
        assigned.add(index)

    for label in sorted(TOPIC_CLASSES, key=totals.__getitem__):
        for name in ("val", "test", "train"):
            if label in covered[name]:
                continue
            candidates = [i for i in order if i not in assigned and label in rows[i]["labels"]]
            if not candidates or len(splits[name]) >= targets[name]:
                raise ValueError(f"无法在 {name} 分配类目 {label}，请补充稀有组合的样本")
            candidate = max(candidates, key=lambda i: len(set(rows[i]["labels"]) - covered[name]))
            assign(candidate, name)

    for key, members in sorted(strata.items(), key=lambda pair: -len(pair[1])):
        rng.shuffle(members)
        for index in members:
            if index in assigned:
                continue
            available = [name for name in SPLITS if len(splits[name]) < targets[name]]
            name = max(available, key=lambda part: (
                targets[part] * len(members) / len(rows) - counts[part][key],
                targets[part] - len(splits[part]),
            ))
            assign(index, name)
    for split in splits.values():
        rng.shuffle(split)
    validate_splits(splits)
    return splits
