"""Shared paths, dataset validation and report I/O without ML dependencies."""

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.core.taxonomy import TOPIC_CLASSES

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ch10"
SUPPLIED = ROOT / "docs" / "ch10-fine-turning"
DATASET = DATA / "dataset"
MODEL = DATA / "model"
ONNX = DATA / "onnx"
REPORTS = DATA / "reports"
SPLITS = ("train", "val", "test")
MAX_LENGTH = 128
CLASSIFIER_URL = "http://127.0.0.1:8110"
MAX_BATCH = 64


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(content)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows) -> None:
    write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_samples(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            text, labels = row["text"].strip(), row["labels"]
            if not text or not isinstance(labels, list) or not labels or not all(
                label in TOPIC_CLASSES for label in labels
            ) or len(set(labels)) != len(labels):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"{path}:{line_no} 的文本或标签无效") from exc
        rows.append({**row, "text": text, "labels": labels})
    if not rows:
        raise ValueError(f"{path} 没有样本")
    return rows


def dataset_dir() -> Path:
    # A prepared dataset takes precedence. A partial preparation must surface as an error.
    return DATASET if any((DATASET / f"{name}.jsonl").exists() for name in SPLITS) else SUPPLIED


def dataset_source(directory: Path) -> str:
    if directory == SUPPLIED:
        return "supplied"
    try:
        return read_json(directory / "manifest.json")["source"]
    except (OSError, ValueError, KeyError, TypeError):
        return "prepared"


def split_leaks(splits: dict[str, list[dict]]) -> dict[str, int]:
    texts = {name: {row["text"] for row in rows} for name, rows in splits.items()}
    return {f"{left}/{right}": len(texts[left] & texts[right])
            for index, left in enumerate(SPLITS) for right in SPLITS[index + 1:]}


def validate_splits(splits: dict[str, list[dict]]) -> None:
    leaks = split_leaks(splits)
    if any(leaks.values()):
        raise ValueError(f"数据集有跨集文本重叠：{leaks}")
    for name in SPLITS:
        missing = set(TOPIC_CLASSES) - {label for row in splits[name] for label in row["labels"]}
        if missing:
            raise ValueError(f"{name} 缺少类目：{'、'.join(sorted(missing))}")


def read_dataset() -> dict[str, list[dict]]:
    directory = dataset_dir()
    splits = {name: read_samples(directory / f"{name}.jsonl") for name in SPLITS}
    validate_splits(splits)
    return splits


def split_digest(rows: list[dict]) -> str:
    pairs = [(row["text"], sorted(row["labels"])) for row in rows]
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode("utf-8")).hexdigest()


def publish_directory(stage: Path, destination: Path) -> None:
    """Swap complete artifacts into place and restore the previous version if promotion fails."""
    backup = stage.parent / "previous"
    if destination.exists():
        destination.rename(backup)
    try:
        stage.rename(destination)
    except OSError:
        if backup.exists():
            backup.rename(destination)
        raise
    if backup.exists():
        shutil.rmtree(backup)
