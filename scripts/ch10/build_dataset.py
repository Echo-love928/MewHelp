"""Import the supplied splits or rebuild splits from the reviewed corpus."""

import argparse
import asyncio
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock

from app.core.topic_artifacts import (
    DATA, DATASET, SPLITS, SUPPLIED, now, publish_directory, read_samples, validate_splits, write_json, write_jsonl,
)
from scripts.ch10.corpus_lib import batches, redact, stratified_split


async def augment(splits: dict[str, list[dict]]) -> None:
    from scripts.ch10.prelabel import CorpusModel, bounded_map

    model = CorpusModel()
    seen = {row["text"] for rows in splits.values() for row in rows}

    async def rewrite(rows: list[dict]) -> list[str]:
        return await model.rewrite([row["text"] for row in rows],
                                   "每条生成一个保留原意和全部诉求的近义改写，可换措辞和句式，不能原样复制。")

    variants = []
    pending = splits["train"][:]
    for _ in range(3):
        if not pending:
            break
        texts = [text for group in await bounded_map(rewrite, batches(pending)) for text in group]
        retry = []
        for source, text in zip(pending, texts, strict=True):
            text = redact(text)
            if not text or text in seen:
                retry.append(source)
                continue
            variants.append({"text": text, "labels": source["labels"], "origin": "augmented"})
            seen.add(text)
        pending = retry
    if pending:
        raise ValueError(f"{len(pending)} 条改写仍与现有数据重复，未发布新切分")
    splits["train"].extend(variants)


def main(rebuild: bool, reviewed: bool) -> None:
    if rebuild and not reviewed:
        raise SystemExit("请先复核 sample_review.md 和 corpus_labeled.jsonl，再加 --reviewed 重建")
    DATA.mkdir(parents=True, exist_ok=True)
    with FileLock(DATA / ".training.lock", timeout=0):
        with TemporaryDirectory(dir=DATA, prefix="dataset-") as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir()
            if rebuild:
                with FileLock(DATA / ".corpus.lock", timeout=0):
                    rows = read_samples(DATA / "corpus_labeled.jsonl")
                splits = stratified_split(rows)
                asyncio.run(augment(splits))
                validate_splits(splits)
                for name in SPLITS:
                    write_jsonl(stage / f"{name}.jsonl", splits[name])
            else:
                splits = {name: read_samples(SUPPLIED / f"{name}.jsonl") for name in SPLITS}
                validate_splits(splits)
                for name in SPLITS:
                    shutil.copyfile(SUPPLIED / f"{name}.jsonl", stage / f"{name}.jsonl")
            sizes = {name: len(rows) for name, rows in splits.items()}
            write_json(stage / "manifest.json", {"source": "rebuilt" if rebuild else "supplied",
                       "ran_at": now(), "sizes": sizes})
            publish_directory(stage, DATASET)
    print(f"数据集已检查和发布：{sizes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--reviewed", action="store_true")
    args = parser.parse_args()
    main(args.rebuild, args.reviewed)
