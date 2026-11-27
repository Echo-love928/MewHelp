import json
from collections import Counter
from pathlib import Path

from app.kb.sources import ROOT_DIR, SOURCE_TYPES, load_source

DATASET = ROOT_DIR / "tests" / "data" / "eval_ch04.jsonl"
BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_absent", "E_multi")
GRADED_BUCKETS = tuple(bucket for bucket in BUCKETS if bucket != "D_absent")


def load_samples(path: Path = DATASET) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(value: str) -> str:
    return "".join(value.casefold().split())


def section_groups(sample: dict) -> list[list[str]]:
    if "expect_sections_all" in sample:
        return sample["expect_sections_all"]
    section = sample.get("expect_section")
    return [[section]] if isinstance(section, str) else [section] if section else []


def matches(path: str, group: list[str]) -> bool:
    return any(norm(keyword) in norm(path) for keyword in group)


def validate(samples: list[dict]) -> list[str]:
    errors = []
    counts = Counter(row["bucket"] for row in samples)
    if counts != Counter(dict.fromkeys(BUCKETS, 60)):
        errors.append(f"五桶应各有 60 题，实际 {dict(counts)}")
    for field in ("id", "query"):
        errors.extend(f"重复 {field}: {key}" for key, n in Counter(norm(row[field]) for row in samples).items() if n > 1)
    chunks = [chunk for name in SOURCE_TYPES for chunk in load_source(name)]
    for row in samples:
        groups = section_groups(row)
        points = row["expect_points"]
        if row["should_refuse"]:
            if row["bucket"] != "D_absent" or groups or points:
                errors.append(f"{row['id']} 拒答题不得携带章节或答案标签")
            continue
        if row["bucket"] == "D_absent" or not groups or any(not group for group in groups) or not points:
            errors.append(f"{row['id']} 缺少有效的答案标签")
            continue
        targets = [[chunk for chunk in chunks if matches(chunk.section_path, group)] for group in groups]
        missing = not all(targets) or any(not any(norm(point) in norm(chunk.answer)
                         for group in targets for chunk in group) for point in points)
        if missing and not row.get("annotation_issue"):
            errors.append(f"{row['id']} 预期章节或要点无法在知识库中定位")
        elif not missing and row.get("annotation_issue"):
            errors.append(f"{row['id']} 预期章节和要点已齐全，请重新检查争议标注")
    return errors


if __name__ == "__main__":
    samples = load_samples()
    errors = validate(samples)
    flagged = [row['id'] for row in samples if row.get('annotation_issue')]
    print(f"{len(samples)} 题，五桶各 60 题，{len(flagged)} 题有争议标注，{len(errors)} 个数据错误")
    if flagged:
        print("争议题保留原题并跳过评分：" + "、".join(flagged))
    for error in errors:
        print(error)
    raise SystemExit(bool(errors))
