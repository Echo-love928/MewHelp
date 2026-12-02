from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from app.core import classifier_client, jobs, topic_artifacts as artifacts
from app.core.taxonomy import RED_LINES, TOPIC_CLASSES, TOPICS
from app.db import repository

router = APIRouter(prefix="/api/acceptance", tags=["acceptance"])

REPORTS = {
    "golden": ("golden_report.json", "ch10-golden"),
    "eval": ("eval_report.json", "ch10-eval"),
    "scan": ("threshold_scan.json", "ch10-threshold-scan"),
    "export": ("export_report.json", "ch10-export"),
    "pool": ("classify_run.json", "classify-pool"),
}


def _read(path: Path) -> dict | None:
    try:
        value = artifacts.read_json(path)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _stat(path: Path) -> dict:
    result = {"name": path.name, "path": path.relative_to(artifacts.ROOT).as_posix(), "present": False}
    try:
        info = path.stat()
        if not path.is_file():
            return result
        result.update(present=True, bytes=info.st_size,
                      updated_at=datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(timespec="seconds"))
        if path.suffix in {".jsonl", ".md"}:
            with path.open(encoding="utf-8-sig") as source:
                result["rows"] = sum(bool(line.strip()) if path.suffix == ".jsonl" else 1 for line in source)
    except (OSError, ValueError):
        result["present"] = False
    return result


def _artifact(report: str, *, model_id: str | None = None, dataset: dict | None = None) -> dict:
    filename, target = REPORTS[report]
    payload = _read(artifacts.REPORTS / filename)
    info = {"present": False, "make": target, "hint": f"运行 make {target} 生成报告"}
    if payload is None:
        return info
    if report in {"eval", "export", "scan"}:
        if not model_id or payload.get("model_id") != model_id:
            return {**info, "hint": "已有报告属于先前的模型，请重新运行"}
    if report in {"eval", "scan"} and dataset is not None:
        field, split = ("test_digest", "test") if report == "eval" else ("val_digest", "val")
        if not dataset["clean"] or payload.get(field) != dataset["splits"][split].get("digest"):
            return {**info, "hint": "数据集已变更或有校验问题，请检查数据后重新运行"}
    return {**payload, "present": True, "make": target}


def _split_stats() -> dict:
    directory = artifacts.dataset_dir()
    result = {"splits": {}, "leaks": None, "clean": False, "present": False,
              "source": artifacts.dataset_source(directory)}
    samples = {}
    for name in artifacts.SPLITS:
        path = directory / f"{name}.jsonl"
        file = _stat(path)
        result["splits"][name] = file
        if file["present"]:
            try:
                rows = artifacts.read_samples(path)
                samples[name] = rows
                count = Counter(label for row in rows for label in row["labels"])
                file.update(counts={label: count[label] for label in TOPIC_CLASSES},
                            duplicates=len(rows) - len({row["text"] for row in rows}),
                            digest=artifacts.split_digest(rows))
            except (OSError, ValueError) as exc:
                file["error"] = str(exc)
    result["present"] = all(file["present"] for file in result["splits"].values())
    if len(samples) == len(artifacts.SPLITS):
        result["leaks"] = artifacts.split_leaks(samples)
        result["clean"] = not any(result["leaks"].values())
        try:
            artifacts.validate_splits(samples)
        except ValueError as exc:
            result["error"] = str(exc)
            result["clean"] = False
    elif result["present"]:
        result["error"] = "有数据集文件无法读取或样本格式无效"
    return result


def _bundle(directory: Path, filenames: tuple[str, ...]) -> dict:
    files = [_stat(directory / name) for name in filenames]
    config = _read(directory / "threshold.json") or {}
    return {"files": files, "present": all(file["present"] for file in files) and bool(config.get("model_id")),
            "threshold": config.get("threshold"), "model_id": config.get("model_id")}


@router.get("/data")
def data():
    directory = artifacts.DATA
    dataset = _split_stats()
    lineage = [{"title": title, "file": _stat(directory / name)} for title, name in (
        ("捞取与脱敏", "corpus_raw.jsonl"), ("清洗与对照", "corpus_clean.jsonl"), ("预标与模拟补足", "corpus_labeled.jsonl"),
    )]
    lineage.append({"title": "训练／验证／测试", "files": list(dataset["splits"].values())})
    model = _bundle(artifacts.MODEL, ("model.safetensors", "config.json", "tokenizer.json", "threshold.json"))
    model["training"] = _read(artifacts.MODEL / "training_report.json")
    model["current"] = bool(model["present"] and model["training"] and dataset["clean"] and all(
        model["training"].get("dataset_digests", {}).get(name) == dataset["splits"][name].get("digest")
        for name in ("train", "val")
    ))
    onnx = _bundle(artifacts.ONNX, ("model.onnx", "tokenizer.json", "threshold.json"))
    return {
        "lineage": lineage, "dataset": dataset, "sample_review": _stat(directory / "sample_review.md"),
        "golden_samples": _stat(artifacts.ROOT / "scripts" / "ch10" / "golden_samples.jsonl"),
        "model": model, "onnx": onnx, "topic_names": TOPIC_CLASSES,
    }


def _model_id(snapshot: dict) -> str | None:
    return snapshot["model"]["model_id"] if snapshot["model"]["current"] else None


@router.get("/service")
async def service():
    return await classifier_client.service_status()


class DemoQuestion(BaseModel):
    text: classifier_client.QuestionText


@router.post("/classify")
async def classify(body: DemoQuestion):
    try:
        async with classifier_client.client(timeout=6) as client:
            response = await classifier_client.classify(client, [body.text])
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(503, "分类器暂时不可用，请先启动分类器并查看日志") from exc
    return {**response.results[0].model_dump(), "threshold": response.threshold, "model_id": response.model_id}


@router.get("/eval")
async def evaluation():
    snapshot = await run_in_threadpool(data)
    model_id = _model_id(snapshot)
    return {
        "eval": _artifact("eval", model_id=model_id, dataset=snapshot["dataset"]),
        "scan": _artifact("scan", model_id=model_id, dataset=snapshot["dataset"]),
        "threshold_in_use": snapshot["model"]["threshold"] if model_id else None,
        "severity": {topic.name: topic.severity for topic in TOPICS}, "classifier": await service(),
    }


@router.get("/errors")
def errors():
    snapshot = data()
    report = _artifact("eval", model_id=_model_id(snapshot), dataset=snapshot["dataset"])
    rows = report.get("errors", [])
    kinds = Counter(row["kind"] for row in rows)
    pairs = Counter((missed, extra) for row in rows for missed in row["missed"] for extra in row["extra"])
    return {
        "eval": report, "errors": rows, "kinds": {kind: kinds[kind] for kind in ("漏打", "多打", "错位")},
        "matrix_entries": report.get("total_cells", 0), "total_fp": report.get("total_fp", 0),
        "total_fn": report.get("total_fn", 0),
        "pairs": [{"missed": missed, "extra": extra, "count": count} for (missed, extra), count in pairs.most_common()],
        "recipes": {topic.name: topic.boundary for topic in TOPICS},
    }


def _gate(key, number, title, path, status, headline, note, *job_names):
    return {"key": key, "no": number, "title": title, "page": path, "status": status, "headline": headline,
            "note": note, "jobs": list(job_names)}


def _report_state(report: dict, flag: str) -> str:
    return ("pass" if report.get(flag) else "fail") if report["present"] else "missing"


@router.get("/overview")
async def overview():
    snapshot = await run_in_threadpool(data)
    dataset, model, onnx = (snapshot[key] for key in ("dataset", "model", "onnx"))
    model_id = _model_id(snapshot)
    golden = _artifact("golden")
    report = _artifact("eval", model_id=model_id, dataset=dataset)
    scan = _artifact("scan", model_id=model_id, dataset=dataset)
    exported = _artifact("export", model_id=model_id)
    pool = _artifact("pool")
    classifier = await service()
    runtime_current = classifier.get("model_id") == model_id == onnx["model_id"] and classifier["online"]
    try:
        distribution = await repository.topic_distribution()
    except SQLAlchemyError:
        distribution = None
    classified = distribution["total"] if distribution is not None else None
    pool_state, pool_note = "missing", "运行归类后可查看问题池写入结果"
    if classified is None:
        pool_note = "数据库或主题表暂时不可用"
    elif pool.get("status") == "failed":
        pool_state, pool_note = "fail", "最近一次归类未完成，请查看作业日志"
    elif pool["present"] and classified:
        pool_state, pool_note = "pass", f"最近一轮写入 {pool['written']} 条，当前共 {classified} 条"
    elif pool.get("status") == "below_batch":
        pool_note = f"待归类 {pool['pending']} 条，攒满 10 条后归类，也可强制运行"
    elif pool.get("status") == "empty":
        pool_note = "当前没有已归并且待归类的问题"
    eval_note = report.get("hint", "严档 F1 ≥ 0.90，中档 ≥ 0.80，宽档不设红线")
    blocks = [
        _gate("data", 1, "语料与数据集", "/acceptance/data", "pass" if dataset["clean"] else
              "fail" if dataset["present"] else "missing", "三份数据已校验" if dataset["clean"] else "数据集检查",
              dataset.get("error") or ("跨集文本重叠为 0，17 类均有样本" if dataset["clean"] else "等待三份数据"),
              "ch10-dataset", "ch10-corpus", "ch10-dataset-rebuild"),
        _gate("golden", 2, "黄金样例", "/acceptance/data#golden", _report_state(golden, "passed"),
              f"{golden['hits']}/{golden['total']} 标签集合一致" if golden["present"] else "等待黄金样例验证",
              golden.get("hint", "预标精确匹配率至少 80% 才允许批量预标"), "ch10-golden"),
        _gate("training", 3, "全参微调", "/acceptance/data#model", "pass" if model["current"] else "missing",
              f"验证阈值 {model['threshold']:.2f}" if model["current"] else "等待当前数据集的训练产物",
              "权重、tokenizer 与阈值文件齐备" if model["current"] else "运行训练生成模型与阈值", "ch10-train"),
        _gate("onnx", 4, "ONNX 与推理服务", "/acceptance/data#onnx", "pass" if exported.get("passed") and
              onnx["present"] and runtime_current else "fail" if exported["present"] else "missing",
              f"核验 {exported['checked']} 条" if exported["present"] else "等待 ONNX 导出",
              ("模型已上线" if runtime_current else "请启动与当前产物匹配的分类器") if exported.get("passed")
              else exported.get("hint", "ONNX 一致性验证未通过"), "ch10-export", "classifier-up", "classifier-down"),
        _gate("eval", 5, "留出集评测", "/acceptance/eval", _report_state(report, "red_line_passed"),
              f"micro-F1 {report['micro']['f1']:.3f}" if report["present"] else "等待测试集评测",
              eval_note, "ch10-eval"),
        _gate("threshold", 6, "阈值复算", "/acceptance/eval#threshold", _report_state(scan, "consistent"),
              f"复算当选 {scan['best_threshold']:.2f}" if scan["present"] else "等待九条候选线复算",
              scan.get("hint", f"在用阈值 {scan.get('in_use_threshold', 0):.2f}"), "ch10-threshold-scan"),
        _gate("matrix", 7, "混淆矩阵", "/acceptance/eval#matrices", "pass" if len(report.get("classes", [])) == len(TOPICS)
              else "missing", "17 类 2×2 矩阵", report.get("hint", "可逐类核对命中、冤枉、放跑和正确排除"), "ch10-eval"),
        _gate("errors", 8, "错例复核", "/acceptance/errors", "pass" if report["present"] else "missing",
              f"{len(report['errors'])} 条错例" if report["present"] else "等待错例报告",
              report.get("hint", "可对照标准标签、预测结果与错误方向"), "ch10-eval"),
        _gate("pool", 9, "问题池归类", "/topics", pool_state, f"已归类 {classified} 条" if classified is not None
              else "问题池暂不可用", pool_note, "classify-pool", "classify-pool-force", "ch10-schema"),
    ]
    passed = sum(block["status"] == "pass" for block in blocks)
    allowed = {name for block in blocks for name in block["jobs"]}
    return {"blocks": blocks, "passed": passed, "total": len(blocks), "all_pass": passed == len(blocks),
            "classifier": classifier, "jobs": [job for job in jobs.list_jobs() if job["name"] in allowed],
            "classified": classified, "eval_passed": report.get("red_line_passed")}
