"""Evaluate the selected model on the held-out test split."""

from sklearn.metrics import multilabel_confusion_matrix, precision_recall_fscore_support

from app.core.taxonomy import RED_LINES, TOPICS
from app.core.topic_artifacts import MODEL, REPORTS, now, read_dataset, read_json, split_digest, write_json, write_text
from scripts.ch10.inference_lib import apply_threshold, label_matrix, names, sigmoid
from scripts.ch10.modeling import load_model, torch_logits


def score_report(samples: list[dict], predicted, threshold: float) -> dict:
    gold = label_matrix(samples)
    kwargs = {"zero_division": 0}
    p, r, f1, support = precision_recall_fscore_support(gold, predicted, **kwargs)
    matrices = multilabel_confusion_matrix(gold, predicted)
    classes = []
    for i, topic in enumerate(TOPICS):
        tn, fp, fn, tp = matrices[i].ravel().tolist()
        red_line = RED_LINES[topic.severity]
        classes.append({
            "name": topic.name, "severity": topic.severity, "red_line": red_line,
            "p": float(p[i]), "r": float(r[i]), "f1": float(f1[i]), "support": int(support[i]),
            "passed": bool(f1[i] >= red_line) if red_line is not None else None,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        })
    errors = []
    for sample, row in zip(samples, predicted, strict=True):
        prediction = names(row)
        missed = [label for label in sample["labels"] if label not in prediction]
        extra = [label for label in prediction if label not in sample["labels"]]
        if missed or extra:
            errors.append({
                "text": sample["text"], "gold": sample["labels"], "pred": prediction,
                "missed": missed, "extra": extra, "kind": "错位" if missed and extra else "漏打" if missed else "多打",
                "matrix_entries": len(missed) + len(extra),
            })
    total_fp = sum(row["fp"] for row in classes)
    total_fn = sum(row["fn"] for row in classes)
    report = {
        "ran_at": now(), "test_size": len(samples), "threshold": threshold, "red_lines": RED_LINES,
        "classes": classes, "errors": errors, "total_cells": total_fp + total_fn,
        "total_fp": total_fp, "total_fn": total_fn,
        "red_line_passed": all(row["passed"] is not False for row in classes),
    }
    for average in ("micro", "macro"):
        scores = precision_recall_fscore_support(gold, predicted, average=average, **kwargs)[:3]
        report[average] = dict(zip(("p", "r", "f1"), map(float, scores), strict=True))
    return report


def markdown(report: dict) -> str:
    lines = [
        "# 留出测试集评测", "",
        f"样本 {report['test_size']} 条，判定阈值 {report['threshold']:.2f}。来源：{report['dataset_source']}。",
        "提供的数据集没有逐条来源标记时，无法计算真实和模拟语料占比。", "",
        "| 汇总 | P | R | F1 |", "| --- | ---: | ---: | ---: |",
    ]
    for key in ("micro", "macro"):
        row = report[key]
        lines.append(f"| {key} | {row['p']:.4f} | {row['r']:.4f} | {row['f1']:.4f} |")
    lines += ["", "| 类目 | 档位 | P | R | F1 | Support | 红线 | 结果 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in report["classes"]:
        line = f"{row['red_line']:.2f}" if row["red_line"] is not None else "—"
        status = {True: "达标", False: "未达标", None: "—"}[row["passed"]]
        lines.append(f"| {row['name']} | {row['severity']} | {row['p']:.4f} | {row['r']:.4f} | "
                     f"{row['f1']:.4f} | {row['support']} | {line} | {status} |")
    lines += ["", "## 混淆矩阵", "", "| 类目 | TN | FP | FN | TP |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in report["classes"]:
        lines.append(f"| {row['name']} | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} |")
    return "\n".join(lines) + "\n"


def error_markdown(report: dict) -> str:
    lines = ["# 测试集判错样本", "",
             f"错例 {len(report['errors'])} 条，漏标 {report['total_fn']} 笔，多标 {report['total_fp']} 笔。", ""]
    for row in report["errors"]:
        lines += [f"### {row['kind']}（{row['matrix_entries']} 笔）", "", row["text"], "",
                  f"- 标准：{'、'.join(row['gold'])}", f"- 预测：{'、'.join(row['pred'])}",
                  f"- 漏标：{'、'.join(row['missed']) or '—'}",
                  f"- 多标：{'、'.join(row['extra']) or '—'}", ""]
    return "\n".join(lines)


def main() -> None:
    dataset = read_dataset()
    training = read_json(MODEL / "training_report.json")
    if any(training["dataset_digests"][name] != split_digest(dataset[name]) for name in ("train", "val")):
        raise ValueError("当前训练集或验证集已经变化，请先重新训练")
    config = read_json(MODEL / "threshold.json")
    model, tokenizer = load_model(MODEL)
    samples = dataset["test"]
    logits = torch_logits(model, tokenizer, [row["text"] for row in samples])
    threshold = config["threshold"]
    report = score_report(samples, apply_threshold(sigmoid(logits), threshold), threshold)
    report.update(model_id=config["model_id"], test_digest=split_digest(samples), dataset_source=training["dataset_source"])
    write_text(REPORTS / "eval_report.md", markdown(report))
    write_text(REPORTS / "error_samples.md", error_markdown(report))
    write_json(REPORTS / "eval_report.json", report)
    print(f"测试 micro-F1 {report['micro']['f1']:.4f}，macro-F1 {report['macro']['f1']:.4f}；报告：{REPORTS}")
    if not report["red_line_passed"]:
        print("部分主题低于档位红线，详见评测报告。")


if __name__ == "__main__":
    main()
