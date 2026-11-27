from app.kb import sources

_FEATURES = {"recursive": "递归切分", "sentence_overlap": "句末重叠", "table_split": "表格按行拆"}


def main() -> None:
    total = 0
    for name in sources.SOURCE_TYPES:
        summary = sources.source_summary(name, sources.load_source(name))
        enabled = "、".join(_FEATURES[key] for key, active in summary["features"].items() if active)
        print(f"{name} · {summary['chunks']} 块，关键条款 {summary['key_clauses']} 块 · {enabled or '按标题切分'}")
        total += summary["chunks"]
    print(f"共 {total} 块")


if __name__ == "__main__":
    main()
