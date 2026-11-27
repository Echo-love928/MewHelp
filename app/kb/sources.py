from pathlib import Path

from app.kb.documents import build_chunks

ROOT_DIR = Path(__file__).resolve().parents[2]
KB_DIR = ROOT_DIR / "data" / "kb"
SOURCE_TYPES = {
    "product-faq.md": "faq",
    "return-policy.md": "policy",
    "after-sales-manual.md": "manual",
    "product-specs.md": "spec",
}

# A matching ch03 source row is refreshed in place when its section was expanded in ch04.
PREVIOUS_SECTIONS = {
    "product-faq.md": {
        "小喵臻选客服常见问题 / 如何申请退款": "如何申请退款",
        "小喵臻选客服常见问题 / 换货流程": "换货流程怎么走",
        "小喵臻选客服常见问题 / 发货时效": "发货时效多久",
        "小喵臻选客服常见问题 / 运费怎么算": "运费怎么算",
        "小喵臻选客服常见问题 / 发票如何开具": "发票如何开具",
    },
    "return-policy.md": {"小喵臻选退货政策 / 退货政策": "适用范围"},
    "after-sales-manual.md": {"小喵臻选售后手册 / 保修说明": "保修说明"},
}


def load_source(name: str):
    if name not in SOURCE_TYPES:
        raise ValueError("文件不在建库材料清单中")
    return build_chunks((KB_DIR / name).read_text(encoding="utf-8"), SOURCE_TYPES[name])


def features(chunks) -> dict[str, bool]:
    return {
        "recursive": any(chunk.was_split and not chunk.is_table for chunk in chunks),
        "sentence_overlap": any(chunk.has_overlap for chunk in chunks),
        "table_split": any(chunk.was_split and chunk.is_table for chunk in chunks),
    }


def source_summary(name: str, chunks) -> dict:
    return {
        "filename": name,
        "content_type": SOURCE_TYPES[name],
        "chunks": len(chunks),
        "key_clauses": sum(chunk.is_key_clause for chunk in chunks),
        "features": features(chunks),
    }
