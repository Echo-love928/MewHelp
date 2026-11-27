from dataclasses import dataclass

from app.kb import chunking

CONTENT_TYPES = ("policy", "manual", "faq", "spec", "mined")
_KEY_TERMS = ("退款", "退货", "时效", "运费", "邮费", "费用", "保修", "赔偿", "期限", "包邮")
_KEY_MARK = "[关键]"


@dataclass(frozen=True)
class Chunk:
    category: str
    questions: str
    answer: str
    section_path: str
    content_type: str
    is_key_clause: bool = False
    is_table: bool = False
    was_split: bool = False
    has_overlap: bool = False


def build_chunks(
    md: str, content_type: str, chunk_size: int = 400,
    overlap: int = 60, table_max_rows: int = 10,
) -> list[Chunk]:
    if content_type not in CONTENT_TYPES:
        raise ValueError("请选择有效的内容类型")
    if not 0 <= overlap < chunk_size or table_max_rows < 1:
        raise ValueError("切块尺寸、重叠或表格行数无效")

    chunks = []
    for raw_path, body in chunking.split_sections(md):
        path = tuple(part.replace(_KEY_MARK, "").strip() for part in raw_path)
        title = (path[-1] if path else "") or content_type
        category = " / ".join(path[:-1]) or content_type
        section_path = " / ".join(path)
        if len(category) > 255 or len(section_path) > 512:
            raise ValueError("章节路径过长")
        marked = any(_KEY_MARK in part for part in raw_path)
        inferred = any(term in title + body[:40] for term in _KEY_TERMS)
        for text, rows in chunking.split_blocks(body):
            if rows:
                pieces = [(piece, False) for piece in chunking.split_table(text, rows, table_max_rows, chunk_size)]
            else:
                pieces = list(chunking.split_prose(text, chunk_size, overlap))
            for piece, has_overlap in pieces:
                if len(piece.encode("utf-8")) > 65535:
                    raise ValueError("单个表格行或知识块超过存储上限")
                chunks.append(Chunk(
                    category, title, piece, section_path, content_type,
                    is_key_clause=marked or inferred, is_table=bool(rows),
                    was_split=len(pieces) > 1, has_overlap=has_overlap,
                ))
    return chunks
