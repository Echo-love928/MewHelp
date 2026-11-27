import pytest

from app.kb.dedup import normalize, fingerprint
from app.kb.documents import build_chunks


def test_mixed_markdown_preserves_order_and_repeats_table_header():
    rows = "\n".join(f"| 商品{i} | {i} |" for i in range(12))
    markdown = f"# 售后手册\n\n## [关键] 价目\n\n请查表。\n\n| 商品 | 价格 |\n| --- | ---: |\n{rows}\n\n请联系客服。"
    chunks = build_chunks(markdown, "manual", table_max_rows=5)
    assert [chunk.is_table for chunk in chunks] == [False, True, True, True, False]
    assert chunks[0].answer == "请查表。"
    assert chunks[-1].answer == "请联系客服。"
    assert sum(chunk.answer.count("| 商品") - 1 for chunk in chunks if chunk.is_table) == 12
    for chunk in chunks:
        assert (chunk.category, chunk.questions, chunk.section_path) == ("售后手册", "价目", "售后手册 / 价目")
        assert chunk.is_key_clause


def test_long_prose_keeps_only_complete_sentences_in_overlap():
    markdown = "# 规则\n\n" + "".join(f"这是第{i}条独立规则。" for i in range(12))
    chunks = build_chunks(markdown, "policy", chunk_size=34, overlap=12)
    assert len(chunks) > 2
    assert all(chunk.answer.startswith("这是第") and chunk.answer.endswith("。") for chunk in chunks)
    assert chunks[0].answer.split("。")[-2] in chunks[1].answer
    assert any(chunk.has_overlap for chunk in chunks[1:])


def test_fenced_markdown_is_not_parsed_as_headings_or_tables():
    raw = '# 示例\n\n~~~md\n## 内嵌标题\n| 列 |\n| --- |\n| 值 |\n~~~'
    (chunk,) = build_chunks(raw, "manual")
    assert chunk.questions == "示例"
    assert not chunk.is_table
    assert "## 内嵌标题" in chunk.answer


@pytest.mark.parametrize("text", ["ＡＢ Ｃ？", "  ab c！", "Ab\nC"])
def test_normalization_and_pair_fingerprint(text):
    assert normalize(text) == "abc"
    assert fingerprint(text, "价格 10 元。") == fingerprint("abc", "价格10元")
    assert fingerprint(text, "价格 20 元。") != fingerprint("abc", "价格10元")
