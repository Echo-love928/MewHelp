from uuid import uuid4

from app.core.embeddings import EMBED_DIM
from app.kb import milvus_client as index


def main() -> None:
    collection = f"smoke_bm25_{uuid4().hex}"
    vector = [1.0] + [0.0] * (EMBED_DIM - 1)
    rows = [
        {"id": 1, "dense": vector, "text": "满99元包邮 运费", "question": "运费", "answer": "满99元包邮",
         "section_path": "运费规则", "content_type": "faq", "category": "配送"},
        {"id": 2, "dense": [0.0, 1.0, *vector[2:]], "text": "智能猫砂盆 MH-LP100 自动清理",
         "question": "MH-LP100", "answer": "支持自动清理", "section_path": "型号 MH-LP100",
         "content_type": "spec", "category": "商品"},
    ]
    try:
        index.upsert(rows, collection)
        assert index.dense_search(vector, 2, collection=collection)[0]["id"] == 1
        assert index.bm25_search("猫砂盆 MH-LP100", 2, collection=collection)[0]["id"] == 2
        assert index.hybrid_search(vector, "运费", 2, 2, collection=collection)[0]["id"] == 1
        filtered = index.hybrid_search(vector, "猫砂盆 MH-LP100", 2, 2, 'category == "商品"', collection)
        assert [hit["id"] for hit in filtered] == [2]
        print("GO: Milvus Standalone 中文 BM25、dense、RRF 与元数据过滤")
    finally:
        index.drop(collection)


if __name__ == "__main__":
    main()
