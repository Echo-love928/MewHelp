from contextlib import contextmanager
from typing import NotRequired, TypedDict

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker

from app.config import settings
from app.core.embeddings import EMBED_DIM

FIELDS = ["question", "answer", "section_path", "content_type", "category"]
DENSE_PARAMS = {"metric_type": "COSINE"}
BM25_PARAMS = {"metric_type": "BM25"}
TIMEOUT = 8


class Hit(TypedDict):
    id: int
    score: float
    question: str
    answer: str
    section_path: NotRequired[str]
    content_type: NotRequired[str]
    category: NotRequired[str]
    rerank_score: NotRequired[float]


@contextmanager
def _client():
    client = MilvusClient(uri=settings.milvus_uri, timeout=TIMEOUT)
    try:
        yield client
    finally:
        client.close()


def _ensure_collection(client: MilvusClient, collection: str) -> None:
    if client.has_collection(collection, timeout=TIMEOUT):
        return
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=EMBED_DIM)
    schema.add_field("text", DataType.VARCHAR, max_length=65535,
                     enable_analyzer=True, analyzer_params={"type": "chinese"})
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    for field, length in zip(FIELDS, (65535, 65535, 2048, 128, 1020), strict=True):
        schema.add_field(field, DataType.VARCHAR, max_length=length)
    schema.add_function(Function(
        name="text_bm25", input_field_names=["text"], output_field_names=["sparse"],
        function_type=FunctionType.BM25,
    ))
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
    indexes.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    client.create_collection(collection, schema=schema, index_params=indexes, timeout=60,
                             consistency_level="Strong")


def exists(collection: str | None = None) -> bool:
    with _client() as client:
        return client.has_collection(collection or settings.milvus_collection, timeout=TIMEOUT)


def upsert(rows: list[dict], collection: str | None = None) -> None:
    if not rows:
        return
    collection = collection or settings.milvus_collection
    with _client() as client:
        _ensure_collection(client, collection)
        result = client.upsert(collection, rows, timeout=60)
        if result["upsert_count"] != len(rows):
            raise RuntimeError("Milvus 未确认整批向量写入")
        client.flush(collection, timeout=60)


def delete_chunks(ids: list[int]) -> None:
    collection = settings.milvus_collection
    with _client() as client:
        if client.has_collection(collection, timeout=TIMEOUT):
            client.delete(collection, ids=ids, timeout=TIMEOUT)
            client.flush(collection, timeout=TIMEOUT)


def _hits(result) -> list[Hit]:
    return [Hit(id=int(hit["id"]), score=float(hit["distance"]),
                **{field: hit["entity"].get(field, "") for field in FIELDS})
            for hit in result[0]]


def _search(data: list, field: str, params: dict, top_k: int, filter: str, collection: str | None) -> list[Hit]:
    collection = collection or settings.milvus_collection
    with _client() as client:
        if not client.has_collection(collection, timeout=TIMEOUT):
            return []
        return _hits(client.search(
            collection, data=data, anns_field=field, limit=top_k, filter=filter,
            search_params=params, output_fields=FIELDS, timeout=TIMEOUT,
        ))


def dense_search(vector: list[float], top_k: int, filter: str = "", collection: str | None = None) -> list[Hit]:
    return _search([vector], "dense", DENSE_PARAMS, top_k, filter, collection)


def bm25_search(query: str, top_k: int, filter: str = "", collection: str | None = None) -> list[Hit]:
    return _search([query], "sparse", BM25_PARAMS, top_k, filter, collection)


def hybrid_search(vector: list[float], query: str, candidates: int, top_k: int,
                  filter: str = "", collection: str | None = None) -> list[Hit]:
    collection = collection or settings.milvus_collection
    with _client() as client:
        if not client.has_collection(collection, timeout=TIMEOUT):
            return []
        requests = [
            AnnSearchRequest([vector], "dense", DENSE_PARAMS, candidates, expr=filter or None),
            AnnSearchRequest([query], "sparse", BM25_PARAMS, candidates, expr=filter or None),
        ]
        return _hits(client.hybrid_search(collection, requests, RRFRanker(), limit=top_k,
                                          output_fields=FIELDS, timeout=TIMEOUT))


def count(collection: str | None = None) -> int:
    collection = collection or settings.milvus_collection
    with _client() as client:
        if not client.has_collection(collection, timeout=TIMEOUT):
            return 0
        # Storage statistics can count the superseded version after an upsert.
        (result,) = client.query(collection, filter="", output_fields=["count(*)"],
                                 consistency_level="Strong", timeout=TIMEOUT)
        return int(result["count(*)"])


def drop(collection: str | None = None) -> None:
    collection = collection or settings.milvus_collection
    with _client() as client:
        if client.has_collection(collection, timeout=TIMEOUT):
            client.drop_collection(collection, timeout=TIMEOUT)
