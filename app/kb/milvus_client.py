from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

from filelock import FileLock
from milvus_lite.server_manager import server_manager_instance
from pymilvus import DataType, MilvusClient

from app.config import settings
from app.core.embeddings import EMBED_DIM
from app.kb.sources import ROOT_DIR

COLLECTION = "knowledge"
FIELDS = ["question", "answer"]


class Hit(TypedDict):
    id: int
    score: float
    question: str
    answer: str


def storage_path() -> Path:
    path = (ROOT_DIR / settings.milvus_uri).resolve()
    if path.suffix != ".db":
        raise ValueError("KB_MILVUS_URI 须指向以 .db 结尾的本地 Lite 存储路径")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def _client():
    path = storage_path()
    # The SDK only closes its gRPC client. Also stop the local server to hand
    # the storage directory lock to other processes, including make jobs.
    with FileLock(f"{path}.access.lock", timeout=5):
        try:
            client = MilvusClient(uri=str(path), timeout=5)
            try:
                yield client
            finally:
                client.close()
        finally:
            server_manager_instance.release_server(str(path))


def _ensure_collection(client: MilvusClient) -> None:
    if client.has_collection(COLLECTION):
        return
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBED_DIM)
    for field in FIELDS:
        schema.add_field(field, DataType.VARCHAR, max_length=65535)
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
    client.create_collection(COLLECTION, schema=schema, index_params=indexes)


def upsert(rows: list[dict]) -> None:
    if not rows:
        return
    with _client() as client:
        _ensure_collection(client)
        result = client.upsert(COLLECTION, rows)
        if result["upsert_count"] != len(rows):
            raise RuntimeError("Milvus 未确认整批向量写入")
        client.flush(COLLECTION)


def search(vector: list[float], top_k: int) -> list[Hit]:
    with _client() as client:
        if not client.has_collection(COLLECTION):
            return []
        client.load_collection(COLLECTION)
        (hits,) = client.search(
            COLLECTION, data=[vector], anns_field="vector", limit=top_k,
            search_params={"metric_type": "COSINE"}, output_fields=FIELDS,
        )
        return [
            Hit(
                id=int(hit["id"]), score=float(hit["distance"]),
                question=hit["entity"]["question"], answer=hit["entity"]["answer"],
            )
            for hit in hits
        ]


def count() -> int:
    with _client() as client:
        if not client.has_collection(COLLECTION):
            return 0
        return int(client.get_collection_stats(COLLECTION)["row_count"])


def drop() -> None:
    with _client() as client:
        if client.has_collection(COLLECTION):
            client.drop_collection(COLLECTION)
