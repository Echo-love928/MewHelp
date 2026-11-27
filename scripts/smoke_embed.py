import asyncio

from app.core.embeddings import EmbeddingsUnavailable, embed_texts


async def main() -> None:
    vectors = await embed_texts(["邮费是多少", "运费怎么算"])
    print(f"嵌入冒烟通过：返回 {len(vectors)} 条向量，维度 {[len(vector) for vector in vectors]}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except EmbeddingsUnavailable as exc:
        raise SystemExit(str(exc)) from None
