import asyncio

from app.core.rerank import rerank


async def main() -> None:
    hits = [{"id": i, "question": "", "answer": doc, "score": 0.0} for i, doc in enumerate((
        "香蕉是黄色的", "红苹果是红色的", "杯子用来喝水",
    ))]
    results = await rerank("红苹果是什么颜色", hits, top_k=3)
    if not results or results[0]["id"] != 1:
        raise RuntimeError("重排冒烟未将正确答案排在第一位")
    print(f"GO: rerank 首位命中，得分 {results[0]['rerank_score']:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
