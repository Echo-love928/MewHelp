import asyncio

from app.kb.dualwrite import reset_knowledge


if __name__ == "__main__":
    asyncio.run(reset_knowledge())
    print("知识原文、抽取暂存和向量集合已清空")
