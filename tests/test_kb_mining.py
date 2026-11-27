import pytest

from app.db import repository
from app.kb import dualwrite, mining
from app.kb.documents import Chunk

pytestmark = pytest.mark.mysql


async def test_mining_stages_batches_deduplicates_and_resumes(db_session_factory, monkeypatch):
    for question in ("运费是多少？", "申请保修要准备什么？", "申请保修要准备什么！"):
        conversation = await repository.create_conversation("ch03-test")
        await repository.append_message(conversation, "user", question)
        await repository.append_message(conversation, "assistant", "请准备型号和凭证。")
    await dualwrite.write_pending([Chunk("配送", "运费是多少", "满 99 元包邮。", "配送", "faq")])

    extracted = []

    async def extract(transcripts):
        (transcript,) = transcripts
        question = transcript.splitlines()[0].removeprefix("user: ")
        extracted.append(question)
        if len(extracted) == 2:
            raise RuntimeError("interrupted")
        return [mining.QaPair(source=1, question=question, answer="客服规则")]

    monkeypatch.setattr(mining, "extract_qa", extract)
    with pytest.raises(RuntimeError, match="interrupted"):
        await mining.mine_knowledge(batch_size=1)
    assert (await repository.staging_stats())["extracted"] == 1
    assert await mining.mine_knowledge(batch_size=1) == {"extracted": 2, "kept": 1, "discarded": 2}
    assert await mining.mine_knowledge(batch_size=1) == {"extracted": 0, "kept": 0, "discarded": 0}
    assert extracted.count("运费是多少？") == 1
    assert (await repository.knowledge_stats())["pending"] == 2
    rows = await repository.list_staging(0, 10, "kept")
    assert len(rows) == 1
    assert rows[0].source_ref.startswith("conversation:")
