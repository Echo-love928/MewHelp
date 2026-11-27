import pytest

from app.graph import nodes


@pytest.fixture(autouse=True)
def offline_reference_rewrite(monkeypatch):
    async def passthrough(query, history):
        return query

    monkeypatch.setattr(nodes.coref, "resolve", passthrough)
