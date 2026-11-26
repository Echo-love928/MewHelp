import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.api import extract as extract_api
from app.main import app
from app.schemas.extract import AfterSalesTicket


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def override_extractor(function):
    app.dependency_overrides[extract_api.get_extractor] = lambda: RunnableLambda(function)


@pytest.mark.parametrize("order_id", ["MH20260701123", None])
def test_extract_returns_structured_json(client, order_id):
    text = "猫爬架散架了，退款" if order_id is None else f"订单 {order_id} 散架了，退款"

    def fake(inputs):
        assert inputs == {"text": text}
        return AfterSalesTicket(order_id=order_id, request_type="退款", expected_solution="退全款")

    override_extractor(fake)

    response = client.post("/api/extract", json={"text": text})

    assert response.status_code == 200
    assert response.json() == {"order_id": order_id, "request_type": "退款", "expected_solution": "退全款"}


def test_extract_discards_order_ids_missing_from_the_source(client):
    override_extractor(lambda _: AfterSalesTicket(order_id="MADE-UP", request_type="维修", expected_solution="修理"))
    response = client.post("/api/extract", json={"text": "喂食器坏了，帮我修一下"})
    assert response.status_code == 200
    assert response.json()["order_id"] is None


def test_extract_model_failure_returns_502(client):
    def fail(_):
        raise RuntimeError("private upstream detail")

    override_extractor(fail)
    response = client.post("/api/extract", json={"text": "订单 MH1 坏了"})

    assert response.status_code == 502
    assert "detail" in response.json()
    assert "private upstream detail" not in response.text


def test_extract_invalid_output_returns_502(client):
    override_extractor(lambda _: None)
    assert client.post("/api/extract", json={"text": "订单 MH1 坏了"}).status_code == 502


def test_extract_validates_empty_text(client):
    assert client.post("/api/extract", json={"text": ""}).status_code == 422
