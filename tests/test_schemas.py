import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatRequest
from app.schemas.extract import AfterSalesTicket, ExtractRequest, RequestType


@pytest.mark.parametrize("field", ["session_id", "message"])
def test_chat_request_rejects_empty_fields(field):
    payload = {"session_id": "s1", "message": "在吗"}
    payload[field] = ""
    with pytest.raises(ValidationError):
        ChatRequest(**payload)


def test_extract_request_rejects_empty_text():
    with pytest.raises(ValidationError):
        ExtractRequest(text="")


def test_ticket_order_id_is_nullable():
    ticket = AfterSalesTicket(request_type="退款", expected_solution="退全款")
    assert ticket.order_id is None
    assert ticket.request_type is RequestType.REFUND


def test_ticket_rejects_unknown_request_type():
    with pytest.raises(ValidationError):
        AfterSalesTicket(request_type="砍价", expected_solution="询问折扣")
