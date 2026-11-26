from langchain_core.messages import HumanMessage

from app.core.prompts import CUSTOMER_SERVICE_PROMPT, EXTRACT_PROMPT


def test_customer_service_prompt_renders_with_history():
    question = HumanMessage("你们卖猫粮吗？")
    system, message = CUSTOMER_SERVICE_PROMPT.format_messages(history=[question])
    assert system.type == "system"
    assert all(word in system.content for word in ("客服", "不臆造", "订单"))
    assert message == question


def test_extract_prompt_renders_the_original_text():
    text = "订单 MH1 坏了，要退款 {原文}"
    system, message = EXTRACT_PROMPT.format_messages(text=text)
    assert system.type == "system"
    assert message.type == "human"
    assert message.content == text
