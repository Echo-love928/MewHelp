from langchain_core.tools import BaseTool

from app.tools.business import create_ticket, query_faq, query_logistics, query_order, query_product, submit_refund

_BY_NAME = {
    tool.name: tool
    for tool in (query_order, query_product, query_logistics, query_faq, create_ticket, submit_refund)
}
NO_RETRY = frozenset({create_ticket.name, query_faq.name})
INJECT_CONVERSATION = frozenset({create_ticket.name})


def get_all_tools() -> list[BaseTool]:
    return list(_BY_NAME.values())


def get_tool(name: str) -> BaseTool | None:
    return _BY_NAME.get(name)
