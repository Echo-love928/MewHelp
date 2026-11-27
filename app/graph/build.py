from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.routing import confidence_gate, route_by_intent, should_continue
from app.graph.state import ConversationState

ROUTE_NODES = {
    "escalate": "complaint_reply",
    "fallback_script": "script_reply",
    "knowledge": "retrieve_knowledge",
    "refund_flow": "fetch_order",
    "business": "main_agent",
}


def build_graph(checkpointer=None):
    graph = StateGraph(ConversationState)
    graph.add_node("resolve_reference", nodes.resolve_reference)
    graph.add_node("classify_intent", nodes.classify_intent)
    graph.add_node("retrieve_knowledge", nodes.retrieve_knowledge)
    graph.add_node("fetch_order", nodes.fetch_order)
    graph.add_node("retrieve_policy", nodes.retrieve_policy)
    graph.add_node("confidence_check", nodes.confidence_check)
    graph.add_node("main_agent", nodes.main_agent)
    graph.add_node("agent_tools", nodes.agent_tools)
    graph.add_node("complaint_reply", nodes.complaint_reply)
    graph.add_node("script_reply", nodes.script_reply)
    graph.add_node("fallback_reply", nodes.fallback_reply)
    graph.add_node("log", nodes.log_node)

    graph.add_edge(START, "resolve_reference")
    graph.add_edge("resolve_reference", "classify_intent")
    graph.add_conditional_edges("classify_intent", route_by_intent, ROUTE_NODES)
    graph.add_edge("fetch_order", "retrieve_policy")
    graph.add_edge("retrieve_policy", "main_agent")
    graph.add_edge("retrieve_knowledge", "confidence_check")
    graph.add_conditional_edges("confidence_check", confidence_gate, {
        "strong": "main_agent", "weak": "fallback_reply",
    })
    graph.add_conditional_edges("main_agent", should_continue, {
        "continue": "agent_tools", "stop": "log", "fallback": "fallback_reply",
    })
    graph.add_conditional_edges("agent_tools", _after_tools, {
        "fallback": "fallback_reply", "continue": "main_agent",
    })
    for node in ("complaint_reply", "script_reply", "fallback_reply"):
        graph.add_edge(node, "log")
    graph.add_edge("log", END)
    return graph.compile(checkpointer=checkpointer)


def _after_tools(state: ConversationState) -> str:
    return "fallback" if state.get("trace", {}).get("faq_fallback") else "continue"
