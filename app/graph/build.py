from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.routing import confidence_gate, route_by_intent, should_continue
from app.graph.state import ConversationState


def build_graph(checkpointer=None):
    graph = StateGraph(ConversationState)
    graph.add_node("coref", nodes.coref)
    graph.add_node("classify_intent", nodes.classify_intent)
    graph.add_node("forced_rag", nodes.forced_rag)
    graph.add_node("confidence_check", nodes.confidence_check)
    graph.add_node("agent_llm", nodes.agent_llm)
    graph.add_node("agent_tools", nodes.agent_tools)
    graph.add_node("complaint_reply", nodes.complaint_reply)
    graph.add_node("chitchat_reply", nodes.chitchat_reply)
    graph.add_node("fallback_reply", nodes.fallback_reply)
    graph.add_node("log", nodes.log_node)

    graph.add_edge(START, "coref")
    graph.add_edge("coref", "classify_intent")
    graph.add_conditional_edges("classify_intent", route_by_intent, {
        "knowledge": "forced_rag", "business": "agent_llm",
        "complaint": "complaint_reply", "chitchat": "chitchat_reply",
    })
    graph.add_edge("forced_rag", "confidence_check")
    graph.add_conditional_edges("confidence_check", confidence_gate, {
        "strong": "agent_llm", "weak": "fallback_reply",
    })
    graph.add_conditional_edges("agent_llm", should_continue, {
        "continue": "agent_tools", "stop": "log", "fallback": "fallback_reply",
    })
    graph.add_conditional_edges("agent_tools", _after_tools, {
        "fallback": "fallback_reply", "continue": "agent_llm",
    })
    for node in ("complaint_reply", "chitchat_reply", "fallback_reply"):
        graph.add_edge(node, "log")
    graph.add_edge("log", END)
    return graph.compile(checkpointer=checkpointer)


def _after_tools(state: ConversationState) -> str:
    return "fallback" if state.get("trace", {}).get("faq_fallback") else "continue"
