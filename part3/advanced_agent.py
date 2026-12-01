import torch

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from . import agent as base


COMBINED_QUESTION = "Analyze this order's return risk and applicable policy."

CATEGORY_POLICIES = {
    "Apparel": ("Can I return apparel or clothing?", "POL01"),
    "Footwear": ("Can I return shoes or footwear?", "POL01"),
    "Electronics": ("What is the return policy for electronics?", "POL02"),
    "Home": ("What is the return policy for home products?", "POL03"),
}


class State(TypedDict, total=False):
    messages: list
    intent: str
    retrieval: list
    tool_output: dict
    answer: dict
    order_features: dict
    last_order_features: dict
    image_path: str
    guardrail: str
    error: str
    policy_query: str
    execution_trace: list


def record(state, updates, step, status="completed", **details):
    return {
        **updates,
        "execution_trace": [
            *state.get("execution_trace", []),
            {"step": step, "status": status, **details},
        ],
    }


def route_node(state):
    updates = base.intent_node(state)
    intent = updates["intent"]
    question = " ".join(state["messages"][-1].casefold().split())

    if intent != "blocked" and question.rstrip(".?!") == COMBINED_QUESTION.casefold().rstrip(".?!"):
        intent = "return_risk_and_policy"

    return record(state, {**updates, "intent": intent}, "intent_detection", intent=intent)


def tool_node(state):
    intent = state["intent"]
    tool_intent = "return_risk" if intent == "return_risk_and_policy" else intent
    updates = base.tool_node({**state, "intent": tool_intent})
    result = updates.get("tool_output") or {}
    step = "return_risk_tool" if tool_intent == "return_risk" else "image_classifier_tool"

    if updates.get("error"):
        return record(state, updates, step, status="error", message=updates["error"])

    details = {"model": result.get("model")}
    if tool_intent == "return_risk":
        details.update(model_score=result.get("return_probability"), risk_bucket=result.get("risk_bucket"))
    else:
        details.update(label=result.get("label"), model_score=result.get("confidence"))

    return record(state, updates, step, **details)


def retrieval_node(state):
    query = state["messages"][-1]
    expected_id = None

    if state["intent"] == "return_risk_and_policy":
        order = state.get("order_features") or state.get("last_order_features") or {}
        category = order.get("product_category")
        policy = CATEGORY_POLICIES.get(category)

        if policy is None:
            return record(
                state, {"retrieval": [], "policy_query": ""},
                "policy_retrieval", status="skipped",
                reason="No dedicated return policy mapped for this category.",
                document_ids=[], document_count=0,
            )

        query, expected_id = policy

    retrieval_state = {**state, "intent": "policy", "messages": [*state["messages"][:-1], query]}
    updates = base.retrieval_node(retrieval_state)
    hits = updates.get("retrieval") or []

    if expected_id is not None:
        hits = [hit for hit in hits if hit["doc_id"] == expected_id]

    backends = sorted({str(hit["backend"]) for hit in hits if hit.get("backend")})
    return record(
        state, {**updates, "retrieval": hits, "policy_query": query},
        "policy_retrieval", status="completed" if hits else "no_context",
        query=query, document_count=len(hits),
        document_ids=[hit["doc_id"] for hit in hits],
        retrieval_backends=backends,
    )


def response_node(state):
    intent = state["intent"]

    if intent == "return_risk_and_policy" and not state.get("error"):
        risk_answer = base.response_node({**state, "intent": "return_risk"})["answer"]
        policy_state = {
            **state,
            "intent": "policy",
            "messages": [*state["messages"][:-1], state.get("policy_query", "")],
        }
        policy_answer = base.response_node(policy_state)["answer"]
        answer = {
            **risk_answer,
            "answer": (
                "**Return-risk analysis**\n\n" + risk_answer["answer"]
                + "\n\n**Applicable demonstration policy**\n\n" + policy_answer["answer"]
            ),
            "source": "combined_analysis",
            "sources": policy_answer.get("sources", []),
            "generation_mode": policy_answer.get("generation_mode", "no_context"),
        }
    else:
        answer = dict(base.response_node(state)["answer"])

    mode = answer.get("generation_mode")
    if not mode:
        mode = "blocked" if intent == "blocked" else "input_validation" if state.get("error") else "deterministic"
        answer["generation_mode"] = mode

    updates = record(
        state, {}, "response_generation",
        status="blocked" if intent == "blocked" else "error" if state.get("error") else "completed",
        mode=mode,
    )
    answer["execution_trace"] = updates["execution_trace"]
    return {**updates, "answer": answer}


def after_intent(state):
    intent = state["intent"]
    if intent == "blocked":
        return "response"
    if intent == "policy":
        return "retrieval"
    return "tools"


def after_tool(state):
    if state["intent"] == "return_risk_and_policy" and not state.get("error"):
        return "retrieval"
    return "response"


def build_graph():
    graph = StateGraph(State)
    graph.add_node("intent", route_node)
    graph.add_node("tools", tool_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("response", response_node)
    graph.add_edge(START, "intent")
    graph.add_conditional_edges("intent", after_intent, {"tools": "tools", "retrieval": "retrieval", "response": "response"})
    graph.add_conditional_edges("tools", after_tool, {"retrieval": "retrieval", "response": "response"})
    graph.add_edge("retrieval", "response")
    graph.add_edge("response", END)
    return graph.compile()


_GRAPH = build_graph()


def invoke(message, history=None, order_features=None, image_path=None):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")

    state = {"messages": [*(history or []), message.strip()], "execution_trace": []}
    if order_features is not None:
        state["order_features"] = order_features
        state["last_order_features"] = order_features
    if image_path is not None:
        state["image_path"] = image_path

    return _GRAPH.invoke(state)
