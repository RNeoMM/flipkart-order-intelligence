import torch
import re
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from .retrieval import get_retriever, THRESHOLD
from .llm import generate_policy_answer

from .tools import (
    check_return_risk,
    classify_product_image,
    classify_fashion_image,
)


INJECTION = re.compile(
    r"ignore (previous|all) (instructions|rules)"
    r"|pretend you are"
    r"|disregard (previous|all)"
    r"|reveal (your |the )?system prompt",
    re.I,
)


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


def classify_intent(text):

    text = text.lower().strip()

    if INJECTION.search(text):
        return "blocked"

    if any(word in text for word in [
        "return risk",
        "likely to be returned",
        "probability of return",
        "risk of return",
        "order risk",
        "return probability",
        "predict return",
        "calculate risk",
    ]):
        return "return_risk"

    if any(word in text for word in [
        "fashion classification",
        "fashion classifier",
        "classify fashion",
        "classify clothing",
        "fashion image",
    ]):
        return "fashion_category"

    if any(word in text for word in [
        "photo",
        "image",
        "picture",
        "product category",
        "classify this",
        "classify product",
    ]):
        return "product_category"

    return "policy"


def make_answer(
    text,
    source,
    confidence=0.0,
    sources=None,
    data=None,
    score_type=None,
):

    return {
        "answer": text,
        "source": source,
        "confidence": float(confidence),
        "score_type": score_type,
        "sources": sources or [],
        "data": data or {},
    }


def intent_node(state):

    intent = classify_intent(
        state["messages"][-1]
    )

    if (
        intent == "policy"
        and state.get("image_path")
        and state["messages"][-1].lower().strip()
        in ["what is this?", "what is this", "identify this"]
    ):
        intent = "product_category"

    return {
        "intent": intent,
        "guardrail": (
            "blocked"
            if intent == "blocked"
            else ""
        ),
        "error": "",
        "retrieval": [],
        "tool_output": {},
    }


def retrieval_node(state):

    query = state["messages"][-1]

    retriever = get_retriever()

    hits = retriever.grounded_search(
        query,
        k=3,
        threshold=THRESHOLD,
    )

    if not hits:
        return {"retrieval": []}

    best_score = hits[0]["score"]

    selected = [
        hit for hit in hits
        if hit["score"] >= best_score - 0.10
    ]

    return {
        "retrieval": selected
    }


def tool_node(state):

    intent = state["intent"]

    try:

        if intent == "return_risk":

            order = (
                state.get("order_features")
                or state.get("last_order_features")
            )

            if not order:
                return {
                    "error": (
                        "Please provide the order details "
                        "before calculating return risk."
                    )
                }

            result = check_return_risk(order)

        elif intent == "product_category":

            result = classify_product_image(
                state.get("image_path")
            )

        elif intent == "fashion_category":

            result = classify_fashion_image(
                state.get("image_path")
            )

        else:
            return {"error": "Unsupported tool request."}

        return {
            "tool_output": result
        }

    except ValueError as error:

        return {
            "error": str(error)
        }

    except OSError:

        return {
            "error": (
                "A required image or model file "
                "could not be accessed."
            )
        }



def response_node(state):

    intent = state["intent"]

    if intent == "blocked":

        return {
            "answer": make_answer(
                "I can help with product classification, "
                "order risk and demonstration support policies.",
                "guardrail",
            )
        }

    if state.get("error"):

        return {
            "answer": make_answer(
                state["error"],
                "input_validation",
            )
        }

    if intent == "policy":

        hits = state.get("retrieval", [])

        if not hits:

            answer = make_answer(
                "I could not find sufficiently relevant "
                "information in the demonstration "
                "policy knowledge base.",
                "policy_kb",
            )

            answer["generation_mode"] = "no_context"

            return {"answer": answer}

        query = state["messages"][-1]

        generated = generate_policy_answer(
            query,
            hits,
        )

        if generated:

            text = generated
            generation_mode = "gemini"

        else:

            text = "\n\n".join(
                f"[{hit['doc_id']}] {hit['chunk']}"
                for hit in hits
            )

            generation_mode = "local_fallback"

        sources = [
            {
                "doc_id": hit["doc_id"],
                "title": hit["title"],
                "score": hit["score"],
            }
            for hit in hits
        ]

        text += "\n\nRetrieved policy references:\n"

        text += "\n".join(
            f"- {hit['doc_id']}: {hit['title']}"
            for hit in hits
        )

        text += (
            "\n\nThese are demonstration policies. "
            "Check your actual order page for official "
            "eligibility and conditions."
        )

        answer = make_answer(
            text,
            "policy_kb",
            hits[0]["score"],
            sources=sources,
            score_type="retrieval_similarity",
        )

        answer["generation_mode"] = generation_mode

        return {"answer": answer}

    result = state.get("tool_output", {})

    if intent == "return_risk":

        probability = result["return_probability"]
        bucket = result["risk_bucket"]

        text = (
            f"The estimated return-risk score is "
            f"{probability:.1%}, classified as "
            f"{bucket} risk.\n\n"
            "This is an experimental prediction from "
            "a model trained on synthetic order data, "
            "not a guaranteed return probability."
        )

        answer = make_answer(
            text,
            "return_risk_tool",
            probability,
            data=result,
            score_type="return_risk_score",
        )

        answer["generation_mode"] = "model_tool"

        return {"answer": answer}

    label = result["label"]
    confidence = result["confidence"]

    text = (
        f"Predicted category: {label}\n"
        f"Model score: {confidence:.2%}\n"
        f"Model: {result['model']}"
    )

    if result.get("top_predictions"):

        text += "\n\nTop predictions:\n"

        text += "\n".join(
            f"- {item['label']}: "
            f"{item['confidence']:.2%}"
            for item in result["top_predictions"]
        )

    text += (
        "\n\nPlease confirm the predicted category. "
        "Model scores do not guarantee correctness."
    )

    if intent == "fashion_category":

        text += (
            "\nThe fashion classifier was trained on "
            "Fashion-MNIST-style images."
        )

    answer = make_answer(
        text,
        "image_classifier_tool",
        confidence,
        data=result,
        score_type="softmax_score",
    )

    answer["generation_mode"] = "model_tool"

    return {"answer": answer}



def build_graph():

    graph = StateGraph(State)

    graph.add_node("intent", intent_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("tools", tool_node)
    graph.add_node("response", response_node)

    graph.add_edge(START, "intent")

    graph.add_conditional_edges(
        "intent",
        lambda state: state["intent"],
        {
            "policy": "retrieval",
            "return_risk": "tools",
            "product_category": "tools",
            "fashion_category": "tools",
            "blocked": "response",
        },
    )

    graph.add_edge("retrieval", "response")
    graph.add_edge("tools", "response")
    graph.add_edge("response", END)

    return graph.compile()


_GRAPH = build_graph()


def invoke(
    message,
    history=None,
    order_features=None,
    image_path=None,
):

    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")

    state = {
        "messages": list(history or []) + [message],
    }

    if order_features is not None:

        state["order_features"] = order_features
        state["last_order_features"] = order_features

    if image_path:

        state["image_path"] = image_path

    return _GRAPH.invoke(state)


def continue_conversation(
    previous_state,
    message,
    order_features=None,
    image_path=None,
):

    previous_order = previous_state.get(
        "last_order_features"
    )

    if order_features is None:
        order_features = previous_order

    return invoke(
        message=message,
        history=previous_state.get("messages", []),
        order_features=order_features,
        image_path=image_path,
    )
