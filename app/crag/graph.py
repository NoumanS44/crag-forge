from langgraph.graph import StateGraph, START, END
from app.crag.state import CRAGState
from app.crag.nodes import (
    retrieve_node, grade_node, rewrite_node, web_search_node, generate_node,
)


def route_after_grade(state: CRAGState) -> str:
    # Faisla pure code mein
    return state["verdict"]   # correct | ambiguous | incorrect


def build_graph():
    b = StateGraph(CRAGState)
    b.add_node("retrieve", retrieve_node)
    b.add_node("grade", grade_node)
    b.add_node("rewrite", rewrite_node)
    b.add_node("web_search", web_search_node)
    b.add_node("generate", generate_node)

    b.add_edge(START, "retrieve")
    b.add_edge("retrieve", "grade")

    b.add_conditional_edges(
        "grade", route_after_grade,
        {
            "correct": "generate",       # sirf documents
            "ambiguous": "rewrite",      # documents + web
            "incorrect": "rewrite",      # sirf web
        },
    )
    b.add_edge("rewrite", "web_search")
    b.add_edge("web_search", "generate")
    b.add_edge("generate", END)
    return b.compile()