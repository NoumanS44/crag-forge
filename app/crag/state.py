from typing import TypedDict


class CRAGState(TypedDict, total=False):
    kb_id: str
    question: str
    search_query: str
    documents: list
    relevant_docs: list
    web_results: list      # [{"title","url","content"}]
    verdict: str           # correct / ambiguous / incorrect
    answer: str
    sources: list