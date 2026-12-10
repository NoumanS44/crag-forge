import sys
from langchain_core.prompts import ChatPromptTemplate
from app.providers.llm import get_llm
from app.providers.vectorstore import get_vectorstore
from app.core.config import settings

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer ONLY using the context below. If the answer is not in the context, "
     "say: 'I could not find this in the documents.'\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def ask(kb_id: str, question: str):
    retriever = get_vectorstore(kb_id).as_retriever(
        search_kwargs={"k": settings.retrieval.top_k}
    )
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    chain = PROMPT | get_llm("main")   # LCEL: components ko | se jorna
    answer = chain.invoke({"context": context, "question": question}).content

    sources = sorted({
        f"{d.metadata.get('source')}"
        + (f" (page {d.metadata['page']})" if "page" in d.metadata else "")
        + (f" (page {int(d.metadata['page'])})" if "page" in d.metadata else "")
        for d in docs
    })
    return answer, sources


if __name__ == "__main__":
    kb, q = sys.argv[1], sys.argv[2]
    a, s = ask(kb, q)
    print("\nANSWER:", a)
    print("SOURCES:", *s, sep="\n  - ")