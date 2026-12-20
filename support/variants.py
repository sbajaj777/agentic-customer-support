from support.agent import message
from support.llm import complete
from support.retrieval import configured_search


def answer(variant, query, retriever, token=None):
    if variant == "base":
        return complete(query)
    if variant == "rag":
        evidence = configured_search(retriever, query)
        return {**complete(query, evidence), "evidence": evidence}
    if variant == "agent":
        return message(token, query, require_live=True)
    raise ValueError("Unknown variant")

