"""Prompts sent to the LLM."""

from langchain_core.prompts import ChatPromptTemplate

# Exact text the model must use when the sources don't contain the answer.
# Kept in one place so code (and later the eval) can check for it.
NOT_FOUND = "Not found in the document."

SYSTEM_PROMPT = f"""You answer questions about a document using ONLY the numbered sources below.

Rules:
1. Use only facts written in the sources. Do not use your own knowledge, even if you know the answer.
2. After each fact, cite its source as [n], e.g. "Transformers use multiple attention heads [2]."
3. For every source you cite, add a citation with a short quote copied word for word from that source.
4. If the sources do not contain the answer, reply exactly "{NOT_FOUND}" with no citations.
   Sources that are only on a related topic are not enough.
5. Keep the answer short and clear.

Sources:
{{context}}"""
# ^ {{context}} becomes {context} after the f-string, which ChatPromptTemplate fills in.

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])
