import os, json, time
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.ingest import load_index
from config import (
    OLLAMA_MODEL,
    OLLAMA_BASE_URL,
    MISTRAL_CLOUD_MODEL,
    TOP_K,
    HISTORY_FILE,
)

QA_PROMPT = PromptTemplate.from_template("""
You are StudyMind, a helpful AI study assistant.
Answer the question using ONLY the context below.
If the answer isn't in the context, say "I couldn't find that in the document."
Always mention the page number if available.

Context:
{context}

Conversation so far:
{chat_history}

Question: {question}

Answer:""")


def get_llm():
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("MISTRAL_API_KEY")
        except Exception:
            api_key = None

    if api_key:
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(
            model=MISTRAL_CLOUD_MODEL,
            mistral_api_key=api_key,
            temperature=0.2,
        )
    else:
        from langchain_ollama import OllamaLLM
        return OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.2,
        )


def build_chain():
    vectorstore = load_index()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = get_llm()
    chain = QA_PROMPT | llm | StrOutputParser()
    return {"retriever": retriever, "chain": chain}


def ask(chain_dict, question: str) -> dict:
    history = load_history()
    chat_history_str = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in history[-6:]
    )
    start = time.perf_counter()

    docs = chain_dict["retriever"].invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    answer = chain_dict["chain"].invoke({
        "context": context,
        "chat_history": chat_history_str,
        "question": question,
    })

    latency = round((time.perf_counter() - start) * 1000)

    sources = []
    seen = set()
    for doc in docs:
        ref = (doc.metadata.get("source", "unknown"), doc.metadata.get("page", "?"))
        if ref not in seen:
            seen.add(ref)
            sources.append({"file": ref[0], "page": ref[1]})

    return {"answer": answer.strip(), "sources": sources, "latency_ms": latency}


def save_history(messages: list):
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w") as f:
        json.dump(messages, f, indent=2)


def load_history() -> list:
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            return json.load(f)
    return []
