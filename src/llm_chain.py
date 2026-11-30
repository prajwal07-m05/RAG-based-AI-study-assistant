import os, json, time, sys, urllib.request
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.ingest import load_index
from config import OLLAMA_MODEL, OLLAMA_BASE_URL, TOP_K, HISTORY_FILE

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

def pick_groq_model(api_key: str) -> str:
    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "StudyMind/1.0"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            models = [m["id"] for m in json.loads(resp.read().decode()).get("data", [])]
        chat_models = [
            m for m in models
            if not any(skip in m.lower() for skip in ("whisper", "guard", "tts", "orpheus", "safeguard"))
        ]
        for preferred in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b", "qwen/qwen3-32b"):
            if preferred in chat_models:
                return preferred
        if chat_models:
            return chat_models[0]
    except Exception:
        pass
    return "llama-3.1-8b-instant"

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except Exception:
            api_key = None

    if api_key:
        from langchain_groq import ChatGroq
        return ChatGroq(model=pick_groq_model(api_key), groq_api_key=api_key, temperature=0.2)
    from langchain_ollama import OllamaLLM
    return OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.2)

def build_chain():
    vectorstore = load_index()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    chain = QA_PROMPT | get_llm() | StrOutputParser()
    return {"retriever": retriever, "chain": chain}

def ask(chain_dict, question: str) -> dict:
    history = load_history()
    chat_history_str = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    start = time.perf_counter()
    docs = chain_dict["retriever"].invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    answer = chain_dict["chain"].invoke({"context": context, "chat_history": chat_history_str, "question": question})
    latency = round((time.perf_counter() - start) * 1000)

    sources, seen = [], set()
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
