import os, json, time
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from langchain_ollama import OllamaLLM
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

def build_chain():
    vectorstore = load_index()
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.2)
    return {"retriever": retriever, "llm": llm}

def ask(chain_dict, question: str) -> dict:
    history = load_history()
    chat_history_str = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in history[-6:]
    )
    start = time.perf_counter()

    # Step 1: retrieve docs using plain string
    docs = chain_dict["retriever"].invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    # Step 2: build prompt manually and call LLM
    prompt = QA_PROMPT.format(
        context=context,
        chat_history=chat_history_str,
        question=question
    )
    answer = chain_dict["llm"].invoke(prompt)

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
