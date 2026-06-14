# ─── config.py ───────────────────────────────────────────────
# Central config — change values here, everything else adapts.

# Paths
UPLOAD_DIR      = "data/uploads"
INDEX_DIR       = "vectorstore/faiss_index"
HISTORY_FILE    = "vectorstore/chat_history.json"

# Chunking
CHUNK_SIZE      = 500
CHUNK_OVERLAP   = 50

# Retrieval
TOP_K           = 4

# Embedding model (free, runs locally via HuggingFace)
EMBED_MODEL     = "all-MiniLM-L6-v2"

# Ollama / Mistral
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "mistral"

# UI
APP_TITLE       = "StudyMind — AI Study Assistant"
APP_ICON        = "🧠"
