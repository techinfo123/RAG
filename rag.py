from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage, Document, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
import os
import fitz  # PyMuPDF

PERSIST_DIR = "storage"

# ---------------- SETTINGS ----------------
# Local embedding model (NO OpenAI)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Optional: connect Ollama LLM
Settings.llm = Ollama(
    model="deepseek-coder:1.3b",
    base_url="http://localhost:11434",
    request_timeout=180.0
)

# ---------------- LOAD DOCUMENTS ----------------
def load_documents(data_path):
    docs = []

    for file in os.listdir(data_path):
        path = os.path.join(data_path, file)

        if file.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                docs.append(Document(text=f.read()))

        elif file.endswith(".pdf"):
            pdf = fitz.open(path)
            text = ""

            for page in pdf:
                text += page.get_text()

            docs.append(Document(text=text))

    return docs


# ---------------- BUILD INDEX ----------------
def build_index(data_path="data"):
    documents = load_documents(data_path)

    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=PERSIST_DIR)

    return index


# ---------------- LOAD INDEX ----------------
def load_index():
    if not os.path.exists(PERSIST_DIR):
        return None

    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(storage_context)

    return index


# ---------------- QUERY ----------------
def query_index(index, query):
    query_engine = index.as_query_engine()
    response = query_engine.query(query)
    return str(response)