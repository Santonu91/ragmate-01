import os
os.environ["HF_HUB_OFFLINE"] = "1"
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# Ensure local directories exist
for folder in ["data", "static", "chroma_db"]:
    if not os.path.exists(folder):
        os.makedirs(folder)

app = FastAPI()

# 1. Configuration: Local LLM & Embeddings
# Change from "llama3.2" (which defaults to 3B) to "llama3.2:1b" for 1B model for faster performance
#Settings.llm = Ollama(model="llama3.2", base_url="http://localhost:11434", request_timeout=300.0)
Settings.llm = Ollama(model="llama3.2:1b", base_url="http://localhost:11434", request_timeout=300.0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# 2. Database: Persistent ChromaDB
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("ragmate_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 3. API Routes
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        path = f"./data/{file.filename}"
        with open(path, "wb") as f:
            f.write(await file.read())

        # Load and Index
        documents = SimpleDirectoryReader(input_files=[path]).load_data()
        
        # We use the storage_context to ensure it saves to ChromaDB
        VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context,
            show_progress=True
        )
        return {"message": f"Successfully indexed {file.filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(data: dict):
    try:
        # Re-attach to the vector store for querying
        index = VectorStoreIndex.from_vector_store(
            vector_store, 
            storage_context=storage_context
        )
        query_engine = index.as_query_engine(streaming=False)
        response = query_engine.query(data["prompt"])
        return {"response": str(response)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 4. Serve Frontend (Must be at the very bottom)
app.mount("/", StaticFiles(directory="static", html=True), name="static")