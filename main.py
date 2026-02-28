import os
import chromadb
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings, PromptTemplate
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Setup Environment
for folder in ["data", "static", "chroma_db"]:
    if not os.path.exists(folder):
        os.makedirs(folder)

app = FastAPI()

# 2. Optimized Configuration
# Using MiniLM for fast embeddings & Qwen 0.5B for instant CPU responses
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
Settings.llm = Ollama(model="qwen2.5:0.5b", base_url="http://localhost:11434", temperature=0.1)

# Chunking tuned for MiniLM's context window
Settings.chunk_size = 512 
Settings.chunk_overlap = 50

# 3. Persistent Database Initialization
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("ragmate_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# 4. Hybrid Prompt (RAG + Conversational)
# This prompt tells the AI to use context if it's there, otherwise be a friend.
HYBRID_PROMPT = PromptTemplate(
    "You are RAGmate, a friendly AI assistant.\n"
    "INSTRUCTIONS:\n"
    "1. If relevant CONTEXT is provided, answer the question accurately using it.\n"
    "2. If the CONTEXT is empty or irrelevant, answer using your general knowledge.\n"
    "3. Be conversational and helpful.\n\n"
    "CONTEXT:\n{context_str}\n\n"
    "USER QUERY: {query_str}\n"
    "ANSWER:"
)

# --- API ROUTES ---

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        path = f"./data/{file.filename}"
        with open(path, "wb") as f:
            f.write(await file.read())
        
        documents = SimpleDirectoryReader(input_files=[path]).load_data()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Build index with explicit embedding model
        VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context,
            embed_model=Settings.embed_model
        )
        return {"message": f"Successfully indexed {file.filename}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat")
async def chat(data: dict):
    try:
        user_prompt = data.get("prompt", "")
        
        # Step 1: Check if we have any documents at all
        if chroma_collection.count() == 0:
            # Fallback to direct conversation if DB is empty
            response = Settings.llm.complete(user_prompt)
            return {"response": str(response)}

        # Step 2: Attempt RAG
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=Settings.embed_model
        )
        
        # similarity_top_k=5 ensures we don't miss context
        query_engine = index.as_query_engine(similarity_top_k=5)
        query_engine.update_prompts({"response_synthesizer:text_qa_template": HYBRID_PROMPT})
        
        response = query_engine.query(user_prompt)
        
        # Step 3: Handle the 'Empty Response' edge case
        if "Empty Response" in str(response) or not str(response).strip():
            response = Settings.llm.complete(user_prompt)
            
        return {"response": str(response)}

    except Exception as e:
        print(f"Error: {e}")
        return {"response": "I'm having a technical glitch, but I'm still here! What's on your mind?"}

@app.post("/set_model")
async def set_model(data: dict):
    model_name = data.get("model", "qwen2.5:0.5b")
    Settings.llm = Ollama(model=model_name, base_url="http://localhost:11434", temperature=0.1)
    return {"message": f"Switched brain to {model_name}"}

# --- STATIC FILES ---
# Placed at the end so it doesn't override API routes
app.mount("/", StaticFiles(directory="static", html=True), name="static")