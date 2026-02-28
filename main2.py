import os
import shutil

# 1. Environment & Folder Setup
#os.environ["HF_HUB_OFFLINE"] = "1"  # Stay 100% local

for folder in ["data", "static", "chroma_db"]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Optional: Uncomment the line below if you want to wipe data on every restart
# if os.path.exists("./chroma_db"): shutil.rmtree("./chroma_db"); os.makedirs("./chroma_db")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings, PromptTemplate
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

app = FastAPI()

# 2. Configuration: Heavy-duty Embeddings & Initial Model
# Using 'large' embeddings because you have 32GB RAM—this reduces hallucinations.
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
Settings.llm = Ollama(model="llama3.2:1b", base_url="http://localhost:11434", request_timeout=300.0, temperature=0.1)

# 3. Database: Persistent ChromaDB
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("ragmate_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 4. Strict Guardrail Prompt
QA_PROMPT_TMPL = (
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and NOT prior knowledge, "
    "answer the query. If the answer is not in the context, "
    "state that you do not know. Do not make things up.\n"
    "Query: {query_str}\n"
    "Answer: "
)
qa_prompt = PromptTemplate(QA_PROMPT_TMPL)

# 5. API Routes
@app.post("/set_model")
async def set_model(data: dict):
    model_name = data.get("model", "llama3.2:1b")
    # Dynamically update the model in settings
    Settings.llm = Ollama(model=model_name, base_url="http://localhost:11434", request_timeout=300.0, temperature=0.1)
    return {"message": f"Switched to {model_name}"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        path = f"./data/{file.filename}"
        with open(path, "wb") as f:
            f.write(await file.read())

        documents = SimpleDirectoryReader(input_files=[path]).load_data()
        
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
        index = VectorStoreIndex.from_vector_store(
            vector_store, 
            storage_context=storage_context
        )
        # Apply the strict prompt and lower temperature via Settings
        query_engine = index.as_query_engine(streaming=False)
        query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt})
        
        response = query_engine.query(data["prompt"])
        return {"response": str(response)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 6. Serve Frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")