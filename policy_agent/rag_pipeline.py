import os
import time
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage, BaseMessage

class VertexAIFallbackLLM(Runnable):
    def invoke(self, input_messages, config=None, **kwargs):
        from api.vertex_ai_client import generate_text_vertexai
        prompt = ""
        if isinstance(input_messages, str):
            prompt = input_messages
        elif isinstance(input_messages, list):
            for msg in input_messages:
                if isinstance(msg, BaseMessage):
                    prompt += msg.content + "\n"
                elif isinstance(msg, dict) and "content" in msg:
                    prompt += msg["content"] + "\n"
                elif isinstance(msg, str):
                    prompt += msg + "\n"
        else:
            prompt = str(input_messages)
            
        print(f"[RAG POLICY] Routing to Vertex AI fallback...")
        try:
            vertex_resp = generate_text_vertexai(prompt.strip())
            return AIMessage(content=vertex_resp)
        except Exception as e:
            print(f"[RAG POLICY] Vertex AI fallback failed: {e}")
            raise e

# ==========================================
# 1. SETUP & INITIALIZATION
# ==========================================
# Load environment variables (API Keys)
load_dotenv()

# Initialize the LLM (Groq) with automatic multi-key fallback
def get_groq_llm_with_fallback():
    groq_keys = []
    for i in range(1, 10):
        k = os.getenv(f"GROQ_API_KEY_{i}")
        if k and k.strip() and k.strip() not in groq_keys:
            groq_keys.append(k.strip())
    single_k = os.getenv("GROQ_API_KEY")
    if single_k and single_k.strip() and single_k.strip() not in groq_keys:
        groq_keys.append(single_k.strip())
    if not groq_keys:
        return None

    raw_model = os.getenv("GROQ_POLICY_MODEL", os.getenv("POLICY_LLM_MODEL", "llama-3.3-70b-versatile"))
    model_name = "llama-3.3-70b-versatile" if raw_model in ("llama3.2", "llama3") else raw_model

    llms = [ChatGroq(temperature=0, model_name=model_name, api_key=key, max_retries=1) for key in groq_keys]
    
    # Ultimate fallback to Vertex AI
    llms.append(VertexAIFallbackLLM())
    
    return llms[0].with_fallbacks(llms[1:]) if len(llms) > 1 else llms[0]

llm = get_groq_llm_with_fallback()

# Initialize Embeddings ONCE to be used globally by the functions below
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_policy_index")

# ==========================================
# 2. DATABASE FUNCTIONS
# ==========================================
def build_vector_database(pdf_directory: str = os.path.join(BASE_DIR, "policies")):
    """
    Reads all PDFs in the directory, chunks them, generates embeddings, 
    and saves the FAISS vector database locally.
    Run this ONLY ONCE when you add new policy PDFs.
    """
    print(f"Loading PDFs from '{pdf_directory}'...")
    documents = []
    
    # Iterate through all PDFs in the folder
    if not os.path.exists(pdf_directory):
        os.makedirs(pdf_directory)
        print(f"Created '{pdf_directory}' folder. Please add PDFs and run again.")
        return

    for file in os.listdir(pdf_directory):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(pdf_directory, file))
            documents.extend(loader.load())
            
    if not documents:
        print("No PDFs found. Please drop an insurance policy PDF in the folder.")
        return

    print(f"Loaded {len(documents)} pages. Chunking text...")
    
    # We chunk by paragraphs/sections to keep the context intact
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    print("Generating embeddings offline using HuggingFaceEmbeddings...")
    
    vectorstore = None
    batch_size = 15 # Send 15 chunks at a time
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        
        # If it's the first batch, create the database. Otherwise, add to it.
        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            vectorstore.add_documents(batch)
            
        print(f"Processed {i + len(batch)} / {len(chunks)} chunks...")
            
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"Success! Vector database saved locally to '{FAISS_INDEX_PATH}'.")


def retrieve_policy_clauses(query: str, top_k: int = 3) -> list[str]:
    """
    Takes a search query (e.g., 'Cardiac Arrest coverage limit') and returns 
    the exact policy text chunks from the vector database.
    """
    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError("FAISS index not found. Run build_vector_database() first.")

    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True # Required for local FAISS loads in Langchain
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(query)
    
    # Return just the text content for the Agent to read
    return [doc.page_content for doc in docs]

# ==========================================
# 3. TEST THE RAG SYSTEM
# ==========================================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--build":
        # Run this in terminal to build DB: python rag_pipeline.py --build
        build_vector_database()
    else:
        # Run this in terminal to test search: python rag_pipeline.py
        try:
            print("--- Testing Policy Retrieval ---")
            test_query = "What is the policy on Cardiac Arrest and Heart Disease?"
            print(f"Query: {test_query}\n")
            
            results = retrieve_policy_clauses(test_query)
            
            for i, result in enumerate(results, 1):
                print(f"--- Retrieved Clause {i} ---")
                print(result)
                print("-" * 40)
        except Exception as e:
            print(f"Error: {e}")