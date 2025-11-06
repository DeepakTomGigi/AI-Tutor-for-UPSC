from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
import os
import logging
from typing import List, Dict
from contextlib import asynccontextmanager

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY missing in .env")

# Global variables for resources
vectorstore = None
retriever = None
rag_chain = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup and cleanup on shutdown"""
    global vectorstore, retriever, rag_chain
    
    try:
        logger.info("Loading FAISS vectorstore...")
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},  # Use 'cuda' if GPU available
            encode_kwargs={'normalize_embeddings': True}
        )
        
        vectorstore = FAISS.load_local(
            "faiss_index/upsc_polity",
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
        
        # Configure retriever with better parameters
        retriever = vectorstore.as_retriever(
            search_type="mmr",  # Maximum Marginal Relevance for diversity
            search_kwargs={
                "k": 4,  # Number of documents to retrieve
                "fetch_k": 20,  # Fetch more candidates for MMR
                "lambda_mult": 0.5  # Diversity vs relevance tradeoff
            }
        )
        
        # Setup LLM
        llm = ChatOpenAI(
            model="meta-llama/llama-3.3-8b-instruct:free",
            temperature=0.7,
            api_key=api_key,
            base_url=base_url,
            timeout=30,  # Add timeout
            max_retries=2  # Add retry logic
        )
        
        # Enhanced prompt template
        prompt = ChatPromptTemplate.from_template("""You are an expert UPSC Polity tutor. Use the provided context to answer the student's question clearly and accurately.

If the context doesn't contain enough information to fully answer the question, use your knowledge but mention that you're supplementing with general knowledge.

Context:
{context}

Question: {question}

Answer: Provide a clear, structured answer suitable for UPSC preparation.""")
        
        # Build optimized LCEL chain
        def format_docs(docs: List) -> str:
            """Format retrieved documents into context string"""
            if not docs:
                return "No specific context found in the knowledge base."
            return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        
        rag_chain = (
            RunnableParallel({
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            })
            | prompt
            | llm
            | StrOutputParser()
        )
        
        logger.info("RAG system initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise
    
    yield  # App runs here
    
    # Cleanup (if needed)
    logger.info("Shutting down RAG system")

# Initialize FastAPI with lifespan
app = FastAPI(
    title="UPSC Polity AI Tutor",
    description="RAG-based question answering system for UPSC Polity",
    version="1.0.0",
    lifespan=lifespan
)

# Define models
class Query(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, description="Question about UPSC Polity")
    
class Answer(BaseModel):
    answer: str
    sources_count: int = Field(description="Number of source documents used")

# Health check endpoint
@app.get("/health")
async def health_check():
    """Check if the service is ready"""
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    return {"status": "healthy", "model": "meta-llama/llama-3.3-8b-instruct:free"}

# Main endpoint
@app.post("/ask", response_model=Answer)
async def ask_question(query: Query):
    """
    Ask a question about UPSC Polity and get an AI-generated answer
    based on the knowledge base.
    """
    if rag_chain is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        logger.info(f"Processing question: {query.question[:50]}...")
        
        # Retrieve relevant documents for metadata
        docs = await retriever.ainvoke(query.question)
        sources_count = len(docs)
        
        # Generate answer using the chain
        response = await rag_chain.ainvoke(query.question)
        
        logger.info(f"Answer generated successfully using {sources_count} sources")
        
        return Answer(
            answer=response,
            sources_count=sources_count
        )
        
    except Exception as e:
        logger.error(f"Error processing question: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

# Optional: Get similar questions endpoint
@app.post("/similar")
async def find_similar(query: Query):
    """Find similar questions in the knowledge base"""
    if retriever is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        docs = await retriever.ainvoke(query.question)
        return {
            "similar_topics": [
                {"content": doc.page_content[:200] + "...", "metadata": doc.metadata}
                for doc in docs[:3]  # Return top 3
            ]
        }
    except Exception as e:
        logger.error(f"Error finding similar content: {e}")
        raise HTTPException(status_code=500, detail=str(e))
