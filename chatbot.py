import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import os
from typing import List
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="UPSC Polity AI Tutor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .chat-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .sidebar-info {
        padding: 1rem;
        background-color: #f0f2f6;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None

@st.cache_resource
def initialize_rag_system():
    """Initialize the RAG system (cached to avoid reloading)"""
    try:
        # Load environment variables
        load_dotenv()
        api_key = os.getenv("OPENROUTER_API_KEY")
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        
        if not api_key:
            st.error("⚠️ OPENROUTER_API_KEY not found in .env file")
            st.stop()
        
        # Load embeddings
        with st.spinner("Loading embeddings model..."):
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
        
        # Load FAISS vectorstore
        with st.spinner("Loading knowledge base..."):
            vectorstore = FAISS.load_local(
                "faiss_index/upsc_polity",
                embeddings=embeddings,
                allow_dangerous_deserialization=True
            )
        
        # Configure retriever
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 20,
                "lambda_mult": 0.5
            }
        )
        
        # Setup LLM
        llm = ChatOpenAI(
            model="meta-llama/llama-3.3-8b-instruct:free",
            temperature=0.7,
            api_key=api_key,
            base_url=base_url,
            timeout=30,
            max_retries=2
        )
        
        # Enhanced prompt template
        prompt = ChatPromptTemplate.from_template("""You are an expert UPSC Polity tutor. Use the provided context to answer the student's question clearly and accurately.

If the context doesn't contain enough information to fully answer the question, use your knowledge but mention that you're supplementing with general knowledge.

Context:
{context}

Question: {question}

Answer: Provide a clear, structured answer suitable for UPSC preparation.""")
        
        # Format documents function
        def format_docs(docs: List) -> str:
            if not docs:
                return "No specific context found in the knowledge base."
            return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)])
        
        # Build LCEL chain
        rag_chain = (
            RunnableParallel({
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            })
            | prompt
            | llm
            | StrOutputParser()
        )
        
        return rag_chain, retriever, vectorstore
    
    except Exception as e:
        st.error(f"❌ Error initializing RAG system: {str(e)}")
        logger.error(f"Initialization error: {e}")
        st.stop()

def get_answer(question: str) -> str:
    """Get answer from RAG system"""
    try:
        if st.session_state.rag_chain is None:
            st.error("RAG system not initialized")
            return "Sorry, the system is not ready yet."
        
        # Get answer
        answer = st.session_state.rag_chain.invoke(question)
        return answer
    
    except Exception as e:
        logger.error(f"Error getting answer: {e}")
        return f"Sorry, I encountered an error: {str(e)}"

def clear_chat():
    """Clear chat history"""
    st.session_state.messages = []
    st.rerun()

# Main UI
def main():
    # Header
    st.markdown('<div class="chat-header">🎓 UPSC Polity AI Tutor</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Flag_of_India.svg/320px-Flag_of_India.svg.png", width=100)
        st.title("About")
        st.markdown("""
        <div class="sidebar-info">
        <b>UPSC Polity AI Tutor</b><br><br>
        Ask questions about Indian Polity and Constitution for UPSC preparation.
        <br><br>
        Powered by:
        <ul>
        <li>🤖 Llama 3.3 (8B)</li>
        <li>📚 FAISS Vector Database</li>
        <li>🔍 Intelligent Retrieval (MMR)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Sample questions
        st.subheader("📝 Sample Questions")
        sample_questions = [
            "What is the structure of Indian Parliament?",
            "Explain fundamental rights",
            "What are Directive Principles?",
            "Explain the role of President",
            "What is judicial review?"
        ]
        
        for question in sample_questions:
            if st.button(question, key=question, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": question})
                with st.spinner("Thinking..."):
                    answer = get_answer(question)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                st.rerun()
        
        st.divider()
        
        # Settings
        st.subheader("⚙️ Settings")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            clear_chat()
        
        # Statistics
        if st.session_state.messages:
            st.divider()
            st.subheader("📊 Session Stats")
            user_msgs = len([m for m in st.session_state.messages if m["role"] == "user"])
            st.metric("Questions Asked", user_msgs)
    
    # Initialize RAG system on first run
    if st.session_state.rag_chain is None:
        with st.spinner("🚀 Initializing AI Tutor... This may take a minute..."):
            rag_chain, retriever, vectorstore = initialize_rag_system()
            st.session_state.rag_chain = rag_chain
            st.session_state.retriever = retriever
            st.session_state.vectorstore = vectorstore
        st.success("✅ AI Tutor is ready!")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about Indian Polity..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = get_answer(prompt)
                st.markdown(answer)
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()
    
    # Welcome message if no messages
    if not st.session_state.messages:
        st.info("👋 Welcome! Ask me any question about Indian Polity and Constitution. Try the sample questions in the sidebar or type your own question below.")

if __name__ == "__main__":
    main()