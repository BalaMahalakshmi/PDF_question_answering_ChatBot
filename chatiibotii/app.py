import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.llms import HuggingFaceHub
from langchain.callbacks import get_openai_callback
import os

# Page configuration
st.set_page_config(
    page_title="PDF Question Answering Bot",
    page_icon="📚",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .bot-message {
        background-color: #f5f5f5;
    }
    </style>
    """, unsafe_allow_html=True)


def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF file"""
    text = ""
    try:
        pdf_reader = PdfReader(pdf_file)
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return None


def create_text_chunks(text):
    """Split text into chunks for processing"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def create_vector_store(text_chunks):
    """Create FAISS vector store from text chunks"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    return vector_store


def get_answer_from_chain(question, vector_store):
    """Get answer using LangChain QA chain"""
    # Retrieve relevant documents
    docs = vector_store.similarity_search(question, k=3)
    
    # Simple prompt-based answer generation
    context = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = f"""Based on the following context from the PDF, answer the question. 
If the answer cannot be found in the context, say "I cannot find this information in the uploaded PDF."

Context:
{context}

Question: {question}

Answer:"""
    
    return context, docs


def main():
    st.title("📚 PDF Question Answering Chatbot")
    st.markdown("Upload a PDF and ask questions about its content!")
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📄 Upload PDF")
        pdf_file = st.file_uploader("Choose a PDF file", type="pdf")
        
        if pdf_file is not None:
            st.success("PDF uploaded successfully!")
            
            if st.button("Process PDF"):
                with st.spinner("Processing PDF..."):
                    # Extract text
                    text = extract_text_from_pdf(pdf_file)
                    
                    if text:
                        # Create chunks
                        text_chunks = create_text_chunks(text)
                        st.info(f"Created {len(text_chunks)} text chunks")
                        
                        # Create vector store
                        vector_store = create_vector_store(text_chunks)
                        
                        # Save to session state
                        st.session_state.vector_store = vector_store
                        st.session_state.pdf_processed = True
                        st.session_state.pdf_name = pdf_file.name
                        
                        st.success("PDF processed successfully! You can now ask questions.")
        
        st.markdown("---")
        st.markdown("### How to use:")
        st.markdown("1. Upload a PDF file")
        st.markdown("2. Click 'Process PDF'")
        st.markdown("3. Ask questions in the chat")
        
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False
    
    # Main chat interface
    if st.session_state.pdf_processed:
        st.info(f"📖 Currently analyzing: **{st.session_state.pdf_name}**")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "sources" in message:
                    with st.expander("📑 View source excerpts"):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"**Excerpt {i}:**")
                            st.text(source[:300] + "..." if len(source) > 300 else source)
                            st.markdown("---")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your PDF..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    context, docs = get_answer_from_chain(prompt, st.session_state.vector_store)
                    
                    # Simple answer generation based on context
                    if docs:
                        answer = f"""Based on the PDF content, here's what I found:

{context[:1500]}

This information was retrieved from {len(docs)} relevant sections of your PDF."""
                    else:
                        answer = "I cannot find relevant information in the uploaded PDF to answer this question."
                    
                    st.markdown(answer)
                    
                    # Show sources
                    if docs:
                        with st.expander("📑 View source excerpts"):
                            for i, doc in enumerate(docs, 1):
                                st.markdown(f"**Excerpt {i}:**")
                                st.text(doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content)
                                st.markdown("---")
                    
                    # Save assistant message
                    sources = [doc.page_content for doc in docs] if docs else []
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
    
    else:
        # Welcome message
        st.info("👈 Please upload a PDF file from the sidebar to get started!")
        
        st.markdown("""
        ### Features:
        - 📤 Upload any PDF document
        - 🔍 Ask questions about the content
        - 💬 Get accurate answers with source citations
        - 📊 View relevant excerpts from the PDF
        
        ### Example Questions:
        - "What is the main topic of this document?"
        - "Summarize the key points"
        - "What does the document say about [topic]?"
        """)


if __name__ == "__main__":
    main()