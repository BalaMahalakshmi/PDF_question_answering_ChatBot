"""
Sample test script for PDF QA Chatbot
This demonstrates how the core functions work
"""

from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS


def test_pdf_processing():
    """Test the PDF processing pipeline"""
    
    print("=" * 50)
    print("PDF QA Chatbot - Test Script")
    print("=" * 50)
    
    # 1. Text Chunking Test
    print("\n1. Testing Text Chunking...")
    sample_text = "Machine learning is a subset of artificial intelligence. " * 50
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        length_function=len
    )
    
    chunks = text_splitter.split_text(sample_text)
    print(f"   ✓ Created {len(chunks)} chunks from sample text")
    print(f"   ✓ First chunk length: {len(chunks[0])} characters")
    
    # 2. Embeddings Test
    print("\n2. Testing Embeddings Model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    test_embedding = embeddings.embed_query("What is machine learning?")
    print(f"   ✓ Embedding model loaded successfully")
    print(f"   ✓ Embedding dimension: {len(test_embedding)}")
    
    # 3. Vector Store Test
    print("\n3. Testing Vector Store...")
    test_docs = [
        "Machine learning is a subset of AI",
        "Deep learning uses neural networks",
        "Supervised learning requires labeled data"
    ]
    
    vector_store = FAISS.from_texts(test_docs, embeddings)
    print(f"   ✓ Vector store created with {len(test_docs)} documents")
    
    # 4. Similarity Search Test
    print("\n4. Testing Similarity Search...")
    query = "What is supervised learning?"
    results = vector_store.similarity_search(query, k=2)
    
    print(f"   ✓ Query: '{query}'")
    print(f"   ✓ Found {len(results)} similar documents:")
    for i, doc in enumerate(results, 1):
        print(f"      {i}. {doc.page_content}")
    
    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    print("=" * 50)
    print("\nYour environment is ready!")
    print("Run: streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    try:
        test_pdf_processing()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nMake sure you have installed all requirements:")
        print("pip install -r requirements.txt")