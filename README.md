# PDF_question_answering_ChatBot

An intelligent chatbot that allows you to upload PDF documents and ask questions about their content using AI-powered natural language processing.

## 🌟 Features

- **PDF Upload**: Support for any PDF document
- **Smart Chunking**: Automatically splits large documents into manageable pieces
- **Vector Search**: Uses FAISS for fast semantic search
- **Conversational Interface**: Chat-like UI powered by Streamlit
- **Source Citations**: Shows relevant excerpts from the PDF
- **Chat History**: Maintains conversation context

## 🛠️ Technology Stack

- **Streamlit**: Web interface
- **LangChain**: Framework for LLM applications
- **HuggingFace Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **FAISS**: Vector database for similarity search
- **PyPDF2**: PDF text extraction

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager

## 🚀 Installation

1. **Clone or download this project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Run the application**:
```bash
streamlit run app.py
```

4. **Access the app**:
Open your browser and go to `http://localhost:8501`

## 💻 Usage

1. **Upload PDF**:
   - Click "Browse files" in the sidebar
   - Select your PDF document
   - Click "Process PDF"

2. **Ask Questions**:
   - Type your question in the chat input
   - Press Enter or click Send
   - View the answer with source citations

3. **View Sources**:
   - Expand "View source excerpts" to see relevant PDF sections
   - Verify the information from original content

## 📁 Project Structure

```
PDF_question_answering_ChatBot/
├── app.py                # Main application
├── requirements.txt       # Python dependencies
└── README.md             # Documentation
```

## 🔧 How It Works

1. **PDF Processing**:
   - Extracts text from uploaded PDF
   - Splits text into chunks (1000 chars with 200 overlap)

2. **Embedding Creation**:
   - Converts text chunks to vector embeddings
   - Uses HuggingFace sentence-transformers model

3. **Vector Storage**:
   - Stores embeddings in FAISS index
   - Enables fast similarity search

4. **Question Answering**:
   - Converts question to embedding
   - Finds 3 most similar chunks
   - Returns relevant context as answer

## 🎯 Example Use Cases

- **Students**: Analyze textbooks, research papers, lecture notes
- **Researchers**: Query scientific papers and documentation
- **Professionals**: Extract insights from reports and manuals
- **Anyone**: Quickly find information in long documents

## ⚙️ Configuration

You can customize the following in `app.py`:

- **Chunk size**: `chunk_size=1000` (line 60)
- **Chunk overlap**: `chunk_overlap=200` (line 61)
- **Number of results**: `k=3` (line 79)
- **Embedding model**: `model_name="sentence-transformers/all-MiniLM-L6-v2"` (line 68)

## 🐛 Troubleshooting

**Issue**: "Error reading PDF"
- Solution: Ensure PDF is not encrypted or corrupted

**Issue**: "Out of memory"
- Solution: Reduce chunk_size or process smaller PDFs

**Issue**: "Model download slow"
- Solution: First run downloads the embedding model (~90MB), be patient

## 📝 Limitations

- Works best with text-based PDFs (not scanned images)
- Large PDFs (>100 pages) may take time to process
- Answers are based on semantic similarity, not deep understanding

## 🚀 Future Enhancements

- [ ] Add support for multiple PDFs
- [ ] Implement GPT/Claude integration for better answers
- [ ] Add PDF preview
- [ ] Export chat history
- [ ] Support for scanned PDFs (OCR)
- [ ] Add authentication

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork, improve, and submit pull requests!

---

**Happy Learning! 📚✨**
