# PDF Q&A Bot 🤖

A Streamlit-based chatbot that allows users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG) powered by Google's Gemini AI and ChromaDB for vector storage.

## Features

- **PDF Upload & Processing**: Upload PDF files and automatically extract, chunk, and embed text
- **AI-Powered Q&A**: Ask questions about the document content with context-aware responses
- **Vector Search**: Uses ChromaDB for efficient similarity search on document chunks
- **Conversation History**: Maintains chat history for contextual follow-up questions
- **Token Tracking**: Monitors API usage with input/output token statistics
- **Fallback Support**: Includes in-memory vector storage if ChromaDB is unavailable

## Prerequisites

- Python 3.8 or higher
- Google Gemini API key

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   cd YOUR_REPO_NAME
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the root directory:
   ```
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

1. Upload a PDF document using the sidebar
2. Wait for the document to be processed and indexed
3. Ask questions about the document in the chat interface
4. View sources used for each answer in the expandable sections

## Dependencies

- streamlit: Web app framework
- google-genai: Google Gemini AI client
- chromadb: Vector database for embeddings
- PyPDF2: PDF text extraction
- python-dotenv: Environment variable management
- numpy: Numerical computations for embeddings

## How It Works

1. **Document Processing**: PDFs are parsed and split into overlapping text chunks
2. **Embedding Generation**: Each chunk is converted to vector embeddings using Gemini
3. **Vector Storage**: Embeddings are stored in ChromaDB collections
4. **Query Processing**: User questions are embedded and matched against document chunks
5. **Response Generation**: Relevant context is provided to Gemini for accurate, document-based answers

## Configuration

- Chunk size: 2000 characters with 200 character overlap (configurable in `chunk_text` function)
- Embedding model: `gemini-embedding-001`
- Chat model: `gemini-2.5-flash`
- Top-k retrieval: 3 most similar chunks per query

## Troubleshooting

- If ChromaDB fails to import, the app falls back to in-memory storage
- Ensure your Gemini API key has sufficient quota for embeddings and text generation
- For large PDFs, processing may take longer; consider increasing chunk size for faster indexing

## License

This project is open source. Feel free to use and modify as needed.