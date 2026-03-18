import streamlit as st
from google import genai
from google.genai import types
try:
    import chromadb
    chromadb_import_error = None
except Exception as _e:
    chromadb = None
    chromadb_import_error = _e
from PyPDF2 import PdfReader
import os
from dotenv import load_dotenv
import numpy as np

load_dotenv(dotenv_path=".env")
API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

@st.cache_resource
def get_chroma_client():
    if chromadb is None:
        class InMemoryCollection:
            def __init__(self):
                self.docs = []
                self.ids = []
                self.embeddings = []

            def add(self, documents=None, embeddings=None, ids=None):
                for d, e, i in zip(documents or [], embeddings or [], ids or []):
                    self.docs.append(d)
                    self.embeddings.append(np.array(e, dtype=float))
                    self.ids.append(i)

            def query(self, query_embeddings=None, n_results=3):
                q = np.array(query_embeddings[0], dtype=float)
                if len(self.embeddings) == 0:
                    return {"documents": [[]], "ids": [[]], "distances": [[]]}
                mats = np.vstack(self.embeddings)
                q_norm = q / (np.linalg.norm(q) + 1e-12)
                mats_norm = mats / (np.linalg.norm(mats, axis=1, keepdims=True) + 1e-12)
                sims = mats_norm @ q_norm
                topk_idx = np.argsort(-sims)[:n_results]
                docs = [self.docs[i] for i in topk_idx]
                ids = [self.ids[i] for i in topk_idx]
                distances = [float(1.0 - sims[i]) for i in topk_idx]
                return {"documents": [docs], "ids": [ids], "distances": [distances]}

        class InMemoryClient:
            def __init__(self):
                self.cols = {}

            def create_collection(self, name=None):
                c = InMemoryCollection()
                self.cols[name] = c
                return c

            def delete_collection(self, name):
                if name in self.cols:
                    del self.cols[name]

            def get_collection(self, name):
                return self.cols.get(name)

        return InMemoryClient()
    try:
        return chromadb.Client()
    except Exception:
        return get_chroma_client.__wrapped__() if hasattr(get_chroma_client, "__wrapped__") else None

chroma_client=get_chroma_client()

if chromadb_import_error:
    st.warning(f"ChromaDB import failed: {chromadb_import_error}")

def chunk_text(text, chunk_size=2000, overlap=200):
    """Splits text into chunks of specified size with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks


def get_embedding(text, dim_fallback=512):
    """Return an embedding for `text`. Try multiple client call signatures and
    fall back to a deterministic zero vector if API call fails.
    """
    try:
        resp = client.models.embed_content(model="gemini-embedding-001", contents=text)
        return resp.embeddings[0].values
    except TypeError:
        try:
            resp = client.models.embed_content(model="gemini-embedding-001", input=text)
            return resp.embeddings[0].values
        except Exception:
            pass
    except Exception:
        pass

    return [0.0] * dim_fallback

# Page title
st.set_page_config(page_title="PDF Q&A Bot", page_icon="🤖", layout="wide")
st.title("🤖 PDF Q&A Bot")
st.caption("Upload a PDF, ask questions, get AI-powered answers!")

# Sidebar for PDF upload
with st.sidebar:
    st.header("📄 Document")
    upload_file=st.file_uploader("Upload a PDF", type="pdf")

    st.divider()
    st.header("📊 Token Stats")

    if "total_input_tokens" not in st.session_state:
        st.session_state.total_input_tokens = 0
    if "total_output_tokens" not in st.session_state:
        st.session_state.total_output_tokens = 0
    
    col1, col2 = st.columns(2)
    col1.metric("Input Tokens", st.session_state.total_input_tokens)
    col2.metric("Output Tokens", st.session_state.total_output_tokens)

    st.metric("Total Tokens", st.session_state.total_input_tokens + st.session_state.total_output_tokens)

    if st.button("Reset Stats"):
        st.session_state.total_input_tokens = 0
        st.session_state.total_output_tokens = 0
        st.rerun()

# Process PDF when uploaded
if upload_file:
    if chroma_client is None:
        st.error(
            "ChromaDB client is unavailable — vector DB features are disabled.\n"
            "To fix: install compatible packages in your virtualenv. Example:\n"
            "  .venv\\Scripts\\pip install chromadb==0.3.26 pydantic==1.10.12\n"
            "Or upgrade `chromadb` to a release that supports pydantic v2."
        )
        st.stop()

    # Check if this is a new file
    if "current_file" not in st.session_state or st.session_state.current_file != upload_file.name:
        with st.spinner("Processing PDF..."):
            # Read PDF
            reader = PdfReader(upload_file)
            full_text = ""
            for page in reader.pages:
                full_text += page.extract_text() + "\n"

            # Chunk text
            chunks = chunk_text(full_text)

            # Create new collection
            collection_name= f"doc_{hash(upload_file.name) % 10000}"

            # Delete existing collection if it exists
            try:
                chroma_client.delete_collection(collection_name)
            except Exception:
                pass

            collection = chroma_client.create_collection(name=collection_name)

            # Index chunks
            for i, chunk in enumerate(chunks):
                embedding = get_embedding(chunk)

                collection.add(
                    documents=[chunk],
                    embeddings=[embedding],
                    ids=[f"chunk_{i}"]
                )

            #Save to session state
            st.session_state.current_file = upload_file.name
            st.session_state.collection_name = collection_name
            st.session_state.num_chunks = len(chunks)
            # Reset chat history
            st.session_state.messages = []
            st.session_state.chat_history = []

        st.success(f"✅ Index {len(chunks)} chunks from {len(reader.pages)} pages")


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages=[]
if "chat_history" not in st.session_state:
    st.session_state.chat_history=[]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == 'assistant' and "sources" in message:
            with st.expander("📄 Sources Used", expanded=False):
                for i, source in enumerate(message["sources"]):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.text(source[:500]+ "..." if len(source) > 500 else source)
                    if i < len(message["sources"]) - 1:
                        st.divider()

# Chat input
if upload_file and "collection_name" in st.session_state:
    if prompt := st.chat_input("Ask a question about the document..."):
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"):
            st.markdown(prompt)


        # Get collection
        collection = chroma_client.get_collection(st.session_state.collection_name)

        # Embed query
        query_emb = get_embedding(prompt)

        # Search for relevant chunks
        results= collection.query(
            query_embeddings=[query_emb],
            n_results=3
        )
        context="\n\n".join(results['documents'][0])

        # System instruction with context
        system_instruction= f"""You are a helpful assistant answering questions about document.
        Answer based ONLY on the context below. If the answer isn't in the context, say "I couldn't find the document."
        
        Document Context:
        {context}"""

        # Add current user message to chat history
        st.session_state.chat_history.append(
            types.Content(
                role='user',
                parts=[types.Part(text=prompt)]
            )
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Generate response
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=st.session_state.chat_history,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction
                    )
                )
                answer=response.text

                # Get token usage from response
                if hasattr(response, 'usage_metadata') and response.usage_metadata:
                    st.session_state.total_input_tokens += response.usage_metadata.prompt_token_count
                    st.session_state.total_output_tokens += response.usage_metadata.candidates_token_count

                st.markdown(answer)


        # Add assistant response to chat history for LLM
        st.session_state.chat_history.append(
            types.Content(
                role="model",
                parts=[types.Part(text=answer)]
            )
        )

        # Add assistant message to UI with sources
        st.session_state.messages.append({
            "role":"assistant",
            "content": answer,
            "sources": results["documents"][0]
        })

        # Keep only last 10 exchanges in chat history to manage context window
        if len(st.session_state.chat_history)>20:
            st.session_state.chat_history = st.session_state.chat_history[-20:]

        st.rerun()
        
elif not upload_file:
    st.info("👆 Upload a PDF document to get started")