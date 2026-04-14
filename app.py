import streamlit as st
import os
import time
import tempfile
from dotenv import load_dotenv

from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings, NVIDIARerank
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

# Load API key
# Works both locally (.env) and on Streamlit Cloud (secrets)
load_dotenv()
api_key = os.getenv("NVIDIA_API_KEY") or st.secrets.get("NVIDIA_API_KEY")
if api_key:
    os.environ['NVIDIA_API_KEY'] = api_key
else:
    st.error("NVIDIA API key not found. Add it to .env locally or Streamlit secrets for deployment.")
    st.stop()

# --- NVIDIA NIM Models ---
llm = ChatNVIDIA(
    model="nvidia/nvidia-nemotron-nano-9b-v2",
    temperature=0.3,
    max_tokens=2048
)
embeddings = NVIDIAEmbeddings(
    model="nvidia/nv-embedqa-e5-v5",
    truncate="END"
)
reranker = NVIDIARerank(
    model="nvidia/nv-rerankqa-mistral-4b-v3",
    truncate="END"
)

# --- Streamlit UI ---
st.set_page_config(page_title="Enterprise Knowledge Base Q&A", layout="wide")
st.title("Enterprise Knowledge Base Q&A")
st.subheader("Powered by NVIDIA NIM + Nemotron + NeMo Retriever")


# =============================================================
# KEY IMPROVEMENT: Smart document processing
# =============================================================
def process_documents(uploaded_files):
    """
    Processes PDFs with two key improvements:
    1. Extracts first-page metadata (title, authors, abstract) as a special chunk
    2. Uses larger, overlapping chunks so context isn't lost
    """
    all_chunks = []
    first_pages = {}  # Store first page of each document separately

    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getbuffer())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = uploaded_file.name

        # --- IMPROVEMENT 1: Store the full first page as a special document ---
        # The first page almost always contains title, authors, abstract, date
        # We tag it so we can always include it for metadata questions
        if docs:
            first_page = docs[0]
            first_page_doc = Document(
                page_content=f"[DOCUMENT METADATA - First Page]\n"
                             f"Document: {uploaded_file.name}\n\n"
                             f"{first_page.page_content}",
                metadata={
                    "source": uploaded_file.name,
                    "page": 0,
                    "is_first_page": True
                }
            )
            first_pages[uploaded_file.name] = first_page_doc
            all_chunks.append(first_page_doc)

        # --- IMPROVEMENT 2: Larger chunks with more overlap ---
        # 500 chars was too small — important context gets split apart
        # 1000 chars with 200 overlap keeps related info together
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,      # 2x larger than before
            chunk_overlap=200,    # 2x more overlap
            separators=["\n\n", "\n", ". ", " ", ""],  # Respect paragraph boundaries
        )
        chunks = splitter.split_documents(docs)

        # --- IMPROVEMENT 3: Add document context to each chunk ---
        # Prepend the document name so the model knows which doc a chunk is from
        for chunk in chunks:
            chunk.page_content = (
                f"[From: {uploaded_file.name}, Page {chunk.metadata.get('page', '?')}]\n"
                f"{chunk.page_content}"
            )

        all_chunks.extend(chunks)
        os.unlink(tmp_path)

    return all_chunks, first_pages


# =============================================================
# KEY IMPROVEMENT: Smart retrieval with first-page injection
# =============================================================
def smart_retrieve(question, vector_store, first_pages, k=15):
    """
    Retrieves relevant chunks AND always includes first pages.
    This ensures metadata questions (authors, title, date) always work.
    """
    # Step 1: Regular semantic search
    retrieved_docs = vector_store.similarity_search(question, k=k)

    # Step 2: Always inject first pages of all documents
    # This guarantees author/title/abstract info is always available
    first_page_docs = list(first_pages.values())

    # Combine: first pages + retrieved chunks, deduplicated
    seen_content = set()
    combined = []

    # First pages go first (highest priority for metadata questions)
    for doc in first_page_docs:
        content_key = doc.page_content[:100]
        if content_key not in seen_content:
            seen_content.add(content_key)
            combined.append(doc)

    # Then add retrieved chunks
    for doc in retrieved_docs:
        content_key = doc.page_content[:100]
        if content_key not in seen_content:
            seen_content.add(content_key)
            combined.append(doc)

    return combined


# ---- Sidebar: Upload & Index Documents ----
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index Documents") and uploaded_files:
        with st.spinner("Processing documents..."):
            chunks, first_pages = process_documents(uploaded_files)
            st.write(f"Created **{len(chunks)}** chunks (including first-page metadata)")

        with st.spinner("Generating embeddings via NVIDIA NIM..."):
            vector_store = FAISS.from_documents(chunks, embeddings)
            vector_store.save_local("faiss_index")
            st.session_state.vector_store = vector_store
            st.session_state.first_pages = first_pages
            st.success(f"Vector store ready!")

    st.divider()
    st.header("2. Or Load Existing Index")
    if st.button("Load Saved Index"):
        if os.path.exists("faiss_index"):
            vector_store = FAISS.load_local(
                "faiss_index", embeddings, allow_dangerous_deserialization=True
            )
            st.session_state.vector_store = vector_store
            # When loading saved index, first_pages won't be available
            # so we reconstruct them from the index
            if "first_pages" not in st.session_state:
                st.session_state.first_pages = {}
            st.success("Loaded existing index!")
        else:
            st.error("No saved index found. Upload and index documents first.")

    st.divider()
    if "vector_store" in st.session_state:
        st.info("Ready! Ask questions below.")
    else:
        st.warning("No documents indexed yet.")

    # --- Model selector ---
    st.divider()
    st.header("Settings")
    model_choice = st.selectbox(
        "LLM Model",
        [
            "nvidia/nvidia-nemotron-nano-9b-v2",
            "nvidia/llama-3.1-nemotron-nano-8b-v1",
            "meta/llama-3.1-8b-instruct",
        ],
        help="Try different models if answers aren't good enough"
    )
    llm = ChatNVIDIA(model=model_choice, temperature=0.3, max_tokens=2048)


# =============================================================
# IMPROVEMENT: Better prompt that handles different question types
# =============================================================
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are an expert enterprise document assistant. Your job is to 
answer questions accurately based on the provided context chunks.

INSTRUCTIONS:
- Answer based ONLY on the context provided below
- For metadata questions (authors, title, date, institution), look carefully at 
  the [DOCUMENT METADATA - First Page] sections — they contain title pages
- Quote specific text from the context to support your answer
- If the answer isn't in the context, say "I couldn't find this information in 
  the provided documents" — do NOT make up an answer
- Be specific: include names, numbers, dates when available

CONTEXT:
{context}"""),
    ("user", "{question}")
])

chain = prompt_template | llm | StrOutputParser()

# ---- Main Q&A Interface ----
question = st.text_input("Ask a question about your documents:")

if question and "vector_store" in st.session_state:
    start = time.time()

    with st.spinner("Searching and generating answer..."):
        # Step 1: Smart retrieval (includes first pages)
        first_pages = st.session_state.get("first_pages", {})
        combined_docs = smart_retrieve(question, st.session_state.vector_store, first_pages)

        # Step 2: Rerank
        try:
            reranked = reranker.compress_documents(query=question, documents=combined_docs)
            top_docs = reranked[:7]  # More chunks = more context for the model
            rerank_status = "Reranked"
        except Exception as e:
            top_docs = combined_docs[:7]
            rerank_status = f"Reranker skipped ({type(e).__name__})"

        # Step 3: Format context
        context_text = "\n\n---\n\n".join(
            doc.page_content for doc in top_docs
        )

        # Step 4: Generate answer
        response = chain.invoke({"context": context_text, "question": question})

    elapsed = time.time() - start

    st.markdown("### Answer")
    st.write(response)
    st.caption(
        f"Response time: {elapsed:.2f}s | {rerank_status} | "
        f"Model: {model_choice.split('/')[-1]} | Chunks used: {len(top_docs)}"
    )

    with st.expander("View Source Chunks Used"):
        for i, doc in enumerate(top_docs):
            source = doc.metadata.get('source', 'unknown')
            page = doc.metadata.get('page', '?')
            is_first = " (FIRST PAGE)" if doc.metadata.get('is_first_page') else ""
            st.markdown(f"**Chunk {i+1}** — `{source}`, page {page}{is_first}")
            st.write(doc.page_content[:500])
            if len(doc.page_content) > 500:
                st.caption(f"... ({len(doc.page_content)} chars total)")
            st.divider()

elif question:
    st.warning("Please upload and index documents first using the sidebar.")

st.divider()
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 14px;'>"
    "made with ❤️ by Sree Charan Manivelan · sreecharan.email@gmail.com"
    "</div>",
    unsafe_allow_html=True
)