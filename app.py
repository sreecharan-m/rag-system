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
load_dotenv()
os.environ['NVIDIA_API_KEY'] = os.getenv("NVIDIA_API_KEY")

# --- NVIDIA NIM Models (all running on NVIDIA's cloud, free) ---
llm = ChatNVIDIA(
    model="nvidia/nvidia-nemotron-nano-9b-v2",
    temperature=0.3,
    max_tokens=1024
)
embeddings = NVIDIAEmbeddings(
    model="nvidia/nv-embedqa-e5-v5",
    truncate="END"
)
reranker = NVIDIARerank(
    model="nvidia/nv-rerankqa-mistral-4b-v3",  # FIXED: updated model name
    truncate="END"
)

# --- Streamlit UI ---
st.set_page_config(page_title="Enterprise Knowledge Base Q&A", layout="wide")
st.title("Enterprise Knowledge Base Q&A")
st.subheader("Powered by NVIDIA NIM + Nemotron + NeMo Retriever")

# ---- Sidebar: Upload & Index Documents ----
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if st.button("Index Documents") and uploaded_files:
        all_docs = []

        with st.spinner("Reading PDFs..."):
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name

                loader = PyPDFLoader(tmp_path)
                docs = loader.load()

                for doc in docs:
                    doc.metadata["source"] = uploaded_file.name

                all_docs.extend(docs)
                os.unlink(tmp_path)

            st.write(f"Loaded **{len(all_docs)}** pages from {len(uploaded_files)} file(s)")

        with st.spinner("Chunking documents..."):
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
            chunks = splitter.split_documents(all_docs)
            st.write(f"Created **{len(chunks)}** chunks")

        with st.spinner("Generating embeddings via NVIDIA NIM..."):
            vector_store = FAISS.from_documents(chunks, embeddings)
            vector_store.save_local("faiss_index")
            st.session_state.vector_store = vector_store
            st.success(f"Vector store ready with {len(chunks)} chunks!")

    st.divider()
    st.header("2. Or Load Existing Index")
    if st.button("Load Saved Index"):
        if os.path.exists("faiss_index"):
            vector_store = FAISS.load_local(
                "faiss_index", embeddings, allow_dangerous_deserialization=True
            )
            st.session_state.vector_store = vector_store
            st.success("Loaded existing index!")
        else:
            st.error("No saved index found. Upload and index documents first.")

    st.divider()
    if "vector_store" in st.session_state:
        st.info("Vector store is loaded. Ask questions below!")
    else:
        st.warning("No documents indexed yet.")

# ---- Prompt Template ----
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are an expert enterprise assistant. Answer the question 
accurately based ONLY on the provided context. If the context doesn't contain 
enough information, say so clearly. Cite which parts of the context you used.

Context:
{context}"""),
    ("user", "{question}")
])

# ---- Build the chain using LCEL ----
chain = prompt_template | llm | StrOutputParser()

# ---- Main Q&A Interface ----
question = st.text_input("Ask a question about your documents:")

if question and "vector_store" in st.session_state:
    start = time.time()

    with st.spinner("Searching and generating answer..."):
        # Step 1: Retrieve relevant chunks
        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 10})
        retrieved_docs = retriever.invoke(question)

        # Step 2: Rerank for better relevance (with graceful fallback)
        try:
            reranked = reranker.compress_documents(query=question, documents=retrieved_docs)
            top_docs = reranked[:5]
            rerank_status = "Reranked"
        except Exception as e:
            # If reranker fails, just use the top 5 from FAISS directly
            top_docs = retrieved_docs[:5]
            rerank_status = f"Reranker skipped ({type(e).__name__})"

        # Step 3: Format context from top docs
        context_text = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in top_docs
        )

        # Step 4: Generate answer with Nemotron
        response = chain.invoke({"context": context_text, "question": question})

    elapsed = time.time() - start

    st.markdown("### Answer")
    st.write(response)
    st.caption(f"Response time: {elapsed:.2f}s | Retrieval: {rerank_status} | Chunks used: {len(top_docs)}")

    with st.expander("View Source Chunks Used"):
        for i, doc in enumerate(top_docs):
            source = doc.metadata.get('source', 'unknown')
            page = doc.metadata.get('page', '?')
            st.markdown(f"**Chunk {i+1}** — `{source}`, page {page}")
            st.write(doc.page_content)
            st.divider()

elif question:
    st.warning("Please upload and index documents first using the sidebar.")