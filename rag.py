import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# Load variables from .env into os.environ before initializing OpenAI clients
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Page Config ---
st.set_page_config(page_title="Multi-PDF RAG Assistant", layout="wide")
st.title("📚 Multi-PDF RAG Assistant (FAISS + OpenAI)")
st.markdown(
    "Upload your PDFs, index them into a single FAISS vector database, and ask questions. "
    "Every answer includes exact file names and page numbers for verification."
)

# --- Check API Key from .env ---
api_key = os.getenv("OPENAI_API_KEY")

# --- Sidebar: Status & File Upload ---
with st.sidebar:
    st.header("1. API Key Status")
    if api_key:
        st.success("OpenAI API key loaded from .env")
    else:
        st.error(
            "OPENAI_API_KEY not found! Please add it to your `.env` file "
            "and restart the app."
        )

    st.header("2. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs (select 3 or more)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    process_btn = st.button("Process & Index Documents", type="primary")


def process_pdfs(files):
    """Loads PDFs, preserves filename/page metadata, chunks, and embeds into FAISS."""
    all_docs = []

    with tempfile.TemporaryDirectory() as temp_dir:
        for uploaded_file in files:
            temp_path = os.path.join(temp_dir, uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(temp_path)
            pages = loader.load()

            # Preserve clean filename and 1-indexed page numbers in metadata
            for page in pages:
                page.metadata["source"] = uploaded_file.name
                page.metadata["page"] = page.metadata.get("page", 0) + 1

            all_docs.extend(pages)

    # Split documents while keeping metadata attached to every chunk
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(all_docs)

    # Embed and store all chunks in one in-memory FAISS vector store
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key,
    )
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )
    return vectorstore, len(chunks)


def format_docs_with_sources(docs):
    """Formats retrieved chunks with explicit source tags for the LLM."""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown file")
        page = doc.metadata.get("page", "Unknown page")
        formatted.append(f"\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


# --- Indexing Trigger ---
if process_btn:
    if not api_key:
        st.sidebar.error("Missing OPENAI_API_KEY in your .env file.")
    elif not uploaded_files:
        st.sidebar.error("Please upload at least one PDF file.")
    else:
        with st.spinner("Chunking, embedding, and building FAISS vector database..."):
            try:
                vectorstore, num_chunks = process_pdfs(uploaded_files)
                st.session_state["vectorstore"] = vectorstore
                st.session_state["indexed_files"] = [f.name for f in uploaded_files]
                st.sidebar.success(
                    f"Indexed {len(uploaded_files)} files ({num_chunks} chunks)!"
                )
            except Exception as e:
                st.sidebar.error(f"Error processing files: {e}")

# Show currently indexed files
if "indexed_files" in st.session_state:
    st.sidebar.markdown("**Indexed Files:**")
    for fname in st.session_state["indexed_files"]:
        st.sidebar.caption(f"• {fname}")

# --- Chat Interface ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("View Retrieved Sources"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"**{i}. {src['source']} — Page {src['page']}**\n\n"
                        f"> {src['snippet']}..."
                    )

# Handle new user question
if prompt := st.chat_input("Ask a question across your PDFs..."):
    if "vectorstore" not in st.session_state:
        st.warning("Please upload and process your PDFs in the sidebar first.")
        st.stop()
    if not api_key:
        st.warning("OPENAI_API_KEY is missing from your .env file.")
        st.stop()

    # Display user message
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve top 6 relevant chunks across all uploaded PDFs
    retriever = st.session_state["vectorstore"].as_retriever(
        search_type="similarity",
        search_kwargs={"k": 6},
    )
    retrieved_docs = retriever.invoke(prompt)

    # Citation-enforcing prompt
    system_template = (
        "You are a precise research assistant. Answer the user's question using ONLY "
        "the provided context excerpts from multiple PDF documents. "
        "If the answer is not in the context, say that you don't know.\n\n"
        "RULES FOR CITATIONS:\n"
        "1. Every factual claim or detail must be cited inline using the exact format: "
        "(Source: <filename>, Page <number>).\n"
        "2. If information comes from multiple documents, synthesize it and cite each source.\n\n"
        "Context:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_template),
        ("human", "{question}"),
    ])

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key,
    )

    chain = (
        {
            "context": lambda _: format_docs_with_sources(retrieved_docs),
            "question": RunnablePassthrough(),
        }
        | qa_prompt
        | llm
        | StrOutputParser()
    )

    # Generate and display response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating cited answer..."):
            answer = chain.invoke(prompt)
            st.markdown(answer)

            # Deduplicate sources for the expandable verification box
            sources_list = []
            seen = set()
            for doc in retrieved_docs:
                src_name = doc.metadata.get("source", "Unknown")
                page_num = doc.metadata.get("page", "?")
                key = (src_name, page_num)
                if key not in seen:
                    seen.add(key)
                    sources_list.append({
                        "source": src_name,
                        "page": page_num,
                        "snippet": doc.page_content[:250].replace("\n", " "),
                    })

            with st.expander("View Retrieved Sources"):
                for i, src in enumerate(sources_list, 1):
                    st.markdown(
                        f"**{i}. {src['source']} — Page {src['page']}**\n\n"
                        f"> {src['snippet']}..."
                    )

    # Save assistant message and sources to history
    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "sources": sources_list,
    })