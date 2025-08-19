import os
import io
import re
import json
import time
import pickle
import tempfile
from typing import List, Dict, Any, Tuple

import streamlit as st

# Google Drive / Auth
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

# Document parsing
from pypdf import PdfReader
import docx

# Vector store & embeddings
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np

# Optional LLM (OpenAI)
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# -----------------------------
# Config
# -----------------------------
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
INDEX_DIR = "./gdrive_index"
COLLECTION_NAME = "drive_chunks"
SUPPORTED_MIMES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
}

@st.cache_resource(show_spinner=False)
def get_embedder():
    # Light, fast, good quality
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return model

@st.cache_resource(show_spinner=False)
def get_vector_client():
    client = chromadb.PersistentClient(path=INDEX_DIR, settings=Settings(allow_reset=False))
    return client

# -----------------------------
# Google Drive Auth & Access
# -----------------------------

def _write_temp_credentials_from_secrets() -> str:
    """If credentials are in st.secrets, write them to a temp file and return its path."""
    creds_json_str = st.secrets.get("gdrive", {}).get("credentials_json") if hasattr(st, "secrets") else None
    if not creds_json_str:
        return ""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix="_credentials.json")
    tmp.write(creds_json_str.encode("utf-8"))
    tmp.flush()
    tmp.close()
    return tmp.name

@st.cache_resource(show_spinner=False)
def get_drive_service() -> Any:
    """Authenticate the user and return a Drive API service object."""
    creds = None
    token_path = os.path.join(os.getcwd(), "token.pickle")

    # Load existing token
    if os.path.exists(token_path):
        with open(token_path, "rb") as token:
            creds = pickle.load(token)

    # Find credentials.json: prefer secrets, else local file
    creds_file = _write_temp_credentials_from_secrets()
    if not creds_file:
        default_path = os.path.join(os.getcwd(), "credentials.json")
        if os.path.exists(default_path):
            creds_file = default_path

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not creds_file or not os.path.exists(creds_file):
                st.stop()
            flow = InstalledAppFlow.from_client_secrets_file(creds_file, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_path, "wb") as token:
            pickle.dump(creds, token)

    service = build("drive", "v3", credentials=creds)
    return service

# -----------------------------
# Drive Helpers
# -----------------------------

def parse_folder_id_from_url(url_or_id: str) -> str:
    # Accepts a folder URL or raw folder ID
    m = re.search(r"/folders/([a-zA-Z0-9_-]+)", url_or_id)
    return m.group(1) if m else url_or_id.strip()


def list_supported_files(service, folder_id: str) -> List[Dict[str, Any]]:
    """List supported files (pdf, docx, txt) in a folder (non-recursive for simplicity)."""
    q = (
        f"'{folder_id}' in parents and ("
        + " or ".join([f"mimeType='{m}'" for m in SUPPORTED_MIMES.keys()])
        + ") and trashed=false"
    )
    fields = "files(id, name, mimeType, webViewLink)"
    results = service.files().list(q=q, pageSize=1000, fields=fields).execute()
    return results.get("files", [])


def download_file_bytes(service, file_id: str) -> bytes:
    req = service.files().get_media(fileId=file_id)
    fh = io.BytesIO()
    downloader = MediaIoBaseDownload(fh, req)
    done = False
    while not done:
        status, done = downloader.next_chunk()
    fh.seek(0)
    return fh.read()

# -----------------------------
# Parsing & Chunking
# -----------------------------

def extract_pdf_chunks(file_bytes: bytes, file_meta: Dict[str, Any], max_chars_per_chunk: int = 1200) -> List[Dict[str, Any]]:
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # chunk within page to preserve page reference
        for start in range(0, len(text), max_chars_per_chunk):
            part = text[start : start + max_chars_per_chunk]
            if part.strip():
                chunks.append({
                    "text": part,
                    "metadata": {
                        **file_meta,
                        "page": i,
                        "section": f"page {i}",
                    },
                })
    return chunks


def extract_docx_chunks(file_bytes: bytes, file_meta: Dict[str, Any], max_chars_per_chunk: int = 1200) -> List[Dict[str, Any]]:
    fh = io.BytesIO(file_bytes)
    doc = docx.Document(fh)
    text = "\n".join(p.text for p in doc.paragraphs)
    chunks = []
    for i, start in enumerate(range(0, len(text), max_chars_per_chunk), start=1):
        part = text[start : start + max_chars_per_chunk]
        if part.strip():
            chunks.append({
                "text": part,
                "metadata": {**file_meta, "page": None, "section": f"section {i}"},
            })
    return chunks


def extract_txt_chunks(file_bytes: bytes, file_meta: Dict[str, Any], max_chars_per_chunk: int = 1200) -> List[Dict[str, Any]]:
    text = file_bytes.decode("utf-8", errors="ignore")
    chunks = []
    for i, start in enumerate(range(0, len(text), max_chars_per_chunk), start=1):
        part = text[start : start + max_chars_per_chunk]
        if part.strip():
            chunks.append({
                "text": part,
                "metadata": {**file_meta, "page": None, "section": f"section {i}"},
            })
    return chunks


PARSERS = {
    "application/pdf": extract_pdf_chunks,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": extract_docx_chunks,
    "text/plain": extract_txt_chunks,
}

# -----------------------------
# Indexing
# -----------------------------

def ensure_collection(client, embedder):
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    return collection


def embed_texts(embedder, texts: List[str]) -> List[List[float]]:
    vecs = embedder.encode(texts, normalize_embeddings=True)
    return vecs.tolist() if isinstance(vecs, np.ndarray) else vecs


def index_files(service, folder_id: str, rebuild: bool = False) -> Tuple[int, int]:
    embedder = get_embedder()
    client = get_vector_client()
    collection = ensure_collection(client, embedder)

    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    files = list_supported_files(service, folder_id)
    if not files:
        return (0, 0)

    total_files = 0
    total_chunks = 0

    for f in files:
        mime = f.get("mimeType")
        parser = PARSERS.get(mime)
        if not parser:
            continue
        try:
            content = download_file_bytes(service, f["id"])  # bytes
            meta_base = {
                "file_id": f["id"],
                "file_name": f.get("name", "(no name)"),
                "webViewLink": f.get("webViewLink"),
                "mimeType": mime,
            }
            chunks = parser(content, meta_base)

            if not chunks:
                continue

            ids = [f"{f['id']}::{i}" for i in range(len(chunks))]
            texts = [c["text"] for c in chunks]
            metadatas = [c["metadata"] for c in chunks]
            embeddings = embed_texts(embedder, texts)

            # Upsert into Chroma
            collection.upsert(documents=texts, metadatas=metadatas, ids=ids, embeddings=embeddings)

            total_files += 1
            total_chunks += len(chunks)
        except Exception as e:
            st.warning(f"Failed to index {f.get('name')}: {e}")

    return (total_files, total_chunks)

# -----------------------------
# Retrieval & Answering
# -----------------------------

def search_chunks(query: str, k: int = 5):
    embedder = get_embedder()
    client = get_vector_client()
    collection = ensure_collection(client, embedder)
    qvec = embed_texts(embedder, [query])[0]
    res = collection.query(query_embeddings=[qvec], n_results=k, include=["documents", "metadatas", "distances"])
    return res


def format_citations(res) -> List[Dict[str, Any]]:
    citations = []
    if not res or not res.get("ids"):
        return citations
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        file_name = meta.get("file_name")
        link = meta.get("webViewLink")
        page = meta.get("page")
        section = meta.get("section")
        score = 1 - float(dist) if dist is not None else None  # cosine similarity approx
        citations.append({
            "file_name": file_name,
            "link": link,
            "page": page,
            "section": section,
            "score": score,
            "snippet": doc[:400] + ("…" if len(doc) > 400 else ""),
        })
    return citations


def call_openai_answer(query: str, citations: List[Dict[str, Any]]) -> str:
    if not OPENAI_AVAILABLE:
        raise RuntimeError("OpenAI client not installed")
    api_key = os.getenv("OPENAI_API_KEY") or st.session_state.get("openai_api_key")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")

    client = OpenAI(api_key=api_key)

    # Build a grounded prompt
    context_blocks = []
    for i, c in enumerate(citations, start=1):
        loc = f"page {c['page']}" if c.get("page") else c.get("section") or "section"
        context_blocks.append(
            f"[Source {i}] File: {c['file_name']} ({loc})\nURL: {c['link']}\nExcerpt:\n{c['snippet']}\n"
        )

    system = (
        "You are a helpful assistant that ONLY answers using the provided sources. "
        "If the answer is not contained in the sources, say you don't know. "
        "Cite sources inline like [1], [2] matching the provided numbering."
    )

    user = (
        "Answer the user's question strictly from these sources.\n\n" +
        "\n\n".join(context_blocks) +
        f"\n\nUser question: {query}"
    )

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content.strip()

# -----------------------------
# UI
# -----------------------------

st.set_page_config(page_title="GDrive RAG Chatbot", page_icon="📎", layout="wide")

st.title("📎 Google Drive RAG Chatbot — with citations")
st.caption("Answers come only from your selected Drive folder. Citations include direct Drive links and page numbers (for PDFs).")

with st.sidebar:
    st.header("🔐 Authentication & Keys")
    st.write("Google Drive auth uses OAuth. Put `credentials.json` beside this app or in `st.secrets` as shown in the header comments.")

    openai_key_input = st.text_input("OpenAI API Key (optional)", type="password")
    if openai_key_input:
        st.session_state["openai_api_key"] = openai_key_input
        os.environ["OPENAI_API_KEY"] = openai_key_input

    st.divider()
    st.header("📁 Index Settings")
    folder_hint = "Folder URL like https://drive.google.com/drive/folders/… or a raw folder ID"
    folder_input = st.text_input("Google Drive Folder URL or ID", help=folder_hint)
    rebuild = st.checkbox("Rebuild index (clear & reindex)", value=False, help="Deletes the existing vector index before indexing.")
    index_btn = st.button("Index / Re-index Folder", type="primary")

    st.divider()
    st.caption("Index is stored in ./gdrive_index. Supported: PDF, DOCX, TXT.")

# Connect to Drive lazily
service = None

if index_btn:
    if not folder_input.strip():
        st.error("Please paste a Google Drive folder URL or ID in the sidebar.")
        st.stop()
    with st.spinner("Connecting to Google Drive… (a browser window may open)"):
        service = get_drive_service()
    folder_id = parse_folder_id_from_url(folder_input)
    with st.spinner("Indexing files from the folder…"):
        files_count, chunks_count = index_files(service, folder_id, rebuild=rebuild)
    st.success(f"Indexed {files_count} files with {chunks_count} chunks.")

# Chat UI
st.subheader("💬 Chat")
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask a question about the documents…")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching your Drive index…"):
            res = search_chunks(prompt, k=5)
            citations = format_citations(res)

        if not citations:
            st.warning("No results found in the index. Did you index the right folder?")
        else:
            # Try OpenAI if available
            answer = None
            if OPENAI_AVAILABLE and (os.getenv("OPENAI_API_KEY") or st.session_state.get("openai_api_key")):
                try:
                    answer = call_openai_answer(prompt, citations)
                except Exception as e:
                    st.info(f"LLM answer unavailable ({e}). Showing top snippets instead.")

            if answer:
                st.markdown(answer)
            else:
                st.markdown("**Top matching snippets (no LLM key set):**")
                for i, c in enumerate(citations, start=1):
                    loc = f"page {c['page']}" if c.get("page") else c.get("section")
                    st.markdown(f"**[{i}] {c['file_name']}** — {loc}")
                    st.write(c["snippet"])

            st.markdown("\n---\n**Sources**")
            for i, c in enumerate(citations, start=1):
                loc = f"(page {c['page']})" if c.get("page") else f"({c.get('section')})"
                link = c.get("link") or ""
                if link:
                    st.markdown(f"[{i}] [{c['file_name']} {loc}]({link})")
                else:
                    st.markdown(f"[{i}] {c['file_name']} {loc}")

            final_text = answer if answer else "\n".join([c["snippet"] for c in citations])
            st.session_state["messages"].append({"role": "assistant", "content": final_text})

# Footer help
with st.expander("❓ Setup Help / FAQ"):
    st.markdown(
        """
        **How do I put the credentials?**
        - Local: download your OAuth **credentials.json** and place it next to `app.py`.
        - Streamlit Cloud: put the JSON content into **`st.secrets`** under key `gdrive.credentials_json` (see header comment for example).

        **How do I get a folder ID?**  Open the folder in Drive and copy the URL part after `/folders/…`.

        **Why are some links not opening for other people?**  `webViewLink` respects Drive permissions.
        If you want broader access, share the file/folder in Drive appropriately.

        **Can I index subfolders?**  This demo lists only the files directly in the folder. You can extend `list_supported_files` to recurse.

        **How to add more file types?**  Add a parser in `PARSERS` with its MIME type and extraction function.
        """
    )
