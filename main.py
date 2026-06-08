import requests
from fastapi import FastAPI,UploadFile, File
from tavily import TavilyClient
from bs4 import BeautifulSoup
from pypdf import PdfReader
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


app = FastAPI()


# 🧠 EMBEDDING MODEL
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize Tavily client with API key
tavily_client = TavilyClient(api_key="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")


# -----------------------------
# 🔎 WEB SEARCH (TAVILY API)
# -----------------------------
@app.post("/web-search")
def web_search(query: str):
    try:
        # Call Tavily search
        response = tavily_client.search(
            query=query,
            search_depth="advanced",
            max_results=5
        )

        # Extract and format results
        results = []

        for item in response.get("results", []):
            results.append({
                "title": item.get("title"),
                "url": item.get("url"),
                "content": item.get("content")
            })

        return {
            "query": query,
            "results": results
        }

    except Exception as e:
        return {
            "error": str(e)
        }
    


# =========================================================
# 🌐 TAB 2: WEBSITE READER AGENT
# =========================================================
@app.post("/read-website")
def read_website(url: str):

    try:
        # Step 1: Validate URL
        if not url.startswith("http"):
            return {"error": "Invalid URL"}

        # Step 2: Fetch website
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        # Step 3: Parse HTML
        soup = BeautifulSoup(response.text, "html.parser")

        # Step 4: Remove noise
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
            tag.decompose()

        # Step 5: Extract text
        text = soup.get_text(separator=" ")

        # Step 6: Clean text
        clean_text = " ".join(text.split())

        return {
            "tool": "website_reader",
            "url": url,
            "content": clean_text[:3000]
        }

    except Exception as e:
        return {"error": str(e)}
    



# -----------------------------
# 📄 PDF READER (SIMPLE VERSION)
# -----------------------------
@app.post("/upload-pdf")
def upload_pdf(file: UploadFile):

    # Step 1: Save file locally
    file_path = file.filename

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Step 2: Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Step 3: Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    # Step 4: Store in Chroma DB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    return {
        "msg": "PDF processed successfully",
        "total_chunks": len(chunks)
    }


@app.post("/ask-pdf")
def ask_pdf(question: str):

    # Load stored DB
    db = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    # Search relevant chunks
    results = db.similarity_search(question, k=3)

    # Combine results
    answer = "\n".join([doc.page_content for doc in results])

    return {
        "question": question,
        "answer": answer
    }