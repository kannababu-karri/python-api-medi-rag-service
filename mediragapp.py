from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import RetrievalQA
from collections import defaultdict
from dotenv import load_dotenv
from typing import List
import tempfile
import os
import logging

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from pdf2image import convert_from_path
from pydantic import BaseModel
import pytesseract

# Windows local start
#POPPLER_PATH = os.getenv("POPPLER_PATH")
#POPPLER_PATH = r"C:\poppler-23.11.0\Library\bin"
# full path to tesseract.exe
#TESSERACT_PATH  = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
#pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
# Windows local end

# AWS EC2 instance start
#import shutil
POPPLER_PATH = "/usr/bin"
TESSERACT_PATH = "/usr/local/bin/tesseract"
# Assign to pytesseract
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
# Check if they exist
if not os.path.exists(POPPLER_PATH):
    raise Exception(f"Poppler not found at {POPPLER_PATH}")
if not os.path.exists(TESSERACT_PATH):
    raise Exception(f"Tesseract not found at {TESSERACT_PATH}")
# AWS EC2 instance end

load_dotenv()

log_dir = "/opt/apps/ai-medi-rag-service/logs"
os.makedirs(log_dir, exist_ok=True)

# Set API keys
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.makedirs("db", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

logging.basicConfig(
    filename=os.path.join(log_dir, "python-aimedirag-api.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logging.info("AI Medi-Rag API service started")
logging.info(POPPLER_PATH)

app = FastAPI(title="RAG Chatbot with File Upload")

# Initialize embeddings & Chroma
embeddings = OpenAIEmbeddings()
db = Chroma(persist_directory="db", embedding_function=embeddings)

# Create a retriever & QA chain
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

@app.get("/health")
def health():
    return {"status": "Medi-Rag API Service is UP"}

@app.get("/test-medirag", response_class=HTMLResponse)
def home():
    return """
    <html>
    <body>
        <h2>Upload Files for RAG</h2>
        <form action="/upload-medirag" enctype="multipart/form-data" method="post">
        <input type="file" name="files" multiple>
        <input type="submit">
        </form>
        <h2>Ask a question</h2>
        <form action="/ask-medireg-question" method="post">
        <input type="text" name="query" size="50">
        <input type="submit">
        </form>
    </body>
    </html>
    """

@app.post("/upload-medirag")
async def upload_files(files: List[UploadFile] = File(...)):
    try:
        all_docs = []
        for file in files:
            logging.info(f"Reading file: {file.filename}")
            content = await file.read()
            if not content:
                raise HTTPException(
                    status_code=400,
                    detail=f"{file.filename} is empty"
                )
            # ----------------------------
            # Save to temp file (NOT uploads folder)
            # ----------------------------
            suffix = os.path.splitext(file.filename)[1]
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as tmp:
                tmp.write(content)
                temp_path = tmp.name

            try:
                # ----------------------------
                # PDF
                # ----------------------------
                if file.filename.lower().endswith(".pdf"):
                    loader = PyPDFLoader(temp_path)
                    docs = loader.load()

                    # If loader returns empty → OCR
                    if not docs or all(len(d.page_content.strip()) < 20 for d in docs):
                        logging.info("No text found in PDF. Using OCR...")
                        docs = load_pdf_with_ocr(temp_path, file.filename)

                    if not docs:
                        raise ValueError("No text extracted from PDF")
                    # Add filename + page
                    for d in docs:
                        d.metadata["source_file"] = file.filename
                        d.metadata["page"] = d.metadata.get("page", 1)
                    all_docs.extend(docs)
                # ----------------------------
                # Text file
                # ----------------------------
                else:
                    text = content.decode("utf-8", errors="ignore")
                    if len(text.strip()) < 20:
                        raise ValueError("Text file has no content")
                    doc = Document(
                        page_content=text,
                        metadata={
                            "source_file": file.filename,
                            "page": 1
                        }
                    )
                    all_docs.append(doc)
            finally:
                # Always cleanup temp file
                os.remove(temp_path)
        # ----------------------------
        # Check if documents exist
        # ----------------------------
        if not all_docs:
            raise HTTPException(
                status_code=400,
                detail="No valid documents extracted"
            )
        # ----------------------------
        # Split
        # ----------------------------
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        chunks = splitter.split_documents(all_docs)
        logging.info(f"Total chunks created: {len(chunks)}")
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Document splitting failed"
            )
        # ----------------------------
        # Store in Chroma
        # ----------------------------
        embeddings = OpenAIEmbeddings()

        db = Chroma(
            persist_directory="db",
            embedding_function=embeddings
        )
        db.add_documents(chunks)
        db.persist()
        return {
            "message": f"{len(files)} files uploaded and indexed",
            "total_chunks": len(chunks)
        }
    except HTTPException:
        raise
    except Exception as e:
        logging.exception("Server error")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

class QueryRequest(BaseModel):
    query: str

@app.post("/ask-medireg-question")
async def ask_question(req: QueryRequest):
    logging.info("AI Medi-Rag API service ask_question started")
    try:
        query = req.query
        result = qa_chain({"query": query})  # your RAG chain
        answer = result.get("result", "No results found.")
        sources = []

        logging.info("for started")
        for doc in result.get("source_documents", []):
            meta = doc.metadata or {}
            file = (
                    meta.get("source_file")
                    or meta.get("source")
                    or meta.get("filename")
                    or "Sources not found."
            )
            file = file.split("/")[-1]  # remove path
            sources.append(file)

        logging.info(f"Answer: {answer}")
        logging.info(f"Sources found: {sources}")

        return {
            "answer": answer,
            "sources": sources  # List[str]
        }

    except HTTPException:
        raise

    except Exception as e:
        logging.exception("Server error: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )

@app.get("/medirag-all-docs")
def get_all_docs():
    logging.info("AI Medi-Rag API service get_all_docs started")
    try:
        data = db.get()
        grouped = defaultdict(list)
        logging.info("AI Medi-Rag API service for started")
        for i in range(len(data["documents"])):
            meta = data["metadatas"][i] or {}

            file_name = meta.get("source_file", "Unknown")
            grouped[file_name].append({
                "id": data["ids"][i],
                "content_preview": data["documents"][i][:300],
                "page": meta.get("page", 0)
            })

        logging.info("AI Medi-Rag API service for ended")
        result = []
        logging.info("AI Medi-Rag API service file_name for started")
        for file_name, pages in grouped.items():
            result.append({
                "file_name": file_name,
                "total_pages": len(pages),
                "pages": pages
            })

        logging.info("AI Medi-Rag API service file_name for ended")
        return {
            "total_files": len(result),
            "documents": result
        }
    except HTTPException:
        raise

    except Exception as e:
        logging.exception("Server error: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )

def load_pdf_with_ocr(file_path, filename):
    docs = []
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")
    images = convert_from_path(file_path, poppler_path=POPPLER_PATH)
    for i, image in enumerate(images):
        text = pytesseract.image_to_string(image)
        if text.strip():
            doc = Document(
                page_content=text,
                metadata={
                    "source_file": filename,
                    "page": i + 1
                }
            )
            docs.append(doc)
    return docs
