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
import openai
from pdfminer.high_level import extract_text
from io import BytesIO
import re, json
from openai.types.chat import ChatCompletionUserMessageParam, ChatCompletionSystemMessageParam

# Windows local start
#POPPLER_PATH = os.getenv("POPPLER_PATH")
#POPPLER_PATH = r"C:\poppler-23.11.0\Library\bin"
# full path to tesseract.exe
#TESSERACT_PATH  = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
#pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
# Windows local end

# AWS EC2 instance start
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
openai.api_key = os.getenv("OPENAI_API_KEY")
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

##Start: Resume agents
class MatchResponse(BaseModel):
    match: bool
    reason: str
##End: Resume agents

##Start: Log agents
class LogResponse(BaseModel):
    severity: str
    affectedComponent: str
    rootCauses: List[str]
    solutions: List[str]
    fixCommands: List[str]
    confidenceScore: float
##End: Log agents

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

@app.post("/ai/match/resume", response_model=MatchResponse)
async def match_resume(
        resumeFile: UploadFile = File(...),
        jobDescription: str = Form(...)
):

    logging.info("AI Medi-Rag API service match_resume started")

    try:

        # Read file
        file_bytes = await resumeFile.read()

        # Convert PDF to text
        resume_text = extract_text(BytesIO(file_bytes))

        logging.info("Resume text extracted")

        prompt = f"""
You are an AI recruiter.

Step 1: Validate the job description.
If the job description is nonsense, random characters, or not a real job description,
return match=false with reason "Invalid job description".

Step 2: If the job description is valid, compare the resume and job.

Resume:
{resume_text}

Job Description:
{jobDescription}

Rules:
- If the job description is invalid or meaningless → match=false
- If skills align → match=true
- If skills do not align → match=false

Return ONLY valid JSON:

{{
 "match": true or false,
 "reason": "short explanation"
}}
"""
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                ChatCompletionSystemMessageParam(
                    role="system",
                    content="You are a DevOps AI assistant."
                ),
                ChatCompletionUserMessageParam(
                    role="user",
                    content=prompt
                )
            ],
            temperature=0.1
        )

        result = response.choices[0].message.content
        logging.info("match_resume result: %s", result)

        # Extract JSON safely
        match = re.search(r'\{.*\}', result, re.S)
        if match:
            return json.loads(match.group())
        else:
            raise ValueError("In resume file no JSON found in LLM response.")

    except Exception as e:
        logging.exception("Server error on resume agent: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Internal server error on resume agent"
        )

@app.post("/ai/log/analyze", response_model=LogResponse)
async def analyze_logs(
        logFile: UploadFile = File(...)
):
    logging.info("AI Medi-Rag API service analyze_logs start")

    try:
        # Read file
        file_bytes = await logFile.read()

        # Detect file type
        if logFile.filename.endswith(".pdf"):
            log_text = extract_text(BytesIO(file_bytes))

        elif logFile.filename.endswith(".log") or logFile.filename.endswith(".txt"):
            log_text = file_bytes.decode("utf-8", errors="ignore")

        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type"
            )

        logging.info("Log text extracted")

        prompt = f"""
You are a senior DevOps AI assistant.

Analyze the following system logs and identify operational issues.

Logs:
{log_text}

Return JSON only in this format:

{{
 "severity": "LOW | MEDIUM | HIGH | CRITICAL",
 "affectedComponent": "Spring Boot | Database | Kubernetes | Docker | Network | Unknown",
 "rootCauses": ["cause1","cause2"],
 "solutions": ["solution1","solution2"],
 "fixCommands": ["command1","command2"],
 "confidenceScore": 0.0-1.0
}}

Rules:
- Identify all possible root causes
- Suggest real DevOps solutions
- Provide terminal commands if applicable
- Return valid JSON only
"""

        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                ChatCompletionSystemMessageParam(
                    role="system",
                    content="You are an expert DevOps troubleshooting assistant."
                ),
                ChatCompletionUserMessageParam(
                    role="user",
                    content=prompt
                )
            ],
            temperature=0.1
        )

        result = response.choices[0].message.content
        logging.info("log analyze result: %s", result)

        # Extract JSON safely
        match = re.search(r'\{.*\}', result, re.S)
        return json.loads(match.group())

    except Exception as e:
        logging.exception("Server error on log agent: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Internal server error on processing logs agent"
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



