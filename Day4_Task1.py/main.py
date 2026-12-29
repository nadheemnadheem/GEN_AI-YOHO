import os
import uuid
import fitz
import chromadb


from docx import Document
from fastapi import FastAPI, UploadFile, File, HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


app = FastAPI()


os.makedirs("uploads", exist_ok=True)
os.makedirs("chroma_db", exist_ok=True)


client = chromadb.PersistentClient(path="./chroma_db")


collection = client.get_or_create_collection(name="documents")


model = SentenceTransformer("all-MiniLM-L6-v2")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


documents = {}




def extract_text(file_path, extension):
    pages = []


    if extension == ".pdf":
        pdf = fitz.open(file_path)


        for page_number, page in enumerate(pdf):
            pages.append({
                "text": page.get_text(),
                "page": page_number + 1
            })


        pdf.close()


    elif extension == ".docx":
        doc = Document(file_path)


        text = "\n".join(
            paragraph.text for paragraph in doc.paragraphs
        )


        pages.append({
            "text": text,
            "page": 1
        })


    return pages




@app.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):


    extension = os.path.splitext(file.filename)[1].lower()


    if extension not in [".pdf", ".docx"]:
        raise HTTPException(
            status_code=415,
            detail="Only PDF and DOCX files are supported"
        )


    document_id = str(uuid.uuid4())


    file_path = os.path.join(
        "uploads",
        document_id + extension
    )


    content = await file.read()


    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )


    with open(file_path, "wb") as f:
        f.write(content)


    try:
        pages = extract_text(file_path, extension)


        chunks = []
        metadatas = []
        ids = []


        for page_data in pages:
            page_chunks = splitter.split_text(
                page_data["text"]
            )


            for chunk in page_chunks:
                chunks.append(chunk)


                metadatas.append({
                    "file_name": file.filename,
                    "page": page_data["page"],
                    "document_id": document_id
                })


                ids.append(str(uuid.uuid4()))


        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text found in uploaded document"
            )


        embeddings = model.encode(chunks).tolist()


        collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )


        documents[document_id] = {
            "id": document_id,
            "name": file.filename
        }


        return {
            "id": document_id,
            "chunks": len(chunks)
        }


    except Exception:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise




@app.get("/documents")
def list_documents():
    return list(documents.values())