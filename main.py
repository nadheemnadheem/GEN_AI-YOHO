import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


app = FastAPI(title="RAG Support Assistant")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = Chroma(
    collection_name="hr_policy",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)




class QuestionRequest(BaseModel):
    question: str




class ChatRequest(BaseModel):
    message: str




class ClassifyRequest(BaseModel):
    ticket: str




@app.get("/")
def home():
    return {"message": "RAG Support Assistant API is running"}




@app.post("/ask")
def ask(request: QuestionRequest):
    results = vectorstore.similarity_search(
        request.question,
        k=3
    )


    context = "\n\n".join(
        document.page_content for document in results
    )


    pages = sorted(set(
        document.metadata.get("page", 0)
        for document in results
    ))


    prompt = f"""
Answer the question using ONLY the provided context.
If the answer is not available, respond exactly:
I don't know.


Context:
{context}


Question:
{request.question}
"""


    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={"temperature": 0}
    )


    return {
        "question": request.question,
        "answer": response.text.strip(),
        "source_pages": pages
    }




@app.post("/classify")
def classify(request: ClassifyRequest):
    prompt = f"""
Classify this support ticket into Billing, Technical, or Account.
Return only the category.


Ticket: {request.ticket}
"""


    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={"temperature": 0}
    )


    return {"category": response.text.strip()}




@app.post("/chat")
def chat(request: ChatRequest):
    return ask(QuestionRequest(question=request.message))