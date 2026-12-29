import os
import chromadb


from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from google import genai




load_dotenv()


app = FastAPI()


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


chroma_client = chromadb.PersistentClient(
    path="./Day4_Task1.py/chroma_db"
)


collection = chroma_client.get_collection(
    name="documents"
)


embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


conversation_memory = {}




class ChatRequest(BaseModel):
    message: str
    session_id: str




class Source(BaseModel):
    file_name: str
    page: int




class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[Source]




@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):


    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )


    query_embedding = embedding_model.encode(
        [request.message]
    ).tolist()


    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )


    retrieved_documents = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]


    if not retrieved_documents:
        return ChatResponse(
            session_id=request.session_id,
            answer="I don't know",
            sources=[]
        )


    context = "\n\n".join(retrieved_documents)


    history = conversation_memory.get(
        request.session_id,
        []
    )


    history_text = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in history[-5:]
    )


    prompt = f"""
You are an HR policy assistant.


Answer the user's question using only the provided context.


If the answer is not available in the context,
reply exactly: I don't know.


Context:
{context}


Conversation History:
{history_text}


User Question:
{request.message}


Answer:
"""


    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )


        answer = response.text.strip()


    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


    history.append({
        "role": "user",
        "content": request.message
    })


    history.append({
        "role": "assistant",
        "content": answer
    })


    conversation_memory[request.session_id] = history[-5:]


    sources = [
        Source(
            file_name=metadata["file_name"],
            page=metadata["page"]
        )
        for metadata in retrieved_metadata
    ]


    return ChatResponse(
        session_id=request.session_id,
        answer=answer,
        sources=sources
    )