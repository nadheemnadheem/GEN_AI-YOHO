import os
from typing import Literal


from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()


app = FastAPI(title="AI Assistant - Email Draft Feature")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


conversation_history = {}




class ChatRequest(BaseModel):
    message: str
    session_id: str




class ChatResponse(BaseModel):
    session_id: str
    answer: str




class DraftEmailRequest(BaseModel):
    session_id: str
    tone: Literal["formal", "friendly"] = "formal"




class EmailDraft(BaseModel):
    subject: str
    body: str




@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):


    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")


    history = conversation_history.setdefault(request.session_id, [])


    prompt = f"""
You are a helpful AI assistant.
Answer the user's question clearly.


Conversation:
{history}


User: {request.message}
"""


    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )


        answer = response.text.strip()


        history.append({
            "user": request.message,
            "assistant": answer
        })


        return ChatResponse(
            session_id=request.session_id,
            answer=answer
        )


    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




@app.post("/draft-email", response_model=EmailDraft)
def draft_email(request: DraftEmailRequest):


    history = conversation_history.get(request.session_id)


    if not history:
        raise HTTPException(
            status_code=404,
            detail="No conversation found for this session."
        )


    prompt = f"""
Create a polite summary email based on this conversation history.


Conversation:
{history}


Tone: {request.tone}


Requirements:
- Generate a suitable email subject.
- Write a polite email body.
- Include the recipient when their name or identity is available.
- Summarize the key points.
- Include appropriate next steps.
- Do not invent missing details.
- Return only structured JSON with subject and body.
- Never send the email. Only create a draft.
"""


    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=EmailDraft
            )
        )


        draft = EmailDraft.model_validate_json(response.text)


        return draft


    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))