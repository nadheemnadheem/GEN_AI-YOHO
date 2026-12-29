import os
import requests
import chromadb


from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from google import genai
from google.genai import types




load_dotenv()


app = FastAPI(title="HR Chat API")
crm_app = FastAPI(title="Mock CRM API")


customers = {
    1: {"id": 1, "name": "Arun", "plan": "Basic", "email": "arun@gmail.com", "city": "Chennai"},
    2: {"id": 2, "name": "Priya", "plan": "Premium", "email": "priya@gmail.com", "city": "Bangalore"},
    3: {"id": 3, "name": "Rahul", "plan": "Standard", "email": "rahul@gmail.com", "city": "Mumbai"},
    4: {"id": 4, "name": "Kumar", "plan": "Basic", "email": "kumar@gmail.com", "city": "Hosur"},
    5: {"id": 5, "name": "Sneha", "plan": "Premium", "email": "sneha@gmail.com", "city": "Hyderabad"}
}


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


chroma_client = chromadb.PersistentClient(
    path=os.path.join(os.path.dirname(__file__), "Day4_Task1.py", "chroma_db")
)


collection = chroma_client.get_collection(name="documents")


embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


conversation_memory = {}


retry_strategy = Retry(
    total=2,
    backoff_factor=0.5,
    status_forcelist=[500, 502, 503, 504],
    allowed_methods=["GET"]
)


session = requests.Session()
adapter = HTTPAdapter(max_retries=retry_strategy)
session.mount("http://", adapter)




@crm_app.get("/customers/{customer_id}")
def get_customer(customer_id: int):
    if customer_id not in customers:
        raise HTTPException(status_code=404, detail="Customer not found")


    return customers[customer_id]




def get_customer_details(customer_id: int) -> dict:
    print(f"Tool called: get_customer_details({customer_id})")


    try:
        response = session.get(
            f"http://127.0.0.1:8001/customers/{customer_id}",
            timeout=3
        )
        response.raise_for_status()
        return response.json()


    except requests.exceptions.HTTPError:
        if response.status_code == 404:
            return {"error": f"Customer {customer_id} not found."}
        return {"error": "CRM service returned an error."}


    except requests.exceptions.Timeout:
        return {"error": "CRM service timed out. Please try again."}


    except requests.exceptions.RequestException:
        return {"error": "CRM service is unavailable. Please try again."}




crm_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_customer_details",
            description="Get customer details from the CRM using customer ID.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "customer_id": types.Schema(
                        type=types.Type.INTEGER,
                        description="Customer ID"
                    )
                },
                required=["customer_id"]
            )
        )
    ]
)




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
        raise HTTPException(status_code=400, detail="Message cannot be empty")


    query_embedding = embedding_model.encode(
        [request.message]
    ).tolist()


    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )


    retrieved_documents = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]


    context = "\n\n".join(retrieved_documents)


    history = conversation_memory.get(request.session_id, [])


    history_text = "\n".join(
        f"{item['role']}: {item['content']}"
        for item in history[-5:]
    )


    prompt = f"""
You are a helpful assistant.


Use the CRM tool whenever the user asks about customer details,
customer plans, customer emails, or customer cities.


For HR policy questions, answer only using the provided context.
If the answer is unavailable in the context, reply exactly: I don't know.


Context:
{context}


Conversation History:
{history_text}


User Question:
{request.message}
"""


    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[crm_tool]
            )
        )


        if response.function_calls:
            function_responses = []


            for function_call in response.function_calls:
                if function_call.name == "get_customer_details":
                    tool_result = get_customer_details(
                        int(function_call.args["customer_id"])
                    )


                    function_responses.append(
                        types.Part.from_function_response(
                            name=function_call.name,
                            response=tool_result
                        )
                    )


            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Content(
                        role="user",
                        parts=[types.Part(text=prompt)]
                    ),
                    response.candidates[0].content,
                    types.Content(
                        role="user",
                        parts=function_responses
                    )
                ],
                config=types.GenerateContentConfig(
                    tools=[crm_tool]
                )
            )


        answer = response.text.strip()


    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


    history.append({"role": "user", "content": request.message})
    history.append({"role": "assistant", "content": answer})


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