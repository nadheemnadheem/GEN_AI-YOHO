import os
import time
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"




class TicketInfo(BaseModel):
    customer_name: str
    product: str
    issue_type: str
    urgency: int = Field(ge=1, le=5)
    summary: str




tickets = [
    "Arun reports his laptop is not starting. Very urgent.",
    "Priya has a billing issue with her subscription.",
    "Rahul cannot log in to his mobile application.",
    "Meena received a damaged product from her order.",
    "Kumar reports that the website is loading slowly."
]




def extract_ticket(ticket):
    prompt = f"""
Extract these details from the support ticket:
customer_name, product, issue_type, urgency, summary.


Urgency must be an integer from 1 to 5.
Return only valid JSON.


Ticket: {ticket}
"""


    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "temperature": 0
                }
            )


            result = TicketInfo.model_validate_json(response.text)
            print(f"Attempt {attempt}: SUCCESS")
            return result


        except Exception as error:
            print(f"Attempt {attempt}: Failed - {error}")
            prompt += f"\nCorrect the previous error: {error}"
            if attempt < 3:
                time.sleep(3)


    return None




for ticket in tickets:
    print("\nTicket:", ticket)
    result = extract_ticket(ticket)


    if result:
        print(result.model_dump_json(indent=2))
    else:
        print("Validation failed after 3 attempts.")