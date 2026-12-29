import os
import json
from dotenv import load_dotenv
from google import genai


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"


customers = {
    1: {"id": 1, "name": "Arun", "plan": "Basic"},
    2: {"id": 2, "name": "Priya", "plan": "Premium"}
}


orders = {
    1042: {"order_id": 1042, "status": "Shipped", "customer": "Priya"},
    1043: {"order_id": 1043, "status": "Processing", "customer": "Arun"}
}




def get_customer(customer_id):
    return customers.get(customer_id, {"error": "Customer not found"})




def get_order_status(order_id):
    return orders.get(order_id, {"error": "Order not found"})




tools = [{
    "function_declarations": [
        {
            "name": "get_customer",
            "description": "Get customer details using customer ID",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "customer_id": {"type": "INTEGER"}
                },
                "required": ["customer_id"]
            }
        },
        {
            "name": "get_order_status",
            "description": "Get order status using order ID",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "order_id": {"type": "INTEGER"}
                },
                "required": ["order_id"]
            }
        }
    ]
}]


query = "Get customer 2 details and check order 1042 status."


response = client.models.generate_content(
    model=MODEL,
    contents=query,
    config={"tools": tools, "temperature": 0}
)


for attempt in range(5):
    candidate = response.candidates[0].content
    calls = [p.function_call for p in candidate.parts if p.function_call]


    if not calls:
        print("\nFinal:", response.text)
        break


    results = []


    for call in calls:
        args = dict(call.args)


        if call.name == "get_customer":
            result = get_customer(**args)
        elif call.name == "get_order_status":
            result = get_order_status(**args)
        else:
            result = {"error": "Unknown tool"}


        print("Tool:", call.name)
        print("Result:", json.dumps(result))


        results.append({
            "function_response": {
                "name": call.name,
                "response": result
            }
        })


    response = client.models.generate_content(
        model=MODEL,
        contents=[
            query,
            candidate,
            {"role": "user", "parts": results}
        ],
        config={"tools": tools, "temperature": 0}
    )
else:
    print("Maximum tool call limit reached.")