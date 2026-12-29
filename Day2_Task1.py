import os
import json
from google import genai
from dotenv import load_dotenv


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


MODEL = "gemini-3.5-flash-lite"


customers = {
    1: {"id": 1, "name": "Arun", "plan": "Basic", "city": "Chennai"},
    2: {"id": 2, "name": "Priya", "plan": "Premium", "city": "Bangalore"},
    3: {"id": 3, "name": "Rahul", "plan": "Standard", "city": "Coimbatore"}
}


def get_customer(customer_id):
    return customers.get(customer_id, {"error": "Customer not found"})


tool = {
    "function_declarations": [
        {
            "name": "get_customer",
            "description": "Get customer details using customer ID",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "customer_id": {
                        "type": "INTEGER",
                        "description": "Customer ID"
                    }
                },
                "required": ["customer_id"]
            }
        }
    ]
}


response = client.models.generate_content(
    model=MODEL,
    contents="Tell me the plan of customer 2",
    config={
        "tools": [tool],
        "temperature": 0
    }
)


function_call = None


for part in response.candidates[0].content.parts:
    if part.function_call:
        function_call = part.function_call
        break


if function_call:
    arguments = dict(function_call.args)


    print(f"Tool called: {function_call.name}({json.dumps(arguments)})")


    result = get_customer(**arguments)


    final_response = client.models.generate_content(
        model=MODEL,
        contents=[
            "Tell me the plan of customer 2",
            response.candidates[0].content,
            {
                "role": "user",
                "parts": [
                    {
                        "function_response": {
                            "name": function_call.name,
                            "response": result
                        }
                    }
                ]
            }
        ],
        config={"temperature": 0}
    )


    print("Final:", final_response.text)
else:
    print("No tool call detected.")