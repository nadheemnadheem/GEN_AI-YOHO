import os
import json
from google import genai
from dotenv import load_dotenv


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


MODEL = "gemini-3.5-flash-lite"


orders = {
    1042: {
        "order_id": 1042,
        "status": "Shipped",
        "customer": "Priya"
    },
    1043: {
        "order_id": 1043,
        "status": "Processing",
        "customer": "Arun"
    }
}




def get_order_status(order_id):
    if order_id not in orders:
        return {
            "success": False,
            "error": f"Order ID {order_id} not found"
        }


    return {
        "success": True,
        "data": orders[order_id]
    }




def calculate_discount(amount, percent):
    discount = amount * percent / 100
    final_amount = amount - discount


    return {
        "success": True,
        "amount": amount,
        "discount_percent": percent,
        "discount_amount": discount,
        "final_amount": final_amount
    }




tool = {
    "function_declarations": [
        {
            "name": "get_order_status",
            "description": "Get order status using order ID",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "order_id": {
                        "type": "INTEGER",
                        "description": "Order ID"
                    }
                },
                "required": ["order_id"]
            }
        },
        {
            "name": "calculate_discount",
            "description": "Calculate discount and final amount",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "amount": {
                        "type": "NUMBER"
                    },
                    "percent": {
                        "type": "NUMBER"
                    }
                },
                "required": ["amount", "percent"]
            }
        }
    ]
}




query = "What is the status of order 1042 and what is 15% off on 8000?"

print("User:", query)


response = client.models.generate_content(
    model=MODEL,
    contents=query,
    config={
        "tools": [tool],
        "temperature": 0
    }
)


for attempt in range(5):


    candidate = response.candidates[0].content


    function_calls = [
        part.function_call
        for part in candidate.parts
        if part.function_call
    ]


    if not function_calls:
        print("\nFinal:", response.text)
        break


    response_parts = []


    for function_call in function_calls:


        name = function_call.name
        arguments = dict(function_call.args)


        print(
            "\nTool called:",
            name,
            json.dumps(arguments)
        )


        if name == "get_order_status":
            result = get_order_status(**arguments)


        elif name == "calculate_discount":
            result = calculate_discount(**arguments)


        else:
            result = {
                "success": False,
                "error": f"Unknown tool: {name}"
            }


        print("Tool result:", json.dumps(result))


        response_parts.append({
            "function_response": {
                "name": name,
                "response": result
            }
        })


    response = client.models.generate_content(
        model=MODEL,
        contents=[
            query,
            candidate,
            {
                "role": "user",
                "parts": response_parts
            }
        ],
        config={
            "tools": [tool],
            "temperature": 0
        }
    )


else:
    print("Maximum tool call limit reached.")