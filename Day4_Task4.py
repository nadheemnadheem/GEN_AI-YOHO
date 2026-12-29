import os
import json
import psycopg2


from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types




load_dotenv()


app = FastAPI(title="PostgreSQL Order Assistant")


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)




def get_db_connection():
    return psycopg2.connect(
        host="localhost",
        port=5432,
        database="order_tool_db",
        user="assistant_readonly",
        password=os.getenv("DB_PASSWORD", "AssistantRead123!")
    )




def get_order_status(order_id: int) -> dict:
    connection = get_db_connection()


    try:
        cursor = connection.cursor()


        cursor.execute(
            """
            SELECT order_id, customer_id, status,
                   ordered_at, shipped_at, delivery_status
            FROM orders
            WHERE order_id = %s
            """,
            (order_id,)
        )


        result = cursor.fetchone()


        if result is None:
            return {"error": f"Order {order_id} not found."}


        return {
            "order_id": result[0],
            "customer_id": result[1],
            "status": result[2],
            "ordered_at": str(result[3]) if result[3] else None,
            "shipped_at": str(result[4]) if result[4] else None,
            "delivery_status": result[5]
        }


    finally:
        connection.close()




def get_customer_orders(customer_id: int) -> dict:
    connection = get_db_connection()


    try:
        cursor = connection.cursor()


        cursor.execute(
            """
            SELECT o.order_id, o.status, o.ordered_at,
                   o.shipped_at, o.delivery_status,
                   oi.product_name, oi.quantity, oi.unit_price
            FROM orders o
            LEFT JOIN order_items oi
            ON o.order_id = oi.order_id
            WHERE o.customer_id = %s
            ORDER BY o.ordered_at DESC
            """,
            (customer_id,)
        )


        results = cursor.fetchall()


        if not results:
            return {
                "error": f"No orders found for customer {customer_id}."
            }


        orders = [
            {
                "order_id": row[0],
                "status": row[1],
                "ordered_at": str(row[2]) if row[2] else None,
                "shipped_at": str(row[3]) if row[3] else None,
                "delivery_status": row[4],
                "product_name": row[5],
                "quantity": row[6],
                "unit_price": float(row[7]) if row[7] else None
            }
            for row in results
        ]


        return {
            "customer_id": customer_id,
            "orders": orders
        }


    finally:
        connection.close()




order_tools = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="get_order_status",
            description="Get the current status and delivery details of an order.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(
                        type=types.Type.INTEGER,
                        description="Order ID"
                    )
                },
                required=["order_id"]
            )
        ),
        types.FunctionDeclaration(
            name="get_customer_orders",
            description="Get all orders belonging to a customer.",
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




class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_used: str | None = None




@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):


    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )


    prompt = f"""
You are a helpful order assistant.


Use the available database tools whenever the user asks
about order status, delivery details, or customer orders.


You must never write or execute SQL.
You can only select the available tools and provide their parameters.


Use only the information returned by the tools.
If an order or customer is not found, clearly say so.


User Question:
{request.message}
"""


    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[order_tools]
            )
        )


        tool_used = None


        if response.function_calls:


            function_responses = []


            for function_call in response.function_calls:


                if function_call.name == "get_order_status":


                    order_id = int(
                        function_call.args["order_id"]
                    )


                    print(f"Tool called: get_order_status({order_id})")


                    tool_result = get_order_status(order_id)


                elif function_call.name == "get_customer_orders":


                    customer_id = int(
                        function_call.args["customer_id"]
                    )


                    print(
                        f"Tool called: get_customer_orders({customer_id})"
                    )


                    tool_result = get_customer_orders(customer_id)


                else:
                    continue


                tool_used = function_call.name


                function_responses.append(
                    types.Part.from_function_response(
                        name=function_call.name,
                        response=tool_result
                    )
                )


            if not function_responses:
                raise HTTPException(
                    status_code=500,
                    detail="No valid tool was called."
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
                    tools=[order_tools]
                )
            )


        answer = response.text.strip()


        return ChatResponse(
            session_id=request.session_id,
            answer=answer,
            tool_used=tool_used
        )


    except psycopg2.Error:
        raise HTTPException(
            status_code=500,
            detail="Database connection failed."
        )


    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )