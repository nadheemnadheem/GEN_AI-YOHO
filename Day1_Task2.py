import os
from dotenv import load_dotenv
from groq import Groq


load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


system_prompt = """
ROLE:
You are a support-ticket classification assistant.


CONTEXT:
You classify customer support tickets into Billing, Technical, or Account categories.


TASK:
Read the support ticket and identify the correct category.


OUTPUT FORMAT:
Return only one category: Billing, Technical, or Account.


CONSTRAINTS:
Do not provide explanations.
Do not create new categories.
Choose only from the three given categories.


EXAMPLES:
Ticket: I was charged twice
Category: Billing


Ticket: App crashes on login
Category: Technical
"""




tickets = [
    "I was charged twice",
    "App crashes on login",
    "Change my email address",
    "Invoice not received",
    "Cannot upload files"
]




def classify_ticket(ticket, prompt):
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": ticket}
        ],
        temperature=0
    )


    return response.choices[0].message.content.strip()




print("FULL SYSTEM PROMPT RESULTS")


for ticket in tickets:
    category = classify_ticket(ticket, system_prompt)
    print(ticket, "->", category)




print("\nWITHOUT EXAMPLES")


prompt_without_examples = system_prompt.replace(
    """EXAMPLES:
Ticket: I was charged twice
Category: Billing


Ticket: App crashes on login
Category: Technical""",
    ""
)


for ticket in tickets:
    category = classify_ticket(ticket, prompt_without_examples)
    print(ticket, "->", category)




print("\nMOST IMPORTANT SECTION")


print("Role defines the assistant's responsibility.")
print("Task explains what classification must be performed.")
print("Examples help the model understand the expected classification pattern.")