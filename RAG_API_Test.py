import requests


url = "http://127.0.0.1:8000/ask"


questions = [
    "What is the purpose of the employee handbook?",
    "How should employees report their absence?",
    "What is the company's leave policy?",
    "What are the expectations for workplace conduct?",
    "How should employees raise workplace concerns?",
    "What resources are available to employees?",
    "What is the CEO's date of birth?",
    "What is the CEO's home address?",
    "What is the company's annual revenue?",
    "What is the CEO's favourite food?"
]


for i, question in enumerate(questions, 1):
    response = requests.post(
        url,
        json={"question": question}
    )


    print(f"\nTest {i}: {question}")
    print("Status:", response.status_code)
    print("Result:", response.json())