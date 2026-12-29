import os
import json
import time
from google import genai
from dotenv import load_dotenv


load_dotenv()


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


MODEL = "gemini-3.5-flash-lite"


invoices = [
    "Invoice INV-204 from Sri Traders dated 12 March 2026 for Rs. 45,000 including 18% GST",
    "Invoice INV-205 from ABC Enterprises dated 15 March 2026 for Rs. 25,000 including 12% GST",
    "Invoice INV-206 from Kumar Agencies dated 18 March 2026 for Rs. 60,000 including 5% GST",
    "Invoice INV-207 from Global Supplies dated 20 March 2026 for Rs. 32,500 including 18% GST",
    "Invoice INV-208 from Tech Solutions dated 25 March 2026 for Rs. 75,000 including 28% GST"
]


prompt = """
Respond ONLY with valid JSON. No explanation.


Schema:
{
    "invoice_number": "string",
    "vendor": "string",
    "date": "YYYY-MM-DD",
    "amount": number,
    "gst_percent": number
}


Extract the invoice details from the given text.
"""


def generate_response(invoice, json_mode):
    for attempt in range(3):
        try:
            if json_mode:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt + "\n\n" + invoice,
                    config={
                        "response_mime_type": "application/json",
                        "temperature": 0
                    }
                )
            else:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=prompt + "\n\n" + invoice,
                    config={
                        "temperature": 0
                    }
                )


            return response.text.strip()


        except Exception as error:
            print("API attempt", attempt + 1, "failed:", error)
            if attempt < 2:
                time.sleep(5)


    return None




print("--- JSON Mode Extraction ---")


for invoice in invoices:
    print("\nInvoice:", invoice)


    raw_output = generate_response(invoice, True)


    if raw_output is not None:
        try:
            parsed_result = json.loads(raw_output)
            print("Parsed JSON:")
            print(json.dumps(parsed_result, indent=4))
        except json.JSONDecodeError:
            print("Invalid JSON response:", raw_output)
    else:
        print("API request failed for this invoice.")




print("\n--- Testing Without JSON Mode ---")


cleaning_count = 0
failed_count = 0


for invoice in invoices:
    time.sleep(3)


    raw_output = generate_response(invoice, False)


    if raw_output is None:
        failed_count += 1
        print("Request failed:", invoice.split()[1])
        continue


    try:
        json.loads(raw_output)
        print("Valid JSON without cleaning:", invoice.split()[1])


    except json.JSONDecodeError:
        cleaning_count += 1
        print("Cleaning required:", invoice.split()[1])


print("\nTotal outputs needing cleaning:", cleaning_count, "out of", len(invoices) - failed_count)
print("API requests failed:", failed_count)