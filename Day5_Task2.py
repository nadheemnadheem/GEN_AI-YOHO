import csv
import time
import unittest
from unittest.mock import patch, MagicMock
import requests


import Day4_Task3
import Day4_Task4




results = []


SCENARIOS = [
    {
        "name": "Document Question 1",
        "url": "http://127.0.0.1:8000/chat",
        "message": "How many casual leaves are employees entitled to?",
        "session": "test_doc_1",
        "expected": None,
        "tool": "Document RAG"
    },
    {
        "name": "Document Question 2",
        "url": "http://127.0.0.1:8000/chat",
        "message": "What should an employee do if unexpectedly absent?",
        "session": "test_doc_2",
        "expected": None,
        "tool": "Document RAG"
    },
    {
        "name": "Document Question 3",
        "url": "http://127.0.0.1:8000/chat",
        "message": "What is the purpose of the HR policy?",
        "session": "test_doc_3",
        "expected": None,
        "tool": "Document RAG"
    },
    {
        "name": "Unanswerable Question 1",
        "url": "http://127.0.0.1:8000/chat",
        "message": "What is the CEO's date of birth?",
        "session": "test_unknown_1",
        "expected": "don't know",
        "tool": "Document RAG"
    },
    {
        "name": "Unanswerable Question 2",
        "url": "http://127.0.0.1:8000/chat",
        "message": "What is the CEO's home address?",
        "session": "test_unknown_2",
        "expected": "don't know",
        "tool": "Document RAG"
    },
    {
        "name": "CRM Question 1",
        "url": "http://127.0.0.1:8000/chat",
        "message": "Which plan is customer 3 on?",
        "session": "test_crm_1",
        "expected": "standard",
        "tool": "CRM Tool"
    },
    {
        "name": "CRM Question 2",
        "url": "http://127.0.0.1:8000/chat",
        "message": "What city does customer 2 live in?",
        "session": "test_crm_2",
        "expected": "bangalore",
        "tool": "CRM Tool"
    },
    {
        "name": "Order Question 1",
        "url": "http://127.0.0.1:8002/chat",
        "message": "Where is order 1042?",
        "session": "test_order_1",
        "expected": "1042",
        "tool": "get_order_status"
    },
    {
        "name": "Order Question 2",
        "url": "http://127.0.0.1:8002/chat",
        "message": "What is the status of order 1051?",
        "session": "test_order_2",
        "expected": "1051",
        "tool": "get_order_status"
    }
]




def run_scenarios():
    for scenario in SCENARIOS:
        start = time.time()


        try:
            response = requests.post(
                scenario["url"],
                json={
                    "message": scenario["message"],
                    "session_id": scenario["session"]
                },
                timeout=60
            )


            elapsed = round(time.time() - start, 2)
            response.raise_for_status()


            data = response.json()
            answer = data.get("answer", "").lower()


            if scenario["expected"] is None:
                passed = bool(answer.strip())
            else:
                passed = scenario["expected"] in answer


            results.append({
                "Scenario": scenario["name"],
                "Result": "PASS" if passed else "FAIL",
                "Response Time": elapsed,
                "Tools Used": scenario["tool"],
                "Response": answer[:300]
            })


        except Exception as error:
            elapsed = round(time.time() - start, 2)


            results.append({
                "Scenario": scenario["name"],
                "Result": "FAIL",
                "Response Time": elapsed,
                "Tools Used": scenario["tool"],
                "Response": str(error)[:300]
            })




def run_email_test():
    start = time.time()


    try:
        session_id = "test_email_1"


        chat_response = requests.post(
            "http://127.0.0.1:8003/chat",
            json={
                "message": "Customer Rahul wants an update about order 1042. It has shipped and is out for delivery.",
                "session_id": session_id
            },
            timeout=240
        )


        chat_response.raise_for_status()


        draft_response = requests.post(
            "http://127.0.0.1:8003/draft-email",
            json={
                "session_id": session_id,
                "tone": "formal"
            },
            timeout=60
        )


        draft_response.raise_for_status()
        draft = draft_response.json()


        passed = bool(draft.get("subject")) and bool(draft.get("body"))


        results.append({
            "Scenario": "Email Draft",
            "Result": "PASS" if passed else "FAIL",
            "Response Time": round(time.time() - start, 2),
            "Tools Used": "Email Draft",
            "Response": str(draft)[:300]
        })


    except Exception as error:
        results.append({
            "Scenario": "Email Draft",
            "Result": "FAIL",
            "Response Time": round(time.time() - start, 2),
            "Tools Used": "Email Draft",
            "Response": str(error)[:300]
        })




class TestCRMTool(unittest.TestCase):


    @patch("Day4_Task3.session.get")
    def test_customer_details(self, mock_get):
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "customer_id": 3,
            "name": "Rahul",
            "plan": "Standard"
        }
        mock_response.status_code = 200
        mock_get.return_value = mock_response


        result = Day4_Task3.get_customer_details(3)


        self.assertEqual(result["name"], "Rahul")
        self.assertEqual(result["plan"], "Standard")




class TestOrderTool(unittest.TestCase):


    @patch("Day4_Task4.get_db_connection")
    def test_order_status(self, mock_connection):
        connection = MagicMock()
        cursor = MagicMock()


        mock_connection.return_value = connection
        connection.cursor.return_value = cursor


        cursor.fetchone.return_value = (
            1042, 3, "Shipped", None, None, "Out for delivery"
        )


        result = Day4_Task4.get_order_status(1042)


        self.assertEqual(result["order_id"], 1042)
        self.assertEqual(result["status"], "Shipped")
        self.assertEqual(result["delivery_status"], "Out for delivery")


    @patch("Day4_Task4.get_db_connection")
    def test_customer_orders(self, mock_connection):
        connection = MagicMock()
        cursor = MagicMock()


        mock_connection.return_value = connection
        connection.cursor.return_value = cursor


        cursor.fetchall.return_value = [
            (1042, "Shipped", None, None, "Out for delivery",
             "Laptop", 1, 50000)
        ]


        result = Day4_Task4.get_customer_orders(3)


        self.assertTrue(result)




def save_report():
    with open("Day5_Scenario_Results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Scenario",
                "Result",
                "Response Time",
                "Tools Used",
                "Response"
            ]
        )
        writer.writeheader()
        writer.writerows(results)


    passed = sum(1 for item in results if item["Result"] == "PASS")
    failed = len(results) - passed


    with open("Day5_Test_Report.txt", "w", encoding="utf-8") as file:
        file.write("INTEGRATED AI ASSISTANT - TEST REPORT\n")
        file.write("------------------------------------\n")
        file.write(f"Total Scenarios: {len(results)}\n")
        file.write(f"Passed: {passed}\n")
        file.write(f"Failed: {failed}\n")
        file.write("\nScenario Results:\n")


        for item in results:
            file.write(
                f"{item['Scenario']}: {item['Result']} | "
                f"{item['Response Time']} seconds | "
                f"{item['Tools Used']}\n"
            )




if __name__ == "__main__":
    print("Starting End-to-End Tests...")


    run_scenarios()
    run_email_test()


    print("\nRunning Mock Unit Tests...")


    unittest.main(argv=["first-arg-is-ignored"], exit=False)


    save_report()


    print("\nScenario Results:")
    for item in results:
        print(item)


    print("\nTest report and CSV results saved.")