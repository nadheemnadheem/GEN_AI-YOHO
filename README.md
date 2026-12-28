Integrated AI Assistant
Project Purpose
The Integrated AI Assistant is an AI-powered application that combines document-based question answering, CRM integration, order management, and email drafting in one system.
The application uses Google Gemini for AI responses, ChromaDB for document retrieval, a CRM API for customer information, and PostgreSQL for order information.

2. Architecture
The application contains the following components:
Frontend UI: Provides a chat interface, document upload, and email drafting.
FastAPI: Handles API requests and connects the frontend with backend services.
Google Gemini: Generates AI-powered responses and selects tools when required.
ChromaDB: Stores document embeddings and retrieves relevant information.
CRM Tool: Retrieves customer details from the Mock CRM API.
PostgreSQL: Stores order information and supports order-related queries.
Email Draft: Generates formal and friendly email drafts.
3. Technologies Used
Python 3.12
FastAPI
Google Gemini API
ChromaDB
Sentence Transformers
PostgreSQL
HTML, CSS and JavaScript
Git and GitHub

4. Environment Variables
Create a .env file in the project root.
Add your Gemini API key:
GEMINI_API_KEY=your_gemini_api_key
Do not upload the .env file or expose API keys on GitHub.

5. Setup Instructions
Step 1: Clone the Repository
git clone YOUR_GITHUB_REPOSITORY_URL
Step 2: Open the Project
cd GEN_AI
Step 3: Install Dependencies
py -3.12 -m pip install fastapi uvicorn python-dotenv google-genai chromadb sentence-transformers requests psycopg2-binary python-multipart
Step 4: Configure Environment Variables
Create the .env file and configure GEMINI_API_KEY.
Step 5: Configure PostgreSQL
Ensure PostgreSQL is running and the order database connection settings in Day4_Task4.py are correctly configured.

6. How to Run
Run each backend service in a separate terminal.
CRM API
py -3.12 -m uvicorn Day4_Task3:crm_app --reload --port 8001
Document and CRM Chat API
py -3.12 -m uvicorn Day4_Task3:app --reload --port 8000
Order API
py -3.12 -m uvicorn Day4_Task4:app --reload --port 8002
Email Assistant API
py -3.12 -m uvicorn Day5_Task1:app --reload --port 8003
Frontend
py -3.12 -m http.server 5500 --directory frontend
Open the frontend in your browser:
http://127.0.0.1:5500

7. Example Questions
Document Questions
What is the purpose of the HR policy?
What should an employee do if unexpectedly absent?
How many casual leaves are employees entitled to?
Unanswerable Questions
What is the CEO's date of birth?
What is the CEO's home address?
The assistant responds with "I don't know" when the information is unavailable in the document context.
CRM Questions
Which plan is customer 3 on?
What city does customer 2 live in?
Order Questions
Where is order 1042?
What is the status of order 1051?
Email Draft
Draft a formal email to Rahul about order 1042.
Create a friendly email regarding an order update.

8. Testing
The project includes:
10 End-to-End test scenarios.
3 Mock Unit Tests for CRM and Order tools.
Scenario result tracking.
Response time measurement.
Tool usage tracking.
Test result files:
Day5_Scenario_Results.csv
Day5_Test_Report.txt

9. Security
API keys are stored in environment variables.
.env is excluded from Git tracking.
Database queries use parameterized SQL statements.

10. Conclusion
The Integrated AI Assistant demonstrates how Generative AI, RAG, API integration, CRM tools, PostgreSQL, and email automation can work together in a single application.