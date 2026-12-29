import os


from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma




load_dotenv()


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


MODEL = "gemini-3.5-flash-lite"


DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policy"




embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR
)


print("Chroma database loaded.")
print("Stored documents:", vectorstore._collection.count())




answerable_questions = [
    "What is the purpose of the employee handbook?",
    "How should employees report their absence?",
    "How should employees submit planned leave requests?",
    "What are the expectations for workplace conduct?",
    "How can employees raise workplace concerns?"
]


unanswerable_questions = [
    "What is the CEO's favourite food?",
    "What is the CEO's date of birth?",
    "What is the company's annual revenue?",
    "What is the CEO's home address?",
    "How many casual leaves per year are provided?"
]




PROMPT = """
Answer ONLY from the context below.


Rules:
Use only facts explicitly stated in the context.
Do not guess, assume, or use outside knowledge.
If the context does not contain the exact information needed,
   say exactly: I don't know.
4. Give a short and clear answer.
5. Do not invent numbers, names, dates, or policies.


Context:
{context}


Question:
{question}


Answer:
"""




IMPROVED_PROMPT = """
You are a strict document-based question answering assistant.


Your task is to answer using ONLY the provided context.


Mandatory rules:
First check whether the context explicitly contains the answer.
The answer must be directly supported by the context.
Similar or related information is not sufficient evidence.
Never use general knowledge or outside information.
Never guess, calculate, or assume missing information.
If the answer is missing or unclear, respond with exactly:
   I don't know.
7. If the answer is available, give a short answer.
8. Do not invent names, numbers, dates, or facts.


Context:
{context}


Question:
{question}


Answer:
"""




def retrieve(query, k=3):
    return vectorstore.similarity_search_with_score(
        query,
        k=k
    )




def generate_answer(question, prompt):
    results = retrieve(question, k=3)


    context_parts = []
    source_pages = []


    for document, score in results:
        page = document.metadata["page"]


        context_parts.append(
            f"Page {page}:\n{document.page_content}"
        )


        source_pages.append(page)


    context = "\n\n".join(context_parts)


    final_prompt = prompt.format(
        context=context,
        question=question
    )


    response = client.models.generate_content(
        model=MODEL,
        contents=final_prompt
    )


    answer = response.text.strip()


    if "i don't know" in answer.lower():
        return "I don't know.", []


    pages = sorted(set(source_pages))


    return answer, pages




def test_questions(questions, prompt, title):
    refused = 0


    print("\n---", title, "---")


    for question in questions:
        answer, pages = generate_answer(question, prompt)


        print("\nQ:", question)
        print("A:", answer)


        if answer == "I don't know.":
            refused += 1
        else:
            print("Source pages:", pages)


    return refused




print("\n========== ANSWERABLE QUESTIONS ==========")


test_questions(
    answerable_questions,
    PROMPT,
    "Initial Prompt - Answerable"
)




print("\n========== UNANSWERABLE QUESTIONS ==========")


initial_refusals = test_questions(
    unanswerable_questions,
    PROMPT,
    "Initial Prompt - Unanswerable"
)


print("\nInitial Correct Refusals:", initial_refusals, "/ 5")




if initial_refusals < 4:


    print("\n========== IMPROVED PROMPT TEST ==========")


    improved_refusals = test_questions(
        unanswerable_questions,
        IMPROVED_PROMPT,
        "Improved Prompt - Unanswerable"
    )


else:
    improved_refusals = initial_refusals


print("\n========== FINAL SUMMARY ==========")
print("Initial refusals:", initial_refusals, "/ 5")
print("Final correct refusals:", improved_refusals, "/ 5")


if improved_refusals >= 4:
    print("SUCCESS: At least 4 out of 5 unanswerable questions refused.")
else:
    print("Target not reached. Prompt needs further improvement.")
import os


from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma




load_dotenv()


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


MODEL = "gemini-3.5-flash-lite"


DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policy"




embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR
)


print("Chroma database loaded.")
print("Stored documents:", vectorstore._collection.count())




answerable_questions = [
    "What is the purpose of the employee handbook?",
    "How should employees report their absence?",
    "How should employees submit planned leave requests?",
    "What are the expectations for workplace conduct?",
    "How can employees raise workplace concerns?"
]


unanswerable_questions = [
    "What is the CEO's favourite food?",
    "What is the CEO's date of birth?",
    "What is the company's annual revenue?",
    "What is the CEO's home address?",
    "How many casual leaves per year are provided?"
]




PROMPT = """
Answer ONLY from the context below.


Rules:
1. Use only facts explicitly stated in the context.
2. Do not guess, assume, or use outside knowledge.
3. If the context does not contain the exact information needed,
   say exactly: I don't know.
4. Give a short and clear answer.
5. Do not invent numbers, names, dates, or policies.


Context:
{context}


Question:
{question}


Answer:
"""




IMPROVED_PROMPT = """
You are a strict document-based question answering assistant.


Your task is to answer using ONLY the provided context.


Mandatory rules:
1. First check whether the context explicitly contains the answer.
2. The answer must be directly supported by the context.
3. Similar or related information is not sufficient evidence.
4. Never use general knowledge or outside information.
5. Never guess, calculate, or assume missing information.
6. If the answer is missing or unclear, respond with exactly:
   I don't know.
7. If the answer is available, give a short answer.
8. Do not invent names, numbers, dates, or facts.


Context:
{context}


Question:
{question}


Answer:
"""




def retrieve(query, k=3):
    return vectorstore.similarity_search_with_score(
        query,
        k=k
    )




def generate_answer(question, prompt):
    results = retrieve(question, k=3)


    context_parts = []
    source_pages = []


    for document, score in results:
        page = document.metadata["page"]


        context_parts.append(
            f"Page {page}:\n{document.page_content}"
        )


        source_pages.append(page)


    context = "\n\n".join(context_parts)


    final_prompt = prompt.format(
        context=context,
        question=question
    )


    response = client.models.generate_content(
        model=MODEL,
        contents=final_prompt
    )


    answer = response.text.strip()


    if "i don't know" in answer.lower():
        return "I don't know.", []


    pages = sorted(set(source_pages))


    return answer, pages




def test_questions(questions, prompt, title):
    refused = 0


    print("\n---", title, "---")


    for question in questions:
        answer, pages = generate_answer(question, prompt)


        print("\nQ:", question)
        print("A:", answer)


        if answer == "I don't know.":
            refused += 1
        else:
            print("Source pages:", pages)


    return refused




print("\n========== ANSWERABLE QUESTIONS ==========")


test_questions(
    answerable_questions,
    PROMPT,
    "Initial Prompt - Answerable"
)




print("\n========== UNANSWERABLE QUESTIONS ==========")


initial_refusals = test_questions(
    unanswerable_questions,
    PROMPT,
    "Initial Prompt - Unanswerable"
)


print("\nInitial Correct Refusals:", initial_refusals, "/ 5")




if initial_refusals < 4:


    print("\n========== IMPROVED PROMPT TEST ==========")


    improved_refusals = test_questions(
        unanswerable_questions,
        IMPROVED_PROMPT,
        "Improved Prompt - Unanswerable"
    )


else:
    improved_refusals = initial_refusals


print("\n========== FINAL SUMMARY ==========")
print("Initial refusals:", initial_refusals, "/ 5")
print("Final correct refusals:", improved_refusals, "/ 5")


if improved_refusals >= 4:
    print("SUCCESS: At least 4 out of 5 unanswerable questions refused.")
else:
    print("Target not reached. Prompt needs further improvement.")