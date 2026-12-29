import os
import time


from dotenv import load_dotenv
from google import genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


load_dotenv()


client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


MODEL = "gemini-3.5-flash-lite"


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vectorstore = Chroma(
    collection_name="hr_policy",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)


print("Chroma database loaded.")
print("Stored documents:", vectorstore._collection.count())




def generate_answer(context, question):
    prompt = f"""
Answer ONLY using the context below.
If the answer is missing, say I don't know.
Do not guess or use outside knowledge.


Context:
{context}


Question:
{question}


Answer:
"""


    start = time.time()


    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )


    elapsed = time.time() - start


    return response.text.strip(), elapsed




def retrieve_and_answer(question):
    results = vectorstore.similarity_search_with_score(
        question,
        k=3
    )


    context_parts = []


    for document, score in results:
        context_parts.append(
            f"Page {document.metadata['page']}:\n"
            f"{document.page_content}"
        )


    context = "\n\n".join(context_parts)


    answer, elapsed = generate_answer(context, question)


    return results, context, answer, elapsed




failure_questions = [
     "What is the company's leave carry-forward limit?",
    "How many casual leaves can an employee take in a year?",
    "What is the exact notice period for resignation?",
    "What is the company's annual revenue?",
    "What is the CEO's date of birth?",
    "What are all the steps for reporting a workplace grievance?",
    "What are all the prohibited workplace behaviours?",
    "What should employees do when they discover a safety hazard?",
    "What are the rules for handling confidential company information?",
    "What are the consequences of misusing company resources?"
    
    "What is the CEO's favourite food?",
    "What is the CEO's date of birth?",
    "What is the company's annual revenue?",
    "What is the CEO's home address?",
    "How many casual leaves are provided per year?",
    "How should employees report an unexpected absence?",
    "What steps should employees follow before taking planned leave?",
    "What actions are considered unacceptable workplace conduct?",
    "Who can employees contact to raise workplace concerns?",
    "How should employees use company resources?"
]




print("\n========== ACTUAL FAILURE ANALYSIS ==========")


failure_table = []


for index, question in enumerate(failure_questions, start=1):


    print("\n----------------------------------------")
    print("Case:", index)
    print("Question:", question)


    results, context, answer, elapsed = retrieve_and_answer(question)


    print("\nRetrieved chunks:")


    for rank, (document, score) in enumerate(results, start=1):
        print(f"\nChunk {rank}")
        print("Page:", document.metadata["page"])
        print("Score:", round(score, 4))
        print("Content:", document.page_content)


    print("\nGenerated answer:", answer)
    print("Response time:", round(elapsed, 2), "seconds")


    print("\nCheck the retrieved chunks above.")
    print("If the correct information is missing, enter R.")
    print("If the correct information is present but answer is wrong or incomplete, enter G.")
    print("R = Retrieval failure, G = Generation failure")


    while True:
        failure_type = input("Failure type (R/G): ").strip().upper()


        if failure_type in ["R", "G"]:
            break


        print("Enter R or G.")


    if failure_type == "R":
        type_name = "Retrieval failure"
        fix = "Improve chunking, metadata, query wording, or retrieval search."
    else:
        type_name = "Generation failure"
        fix = "Improve the prompt to answer completely using only the retrieved evidence."


    failure_table.append(
        (question, answer, type_name, fix)
    )




print("\n========== FAILURE TABLE ==========")


print("Question | What went wrong | Type | Fix")


for question, answer, failure_type, fix in failure_table:
    print("\nQuestion:", question)
    print("What went wrong:", answer)
    print("Type:", failure_type)
    print("Fix:", fix)




all_documents = vectorstore.get(
    include=["documents", "metadatas"]
)


full_document = "\n\n".join(
    all_documents["documents"]
)




comparison_questions = [
    "What is the purpose of the employee handbook?",
    "How should employees report their absence?",
    "What are the expectations for workplace conduct?",
    "How can employees raise workplace concerns?",
    "How should employees submit planned leave requests?"
]




rag_correct = 0
full_correct = 0


rag_times = []
full_times = []


rag_token_estimates = []
full_token_estimates = []


print("\n========== FULL DOCUMENT VS RAG ==========")


for index, question in enumerate(comparison_questions, start=1):


    print("\n----------------------------------------")
    print("Question:", question)


    rag_docs = vectorstore.similarity_search(
        question,
        k=3
    )


    rag_context = "\n\n".join(
        document.page_content
        for document in rag_docs
    )


    rag_answer, rag_time = generate_answer(
        rag_context,
        question
    )


    full_answer, full_time = generate_answer(
        full_document,
        question
    )


    print("\nRAG Answer:", rag_answer)
    print("RAG Time:", round(rag_time, 2), "seconds")


    print("\nFull Document Answer:", full_answer)
    print("Full Document Time:", round(full_time, 2), "seconds")


    print("\nCompare both answers with the HR policy PDF.")


    while True:
        rag_mark = input("Is the RAG answer correct? (Y/N): ").strip().upper()
        if rag_mark in ["Y", "N"]:
            break


    while True:
        full_mark = input("Is the Full Document answer correct? (Y/N): ").strip().upper()
        if full_mark in ["Y", "N"]:
            break


    if rag_mark == "Y":
        rag_correct += 1


    if full_mark == "Y":
        full_correct += 1


    rag_times.append(rag_time)
    full_times.append(full_time)


    rag_token_estimates.append(len(rag_context) / 4)
    full_token_estimates.append(len(full_document) / 4)




print("\n========== FINAL COMPARISON ==========")


print("Questions tested:", len(comparison_questions))


print(
    "RAG accuracy:",
    round(rag_correct / 5 * 100, 2),
    "%"
)


print(
    "Full Document accuracy:",
    round(full_correct / 5 * 100, 2),
    "%"
)


print(
    "RAG average response time:",
    round(sum(rag_times) / 5, 2),
    "seconds"
)


print(
    "Full Document average response time:",
    round(sum(full_times) / 5, 2),
    "seconds"
)


print(
    "Estimated RAG input tokens:",
    round(sum(rag_token_estimates))
)


print(
    "Estimated Full Document input tokens:",
    round(sum(full_token_estimates))
)


print("\nCost comparison:")
print("Fewer input tokens generally mean lower input cost.")
print("Actual cost depends on the model's current token pricing.")


print("\n========== CONTEXT STRATEGY ==========")


print("Use the full document when it is short and fits comfortably within the model context window.")
print("Use RAG when documents are large, numerous, or only specific sections are needed.")


print("\nTask 4 analysis completed.")