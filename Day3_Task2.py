import os


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma




PDF_PATH = "Sample_HR_Policy_20_Pages (2).pdf"
DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policy"




loader = PyPDFLoader(PDF_PATH)
pages = loader.load()


splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)


chunks = splitter.split_documents(pages)


for chunk in chunks:
    chunk.metadata["source"] = PDF_PATH
    chunk.metadata["page"] = chunk.metadata["page"] + 1


print("Pages loaded:", len(pages))
print("Chunks created:", len(chunks))




embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)




vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR
)




if vectorstore._collection.count() == 0:
    vectorstore.add_documents(chunks)
    print("\nDocuments embedded and stored in Chroma.")
else:
    print("\nExisting Chroma database found. Skipping re-embedding.")




print("Stored documents:", vectorstore._collection.count())




print("\n--- Reloading Chroma Database ---")


reloaded_db = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=DB_DIR
)


print("Chroma database reloaded successfully.")




def retrieve(query, k=3):
    results = reloaded_db.similarity_search_with_score(
        query,
        k=k
    )


    return results




questions = [
    "What is the purpose of this employee handbook?",
    "How should employees report their absence?",
    "What is the company's leave policy?",
    "What are the expectations for workplace conduct?",
    "How should employees raise workplace concerns?"
]




print("\n--- Retrieval Results ---")


submission_table = []


for question in questions:
    print("\nQuestion:", question)


    results = retrieve(question, k=3)


    for i, (document, score) in enumerate(results, start=1):
        print(f"\nTop Chunk {i}")
        print("Page:", document.metadata["page"])
        print("Score:", round(score, 4))
        print("Content:", document.page_content)


    top_page = results[0][0].metadata["page"]


    while True:
        relevant = input("\nIs the top chunk relevant? (Y/N): ").strip().upper()


        if relevant in ["Y", "N"]:
            break


        print("Please enter Y or N.")


    submission_table.append(
        (question, top_page, relevant)
    )




print("\n--- Submission Table ---")
print("Question | Top chunk page | Relevant (Y/N)")


for question, page, relevant in submission_table:
    print(f"{question} | {page} | {relevant}")