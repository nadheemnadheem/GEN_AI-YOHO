from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_PATH = "Sample_HR_Policy_20_Pages (2).pdf"


loader = PyPDFLoader(PDF_PATH)
pages = loader.load()


print("Pages:", len(pages))


splitter_512 = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50
)


chunks_512 = splitter_512.split_documents(pages)


print("\nChunks (512/50):", len(chunks_512))


print("\n--- 3 Sample Chunks ---")


for i, chunk in enumerate(chunks_512[:3], start=1):
    print(f"\nSample Chunk {i}")
    print("Page Number:", chunk.metadata["page"] + 1)
    print("Content:", chunk.page_content)


splitter_256 = RecursiveCharacterTextSplitter(
    chunk_size=256,
    chunk_overlap=50
)


chunks_256 = splitter_256.split_documents(pages)


print("\nChunks (256/50):", len(chunks_256))


splitter_1024 = RecursiveCharacterTextSplitter(
    chunk_size=1024,
    chunk_overlap=50
)


chunks_1024 = splitter_1024.split_documents(pages)


print("Chunks (1024/50):", len(chunks_1024))


print("\n--- Chunk Overlap Explanation ---")
print("1. Overlap keeps some text from the previous chunk in the next chunk.")
print("2. It prevents important information from being lost at chunk boundaries.")
print("3. It helps preserve context when searching or retrieving documents.")