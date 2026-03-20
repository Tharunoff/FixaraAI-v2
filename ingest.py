import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

docs = []
for f in os.listdir("docs"):
    if f.endswith(".pdf"):
        print(f"Loading {f}...")
        loader = PyMuPDFLoader(f"docs/{f}")
        docs.extend(loader.load())

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50
)
chunks = splitter.split_documents(docs)

print(f"Creating embeddings for {len(chunks)} chunks...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectordb = Chroma.from_documents(
    chunks, embeddings, persist_directory="db"
)
vectordb.persist()
print(f"Done. Indexed {len(chunks)} chunks from {len(docs)} pages.")