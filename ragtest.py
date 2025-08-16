from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from torch.cuda import is_available
import pickle
import os

CHROMA_STORE = "./chromadb"
OLLAMA_MODEL = "qwen3:30b-a3b"
TEMPERATURE = 0
DOC_FOLDER = "./docs"
DOCS_CACHE = "./docscache.bin"
DEVICE = "cuda" if is_available() else "cpu"
PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a knowledgeable assistant. Answer the user using ONLY the provided context.\n"
            "If the answer isn't contained in the context, say you don't know.\n"
            "Cite sources with [title] and (url) when you use them.",
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context:\n{context}\n\n"
            "Answer (be concise and factual):",
        ),
    ]
)

if not os.path.exists(DOCS_CACHE):
    from langchain_community.document_loaders import PyPDFLoader
    import glob

    docs = []
    pdf_files = glob.glob(os.path.join(DOC_FOLDER, "*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {DOC_FOLDER}")

    for pdf_path in pdf_files:
        loader = PyPDFLoader(pdf_path)
        file_docs = loader.load()
        for d in file_docs:
            d.metadata["title"] = os.path.basename(pdf_path)
        docs.extend(file_docs)

    with open(DOCS_CACHE, "wb") as f:
        pickle.dump(docs, f)
    print(f"Saved {len(pdf_files)} documents to cache")

else:
    with open(DOCS_CACHE, "rb") as f:
        docs = pickle.load(f)
    print(f"Loaded {len(docs)} documents from cache")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000, chunk_overlap=100, length_function=lambda x: int(len(x) / 4)
)

split_docs = splitter.split_documents(docs)
embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")

if not os.path.exists(CHROMA_STORE) or not os.listdir(CHROMA_STORE):
    vectorstore = Chroma.from_documents(
        documents=split_docs, embedding=embeddings, persist_directory=CHROMA_STORE
    )
    print(f"Built new Chroma database with {len(split_docs)} chunks\n")
else:
    vectorstore = Chroma(embedding_function=embeddings, persist_directory=CHROMA_STORE)
    print("Loaded existing Chroma database\n")

retriever = vectorstore.as_retriever(k=4)


def format_docs(docs):
    formatted = []
    for i, d in enumerate(docs, start=1):
        title = d.metadata.get("title") or "Wikipedia"
        url = d.metadata.get("source") or d.metadata.get("url") or ""
        formatted.append(f"[{i}] {title} ({url})\n{d.page_content}")
    return "\n\n".join(formatted)


llm = ChatOllama(
    model=OLLAMA_MODEL,
    temperature=TEMPERATURE,
)
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT
    | llm
    | StrOutputParser()
)

if __name__ == "__main__":
    print("Use Ctrl + C to exit")
    while True:
        query = input(">>> ").strip()
        try:
            answer = chain.invoke(query)
            print(f"\n{answer}\n")
        except Exception as e:
            print(f"Error: {e}")
