from langchain_community.document_loaders import TextLoader,PyPDFLoader,Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
import os 
from dotenv import load_dotenv
load_dotenv()
groq_api = os.getenv("GROQ_API_KEY")
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path




def load_documents(file_paths):
    documents = []
    for file_path in file_paths:
        extension = Path(file_path).suffix.lower()

        if extension == ".pdf":
            loader = PyPDFLoader(file_path)
        elif extension == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif extension == ".docx":
            loader = Docx2txtLoader(file_path)
        else:
            raise ValueError(f"Unsupported file type: {extension}")
        
        loaded_docs = loader.load()

        for doc in loaded_docs:
            doc.metadata["source"] = Path(file_path).name

        documents.extend(loaded_docs)
    return documents


def initialize_rag(file_paths):
    
    documents = load_documents(file_paths)

    chunks = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    final_documents = chunks.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(
        documents=final_documents , 
        embedding=embeddings
    )
    
    model = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=groq_api
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system","""You are a helpful AI assistant.
        Answer the user's question using ONLY the provided context.

        If the answer is not present in the context,
        clearly say that you don't know.
        
        context:"{context}"
        """),
        ("human", "{query}")
    ])

    chain = prompt|model
    return db,chain



def get_answer(query, db, chain):

    context_text = db.similarity_search(
        query=query,
        k=6
    )
    context_parts = []

    for doc in context_text:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")
        context_parts.append(
            f"""
            Source: {source}
            Page: {page}
            Content: {doc.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    result = chain.invoke({
        "query": query,
        "context": context
    })
    return result.content





