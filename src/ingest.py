import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


for k in ("OPENAI_API_KEY", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME_OPENAI", "PG_VECTOR_COLLECTION_NAME_GEMINI", "PDF_PATH"):
    v = os.getenv(k)
    if not v:
        raise RuntimeError(f"Environment variable {k} is not set")

PDF_PATH = os.getenv("PDF_PATH")

        

def ensure_ingestion(modelo="openai"):
    """Garante que exista ingestão para o modelo, caso contrário, executa a ingestão."""
    
    embeddings, collection_name = _get_embeddings_and_collection(modelo)
    
    store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True
    )
    result = store.similarity_search("teste", k=1)
    if not result:
        ingest_pdf(modelo=modelo)


def ingest_pdf(modelo="openai"):
    """Ingesta o conteúdo do PDF no banco de dados PostgreSQL usando PGVector."""
    
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_path = os.path.join(project_root, PDF_PATH)

    
    docs = PyPDFLoader(pdf_path).load()
    
    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=False
    ).split_documents(docs)

    if not splits:
        raise SystemExit("No text found in the PDF document.")
    
    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in ("", None)}
        )
        for d in splits
    ]
    ids = [f"doc-{modelo}-{i}" for i in range(len(enriched))]
    
    
    embeddings, collection_name  = _get_embeddings_and_collection(modelo=modelo)
    
    store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True
    )
    
    try:
        store.add_documents(documents=enriched, ids=ids)
        print(f"Ingestão concluída com sucesso na coleção '{collection_name}'.")
    except Exception as e:
        print(f"Erro durante a ingestão: {e}")
        raise



def _get_embeddings_and_collection(modelo="openai"):
    """Retorna embeddings e collection_name conforme o modelo escolhido."""
    if modelo == "openai":
        embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
        collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME_OPENAI")
    elif modelo == "gemini":
        embeddings = GoogleGenerativeAIEmbeddings(model=os.getenv("GOOGLE_EMBEDDING_MODEL", "gemini-embedding-001"))
        collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME_GEMINI", "documents_gemini")
    else:
        raise ValueError("Modelo inválido. Use 'openai' ou 'gemini'.") 
    return embeddings, collection_name


if __name__ == "__main__":
    ingest_pdf()