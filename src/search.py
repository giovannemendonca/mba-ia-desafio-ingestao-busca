import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableLambda
from langchain.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import GoogleGenerativeAI

load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.
- Sempre responda em frases completas, claras e diretas.
- Não devolva apenas numeros ou palavras soltas; insira-os em uma frase.
- A resposta deve ser natural, como se estivesse explicando para alguém.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


for k in ("OPENAI_API_KEY", "DATABASE_URL", "PG_VECTOR_COLLECTION_NAME_OPENAI", "PG_VECTOR_COLLECTION_NAME_GEMINI", "PDF_PATH"):
  v = os.getenv(k)
  if not v:
    raise RuntimeError(f"Environment variable {k} is not set")
  


def search_prompt(question=None, modelo="openai"):
    if not question:
        raise ValueError("A pergunta do usuário é obrigatória.")
    
    embeddings, llm, collection_name = _get_embeddings_llm_collection(modelo)
      
    store = PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=os.getenv("DATABASE_URL"),
        use_jsonb=True
    )
    
    results = store.similarity_search_with_score(question, k=10)
      
    contexto = "\n".join([doc.page_content for doc, score in results])
    
    add_context = RunnableLambda(lambda  _: {"contexto": contexto, "pergunta": question})
    
    prompt_template = PromptTemplate(
        input_variables=["contexto", "pergunta"],
        template=PROMPT_TEMPLATE
    )
    
    chain = add_context | prompt_template | llm
    
    result = chain.invoke({"pergunta": question})
    
    if modelo == "openai":
      return result.content
    else:
      return result

def _get_embeddings_llm_collection(modelo: str):
    """Retorna embeddings, LLM e nome da collection para o modelo escolhido."""
    if modelo == "openai":
        embeddings = OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
        llm = ChatOpenAI(model="gpt-5-mini", temperature=0)
        collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME_OPENAI")
    elif modelo == "gemini":
        embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("GOOGLE_EMBEDDING_MODEL", "gemini-embedding-001")
        )
        llm = GoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
        collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME_GEMINI")
    else:
        raise ValueError("Modelo inválido. Use 'openai' ou 'gemini'.")
    
    return embeddings, llm, collection_name