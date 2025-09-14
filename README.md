# Desafio MBA Engenharia de Software com IA - Full Cycle

Este projeto implementa um **sistema de perguntas e respostas** baseado em **RAG (Retrieval Augmented Generation)**, usando documentos PDF como fonte de conhecimento.  

Ele utiliza **PostgreSQL com extensão pgvector** para armazenamento de embeddings, e suporta dois modelos de IA:  
- **OpenAI (GPT-5-mini + embeddings)**  
- **Google Gemini (Gemini Flash + embeddings)**  

O usuário pode escolher qual modelo usar no chat, e o sistema garante automaticamente a **ingestão dos documentos PDF** caso ainda não tenha sido feita.

---

## 🚀 Tecnologias utilizadas

- **[LangChain](https://www.langchain.com/)** → Orquestração de LLMs e fluxos RAG  
- **[OpenAI](https://platform.openai.com/)** → Embeddings (`text-embedding-3-small`) e LLM (`gpt-5-mini`)  
- **[Google Gemini](https://ai.google.dev/)** → Embeddings (`gemini-embedding-001`) e LLM (`gemini-2.5-flash-lite`)  
- **[PostgreSQL + pgvector](https://github.com/pgvector/pgvector)** → Banco vetorial para busca semântica  
- **[Docker + Docker Compose](https://docs.docker.com/compose/)** → Infraestrutura do banco PostgreSQL  
- **Python 3.10+** com pacotes:
  - `langchain`, `langchain-openai`, `langchain-google-genai`
  - `langchain-postgres`, `langchain-community`
  - `python-dotenv`

---

## 📂 Estrutura do projeto

```
.
├── docker-compose.yml        # Configuração do PostgreSQL com pgvector
├── document.pdf              # Documento de referência a ser ingerido
├── requirements.txt          # Dependências do Python
└── src
    ├── chat.py               # Interface de chat (CLI)
    ├── ingest.py             # Lógica de ingestão do PDF
    └── search.py             # Busca semântica + construção de prompts
```

---

## ⚙️ Configuração

1. **Clonar o repositório**
   ```bash
   git clone git@github.com:giovannemendonca/mba-ia-desafio-ingestao-busca.git
   cd mba-ia-desafio-ingestao-busca
   ```

2. **Subir o banco PostgreSQL com pgvector**
   ```bash
   docker compose up -d
   ```

   O banco ficará acessível em:
   ```
   host=localhost
   port=5433
   user=postgres
   password=postgres
   database=rag
   ```

3. **Configurar variáveis de ambiente**  
   Crie um arquivo `.env` na raiz do projeto com:

   ```ini
   # Credenciais OpenAI
   OPENAI_API_KEY=your_openai_key
   OPENAI_EMBEDDING_MODEL=text-embedding-3-small
   PG_VECTOR_COLLECTION_NAME_OPENAI=docs_openai

   # Credenciais Google Gemini
   GOOGLE_API_KEY=your_google_api_key
   GOOGLE_EMBEDDING_MODEL=gemini-embedding-001
   PG_VECTOR_COLLECTION_NAME_GEMINI=docs_gemini

   # Banco
   DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/rag

   # PDF
   PDF_PATH=document.pdf
   ```

4. **Instalar dependências Python**
   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows

   pip install -r requirements.txt
   ```

---

## ▶️ Execução

1. **Rodar o chat**
   ```bash
   python src/chat.py
   ```

2. **Exemplo de uso**
   ```
   Chat iniciado. Digite 'sair' para encerrar.

   Qual modelo deseja usar? (OpenAI/Gemini): openai
   Dados já existem na coleção 'docs_openai'. Ingestão não necessária.
   PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
   RESPOSTA: O faturamento da empresa SuperTechIABrazil foi de R$ 10.000.000,00.
   ```

   Se escolher `gemini`:
   ```
   Qual modelo deseja usar? (OpenAI/Gemini): gemini
   Nenhum dado encontrado na coleção 'docs_gemini'. Iniciando ingestão...
   Ingestão concluída com sucesso na coleção 'docs_gemini'.
   ```

---

## 📌 Características

- **RAG (Retrieval-Augmented Generation)** → garante que a resposta seja **sempre baseada no PDF ingerido**  
- **Multimodelos** → usuário pode escolher **OpenAI** ou **Gemini**  
- **Ingestão automática** → se não houver embeddings na coleção, o sistema ingere o PDF  
- **Respostas naturais** → prompt força a saída em frases completas, claras e contextuais  
- **Extensível** → fácil adicionar novos modelos de embeddings/LLM  

---

## 🧪 Testando ingestão manualmente

Se quiser rodar apenas a ingestão sem iniciar o chat:
```bash
python src/ingest.py
```

---

## 🛠️ Próximos passos (ideias de evolução)

- Adicionar **interface web** (Streamlit ou FastAPI)  
- Suporte a múltiplos documentos por vez  
- Melhorar logs e monitoramento  
- Deploy em nuvem (AWS/DigitalOcean)  
