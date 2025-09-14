from search import search_prompt
from ingest import ensure_ingestion

def main():
    print("Chat iniciado. Digite 'sair' para encerrar.\n")
    
    modelo = input("Qual modelo deseja usar? (OpenAI/Gemini): ").strip().lower()
    
    if modelo not in ("openai", "gemini"):
        print("Modelo inválido. Usando OpenAI por padrão.")
        modelo = "openai"
        
    ensure_ingestion(modelo=modelo)
    
    while True:
        pergunta = input("PERGUNTA: ")
        if pergunta.lower() in ("sair", "exit", "quit"):
            print("Encerrando o chat.")
            break
        
        try:
            resposta = search_prompt(question=pergunta, modelo=modelo)
            print(f"RESPOSTA: {resposta}\n")
            print("-" * 50)
        except Exception as e:
            print(f"Erro ao processar a pergunta: {e}\n")

if __name__ == "__main__":
    main()