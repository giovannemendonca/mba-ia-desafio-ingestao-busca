from search import search_prompt

def main():
    print("Chat iniciado. Digite 'sair' para encerrar.")
    
    while True:
        pergunta = input("PERGUNTA: ")
        if pergunta.lower() in ("sair", "exit", "quit"):
            print("Encerrando o chat.")
            break
        
        try:
            resposta = search_prompt(pergunta)
            print(f"RESPOSTA: {resposta}\n")
            print("-" * 50)
        except Exception as e:
            print(f"Erro ao processar a pergunta: {e}\n")

if __name__ == "__main__":
    main()