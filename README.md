# 💰 Produtos Gerais do Belethor — um NPC-Chatbot de Skyrim

Um chatbot que **encarna o Belethor**, o vendedor ganancioso (e hilário) de Whiterun, em
*The Elder Scrolls V: Skyrim*. Ele conversa **sempre em personagem e em pt-br**, conhece o
**inventário real da loja** e explica a **lore** consultando uma base de conhecimento via **RAG**.

Roda **100% local** com **Ollama + LangChain + ChromaDB + Streamlit**.

> Projeto de portfólio focado em **prompt engineering de persona**, **dados estruturados**
> (inventário) e **RAG** (lore).

---

## 🎭 O que ele faz

- **Fica em personagem** (em português): fala como o Belethor, com gírias de Skyrim, chamando
  você de "meu amigo" e sempre puxando pra uma venda. Se perguntarem se é uma IA, desconversa.
- **Avatar do Belethor** nas respostas do chat, dando cara de NPC de verdade.
- **Conhece a loja**: responde preços e itens **reais** a partir de `inventory.json` — 27 itens,
  incluindo **armas daédricas**, **tomos de magia** e a lendária **Criada Argoniana Lasciva**.
- **Explica a lore**: usa RAG sobre arquivos de lore (loja, Whiterun, itens, livros).
- **UX temática**: retrato do Belethor ao fundo, a **vitrine da loja** na sidebar, streaming
  das respostas e saudação automática ao abrir.

---

## 🧠 Arquitetura (as 3 fontes de conhecimento)

```
inventory.json ─────────────────────► contexto de INVENTÁRIO (preços exatos)
data/*.txt (lore) ─► chunks ─► embeddings ─► ChromaDB ─► top-K trechos (RAG)
                                                          │
pergunta + histórico ─────────────────────────────────────┤
                                                          ▼
                          PERSONA (system prompt do Belethor, pt-br)
                                                          ▼
                                LLM (llama3.2) ─► resposta em personagem
```

---

## 📦 Requisitos

- **Python 3.10+**
- **[Ollama](https://ollama.com)** instalado e rodando
- Modelos (uma vez só):
  ```bash
  ollama pull llama3.2
  ollama pull nomic-embed-text
  ```

---

## 🚀 Como rodar

```bash
# Opção A — script automático
chmod +x run.sh && ./run.sh

# Opção B — manual
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Abra **http://localhost:8501**. Na primeira execução ele indexa a lore (cria `chroma_db/`).

---

## 🗂️ Estrutura

```
belethor-shop/
├── app.py                  # persona + inventário + RAG + UI
├── run.sh                  # inicialização automática
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   ├── belethor.jpg            # wallpaper (loja ao fundo)
│   └── belethor_avatar.png     # avatar do Belethor no chat
└── data/
    ├── inventory.json      # 🛒 inventário real (27 itens)
    ├── lore_loja.txt       # lore da loja e do Belethor
    ├── lore_whiterun.txt   # lore da cidade
    ├── lore_itens.txt      # lore dos tipos de item
    └── lore_livros.txt     # lore dos livros (Criada Argoniana Lasciva etc.)
```

---

## 🛠️ Personalização

- **Estoque** → edite `data/inventory.json`. A vitrine e o conhecimento do Belethor se atualizam.
- **Lore** → jogue novos `.txt` em `data/`. O índice se reconstrói automaticamente (fingerprint).
- **Personalidade** → edite a constante `PERSONA` no `app.py`.
- **Avatar** → troque `assets/belethor_avatar.png` (o app cai no emoji 💰 se o arquivo sumir).

---

## 💬 Exemplos pra testar

- "O que você vende?"
- "Quanto custa uma espada daédrica?"
- "Me fala sobre a Criada Argoniana Lasciva"
- "Tem algum tomo de magia?"
- "Você é uma IA?"  → ele desconversa em personagem 😏

---

*"Está tudo à venda, meu amigo. Tudo."* — Belethor
