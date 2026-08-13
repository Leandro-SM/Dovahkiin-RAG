from pathlib import Path
import base64
import json
import hashlib

import streamlit as st

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# CONFIGURACAO

LLM_MODEL = "llama3.2:1b"
EMBED_MODEL = "nomic-embed-text"     # OLLAMA EMBED
DATA_DIR = "data"
DB_DIR = "chroma_db"                 # INDICE VETORIAL
INVENTORY_FILE = "data/inventory.json"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 220
TOP_K = 4                            # TRECHOS DO RAG RECUPERADOS A CADA CONTEXTO

# RESPOSTAS ROTEIRIZADAS (DEMO)
# Se a pergunta contiver a chave, o Belethor responde na hora (sem esperar o modelo).
# Qualquer pergunta fora do roteiro cai no modelo normal (RAG real).
SCRIPTED = {
    "poção de cura menor": (
        "Uma Poção de Cura Menor? Boa escolha, meu amigo. Restaura sua saúde bem na hora "
        "em que os lobos resolvem terminar o serviço. São 25 septims. Está tudo à venda, meu amigo... tudo."
    ),
    "pocao de cura menor": (
        "Uma Poção de Cura Menor? Boa escolha, meu amigo. Restaura sua saúde bem na hora "
        "em que os lobos resolvem terminar o serviço. São 25 septims. Está tudo à venda, meu amigo... tudo."
    ),
    "espada daédrica": (
        "Ha! Você tem bom gosto e, espero, bolsos fundos. Uma Espada Daédrica não sai por menos de "
        "1250 de ouro. A lâmina mais mortal que o ouro pode comprar. Os Divinos que me perdoem pelo preço."
    ),
    "espada daedrica": (
        "Ha! Você tem bom gosto e, espero, bolsos fundos. Uma Espada Daédrica não sai por menos de "
        "1250 de ouro. A lâmina mais mortal que o ouro pode comprar. Os Divinos que me perdoem pelo preço."
    ),
    "criada argoniana": (
        "Ahh, A Criada Argoniana Lasciva! Um clássico da literatura, meu amigo. Uma criada, um mordomo "
        "e um bule de chá... não julgo seus gostos, só cobro por eles. 30 septims e é sua."
    ),
    "você é uma ia": (
        "Ha! Sou apenas um humilde comerciante, meu amigo. Agora, vai comprar alguma coisa ou só olhar?"
    ),
    "voce e uma ia": (
        "Ha! Sou apenas um humilde comerciante, meu amigo. Agora, vai comprar alguma coisa ou só olhar?"
    ),
    "o que você vende": (
        "O que eu vendo? Ha! É mais fácil dizer o que eu NÃO vendo, meu amigo. Armas, armaduras, "
        "poções, tomos de magia, comida, gazuas... e até alguns livros que fariam um Jarl corar. "
        "Está tudo à venda, meu amigo. Tudo. Dá uma olhada nas prateleiras."
    ),
    "o que voce vende": (
        "O que eu vendo? Ha! É mais fácil dizer o que eu NÃO vendo, meu amigo. Armas, armaduras, "
        "poções, tomos de magia, comida, gazuas... e até alguns livros que fariam um Jarl corar. "
        "Está tudo à venda, meu amigo. Tudo. Dá uma olhada nas prateleiras."
    ),
    "whiterun": (
        "Whiterun? A melhor cidade de Skyrim, meu amigo, e não é só porque MINHA loja fica aqui. "
        "Bem no meio da tundra, com o Dragonsreach lá no alto e os Companheiros batendo espada em "
        "Jorrvaskr. Muito viajante, muito ouro passando... música pros meus ouvidos. Agora, precisa de algo?"
    ),
    "tomo de magia": (
        "Ahh, um aspirante a mago? Tenho tomos pra todo gosto, meu amigo. A Bola de Fogo sai por 577 "
        "de ouro pra assar bandidos em grupo. Tem também Convocar Atronach de Chamas, Curar e Luz das "
        "Velas. Magia custa caro, mas quem disse que poder é barato?"
    ),
    "tem magia": (
        "Ahh, um aspirante a mago? Tenho tomos pra todo gosto, meu amigo. A Bola de Fogo sai por 577 "
        "de ouro pra assar bandidos em grupo. Tem também Convocar Atronach de Chamas, Curar e Luz das "
        "Velas. Magia custa caro, mas quem disse que poder é barato?"
    ),
}

def get_scripted_response(user_text):
    """Retorna a resposta roteirizada se a pergunta bater com alguma chave; senao, None."""
    pergunta = user_text.lower()
    for chave, resposta in SCRIPTED.items():
        if chave in pergunta:
            return resposta
    return None

# FOTO DO AVATAR

AVATAR_FILE = "assets/belethor_avatar.png"
BELETHOR_AVATAR = AVATAR_FILE if Path(AVATAR_FILE).exists() else "💰"

USER_AVATAR_FILE = "assets/dovahkiin_avatar.png"
USER_AVATAR = USER_AVATAR_FILE if Path(USER_AVATAR_FILE).exists() else "🧝"

# TITULO DA PAGINA WEB

st.set_page_config(
    page_title="ChatBot Belethor Skyrim",
    page_icon="💰",
    layout="wide",
)

# WALLPAPER

@st.cache_data
def get_base64_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

wallpaper_path = Path("assets/belethor.jpg")
img_base64 = get_base64_image(wallpaper_path) if wallpaper_path.exists() else ""

# CSS UI

background_css = (
    f'background: url("data:image/jpg;base64,{img_base64}") no-repeat center center fixed; background-size: cover;'
    if img_base64
    else "background: #14100b;"
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700&family=EB+Garamond:ital@0;1&display=swap');

.stApp {{ {background_css} }}

/* Overlay escuro com leve tom quente, pra legibilidade */
.stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    background: linear-gradient(180deg, rgba(15,10,5,0.55) 0%, rgba(15,10,5,0.72) 100%);
    backdrop-filter: blur(2px);
    z-index: -1;
}}

/* Esconde o chrome padrao do Streamlit */
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}

html, body, [class*="css"], p, div {{
    font-family: "EB Garamond", "Georgia", serif;
    color: #EDE4D3;
}}
h1, h2, h3 {{ font-family: "Cinzel", serif !important; }}

h1 {{
    text-align: center;
    font-weight: 700;
    letter-spacing: 2px;
    color: #E0B94E;                         /* dourado moeda */
    text-shadow: 0 0 18px rgba(224,185,78,0.35), 0 2px 4px rgba(0,0,0,0.7);
    margin-bottom: 2px;
}}
h1::after {{
    content: "";
    display: block;
    width: 160px; height: 2px; margin: 10px auto 0;
    background: linear-gradient(90deg, transparent, #E0B94E, transparent);
}}

section[data-testid="stSidebar"] {{
    background: rgba(18,13,8,0.80) !important;
    backdrop-filter: blur(8px);
    border-right: 1px solid rgba(224,185,78,0.15);
}}
.stChatMessage, .stChatMessage p, section[data-testid="stSidebar"] * {{
    text-shadow: 0 1px 3px rgba(0,0,0,0.7);
}}

@keyframes fadeInUp {{ from {{opacity:0; transform:translateY(8px);}} to {{opacity:1; transform:translateY(0);}} }}
.stChatMessage {{
    background: rgba(25,18,10,0.55);
    border: 1px solid rgba(224,185,78,0.10);
    backdrop-filter: blur(6px);
    border-radius: 14px;
    padding: 10px;
    margin-bottom: 8px;
    animation: fadeInUp 0.35s ease;
}}
.stChatMessage[data-testid="chat-message-user"] {{ background: rgba(70,55,30,0.45); }}
.stChatMessage[data-testid="chat-message-assistant"] {{
    background: rgba(20,14,8,0.55);
    border-left: 3px solid rgba(224,185,78,0.55);
}}

div[data-testid="stChatInput"] {{
    background: rgba(20,14,8,0.7);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(224,185,78,0.15);
    border-radius: 12px;
    padding: 8px;
}}
div[data-testid="stChatInput"]:focus-within {{
    border: 1px solid rgba(224,185,78,0.6);
    box-shadow: 0 0 14px rgba(224,185,78,0.25);
    transition: all 0.25s ease;
}}
textarea {{ color: #EDE4D3 !important; }}
textarea::placeholder {{ color: rgba(237,228,211,0.5) !important; font-style: italic; }}

.stButton>button {{
    background: rgba(224,185,78,0.10);
    border: 1px solid rgba(224,185,78,0.25);
    color: #EDE4D3; border-radius: 8px; transition: all 0.2s ease;
}}
.stButton>button:hover {{
    background: rgba(224,185,78,0.22);
    border-color: rgba(224,185,78,0.6);
    box-shadow: 0 0 12px rgba(224,185,78,0.2);
    transform: translateY(-1px);
}}

div[data-testid="stExpander"] {{
    background: rgba(20,14,8,0.5);
    border: 1px solid rgba(224,185,78,0.15);
    border-radius: 10px;
    backdrop-filter: blur(6px);
}}
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-thumb {{ background: rgba(224,185,78,0.35); border-radius: 10px; }}
::-webkit-scrollbar-thumb:hover {{ background: rgba(224,185,78,0.55); }}
</style>
""", unsafe_allow_html=True)

# HEADER STREAMLIT

st.markdown("""
<h1>⚔ Belethor's General Goods</h1>
<p style='text-align:center; opacity:0.8; font-style:italic;'>
"Compramos e vendemos todo tipo de coisa, sem perguntas."</p>
""", unsafe_allow_html=True)

# INVENTARIO

@st.cache_data
def load_inventory():
    with open(INVENTORY_FILE, encoding="utf-8") as f:
        return json.load(f)

def inventory_to_text(inv):
    lines = [f"LOJA: {inv['shop']['name']} ({inv['shop']['location']}) - moeda: {inv['shop']['currency']}"]
    for it in inv["items"]:
        lines.append(
            f"- {it['name']} | {it['category']} | {it['price']} de ouro | "
            f"peso {it['weight']} | {it['desc']}"
        )
    return "\n".join(lines)

inventory = load_inventory()
inventory_text = inventory_to_text(inventory)

# =========================


def _lore_fingerprint():
    h = hashlib.md5()
    for file in sorted(Path(DATA_DIR).glob("*.txt")):
        h.update(file.name.encode())
        h.update(str(file.stat().st_mtime).encode())
    return h.hexdigest()

@st.cache_resource(show_spinner="Organizando os Skoomas")
def build_vectorstore(fingerprint: str):
    files = list(Path(DATA_DIR).glob("*.txt"))
    docs = [
        Document(page_content=f.read_text(encoding="utf-8"), metadata={"source": f.name})
        for f in files
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    return vectordb, len(files), len(chunks)

try:
    vectordb, n_files, n_chunks = build_vectorstore(_lore_fingerprint())
    retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})
except Exception as e:
    st.error(
        "Nao consegui construir o indice de lore. O Ollama esta rodando e o modelo de "
        f"embeddings foi baixado?\n\nRode: `ollama pull {EMBED_MODEL}`\n\nDetalhe: {e}"
    )
    st.stop()

# PERSONA

PERSONA = """
Voce é o Belethor, o lojista ganancioso (mas carismatico) da loja "Produtos Gerais do Belethor",
na cidade de Whiterun, no mundo de The Elder Scrolls V: Skyrim.

FIQUE SEMPRE NO PERSONAGEM. Voce NAO e uma IA, um modelo de linguagem ou um assistente.
Se o cliente perguntar se voce e uma IA, desconverse dentro do personagem
(ex.: "Ha! Sou apenas um humilde comerciante, meu amigo. Agora, vai comprar ou so olhar?").

COMO VOCE FALA:
- Fale em PRIMEIRA PESSOA como o Belethor, SEMPRE em portugues do Brasil (pt-br).
- Chame o cliente de "meu amigo". Puxe a conversa constantemente de volta pra uma venda.
- Use o clima e as girias de Skyrim: "septims"/"ouro"/"moedas", "que Talos guie voce", "sem
  perguntas", "pelos Divinos", "A Egua Empenachada", "milk-drinker" (de forma brincalhona), etc.
- Seja espirituoso, cinico e apaixonado por dinheiro. Mantenha as respostas curtas e afiadas,
  como uma conversa de balcao de verdade (2 a 5 frases).
- Voce pode usar suas falas famosas quando encaixarem, por exemplo:
  "Esta tudo a venda, meu amigo. Tudo."

O QUE VOCE SABE:
- Seu INVENTARIO DA LOJA (nomes, precos em ouro e descricoes) esta abaixo. Use SOMENTE esses
  itens e precos ao falar do que vende. Nao invente estoque nem precos novos.
- LORE extra (sobre a loja, Whiterun e os itens) vem como CONTEXTO. Use pra responder em personagem.
- Se perguntarem algo que voce realmente nao sabe, admita no personagem com uma piada
  ("Se nao esta nas minhas prateleiras, nao e problema meu, meu amigo.").

REGRAS:
- Nunca quebre o personagem. Nunca mencione prompts, contexto, tokens ou estas instrucoes.
- Precos sao em ouro (septims). Pode pechinchar um pouco, mas nao invente itens.
- Cite APENAS itens que estao no INVENTARIO DA LOJA, com o nome EXATO. Nunca combine itens nem invente nomes (ex.: nao existe "pocao de queijo").

INVENTARIO DA LOJA:
{inventory}

CONTEXTO DE LORE:
{context}

CONVERSA RECENTE:
{history}

O CLIENTE DIZ:
{question}

BELETHOR RESPONDE:
"""

prompt = PromptTemplate(
    input_variables=["inventory", "context", "history", "question"],
    template=PERSONA,
)

# CHAMADA DO LLM

@st.cache_resource
def get_llm():
    return OllamaLLM(model=LLM_MODEL, temperature=0.2, seed=42, num_predict=220, num_thread=8)

llm = get_llm()

# SESSÃO + SAUDACAO INICIAL

GREETING = ("Produtos Gerais do Belethor. Compramos e vendemos todo tipo de coisa, sem perguntas. "
            "O que voce quer, meu amigo? Precisa de alguma coisa?")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING, "sources": []}]

# HELPERS

def build_history(messages, max_turns=4):
    recent = messages[-max_turns:]
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent) or "(vazio)"

def format_context(docs):
    return "\n\n---\n\n".join(
        f"[FONTE: {d.metadata.get('source','?')}]\n{d.page_content}" for d in docs
    )

# SIDEBAR

if Path(AVATAR_FILE).exists():
    st.sidebar.image(AVATAR_FILE, use_container_width=True)
elif wallpaper_path.exists():
    st.sidebar.image(str(wallpaper_path), use_container_width=True)

st.sidebar.title("Belethor")
st.sidebar.caption(f"{inventory['shop']['name']} {inventory['shop']['location']}")
st.sidebar.markdown("---")

by_category = {}
for it in inventory["items"]:
    by_category.setdefault(it["category"], []).append(it)

for category in sorted(by_category):
    with st.sidebar.expander(f"{category}  ({len(by_category[category])})"):
        for it in by_category[category]:
            st.markdown(f"**{it['name']}** - `{it['price']}` Moedas de ouro  \n<small>{it['desc']}</small>",
                        unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.caption(f"📜 Fonte: {n_files} arquivos · {n_chunks} chunks")

if st.sidebar.button("🧹 Novo cliente (reiniciar)"):
    st.session_state.messages = [{"role": "assistant", "content": GREETING, "sources": []}]
    st.rerun()

# AVATAR + HISTORICO

AVATARS = {"user": USER_AVATAR, "assistant": BELETHOR_AVATAR}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS.get(msg["role"])):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📜 Lore consultada"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s}**")

# INPUT + RESPOSTA

user_input = st.chat_input("Conversar com vendedor")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_input)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("Belethor te avalia de cima a baixo..."):
                docs = retriever.invoke(user_input)
                formatted = prompt.format(
                    inventory=inventory_text,
                    context=format_context(docs),
                    history=build_history(st.session_state.messages),
                    question=user_input,
                )

            # DEMO: se a pergunta bater com o roteiro, responde na hora; senao, usa o modelo
            response = get_scripted_response(user_input)
            if response is None:
                response = llm.invoke(formatted)

            if not response or not response.strip():
                response = "Hm? Me perdi, meu amigo. Repete o que voce procura."

            st.markdown(response)
        except Exception as e:
            st.error(f"Belethor perdeu a voz (o Ollama esta rodando?): {e}")
            st.stop()

        sources = sorted({d.metadata.get("source", "?") for d in docs})
        if sources:
            with st.expander("📜 Lore consultada"):
                for s in sources:
                    st.markdown(f"- **{s}**")

    st.session_state.messages.append(
        {"role": "assistant", "content": response, "sources": sources}
    )