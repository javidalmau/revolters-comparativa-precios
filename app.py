import os
import streamlit as st
import anthropic

# Inyectar st.secrets en os.environ antes de importar rag_pipeline
# (rag_pipeline lee las keys con os.getenv() al importarse)
for _k, _v in st.secrets.items():
    os.environ[_k] = str(_v)

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_community.tools.tavily_search import TavilySearchResults

from rag_pipeline import indexar_pdf, get_context

# ==================== CONFIG ====================
CLAUDE_MODEL = "claude-haiku-4-5-20251001"
PRECIO_REVOLTERS = 490

# ==================== INIT (cached) ====================
@st.cache_resource
def get_client():
    return anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])

@st.cache_resource
def init_index():
    indexar_pdf()
    return True

client = get_client()
init_index()

# ==================== LLM ====================
def call_claude(prompt_value):
    messages = []
    system = None
    for m in prompt_value.messages:
        if m.type == "system":
            system = m.content
        else:
            role = "user" if m.type == "human" else "assistant"
            messages.append({"role": role, "content": m.content})

    kwargs = {
        "model": CLAUDE_MODEL,
        "max_tokens": 512,
        "temperature": 0.2,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system

    resp = client.messages.create(**kwargs)
    return resp.content[0].text

# ==================== BÚSQUEDA ====================
def buscar_competidores(inputs):
    query = inputs["query"]
    pais = inputs["pais"]
    tavily = TavilySearchResults(max_results=5)
    resultados = tavily.invoke(f"bootcamp {query} {pais} precio")
    return "\n\n".join([f"Fuente: {r['url']}\n{r['content']}" for r in resultados])

# ==================== PROMPTS ====================
extractor_prompt = ChatPromptTemplate.from_template(
    "De estos resultados de búsqueda web sobre cursos en {pais}, extrae hasta 5 programas formativos comparables a un bootcamp de precio máximo de 1000€.\n"
    "Solo incluye programas completos: bootcamps, diplomas, certificaciones profesionales o programas integrales que cubran múltiples temas.\n"
    "Excluye másters y programas de grado universitario ya que el precio suele ser más alto. Precios por encima del máximo, ignoralos.\n"
    "Excluye cursos individuales de Udemy, Domestika, YouTube u otras plataformas que solo cubran un tema puntual.\n"
    "Para cada uno indica: Plataforma/Escuela - Nombre del programa - Precio en dólares.\n"
    "Si el precio está en moneda local de {pais}, conviértelo aproximadamente a dólares.\n"
    "Si no hay precio visible, escribe 'precio no disponible'.\n"
    "Solo incluye programas reales con URL verificable.\n\n"
    "Resultados de búsqueda:\n{resultados}"
)

pricing_prompt = ChatPromptTemplate.from_template(
    "Eres un analista de pricing para Revolters, un programa internacional de marketing con IA.\n\n"
    "Precio actual de Revolters: {precio_revolters}€\n\n"
    "Lo que Revolters cubre sobre '{query}' (según su programa):\n{contexto_revolters}\n\n"
    "Programas competidores encontrados en {pais}:\n{competidores}\n\n"
    "Basándote en estos datos responde:\n"
    "1. ¿Está Revolters bien posicionado en precio frente a estos competidores?\n"
    "2. ¿Los competidores en {pais} están teniendo ofertas, promociones o cambios de precio actualmente que tengamos que tener en cuenta para aplicar una promoción o plan de precio nosotros?"
)

# ==================== CHAINS ====================
extractor_chain = (
    {
        "resultados": RunnableLambda(buscar_competidores),
        "pais": RunnableLambda(lambda inputs: inputs["pais"]),
    }
    | extractor_prompt
    | RunnableLambda(call_claude)
)

pricing_chain = (
    {
        "contexto_revolters": RunnableLambda(lambda inputs: get_context(inputs["query"])),
        "competidores": extractor_chain,
        "query": RunnableLambda(lambda inputs: inputs["query"]),
        "pais": RunnableLambda(lambda inputs: inputs["pais"]),
        "precio_revolters": RunnableLambda(lambda _: PRECIO_REVOLTERS),
    }
    | pricing_prompt
    | RunnableLambda(call_claude)
)

# ==================== UI ====================
st.title("Análisis de Competidores — Revolters")

query = st.text_input("Búsqueda", placeholder="Ej: Quiero aprender n8n")
pais = st.selectbox("País", ["Peru", "Chile", "España", "Costa Rica", "Mexico"])

if st.button("Analizar", type="primary"):
    if not query.strip():
        st.warning("Por favor ingresa una búsqueda.")
    else:
        inputs = {"query": query.strip(), "pais": pais}

        with st.spinner(f"Buscando competidores para '{query}' en {pais}..."):
            competidores = extractor_chain.invoke(inputs)

        st.subheader("Competidores y precios")
        st.write(competidores)

        with st.spinner("Generando análisis estratégico..."):
            analisis = pricing_chain.invoke(inputs)

        st.subheader("Análisis estratégico")
        st.write(analisis)
