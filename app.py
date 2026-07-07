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

from rag_pipeline import indexar_pdf, get_context, CURSOS

# ==================== CONFIG ====================
CLAUDE_MODEL = "claude-haiku-4-5-20251001"

# Precio por curso (ajustar el de Productividad cuando esté definido)
PRECIOS_REVOLTERS = {
    "Marketing": 490,
    "Productividad": 250,
}

# Templates de búsqueda
QUERY_TEMPLATES = [
    "Compara programas que enseñen los fundamentos del prompting y productividad con Inteligencia Artificial",
    "Compara programas que enseñen generación de contenido con Inteligencia Artificial",
    "Compara programas que enseñen Inteligencia Artificial para el analisis y predicción",
    "Compara programas que enseñen SEO y SEM impulsados por Inteligencia Artificial",
    "Compara programas que enseñen automatización con Inteligencia Artificial",
    "Compara programas que enseñen Inteligencia Artificial para Branding y redes sociales",
    "Compara programas que enseñen Inteligencia Artificial en planificación y gestión de proyectos",
]

# ==================== INIT (cached) ====================
@st.cache_resource
def get_client():
    return anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])

@st.cache_resource
def init_index():
    for c in CURSOS:
        indexar_pdf(c["pdf"], c["curso"])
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
        "max_tokens": 1024,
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
    "De estos resultados de búsqueda web sobre cursos en {pais}, extrae 3 programas formativos comparables a un bootcamp de precio máximo de 1000 dólares.\n"
    "Solo incluye programas completos: bootcamps, diplomas, certificaciones profesionales o programas integrales que cubran múltiples temas.\n"
    "Excluye másters y programas de grado universitario ya que el precio suele ser más alto. Precios por encima del máximo, ignoralos.\n"
    "Excluye cursos individuales de Udemy, Domestika, YouTube u otras plataformas que solo cubran un tema puntual.\n"
    "Para cada uno indica: Plataforma/Escuela - Nombre del programa - Precio en dólares.\n"
    "Si el precio está en moneda local de {pais}, conviértelo aproximadamente a dólares.\n"
    "Si no hay precio visible, escribe 'precio no disponible'.\n"
    "Solo incluye programas reales con URL verificable.\n\n"
    "Resultados de búsqueda:\n{resultados}"
)

analisis_prompt = ChatPromptTemplate.from_template(
    "Eres un analista de competitividad para Revolters, específicamente para su programa internacional de {curso} con IA.\n\n"
    "Precio actual del programa: {precio_revolters}$\n\n"
    "Lo que el programa de {curso} de Revolters cubre sobre '{query}' (según su temario):\n{contexto_revolters}\n\n"
    "Programas competidores encontrados en {pais}:\n{competidores}\n\n"
    "Basándote en estos datos responde:\n"
    "1. ¿Está Revolters bien posicionado en precio frente a estos competidores? Dame un analisis muy breve y resumido.\n"
    "2. ¿Qué ofrecen estos competidores en {pais} en terminos de contenido, herramientas a aprender, formato de clases, duración, certificación, número de docentes, etc.?\n"
)

# ==================== CHAINS ====================
# Extractor: busca competidores en la web y los estructura
extractor_chain = (
    {
        "resultados": RunnableLambda(buscar_competidores),
        "pais": RunnableLambda(lambda inputs: inputs["pais"]),
    }
    | extractor_prompt
    | RunnableLambda(call_claude)
)

# Análisis: recibe los competidores YA calculados (evita re-ejecutar
# la búsqueda de Tavily y la llamada a Claude del extractor)
analisis_chain = (
    {
        "contexto_revolters": RunnableLambda(
            lambda inputs: get_context(inputs["query"], curso=inputs["curso"])
        ),
        "competidores": RunnableLambda(lambda inputs: inputs["competidores"]),
        "query": RunnableLambda(lambda inputs: inputs["query"]),
        "pais": RunnableLambda(lambda inputs: inputs["pais"]),
        "curso": RunnableLambda(lambda inputs: inputs["curso"]),
        "precio_revolters": RunnableLambda(
            lambda inputs: PRECIOS_REVOLTERS[inputs["curso"]]
        ),
    }
    | analisis_prompt
    | RunnableLambda(call_claude)
)

# ==================== UI ====================
st.title("Análisis de Competidores — Revolters")

query = st.selectbox("Búsqueda", QUERY_TEMPLATES)
pais = st.selectbox("País", ["Peru", "Chile", "España", "Mexico"])
curso = st.selectbox("Curso Revolters", ["Marketing", "Productividad"])

if st.button("Analizar", type="primary"):
    inputs = {"query": query, "pais": pais, "curso": curso}

    with st.spinner(f"Buscando competidores para '{query}' en {pais}..."):
        competidores = extractor_chain.invoke(inputs)

    st.subheader("Competidores y precios")
    st.write(competidores)

    with st.spinner("Generando análisis estratégico..."):
        analisis = analisis_chain.invoke({**inputs, "competidores": competidores})

    st.subheader("Análisis estratégico")
    st.write(analisis)