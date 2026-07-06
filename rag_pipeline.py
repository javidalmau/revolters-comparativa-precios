import os
import time
from dotenv import load_dotenv
 
load_dotenv()  # Cargar variables de entorno ANTES de leerlas
 
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import networkx as nx

# ==================== CONFIG ====================
 
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
 
PDF_PATH = "Revolters - AI Marketing Brochure.pdf"
 
DENSE_INDEX = "revolters-dense"
SPARSE_INDEX = "revolters-sparse"
 
# Modelos alojados en Pinecone (Inference API)
EMBED_MODEL_DENSE = "multilingual-e5-large"        # embedding denso (semántico, multilingüe)
EMBED_MODEL_SPARSE = "pinecone-sparse-english-v0"  # embedding sparse (léxico, tipo BM25)
RERANKER_MODEL = "bge-reranker-v2-m3"              # reranker multilingüe de Pinecone
 
VECTOR_K = 10   # resultados semánticos (índice denso)
SPARSE_K = 10   # resultados léxicos (índice sparse)
FINAL_K = 4     # contexto final tras el reranker

# ==================== PINECONE: CLIENTE E ÍNDICES ====================
 
pc = Pinecone(api_key=PINECONE_API_KEY)
 
if not pc.has_index(DENSE_INDEX):
    pc.create_index(
        name=DENSE_INDEX,
        dimension=1024,  # dimensión de multilingual-e5-large
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
 
if not pc.has_index(SPARSE_INDEX):
    pc.create_index(
        name=SPARSE_INDEX,
        metric="dotproduct",     # obligatorio para vectores sparse
        vector_type="sparse",    # índice sparse (sin dimensión fija)
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
 
# Esperar a que los índices estén listos
for _nombre in (DENSE_INDEX, SPARSE_INDEX):
    while not pc.describe_index(_nombre).status["ready"]:
        time.sleep(1)
 
dense_index = pc.Index(DENSE_INDEX)
sparse_index = pc.Index(SPARSE_INDEX)

# ==================== INDEXACIÓN DEL PDF ====================
 
def _embed_lote(textos, model, input_type):
    """Embebe textos en lotes (límite de la API de Pinecone Inference)."""
    BATCH = 96
    resultados = []
    for i in range(0, len(textos), BATCH):
        lote = textos[i:i + BATCH]
        res = pc.inference.embed(
            model=model,
            inputs=lote,
            parameters={"input_type": input_type, "truncate": "END"},
        )
        resultados.extend(res.data)
    return resultados
 
def indexar_pdf(forzar=False):
    """
    Carga el PDF, lo divide en chunks y hace upsert a los dos índices.
    Cada vector: id único + vector + metadata.
    Si los índices ya tienen datos, no re-indexa (salvo forzar=True).
    """
    stats = dense_index.describe_index_stats()
    if stats["total_vector_count"] > 0 and not forzar:
        print(f"Índices ya poblados ({stats['total_vector_count']} vectores). Skip indexación.")
        return
 
    # 1. Cargar el PDF y dividir en chunks
    loader = PyPDFLoader(PDF_PATH)
    documentos = loader.load()  # 1 "document" por página
 
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    docs = splitter.split_documents(documentos)
    print(f"PDF cargado: {len(docs)} chunks generados")
 
    # 2. Embeddings con los modelos de Pinecone Inference
    textos = [d.page_content for d in docs]
    dense_embs = _embed_lote(textos, EMBED_MODEL_DENSE, "passage")
    sparse_embs = _embed_lote(textos, EMBED_MODEL_SPARSE, "passage")
 
    # 3. Construir vectores (id único + vector + metadata) y upsert
    vectores_densos = []
    vectores_sparse = []
 
    for i, d in enumerate(docs):
        vec_id = f"chunk-{i}"  # id único
        metadata = {
            "texto": d.page_content,
            "pagina": int(d.metadata.get("page", -1)),
            "fuente": PDF_PATH,
        }
        vectores_densos.append({
            "id": vec_id,
            "values": dense_embs[i]["values"],
            "metadata": metadata,
        })
        vectores_sparse.append({
            "id": vec_id,
            "sparse_values": {
                "indices": sparse_embs[i]["sparse_indices"],
                "values": sparse_embs[i]["sparse_values"],
            },
            "metadata": metadata,
        })
 
    dense_index.upsert(vectors=vectores_densos, batch_size=100)
    sparse_index.upsert(vectors=vectores_sparse, batch_size=100)
    print(f"Upsert completado: {len(docs)} vectores en cada índice")

    # ==================== BÚSQUEDA HÍBRIDA ====================
 
def busqueda_hibrida(query):
    """Denso + sparse + reranker de Pinecone. Devuelve lista de strings (chunks)."""
    # --- embeddings de la query ---
    q_dense = pc.inference.embed(
        model=EMBED_MODEL_DENSE,
        inputs=[query],
        parameters={"input_type": "query"},
    ).data[0]["values"]
 
    q_sparse = pc.inference.embed(
        model=EMBED_MODEL_SPARSE,
        inputs=[query],
        parameters={"input_type": "query"},
    ).data[0]
 
    # --- candidatos de ambas fuentes ---
    res_dense = dense_index.query(
        vector=q_dense,
        top_k=VECTOR_K,
        include_metadata=True,
    )
    res_sparse = sparse_index.query(
        sparse_vector={
            "indices": q_sparse["sparse_indices"],
            "values": q_sparse["sparse_values"],
        },
        top_k=SPARSE_K,
        include_metadata=True,
    )
 
    # --- juntar y quitar duplicados (por id) ---
    candidatos = {}
    for m in list(res_dense["matches"]) + list(res_sparse["matches"]):
        if m["id"] not in candidatos:
            candidatos[m["id"]] = m["metadata"]["texto"]
 
    if not candidatos:
        return []
 
    # --- reranker de Pinecone: evalúa (query, chunk) como par ---
    documentos_rerank = [{"id": vid, "text": txt} for vid, txt in candidatos.items()]
 
    reranked = pc.inference.rerank(
        model=RERANKER_MODEL,
        query=query,
        documents=documentos_rerank,
        top_n=FINAL_K,
        return_documents=True,
    )
 
    return [r["document"]["text"] for r in reranked.data]

# ==================== GRAFO NETWORKX (GraphRAG) ====================
 
G = nx.DiGraph()
 
# --- Nodos: Módulos ---
G.add_node("Módulo 1", tipo="modulo", nombre="Fundamentos, Prompting y Productividad")
G.add_node("Módulo 2", tipo="modulo", nombre="Generación de Contenido con IA")
G.add_node("Módulo 3", tipo="modulo", nombre="IA para Análisis y Predicción")
G.add_node("Módulo 4", tipo="modulo", nombre="SEO y SEM impulsados por IA")
G.add_node("Módulo 5", tipo="modulo", nombre="Automatización con IA")
G.add_node("Módulo 6", tipo="modulo", nombre="IA para Branding y Redes Sociales")
G.add_node("Módulo 7", tipo="modulo", nombre="IA en Planificación y Gestión de Proyectos")
G.add_node("Módulo 8", tipo="modulo", nombre="Ética y Gobernanza")
 
# --- Nodos: Competencias ---
G.add_node("Productividad personal", tipo="competencia")
G.add_node("Creatividad aumentada y contenido generativo", tipo="competencia")
G.add_node("Visión estratégica y analítica", tipo="competencia")
G.add_node("Automatización y escala", tipo="competencia")
G.add_node("Liderazgo ético y sostenible", tipo="competencia")
 
# --- Nodos: Herramientas IA ---
G.add_node("ChatGPT", tipo="herramienta")
G.add_node("Canva", tipo="herramienta")
G.add_node("Midjourney", tipo="herramienta")
G.add_node("DALL-E", tipo="herramienta")
G.add_node("Google Analytics", tipo="herramienta")
G.add_node("n8n", tipo="herramienta")
G.add_node("Zapier", tipo="herramienta")
G.add_node("Make", tipo="herramienta")
G.add_node("Asana", tipo="herramienta")
G.add_node("Trello", tipo="herramienta")
 
# --- Relaciones: secuencia de módulos ---
G.add_edge("Módulo 1", "Módulo 2", relacion="precede_a")
G.add_edge("Módulo 2", "Módulo 3", relacion="precede_a")
G.add_edge("Módulo 3", "Módulo 4", relacion="precede_a")
G.add_edge("Módulo 4", "Módulo 5", relacion="precede_a")
G.add_edge("Módulo 5", "Módulo 6", relacion="precede_a")
G.add_edge("Módulo 6", "Módulo 7", relacion="precede_a")
G.add_edge("Módulo 7", "Módulo 8", relacion="precede_a")
 
# --- Relaciones: módulo -> competencia que desarrolla ---
G.add_edge("Módulo 1", "Productividad personal", relacion="desarrolla")
G.add_edge("Módulo 2", "Creatividad aumentada y contenido generativo", relacion="desarrolla")
G.add_edge("Módulo 3", "Visión estratégica y analítica", relacion="desarrolla")
G.add_edge("Módulo 4", "Automatización y escala", relacion="desarrolla")
G.add_edge("Módulo 5", "Automatización y escala", relacion="desarrolla")
G.add_edge("Módulo 6", "Creatividad aumentada y contenido generativo", relacion="desarrolla")
G.add_edge("Módulo 7", "Visión estratégica y analítica", relacion="desarrolla")
G.add_edge("Módulo 8", "Liderazgo ético y sostenible", relacion="desarrolla")
 
# --- Relaciones: herramienta -> módulo donde se usa ---
G.add_edge("ChatGPT", "Módulo 1", relacion="se_usa_en")
G.add_edge("Canva", "Módulo 2", relacion="se_usa_en")
G.add_edge("Midjourney", "Módulo 2", relacion="se_usa_en")
G.add_edge("DALL-E", "Módulo 2", relacion="se_usa_en")
G.add_edge("Google Analytics", "Módulo 3", relacion="se_usa_en")
G.add_edge("n8n", "Módulo 5", relacion="se_usa_en")
G.add_edge("Zapier", "Módulo 5", relacion="se_usa_en")
G.add_edge("Make", "Módulo 5", relacion="se_usa_en")
G.add_edge("Asana", "Módulo 7", relacion="se_usa_en")
G.add_edge("Trello", "Módulo 7", relacion="se_usa_en")
 
def chunk_desde_grafo(query):
    query_lower = query.lower()
 
    entidad_encontrada = None
 
    # 1. buscar coincidencia directa con el ID del nodo (ej. "ChatGPT", "Canva")
    for nodo in G.nodes:
        if nodo.lower() in query_lower:
            entidad_encontrada = nodo
            break
 
    # 2. si no hubo match, buscar en el atributo "nombre" (ej. "branding" -> Módulo 6)
    if not entidad_encontrada:
        for nodo, datos in G.nodes(data=True):
            nombre = datos.get("nombre", "")
            if nombre and nombre.lower() in query_lower:
                entidad_encontrada = nodo
                break
 
    # 3. tampoco -> buscar si alguna PALABRA del nombre aparece en la query
    if not entidad_encontrada:
        for nodo, datos in G.nodes(data=True):
            nombre = datos.get("nombre", "")
            if nombre:
                palabras_nombre = nombre.lower().split()
                if any(palabra in query_lower for palabra in palabras_nombre if len(palabra) > 4):
                    entidad_encontrada = nodo
                    break
 
    if not entidad_encontrada:
        return None
 
    relaciones_texto = []
 
    for _, vecino, datos in G.out_edges(entidad_encontrada, data=True):
        relaciones_texto.append(f"{entidad_encontrada} {datos['relacion']} {vecino}")
 
    for origen, _, datos in G.in_edges(entidad_encontrada, data=True):
        relaciones_texto.append(f"{origen} {datos['relacion']} {entidad_encontrada}")
 
    if not relaciones_texto:
        return None
 
    return "Relaciones del grafo: " + "; ".join(relaciones_texto) + "."

# ==================== CONTEXTO FINAL ====================
 
def get_context(query):
    """
    Combina la búsqueda híbrida (Pinecone) con el chunk del grafo (NetworkX)
    y devuelve el contexto como string listo para inyectar en el prompt.
    """
    contexto_partes = busqueda_hibrida(query)
 
    chunk_grafo = chunk_desde_grafo(query)
    if chunk_grafo:
        contexto_partes.append(chunk_grafo)
 
    return "\n".join(f"- {c}" for c in contexto_partes)
 
if __name__ == "__main__":
    indexar_pdf()
