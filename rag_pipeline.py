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

# Cursos a indexar: pdf + nombre del curso (se usa como metadato y prefijo de ID)
CURSOS = [
    {"pdf": "Revolters - AI Marketing Brochure.pdf", "curso": "Marketing"},
    {"pdf": "Programa Internacional de Inteligencia Artificial y Productividad.pdf", "curso": "Productividad"},
]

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

# ==================== INDEXACIÓN DE PDFs ====================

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

def curso_ya_indexado(curso):
    """Comprueba si ya existen vectores de este curso (por prefijo de ID)."""
    prefijo = f"{curso.lower()}-"
    for lote_ids in dense_index.list(prefix=prefijo, limit=1):
        if lote_ids:
            return True
    return False

def indexar_pdf(pdf_path, curso, forzar=False):
    """
    Carga UN pdf, lo divide en chunks y hace upsert a los dos índices,
    con el metadato 'curso' y un ID prefijado por curso (evita colisiones).
    Si ese curso ya está indexado, no re-indexa (salvo forzar=True).
    """
    if not forzar and curso_ya_indexado(curso):
        print(f"Curso '{curso}' ya indexado. Skip.")
        return

    # 1. Cargar el PDF y dividir en chunks
    loader = PyPDFLoader(pdf_path)
    documentos = loader.load()  # 1 "document" por página

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    docs = splitter.split_documents(documentos)
    print(f"[{curso}] PDF cargado: {len(docs)} chunks generados")

    # 2. Embeddings con los modelos de Pinecone Inference
    textos = [d.page_content for d in docs]
    dense_embs = _embed_lote(textos, EMBED_MODEL_DENSE, "passage")
    sparse_embs = _embed_lote(textos, EMBED_MODEL_SPARSE, "passage")

    # 3. Construir vectores (id único + vector + metadata) y upsert
    vectores_densos = []
    vectores_sparse = []

    for i, d in enumerate(docs):
        vec_id = f"{curso.lower()}-chunk-{i}"  # id único CON prefijo de curso
        metadata = {
            "texto": d.page_content,
            "pagina": int(d.metadata.get("page", -1)),
            "fuente": pdf_path,
            "curso": curso,  # <-- nuevo metadato filtrable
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
    print(f"[{curso}] Upsert completado: {len(docs)} vectores en cada índice")

# ==================== BÚSQUEDA HÍBRIDA ====================

def busqueda_hibrida(query, curso=None):
    """
    Denso + sparse + reranker de Pinecone. Devuelve lista de strings (chunks).
    Si se pasa 'curso', filtra los resultados por ese metadato.
    """
    filtro = {"curso": {"$eq": curso}} if curso else None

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
        filter=filtro,
    )
    res_sparse = sparse_index.query(
        sparse_vector={
            "indices": q_sparse["sparse_indices"],
            "values": q_sparse["sparse_values"],
        },
        top_k=SPARSE_K,
        include_metadata=True,
        filter=filtro,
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

# --- Nodos: Cursos (nivel jerárquico superior) ---
G.add_node("Marketing", tipo="curso", curso="Marketing",
           nombre="Curso de IA aplicada al Marketing")
G.add_node("Productividad", tipo="curso", curso="Productividad",
           nombre="Programa Internacional de Inteligencia Artificial y Productividad",
           duracion="6 a 8 semanas", modalidad="100% online",
           acceso="12 meses", validacion="Universitat de València (IRTIC)")

# ========== CURSO: MARKETING ==========

# --- Nodos: Módulos ---
G.add_node("MKT-Módulo 1", tipo="modulo", curso="Marketing", nombre="Fundamentos, Prompting y Productividad")
G.add_node("MKT-Módulo 2", tipo="modulo", curso="Marketing", nombre="Generación de Contenido con IA")
G.add_node("MKT-Módulo 3", tipo="modulo", curso="Marketing", nombre="IA para Análisis y Predicción")
G.add_node("MKT-Módulo 4", tipo="modulo", curso="Marketing", nombre="SEO y SEM impulsados por IA")
G.add_node("MKT-Módulo 5", tipo="modulo", curso="Marketing", nombre="Automatización con IA")
G.add_node("MKT-Módulo 6", tipo="modulo", curso="Marketing", nombre="IA para Branding y Redes Sociales")
G.add_node("MKT-Módulo 7", tipo="modulo", curso="Marketing", nombre="IA en Planificación y Gestión de Proyectos")
G.add_node("MKT-Módulo 8", tipo="modulo", curso="Marketing", nombre="Ética y Gobernanza")

# --- Nodos: Competencias ---
G.add_node("MKT-Productividad personal", tipo="competencia", curso="Marketing",
           nombre="Productividad personal")
G.add_node("MKT-Creatividad aumentada", tipo="competencia", curso="Marketing",
           nombre="Creatividad aumentada y contenido generativo")
G.add_node("MKT-Visión estratégica", tipo="competencia", curso="Marketing",
           nombre="Visión estratégica y analítica")
G.add_node("MKT-Automatización y escala", tipo="competencia", curso="Marketing",
           nombre="Automatización y escala")
G.add_node("MKT-Liderazgo ético", tipo="competencia", curso="Marketing",
           nombre="Liderazgo ético y sostenible")

# --- Relaciones: módulo -> curso al que pertenece ---
for _m in range(1, 9):
    G.add_edge(f"MKT-Módulo {_m}", "Marketing", relacion="pertenece_a")

# --- Relaciones: secuencia de módulos ---
G.add_edge("MKT-Módulo 1", "MKT-Módulo 2", relacion="precede_a")
G.add_edge("MKT-Módulo 2", "MKT-Módulo 3", relacion="precede_a")
G.add_edge("MKT-Módulo 3", "MKT-Módulo 4", relacion="precede_a")
G.add_edge("MKT-Módulo 4", "MKT-Módulo 5", relacion="precede_a")
G.add_edge("MKT-Módulo 5", "MKT-Módulo 6", relacion="precede_a")
G.add_edge("MKT-Módulo 6", "MKT-Módulo 7", relacion="precede_a")
G.add_edge("MKT-Módulo 7", "MKT-Módulo 8", relacion="precede_a")

# --- Relaciones: módulo -> competencia que desarrolla ---
G.add_edge("MKT-Módulo 1", "MKT-Productividad personal", relacion="desarrolla")
G.add_edge("MKT-Módulo 2", "MKT-Creatividad aumentada", relacion="desarrolla")
G.add_edge("MKT-Módulo 3", "MKT-Visión estratégica", relacion="desarrolla")
G.add_edge("MKT-Módulo 4", "MKT-Automatización y escala", relacion="desarrolla")
G.add_edge("MKT-Módulo 5", "MKT-Automatización y escala", relacion="desarrolla")
G.add_edge("MKT-Módulo 6", "MKT-Creatividad aumentada", relacion="desarrolla")
G.add_edge("MKT-Módulo 7", "MKT-Visión estratégica", relacion="desarrolla")
G.add_edge("MKT-Módulo 8", "MKT-Liderazgo ético", relacion="desarrolla")

# ========== CURSO: PRODUCTIVIDAD ==========
# Fuente: "Programa Internacional de Inteligencia Artificial y Productividad"

# --- Nodos: Módulos ---
G.add_node("PRO-Módulo 1", tipo="modulo", curso="Productividad",
           nombre="Mejora tu Productividad con IA")
G.add_node("PRO-Módulo 2", tipo="modulo", curso="Productividad",
           nombre="Genera y Automatiza Contenido con IA")
G.add_node("PRO-Módulo 3", tipo="modulo", curso="Productividad",
           nombre="Planifica Proyectos y Estrategias con IA")
G.add_node("PRO-Módulo 4", tipo="modulo", curso="Productividad",
           nombre="Gobernanza y Ética con IA")

# --- Nodos: Competencias (sección "Next Level" del programa) ---
G.add_node("PRO-Dominio de la IA", tipo="competencia", curso="Productividad",
           nombre="Dominio de la IA y prompting")
G.add_node("PRO-Generación de contenidos", tipo="competencia", curso="Productividad",
           nombre="Generación de contenidos")
G.add_node("PRO-Gestión inteligente", tipo="competencia", curso="Productividad",
           nombre="Gestión inteligente de proyectos")
G.add_node("PRO-Productividad profesional", tipo="competencia", curso="Productividad",
           nombre="Productividad profesional")
G.add_node("PRO-Adopción responsable", tipo="competencia", curso="Productividad",
           nombre="Adopción responsable y ética de la IA")

# --- Relaciones: módulo -> curso al que pertenece ---
for _m in range(1, 5):
    G.add_edge(f"PRO-Módulo {_m}", "Productividad", relacion="pertenece_a")

# --- Relaciones: secuencia de módulos ---
G.add_edge("PRO-Módulo 1", "PRO-Módulo 2", relacion="precede_a")
G.add_edge("PRO-Módulo 2", "PRO-Módulo 3", relacion="precede_a")
G.add_edge("PRO-Módulo 3", "PRO-Módulo 4", relacion="precede_a")

# --- Relaciones: módulo -> competencia que desarrolla ---
G.add_edge("PRO-Módulo 1", "PRO-Dominio de la IA", relacion="desarrolla")
G.add_edge("PRO-Módulo 1", "PRO-Productividad profesional", relacion="desarrolla")
G.add_edge("PRO-Módulo 2", "PRO-Generación de contenidos", relacion="desarrolla")
G.add_edge("PRO-Módulo 3", "PRO-Gestión inteligente", relacion="desarrolla")
G.add_edge("PRO-Módulo 4", "PRO-Adopción responsable", relacion="desarrolla")

# ========== HERRAMIENTAS (compartidas entre cursos, curso=None) ==========

G.add_node("ChatGPT", tipo="herramienta", curso=None)
G.add_node("Canva", tipo="herramienta", curso=None)
G.add_node("Midjourney", tipo="herramienta", curso=None)
G.add_node("DALL-E", tipo="herramienta", curso=None)
G.add_node("Google Analytics", tipo="herramienta", curso=None)
G.add_node("n8n", tipo="herramienta", curso=None)
G.add_node("Zapier", tipo="herramienta", curso=None)
G.add_node("Make", tipo="herramienta", curso=None)
G.add_node("Asana", tipo="herramienta", curso=None)
G.add_node("Trello", tipo="herramienta", curso=None)
G.add_node("Gemini", tipo="herramienta", curso=None)
G.add_node("Perplexity", tipo="herramienta", curso=None)
G.add_node("Copilot", tipo="herramienta", curso=None)
G.add_node("Claude", tipo="herramienta", curso=None)
G.add_node("Meta AI", tipo="herramienta", curso=None)
G.add_node("Grammarly", tipo="herramienta", curso=None)
G.add_node("Brandwatch", tipo="herramienta", curso=None)
G.add_node("Freepik", tipo="herramienta", curso=None)
G.add_node("Runway", tipo="herramienta", curso=None)
G.add_node("Metricool", tipo="herramienta", curso=None)

# --- Relaciones: herramienta -> módulo donde se usa (Marketing) ---
G.add_edge("ChatGPT", "MKT-Módulo 1", relacion="se_usa_en")
G.add_edge("Canva", "MKT-Módulo 2", relacion="se_usa_en")
G.add_edge("Midjourney", "MKT-Módulo 2", relacion="se_usa_en")
G.add_edge("DALL-E", "MKT-Módulo 2", relacion="se_usa_en")
G.add_edge("Google Analytics", "MKT-Módulo 3", relacion="se_usa_en")
G.add_edge("n8n", "MKT-Módulo 5", relacion="se_usa_en")
G.add_edge("Zapier", "MKT-Módulo 5", relacion="se_usa_en")
G.add_edge("Make", "MKT-Módulo 5", relacion="se_usa_en")
G.add_edge("Asana", "MKT-Módulo 7", relacion="se_usa_en")
G.add_edge("Trello", "MKT-Módulo 7", relacion="se_usa_en")

# --- Relaciones: herramienta -> módulo donde se usa (Productividad) ---
G.add_edge("ChatGPT", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Gemini", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Claude", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Copilot", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Perplexity", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Meta AI", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Grammarly", "PRO-Módulo 1", relacion="se_usa_en")
G.add_edge("Canva", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Midjourney", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("DALL-E", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Freepik", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Runway", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Metricool", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("n8n", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Zapier", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Make", "PRO-Módulo 2", relacion="se_usa_en")
G.add_edge("Trello", "PRO-Módulo 3", relacion="se_usa_en")
G.add_edge("Asana", "PRO-Módulo 3", relacion="se_usa_en")
G.add_edge("Google Analytics", "PRO-Módulo 3", relacion="se_usa_en")
G.add_edge("Brandwatch", "PRO-Módulo 3", relacion="se_usa_en")

# ==================== CONSULTA AL GRAFO ====================

def _nodo_pertenece_a_curso(nodo, curso):
    """True si el nodo es del curso indicado o es compartido (curso=None)."""
    curso_nodo = G.nodes[nodo].get("curso")
    return curso_nodo is None or curso_nodo == curso

def chunk_desde_grafo(query, curso=None):
    """
    Busca una entidad del grafo mencionada en la query y devuelve sus
    relaciones como texto. Si se pasa 'curso', solo considera nodos de
    ese curso (o compartidos) y filtra las relaciones al mismo curso.
    """
    query_lower = query.lower()

    # Universo de nodos según el filtro de curso
    if curso:
        nodos_validos = [n for n in G.nodes if _nodo_pertenece_a_curso(n, curso)]
    else:
        nodos_validos = list(G.nodes)

    entidad_encontrada = None

    # 1. buscar coincidencia directa con el ID del nodo (ej. "ChatGPT", "Canva")
    for nodo in nodos_validos:
        if nodo.lower() in query_lower:
            entidad_encontrada = nodo
            break

    # 2. si no hubo match, buscar en el atributo "nombre" (ej. "branding" -> MKT-Módulo 6)
    if not entidad_encontrada:
        for nodo in nodos_validos:
            nombre = G.nodes[nodo].get("nombre", "")
            if nombre and nombre.lower() in query_lower:
                entidad_encontrada = nodo
                break

    # 3. tampoco -> buscar si alguna PALABRA del nombre aparece en la query
    if not entidad_encontrada:
        for nodo in nodos_validos:
            nombre = G.nodes[nodo].get("nombre", "")
            if nombre:
                palabras_nombre = nombre.lower().split()
                if any(palabra in query_lower for palabra in palabras_nombre if len(palabra) > 4):
                    entidad_encontrada = nodo
                    break

    if not entidad_encontrada:
        return None

    relaciones_texto = []

    for _, vecino, datos in G.out_edges(entidad_encontrada, data=True):
        if curso and not _nodo_pertenece_a_curso(vecino, curso):
            continue  # no mezclar relaciones de otro curso
        nombre_vecino = G.nodes[vecino].get("nombre", vecino)
        nombre_entidad = G.nodes[entidad_encontrada].get("nombre", entidad_encontrada)
        relaciones_texto.append(f"{nombre_entidad} {datos['relacion']} {nombre_vecino}")

    for origen, _, datos in G.in_edges(entidad_encontrada, data=True):
        if curso and not _nodo_pertenece_a_curso(origen, curso):
            continue
        nombre_origen = G.nodes[origen].get("nombre", origen)
        nombre_entidad = G.nodes[entidad_encontrada].get("nombre", entidad_encontrada)
        relaciones_texto.append(f"{nombre_origen} {datos['relacion']} {nombre_entidad}")

    if not relaciones_texto:
        return None

    return "Relaciones del grafo: " + "; ".join(relaciones_texto) + "."

# ==================== CONTEXTO FINAL ====================

def get_context(query, curso=None):
    """
    Combina la búsqueda híbrida (Pinecone) con el chunk del grafo (NetworkX),
    ambos filtrados por 'curso' si se indica, y devuelve el contexto como
    string listo para inyectar en el prompt.
    """
    contexto_partes = busqueda_hibrida(query, curso=curso)

    chunk_grafo = chunk_desde_grafo(query, curso=curso)
    if chunk_grafo:
        contexto_partes.append(chunk_grafo)

    return "\n".join(f"- {c}" for c in contexto_partes)

if __name__ == "__main__":
    for c in CURSOS:
        indexar_pdf(c["pdf"], c["curso"])