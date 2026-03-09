from sentence_transformers import SentenceTransformer

# loads model
model = SentenceTransformer("all-MiniLM-L6-v2")
DB_PATH = "./brain.db"


# vector_store.py db name
STORE_PATH = "brain"
META_METRICS = {"hnsw:space": "cosine"}
data_folder = "./data"

