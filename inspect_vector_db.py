import chromadb
from config import DB_PATH, STORE_PATH, META_METRICS
from vector_store import create_vector_store

client = chromadb.PersistentClient(path=DB_PATH)
collection = create_vector_store(DB_PATH, STORE_PATH, META_METRICS)
print(collection.count())
# Amount of docs
print(collection.count())
# top 5 docs
top_5_collection = collection.get(limit=5)
print(top_5_collection)
# metadata
metadata = collection.metadata
