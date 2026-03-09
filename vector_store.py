import chromadb
import hashlib
from config import DB_PATH,STORE_PATH, META_METRICS

def create_vector_store(DB_PATH=DB_PATH, name=STORE_PATH, meta_collection=META_METRICS):
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=name, metadata=meta_collection)
    return collection

def save_collection(collection, text, embeddings, one_pdf_path):
    collection.add(
        ids=[hashlib.md5(f"{i}_{chunk}".lower().encode()).hexdigest() for i, chunk in enumerate(text)],
        embeddings=embeddings,
        documents=text,
        metadatas=[{"source":str(one_pdf_path)} for i in text])

    print(f"{collection.count()} Dokumente gespeichert")
    print(one_pdf_path)
