import chromadb
from config import DB_PATH, STORE_PATH, META_METRICS
from vector_store import create_vector_store
from chat import create_chat
from ingest import ingest_file

client = chromadb.PersistentClient(path=DB_PATH)
client.delete_collection("brain")
collection = create_vector_store(DB_PATH, STORE_PATH, META_METRICS)
ingest_file(collection)
while True:
    user_input = input("Aks a question: ")
    if user_input == "exit":
        break 
    response = create_chat(collection, user_input)
    print(response)
    

