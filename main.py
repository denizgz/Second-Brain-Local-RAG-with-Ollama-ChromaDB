import chromadb
from config import DB_PATH, STORE_PATH, META_METRICS, RAG_MODE, multimodal_models
from vector_store import create_vector_store
from chat import create_chat
from ingest import ingest_file, ingest_multimodal_pdf
import pathlib

client = chromadb.PersistentClient(path=DB_PATH)
client.delete_collection("brain")
collection = create_vector_store(DB_PATH, STORE_PATH, META_METRICS)

print(f"\n{'='*50}")
print(f"Second Brain - RAG Mode: {RAG_MODE}")
print(f"{'='*50}")

if RAG_MODE == "multimodal":
    print("\n=== Initializing Multimodal RAG Pipeline ===")
    
    # Access multimodel from config - model loads on first access
    _ = multimodal_models.colqwen2  # Pre-load ColQwen2 retriever
    print(f"ColQwen2 retriever initialized: {multimodal_models.colqwen2.model_name}")
    
    # Ingest PDFs as images for multimodal retrieval
    pdf_paths = list(pathlib.Path("./data").glob("*.pdf"))
    all_pages = []
    all_pdf_paths = []
    
    for pdf_path in pdf_paths:
        image_paths, original_path = ingest_multimodal_pdf(pdf_path)
        all_pages.extend(image_paths)
        all_pdf_paths.append(original_path)
    
    # Store images globally in config's multimodal_models
    from PIL import Image
    multimodal_models._global_all_images = [Image.open(p) for p in all_pages]
    print(f"\nTotal PDF pages ready for multimodal search: {len(all_pages)}")
else:
    print("\n=== Initializing Text-Based RAG Pipeline ===")
    ingest_file(collection)
    print(f"Indexed {collection.count()} documents.")

print("\nSecond Brain is ready. Type your question or exit to quit.\n")

while True:
    user_input = input("Aks a question: ")
    if user_input == "exit":
        break
    response = create_chat(collection, user_input)
    print(response)
