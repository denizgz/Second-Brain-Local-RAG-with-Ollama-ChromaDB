from embeddings import create_embeddings
from vector_store import create_vector_store, save_collection
from config import DB_PATH, data_folder, model
from pypdf import PdfReader
from pathlib import Path

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Teilt Text in überlappende Chunks.
    
    chunk_size: maximale Zeichen pro Chunk
    overlap:    wie viele Zeichen sich Chunks überlappen
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Nicht mitten im Wort schneiden
        # Suche letztes Leerzeichen im Chunk
        if end < len(text):
            last_space = chunk.rfind(" ")
            if last_space != -1:
                end = start + last_space
                chunk = text[start:end]
        
        if len(chunk.strip()) != 0:
            chunks.append(chunk.strip()) 
        # Nächster Chunk beginnt mit Overlap
        start = end - overlap
    
    return chunks


def load_markdown(filepath: str) -> str:
    """Liest eine Markdown oder Text Datei ein."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def ingest_file(collection):
    """Reads all PDFs, creates chunks, embeddings and saves in ChromaDB."""
    pdf_path = Path(data_folder).glob("*.pdf") # return pdf path as list
    #print(pdf_path)
    for one_pdf_path in pdf_path:
        load_pdf_file = load_pdf(one_pdf_path)
        chunks = chunk_text(load_pdf_file)
        embeddings = create_embeddings(model, chunks)
        save_collection(collection, chunks, embeddings, one_pdf_path)

def load_pdf(data_folder):
    "create one string with all merges pdf pages of one pdf"
    # read single pdf 
    reader = PdfReader(data_folder)
    # extact text from all pages and return text
    text = ""
    for pages in reader.pages:
        text += pages.extract_text()

    return text

 


