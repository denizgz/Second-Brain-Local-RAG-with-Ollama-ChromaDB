from embeddings import create_embeddings
from vector_store import create_vector_store, save_collection
from config import DB_PATH, data_folder, model, MULTIMODAL_GEN_MODEL_NAME, DEFAULT_DPI, IMAGE_OUTPUT_FOLDER, TOP_K_PAGES, DEFAULT_IMAGE_FORMAT
from pypdf import PdfReader
from pathlib import Path

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Teilt Text in Ã¼berlappende Chunks.
    
    chunk_size: maximale Zeichen pro Chunk
    overlap:    wie viele Zeichen sich Chunks Ã¼berlappen
    """
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        if end < len(text):
            last_space = chunk.rfind(" ")
            if last_space != -1:
                end = start + last_space
                chunk = text[start:end]
        
        if len(chunk.strip()) != 0:
            chunks.append(chunk.strip()) 
        start = end - overlap
    
    return chunks


def load_markdown(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def ingest_file(collection):
    pdf_path = Path(data_folder).glob("*.pdf")
    for one_pdf_path in pdf_path:
        load_pdf_file = load_pdf(one_pdf_path)
        chunks = chunk_text(load_pdf_file)
        embeddings = create_embeddings(model, chunks)
        save_collection(collection, chunks, embeddings, one_pdf_path)

def load_pdf(data_folder):
    reader = PdfReader(data_folder)
    text = ""
    for pages in reader.pages:
        text += pages.extract_text()
    return text

try:
    from pdf2image import convert_from_path
    
    def extract_pdf_images(pdf_path, output_folder, dpi=DEFAULT_DPI):
        """
        Extracts images from each page of a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            output_folder: Directory to save extracted images
            dpi: Resolution for rendering (default: 200)
            
        Returns:
            List of image paths and original PDF path
        """
        from PIL import Image
        
        if not Path(output_folder).exists():
            Path(output_folder).mkdir(parents=True, exist_ok=True)
        
        images = convert_from_path(
            pdf_path, 
            dpi=dpi, 
            poppler_path=r"C:\Users\miab\poppler-26.02.0\Library\bin"
        )
        image_paths = []
        
        for i, img in enumerate(images):
            image_filename = Path(output_folder) / f"page_{i + 1}.{DEFAULT_IMAGE_FORMAT}"
            img.save(image_filename, "JPEG")
            image_paths.append(str(image_filename))
            print(f"Extracted page {i+1}: {image_filename}")
        
        return list(image_paths), str(pdf_path)
    
    def ingest_multimodal_pdf(pdf_path, top_k=TOP_K_PAGES):
        """
        Ingests PDF images for multimodal RAG.
        
        Args:
            pdf_path: Path to the PDF file
            top_k: Number of top pages to keep for generation
            
        Returns:
            Tuple of (image_paths, pdf_path)
        """
        print(f"\n=== Multimodal Ingestion: {pdf_path} ===")
        image_paths, original_pdf = extract_pdf_images(pdf_path, IMAGE_OUTPUT_FOLDER)
        print(f"Total pages extracted: {len(image_paths)}")
        return image_paths, original_pdf
    
except ImportError:
    def ingest_multimodal_pdf(pdf_path, top_k=TOP_K_PAGES):
        """
        Placeholder for multimodal ingestion when pdf2image is not available.
        Install pdf2image to enable PDF-to-image conversion.
        """
        print(f"\n=== Multimodal Ingestion: {pdf_path} ===")
        print("Warning: pdf2image not installed. Install with: pip install pdf2image")
        return [], str(pdf_path)
