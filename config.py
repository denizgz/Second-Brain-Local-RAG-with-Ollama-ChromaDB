from sentence_transformers import SentenceTransformer

# loads model for text-based RAG
model = SentenceTransformer("all-MiniLM-L6-v2")
DB_PATH = "./brain.db"

# vector_store.py db name
STORE_PATH = "brain"
META_METRICS = {"hnsw:space": "cosine"}
data_folder = "./data"

# ==============================================
# Multimodal RAG Configuration
# ==============================================
MULTIMODAL_RETRIEVAL_MODEL = "vidore/colqwen2-v1.0-hf"
MULTIMODAL_GEN_MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

# PDF image rendering settings
DEFAULT_DPI = 200
IMAGE_OUTPUT_FOLDER = r"test_documents\test_images"
DEFAULT_IMAGE_FORMAT = "jpeg"

# Image processing constraints for Qwen2.5-VL
MIN_PIXELS = 512 * 28 * 28
MAX_PIXELS = 1536 * 28 * 28

# Multimodal retrieval settings
TOP_K_PAGES = 3

# Generation settings for Qwen2.5-VL
MAX_NEW_TOKENS = 800
USE_FLASH_ATTN = True  # Auto-detect availability

# Mode selection ("text", "multimodal")
RAG_MODE = "multimodal"  # change to "text" for backward compatibility with original RAG

# ==============================================
# Multimodal Models - Lazy loading on first access
# ==============================================
class _MultimodalModelLoader:
    """
    Singleton class for lazy-loading multimodal models.
    Models are loaded only when first accessed, then cached globally.
    """
    
    def __init__(self):
        self._colqwen2 = None
        self._gen_model = None
        self._gen_processor = None
        self._global_all_images = []
    
    @property
    def colqwen2(self):
        """Get or initialize the ColQwen2 retriever model."""
        if self._colqwen2 is None:
            from retriever_multimodal import MultimodalRetriever
            self._colqwen2 = MultimodalRetriever(model_name=MULTIMODAL_RETRIEVAL_MODEL)
        return self._colqwen2
    
    @property
    def gen_model(self):
        """Get or initialize the Qwen2.5-VL generation model."""
        if self._gen_model is None:
            import torch
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            from transformers.utils.import_utils import is_flash_attn_2_available
            
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading {MULTIMODAL_GEN_MODEL_NAME} on {device}...")
            
            self._gen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MULTIMODAL_GEN_MODEL_NAME,
                torch_dtype=torch.bfloat16 if device != "cpu" else torch.float32,
                device_map=device,
                attn_implementation=("flash_attention_2" 
                    if is_flash_attn_2_available() else "sdpa"),
            )
            self._gen_processor = AutoProcessor.from_pretrained(
                MULTIMODAL_GEN_MODEL_NAME,
                min_pixels=MIN_PIXELS,
                max_pixels=MAX_PIXELS,
            )
            print(f"Model {MULTIMODAL_GEN_MODEL_NAME} loaded and cached successfully.")
        return self._gen_model, self._gen_processor
    
    @property
    def gen_processor(self):
        """Get the Qwen2.5-VL processor (model must be initialized first)."""
        _ = self.gen_model  # Ensure model is loaded
        return self._gen_processor
    
    @property
    def global_all_images(self):
        """Access globally cached PDF page images."""
        return self._global_all_images

# Global multimodal model loader instance (singleton)
multimodal_models = _MultimodalModelLoader()
