from embeddings import create_embeddings
from config import model, MULTIMODAL_RETRIEVAL_MODEL, TOP_K_PAGES
import torch
from transformers import ColQwen2ForRetrieval, ColQwen2Processor
from transformers.utils.import_utils import is_flash_attn_2_available

class MultimodalRetriever:
    """
    Vision-language retrieval using ColQwen2 model.
    Retrieves relevant PDF pages based on text queries.
    """
    
    def __init__(self, model_name=MULTIMODAL_RETRIEVAL_MODEL):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        
        print(f"Loading {model_name} on {self.device}...")
        
        self.model = ColQwen2ForRetrieval.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if self.device != "cpu" else torch.float32,
            device_map=self.device,
            attn_implementation=("flash_attention_2" 
                if is_flash_attn_2_available() else "sdpa"),
        )
        self.model.eval()
        
        self.processor = ColQwen2Processor.from_pretrained(model_name)
        print("Model loaded successfully.")
    
    def retrieve(self, image_inputs, queries, top_k=TOP_K_PAGES):
        """
        Retrieve most relevant pages for given queries.
        
        Args:
            image_inputs: Either list of PIL Image objects OR list of file paths (strings)
            queries: List of text query strings
            top_k: Number of top results to return per query
            
        Returns:
            Tuple of (top_image_paths, scores, all_scores)
        """
        from PIL import Image as PILImage
        from pathlib import Path
        
        print(f"\nProcessing {len(queries)} query/ies for {len(image_inputs)} images...")
        
        # Detect if inputs are already PIL Images or file paths
        if image_inputs and isinstance(image_inputs[0], PILImage.Image):
            # Already loaded images - use directly
            images = image_inputs
            is_path_based = False
        else:
            # File paths - need to load images
            images = [PILImage.open(p) for p in image_inputs]
            is_path_based = True
        
        inputs_images = self.processor(images=images).to(self.model.device)
        inputs_text = self.processor(text=queries).to(self.model.device)
        
        with torch.no_grad():
            image_embeddings = self.model(**inputs_images).embeddings
            query_embeddings = self.model(**inputs_text).embeddings
        
        scores = self.processor.score_retrieval(query_embeddings, image_embeddings)
        print(f"Retrieval scores shape: {scores.shape}")
        
        scores_first_query = scores[0]
        top_k = min(top_k, len(scores_first_query))
        
        top_indices = torch.topk(scores_first_query, k=top_k).indices.tolist()
        
        # Return full file paths for loading images later
        if is_path_based:
            top_image_paths = [image_inputs[i] for i in top_indices]
        else:
            # If inputs were already PIL images, try to extract paths or use indices
            # For now, return placeholder indices that caller needs to map back to original list
            top_image_paths = top_indices  # Return indices, caller maps to original list
        
        print(f"Top {top_k} relevant pages selected.")
        print("Scores:", scores_first_query[top_indices].tolist())
        
        return top_image_paths, scores_first_query[top_indices], scores
