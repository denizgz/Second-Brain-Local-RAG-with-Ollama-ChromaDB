import ollama 
from retriever import search
from config import RAG_MODE, multimodal_models, TOP_K_PAGES
from PIL import Image
from pathlib import Path
import torch

def create_chat(collection, user_question):
    if RAG_MODE == "multimodal":
        return create_multimodal_chat(user_question)
    else:
        return create_text_based_chat(collection, user_question)

def create_text_based_chat(collection, user_question):
    searched_chunks_result = search(user_question, collection)
    prompt_template = "\n".join(searched_chunks_result)
    kontext = "Please respond this question only based on this kontext"
    prompt = (f"{kontext}. {prompt_template}. {user_question}")
    response = ollama.chat(model="llama3",
                           messages=[{"role":"user", "content":prompt}])
    return response["message"]["content"]

def get_query_instruction(question):
    """
    Generate a flexible instruction based on the user's question type.
    """
    lower_q = question.lower()
    
    if any(word in lower_q for word in ["summarize", "overview", "summary", "brief", "key points"]):
        return """Read these pages carefully and provide a concise summary of the study.
Focus on:
- Main research objectives
- Key methods used
- Important findings or conclusions
Format as 3 clear bullet points."""
    
    elif any(word in lower_q for word in ["what is", "define", "explain", "meaning"]):
        return """Read these pages carefully and provide a clear definition of the concept.
Include:
- What it is (definition)
- How it relates to water quality or environmental studies
- Any specific examples mentioned
Write in complete sentences, not bullet points."""
    
    elif any(word in lower_q for word in ["list", "extract", "parameters", "measurements"]):
        return """Read these pages carefully.
Extract every water quality parameter explicitly mentioned.
- Include every parameter from text, bullets, captions, and tables
- Keep the original wording
- Be exhaustive - don't miss anything
Return as a JSON array of strings."""
    
    else:
        return """Read these pages carefully.
Answer based ONLY on what is mentioned in these pages.
Be specific and cite information directly from the pages.
Do not summarize or hallucinate - only use provided context."""

def create_multimodal_chat(user_question):
    # Use model from config - no local imports or downloads here
    gen_model, gen_processor = multimodal_models.gen_model
    global_retriever = multimodal_models.colqwen2
    
    print(f"\n=== Multimodal Generation ===")
    print(f"Query: {user_question}")
    
    instruction = get_query_instruction(user_question)
    print(f"Instruction type: Determined from query")
    
    # Access globally cached images from config (already PIL Image objects)
    _global_all_images = multimodal_models.global_all_images
    
    if not _global_all_images:
        return "No images found. Ensure PDFs have been processed via multimodal ingestion."
    
    # Retrieve relevant pages based on user question
    retriever = global_retriever
    top_k = min(TOP_K_PAGES, len(_global_all_images))
    
    retrieved_paths, scores, all_scores = retriever.retrieve(
        _global_all_images, [user_question], top_k=top_k
    )
    print(f"\nTop {min(top_k, len(retrieved_paths))} relevant pages selected based on query.")
    print(f"Scores: {[round(float(s), 2) for s in scores.tolist()]}\n")
    
    # Handle case where retrieve returns indices instead of paths
    if isinstance(retrieved_paths[0], int):
        final_images = [_global_all_images[i] for i in retrieved_paths]
    else:
        try:
            final_images = [Image.open(path) for path in retrieved_paths]
        except Exception as e:
            return f"Error loading selected pages: {str(e)}"
    
    print(f"Selected {len(final_images)} pages for generation.")
    
    content = [{"type": "text", "text": instruction}]
    for i, img in enumerate(final_images, start=1):
        content.append({"type": "text", "text": f"Page {i}:"})
        content.append({"type": "image", "image": img})
    
    messages = [{"role": "user", "content": content}]
    
    prompt = gen_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    inputs = gen_processor(text=[prompt], images=final_images, return_tensors="pt").to(gen_model.device)
    
    with torch.no_grad():
        output_ids = gen_model.generate(**inputs, max_new_tokens=1500, do_sample=False)
    
    generated = gen_processor.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return generated
