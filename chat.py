import ollama 
from retriever import search

def create_chat(collection, user_question):
    searched_chunks_result = search(user_question, collection)
    prompt_template = "\n".join(searched_chunks_result)
    kontext = "Please respond this question only based on this kontext"
    prompt = (f"{kontext}. {prompt_template}. {user_question}")
    response = ollama.chat(model="llama3",
                           messages=[{"role":"user", "content":prompt}])
    return response["message"]["content"]
