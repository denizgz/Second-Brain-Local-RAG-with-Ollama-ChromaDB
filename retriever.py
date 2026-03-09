from embeddings import create_embeddings
from config import model

def search(question, collection):
        question_embeddings = create_embeddings(model, question) 
        result = collection.query(query_embeddings=question_embeddings, n_results=1) 
        print(f"\n Questions:  {question}")
        for documents, distances in zip(  
            result["documents"][0],
            result["distances"][0] 
        ): print(f"[{1-float(distances):.2f}] {documents}")

        return result["documents"][0]
              
 
        

