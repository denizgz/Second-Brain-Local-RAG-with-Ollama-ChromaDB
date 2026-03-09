def create_embeddings(model, chunks):
    embeddings = model.encode(chunks).tolist()
    return embeddings