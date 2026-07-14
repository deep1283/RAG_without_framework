import faiss
import pickle
from app.config import INDEX_DIR
from app.embed import embed_text

def load_index():
    return faiss.read_index(str(INDEX_DIR/"index.faiss"))


def load_metadata():
    with open(INDEX_DIR / "metadata.pkl", "rb") as f:
        return pickle.load(f)
index = load_index()
metadata = load_metadata()

def search(query, k=3):
    query_embedding = embed_text(query).reshape(1,-1)

    D, I = index.search(query_embedding, k)

    results = []
    for score,chunk_index in zip(D[0],I[0]): #zip() pairs the elements position by position.
        results.append({
            "score":float(score),
            "chunk":metadata[chunk_index]
        })

    return results
    