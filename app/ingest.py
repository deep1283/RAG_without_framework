from pathlib import Path
import pickle

from app.embed import embed_texts
import faiss


from app.config import CHUNK_SIZE, CHUNK_OVERLAP,DOCUMENTS_DIR,INDEX_DIR





# Load all .txt documents from disk
def load_documents():
    documents = []

    for file in DOCUMENTS_DIR.glob("*.txt"):
        text = file.read_text(encoding="utf-8")

        documents.append({
            "filename": file.name,
            "text": text
        })

    return documents


# DIY Chunker - Version 1 (fixed-size chunks with overlap)
def chunk_text(text: str):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])

        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# DIY Chunker - Version 2 (paragraph-aware chunking)
def recursive_chunk(text: str):
    chunks = []

    paragraphs = text.split("\n\n")

    for paragraph in paragraphs:
        if len(paragraph) <= CHUNK_SIZE:
            chunks.append(paragraph)
        else:
            chunks.extend(chunk_text(paragraph))

    return chunks


# Convert documents into chunk objects with metadata
def create_chunks(documents):
    chunks = []
    chunk_id = 0

    for document in documents:
        text_chunks = recursive_chunk(document["text"])

        for text in text_chunks:
            chunks.append({
                "id": chunk_id,
                "filename": document["filename"],
                "text": text
            })

            chunk_id += 1

    return chunks


# Generate embeddings for all chunks
def create_embeddings(chunks):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embed_texts(texts)

    return embeddings


# Build a FAISS index from embeddings
def build_index(embeddings):
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


# Save FAISS index to disk
def save_index(index):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(
        index,
        str(INDEX_DIR / "index.faiss")
    )


# Save chunk metadata to disk
def save_metadata(chunks):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    with open(INDEX_DIR / "metadata.pkl", "wb") as f:
        pickle.dump(chunks, f)