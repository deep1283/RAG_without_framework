from app.ingest import (
    load_documents,
    create_chunks,
    create_embeddings,
    build_index,
    save_index,
    save_metadata,)

documents = load_documents()
chunks = create_chunks(documents)
embeddings = create_embeddings(chunks)

index = build_index(embeddings)

save_index(index)
save_metadata(chunks)

print("Ingestion complete!")