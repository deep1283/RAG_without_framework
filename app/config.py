from pathlib import Path
EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
CHUNK_SIZE=300
CHUNK_OVERLAP=100
TOP_K=3
DOCUMENTS_DIR = Path("data/documents")
INDEX_DIR = Path("data/index")