
from app.config import EMBEDDING_MODEL
from transformers import AutoTokenizer, AutoModel
import torch
import torch.nn.functional as F



tokenizer=AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
model=AutoModel.from_pretrained(EMBEDDING_MODEL)

model.eval()

def _embed(texts:list[str]):
    inputs=tokenizer(texts, return_tensors="pt",truncation=True, padding=True)

    with torch.no_grad():
        outputs=model(**inputs)

    embeddings=outputs.last_hidden_state.mean(dim=1)
    embeddings=F.normalize(embeddings,p=2,dim=1)

    return embeddings.numpy()

def embed_text(text:str):
    return _embed([text])[0]

def embed_texts(texts:list[str]):
    return _embed(texts)

