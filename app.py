# backend/app.py

import json
import torch
import faiss
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel
import os

# ======================
# CONFIG
# ======================
MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
TOP_K = 5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ARTICLES_PATH = os.path.join(BASE_DIR, "data", "merged_articles_fixed.json")
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "data", "Newembeddings.pt")

# ======================
# INIT
# ======================
app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# LOAD MODEL
# ======================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)

# ======================
# LOAD DATA
# ======================
with open(ARTICLES_PATH, "r", encoding="utf-8") as f:
    articles = json.load(f)

embeddings = torch.load(EMBEDDINGS_PATH, map_location="cpu").numpy().astype("float32")

# ======================
# FAISS
# ======================
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# ======================
# SCHEMA
# ======================
class QueryRequest(BaseModel):
    query: str

# ======================
# FUNCTIONS
# ======================
def embed_query(query: str):
    inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].cpu().numpy().astype("float32")

# ======================
# ROUTES
# ======================
@app.get("/")
def root():
    return {"status": "API running"}

@app.post("/search")
def search(req: QueryRequest):
    if len(req.query.strip()) < 3:
        return {"results": [], "error": "Query muito curta"}

    q_emb = embed_query(req.query)
    _, indices = index.search(q_emb, TOP_K)

    results = []
    for idx in indices[0]:
        art = articles[int(idx)]
        results.append({
            "title": art.get("Title", ""),
            "abstract": art.get("Abstract", "")[:300],
            "journal": art.get("Journal", ""),
            "date": art.get("PublicationDate", ""),
            "doi": art.get("DOI", "")
        })

    return {"results": results}