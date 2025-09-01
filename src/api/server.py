from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from src.utils.config import load_yaml_config, ensure_directories
from src.utils.rag import get_query_engine


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 4
    rebuild: Optional[bool] = False


load_dotenv(override=False)
cfg = load_yaml_config()
persist_dir = os.getenv("CHROMA_DIR", cfg["app"]["persist_dir"])  # type: ignore[index]
data_dir = os.getenv("DATA_DIR", cfg["app"]["data_dir"])  # type: ignore[index]
ensure_directories(persist_dir, data_dir)
engine = get_query_engine(cfg, top_k=4, rebuild=False)

app = FastAPI(title="LLM-RAG API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(req: QueryRequest):
    q_engine = get_query_engine(cfg, top_k=req.top_k or 4, rebuild=bool(req.rebuild))
    res = q_engine.query(req.question)
    return {"answer": str(res)}


# uvicorn src.api.server:app --reload

