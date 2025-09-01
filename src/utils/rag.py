from __future__ import annotations

import os
from typing import Optional

import chromadb
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore


def _init_embedding(model_name: str) -> None:
    Settings.embed_model = HuggingFaceEmbedding(model_name=model_name)


def _create_vector_store(persist_dir: str, collection_name: str) -> ChromaVectorStore:
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name=collection_name)
    return ChromaVectorStore(chroma_collection=collection)


def build_index_from_dir(
    data_dir: str,
    embed_model_name: str,
    persist_dir: str,
    collection_name: str,
    required_exts: Optional[list[str]] = None,
) -> VectorStoreIndex:
    _init_embedding(embed_model_name)
    vector_store = _create_vector_store(persist_dir, collection_name)
    storage = StorageContext.from_defaults(vector_store=vector_store)

    reader = SimpleDirectoryReader(
        data_dir,
        recursive=True,
        required_exts=required_exts or [".txt", ".md"],
    )
    documents = reader.load_data()
    index = VectorStoreIndex.from_documents(documents, storage_context=storage)
    return index


def get_query_engine(
    cfg: dict,
    top_k: int = 4,
    rebuild: bool = False,
):
    embed_model = os.getenv("DEFAULT_EMBED_MODEL", cfg["app"]["embedding_model"])  # type: ignore[index]
    persist_dir = os.getenv("CHROMA_DIR", cfg["app"]["persist_dir"])  # type: ignore[index]
    collection_name = os.getenv("COLLECTION_NAME", cfg["app"]["collection_name"])  # type: ignore[index]
    data_dir = os.getenv("DATA_DIR", cfg["app"]["data_dir"])  # type: ignore[index]

    client = chromadb.PersistentClient(path=persist_dir)
    if rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    # If collection exists but empty, or rebuild, build index; else attach to existing
    try:
        collection = client.get_collection(collection_name)
        if collection.count() == 0 or rebuild:
            index = build_index_from_dir(
                data_dir=data_dir,
                embed_model_name=embed_model,
                persist_dir=persist_dir,
                collection_name=collection_name,
            )
        else:
            from llama_index.core import load_index_from_storage

            vector_store = ChromaVectorStore(chroma_collection=collection)
            storage = StorageContext.from_defaults(vector_store=vector_store)
            index = load_index_from_storage(storage)
    except Exception:
        index = build_index_from_dir(
            data_dir=data_dir,
            embed_model_name=embed_model,
            persist_dir=persist_dir,
            collection_name=collection_name,
        )

    return index.as_query_engine(similarity_top_k=top_k)

