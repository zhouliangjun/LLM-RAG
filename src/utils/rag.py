from __future__ import annotations

import os
from typing import Optional

import chromadb
from chromadb import errors as chroma_errors
from httpx import stream
from llama_index.core import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    StorageContext,
    Settings,
)
from llama_index.vector_stores.chroma import ChromaVectorStore
from src.utils.models import configure_models_from_config
from llama_index.core.node_parser import SentenceSplitter


def _init_embedding(model_name: str) -> None:
    # 兼容旧签名：不再使用该参数，仅维持调用处不改；真实选择由 configure_models_from_config 完成
    return


def _create_vector_store(persist_dir: str, collection_name: str) -> ChromaVectorStore:
    client = chromadb.PersistentClient(path=persist_dir)
    try:
        # 优先获取已存在集合，避免元数据不一致导致的唯一约束冲突
        collection = client.get_collection(name=collection_name)
    except Exception:
        try:
            collection = client.create_collection(name=collection_name)
        except chroma_errors.UniqueConstraintError:
            # 并发/历史元数据不一致时，回退到获取已存在集合
            collection = client.get_collection(name=collection_name)
    return ChromaVectorStore(chroma_collection=collection)


def build_index_from_dir(
    data_dir: str,
    persist_dir: str,
    collection_name: str,
    required_exts: Optional[list[str]] = None,
) -> VectorStoreIndex:
    # 统一由配置选择模型
    from src.utils.config import load_yaml_config
    cfg = load_yaml_config()
    configure_models_from_config(cfg)
    vector_store = _create_vector_store(persist_dir, collection_name)
    storage = StorageContext.from_defaults(vector_store=vector_store)

    reader = SimpleDirectoryReader(
        data_dir,
        recursive=True,
        required_exts=required_exts or [".txt", ".md"],
    )
    documents = reader.load_data()
    # 过滤空文本，避免下游嵌入器收到 None/空串
    documents = [d for d in documents if getattr(d, "text", "").strip()]

    # 无文档则返回空索引（基于现有向量库）
    if not documents:
        return VectorStoreIndex.from_vector_store(vector_store)

    # 切分以降低单段过长导致的服务端限制问题
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # 打印embed_model
    print('embed_model======')
    print(Settings.embed_model)
    print('结束打印embed_model======')
    # 打印llm
    print('llm======')
    print(Settings.llm)
    print('结束打印llm======')
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage,
        transformations=[splitter],
    )
    return index


def get_query_engine(
    cfg: dict,
    top_k: int = 4,
    rebuild: bool = False,
):
    # 统一初始化模型
    configure_models_from_config(cfg)
    persist_dir = os.getenv("CHROMA_DIR", cfg["app"]["persist_dir"])  # type: ignore[index]
    collection_name = os.getenv("COLLECTION_NAME", cfg["app"]["collection_name"])  # type: ignore[index]
    data_dir = os.getenv("DATA_DIR", cfg["app"]["data_dir"])  # type: ignore[index]

    client = chromadb.PersistentClient(path=persist_dir)
    if rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    # 获取或创建集合，避免唯一约束报错
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        try:
            collection = client.create_collection(collection_name)
        except chroma_errors.UniqueConstraintError:
            collection = client.get_collection(collection_name)

    # 如果集合为空或要求重建，则从目录构建；否则直接基于现有向量库加载
    if rebuild or collection.count() == 0:
        index = build_index_from_dir(
            data_dir=data_dir,           
            persist_dir=persist_dir,
            collection_name=collection_name,
        )
    else:
        vector_store = ChromaVectorStore(chroma_collection=collection)
        # 对于已持久化到 Chroma 的向量库，直接从 vector_store 重建索引
        index = VectorStoreIndex.from_vector_store(vector_store)

    return index.as_query_engine(similarity_top_k=top_k,streaming=True)


