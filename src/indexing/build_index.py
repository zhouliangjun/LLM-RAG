from __future__ import annotations

"""从 data/ 构建索引并可选择持久化到目录（doc_emb）。

等价于 notebook 中 5.1~5.6：读取、切分、向量化、建索引。
"""

import argparse
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

from src.utils.dashscope_cfg import configure_llm_and_embedding


def build_index(data_dir: str, chunk_size: int = 1024, chunk_overlap: int = 200):
    reader = SimpleDirectoryReader(data_dir, required_exts=[".txt"])  # 与 notebook 保持一致
    documents = reader.load_data()
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    index = VectorStoreIndex.from_documents(documents, transformations=[splitter])
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="构建向量索引并可选择持久化")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--persist_dir", default="doc_emb")
    parser.add_argument("--no_persist", action="store_true")
    parser.add_argument("--chunk_size", type=int, default=1024)
    parser.add_argument("--chunk_overlap", type=int, default=200)
    args = parser.parse_args()

    configure_llm_and_embedding()

    index = build_index(
        data_dir=args.data_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if not args.no_persist:
        Path(args.persist_dir).mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=args.persist_dir)
        print(f"索引已持久化至: {args.persist_dir}")
    else:
        print("索引构建完成（未持久化）")


if __name__ == "__main__":
    main()

