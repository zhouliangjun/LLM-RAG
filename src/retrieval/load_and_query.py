from __future__ import annotations

"""从持久化目录加载索引并进行查询（6.3、7 节）。"""

import argparse

from llama_index.core import StorageContext, load_index_from_storage

from src.utils.dashscope_cfg import configure_llm_and_embedding


def main() -> None:
    parser = argparse.ArgumentParser(description="从持久化索引加载并查询")
    parser.add_argument("--persist_dir", default="doc_emb")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    configure_llm_and_embedding()

    storage_context = StorageContext.from_defaults(persist_dir=args.persist_dir)
    index = load_index_from_storage(storage_context)
    query_engine = index.as_query_engine(similarity_top_k=args.top_k,streaming=True)
    response = query_engine.query(args.question)
    print(response)


if __name__ == "__main__":
    main()

