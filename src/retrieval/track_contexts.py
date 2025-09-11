from __future__ import annotations

"""追踪检索到的上下文片段（7 节）。"""

import argparse

from llama_index.core import StorageContext, load_index_from_storage, QueryBundle
from llama_index.core.schema import MetadataMode

from src.utils.dashscope_cfg import configure_llm_and_embedding


def main() -> None:
    parser = argparse.ArgumentParser(description="追踪检索片段并打印")
    parser.add_argument("--persist_dir", default="doc_emb")
    parser.add_argument("--question", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    configure_llm_and_embedding()

    storage_context = StorageContext.from_defaults(persist_dir=args.persist_dir)
    index = load_index_from_storage(storage_context)
    query_engine = index.as_query_engine(similarity_top_k=args.top_k,streaming=True)

    contexts = query_engine.retrieve(QueryBundle(args.question))
    print("-" * 10 + "ref" + "-" * 10)
    for i, context in enumerate(contexts):
        print("#" * 10 + f"chunk {i} start" + "#" * 10)
        content = context.node.get_content(metadata_mode=MetadataMode.LLM)
        print(content)
        print("#" * 10 + f"chunk {i} end" + "#" * 10)
    print("-" * 10 + "ref" + "-" * 10)

    response = query_engine.query(args.question)
    print(response)


if __name__ == "__main__":
    main()

