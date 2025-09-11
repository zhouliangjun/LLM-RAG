"""基础演示：读取 data/raw 文本，切分、向量化并构建索引，执行查询（可流式）。"""

from __future__ import annotations

import argparse
import logging
import os

from dotenv import load_dotenv


def main() -> None:
    load_dotenv(override=False)

    # 延迟导入以便在未安装依赖时给出友好提示
    try:
        from llama_index.core import (
            Settings,
            SimpleDirectoryReader,
            VectorStoreIndex,
        )
        from llama_index.core.node_parser import SentenceSplitter
        from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels
        from llama_index.embeddings.dashscope import (
            DashScopeEmbedding,
            DashScopeTextEmbeddingModels,
        )
    except Exception as e:  # noqa: PIE786
        raise RuntimeError(
            "缺少 LlamaIndex DashScope 相关依赖，请先安装：\n"
            "  pip install llama-index-llms-dashscope llama-index-embeddings-dashscope dashscope"
        ) from e

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="LlamaIndex 基础示例")
    parser.add_argument("--data_dir", default=os.getenv("DATA_DIR", "data/raw"))
    parser.add_argument("--question", default="不耐疲劳，口燥、咽干可能是哪些证候？")
    parser.add_argument("--top_k", type=int, default=int(os.getenv("TOP_K", "5")))
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()

    # 指定全局 llm 与 embedding（DashScope）
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("请在环境变量中设置 DASHSCOPE_API_KEY 以运行本示例。")

    Settings.llm = DashScope(model_name=DashScopeGenerationModels.QWEN_MAX, api_key=api_key)
    Settings.embed_model = DashScopeEmbedding(
        model_name=DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3
    )

    documents = SimpleDirectoryReader(args.data_dir, required_exts=[".txt"]).load_data()
    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[SentenceSplitter(chunk_size=256)],
    )

    query_engine = index.as_query_engine(streaming=args.stream, similarity_top_k=args.top_k)
    response = query_engine.query(args.question)
    if args.stream:
        response.print_response_stream()
        print()
    else:
        print(response)


if __name__ == "__main__":
    main()

