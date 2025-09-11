from __future__ import annotations

"""使用 Refine 响应合成器与 SimilarityPostprocessor（8.4 节）。"""

import argparse
import logging
import sys

from llama_index.core import (
    get_response_synthesizer,
    SimpleDirectoryReader,
    VectorStoreIndex,
    Settings,
)
from llama_index.core.callbacks import LlamaDebugHandler, CallbackManager
from llama_index.core.indices.vector_store import VectorIndexRetriever
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import ResponseMode

from src.utils.dashscope_cfg import configure_llm_and_embedding


def main() -> None:
    parser = argparse.ArgumentParser(description="Refine 合成器 + 相似度后处理链")
    parser.add_argument("--data_dir", default="data/raw")
    parser.add_argument("--similarity_top_k", type=int, default=5)
    parser.add_argument("--cutoff", type=float, default=0.6)
    args = parser.parse_args()

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

    configure_llm_and_embedding()

    llama_debug = LlamaDebugHandler(print_trace_on_end=True)
    Settings.callback_manager = CallbackManager([llama_debug])

    documents = SimpleDirectoryReader(args.data_dir, required_exts=[".txt"]).load_data()
    index = VectorStoreIndex.from_documents(documents)

    retriever = VectorIndexRetriever(index=index, similarity_top_k=args.similarity_top_k)
    response_synthesizer = get_response_synthesizer(response_mode=ResponseMode.REFINE)

    query_engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=args.cutoff)],
    )

    response = query_engine.query("不耐疲劳，口燥、咽干可能是哪些证候？")
    print(response)

    event_pairs = llama_debug.get_llm_inputs_outputs()
    if event_pairs:
        print(event_pairs[0][1].payload.get("formatted_prompt", ""))


if __name__ == "__main__":
    main()

