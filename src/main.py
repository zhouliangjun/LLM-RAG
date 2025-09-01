from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from src.utils.config import load_yaml_config, ensure_directories
from src.utils.rag import get_query_engine


def main() -> None:
    load_dotenv(override=False)
    cfg = load_yaml_config()

    persist_dir = os.getenv("CHROMA_DIR", cfg["app"]["persist_dir"])  # type: ignore[index]
    data_dir = os.getenv("DATA_DIR", cfg["app"]["data_dir"])  # type: ignore[index]
    ensure_directories(persist_dir, data_dir)

    parser = argparse.ArgumentParser(description="LLM-RAG minimal runner")
    parser.add_argument("--question", type=str, default=os.getenv("SMOKE_QUESTION", ""))
    parser.add_argument("--top_k", type=int, default=int(os.getenv("TOP_K", "4")))
    parser.add_argument("--rebuild", action="store_true", help="Rebuild vector store from data/")
    args = parser.parse_args()

    engine = get_query_engine(cfg, top_k=args.top_k, rebuild=args.rebuild)

    if args.question:
        response = engine.query(args.question)
        print(str(response))
    else:
        print("未提供问题。示例: python -m src.main --question '介绍一下本项目' --top_k 4")


if __name__ == "__main__":
    main()

