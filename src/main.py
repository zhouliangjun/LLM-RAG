"""LLM-RAG 命令行入口。

该脚本负责：
- 读取环境变量与 YAML 配置
- 确认数据与向量库持久化目录存在
- 解析命令行参数（问题、Top-K、是否重建）
- 构建查询引擎并执行检索增强生成（RAG）查询
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from src.utils.config import load_yaml_config, ensure_directories
from src.utils.rag import get_query_engine


def main() -> None:
    """程序主入口。

    流程：
    1) 加载 .env 与 YAML 配置
    2) 确保数据与持久化目录存在
    3) 解析命令行参数（--question, --top_k, --rebuild）
    4) 构建查询引擎并执行查询
    """

    # 从 .env 加载环境变量（不覆盖已有环境变量）
    load_dotenv(override=False)
    # 读取 YAML 配置
    cfg = load_yaml_config()

    # 向量库持久化目录：优先取环境变量，其次取配置文件
    persist_dir = os.getenv("CHROMA_DIR", cfg["app"]["persist_dir"])  # type: ignore[index]
    # 数据目录：优先取环境变量，其次取配置文件
    data_dir = os.getenv("DATA_DIR", cfg["app"]["data_dir"])  # type: ignore[index]
    # 若目录不存在则创建
    ensure_directories(persist_dir, data_dir)

    # 命令行参数解析
    parser = argparse.ArgumentParser(description="LLM-RAG minimal runner")
    # 用户问题（为空则仅打印用法）
    parser.add_argument("--question", type=str, default=os.getenv("SMOKE_QUESTION", ""))
    # 检索返回的候选文档数量
    parser.add_argument("--top_k", type=int, default=int(os.getenv("TOP_K", "4")))
    # 是否从 data/ 重新构建向量库
    parser.add_argument("--rebuild", action="store_true", help="Rebuild vector store from data/")
    args = parser.parse_args()
 
    # 构建 RAG 查询引擎
    engine = get_query_engine(cfg, top_k=args.top_k, rebuild=args.rebuild)

    if args.question:
        # 执行查询
        response = engine.query(args.question)
        # 打印答案
        print(str(response))
    else:
        # 未提供问题时给出用法提示
        print("未提供问题。示例: python -m src.main --question '介绍一下本项目' --top_k 4")


if __name__ == "__main__":
    main()

