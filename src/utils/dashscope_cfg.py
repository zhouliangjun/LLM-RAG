from __future__ import annotations

import os
from typing import Optional

from llama_index.core import Settings
from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels
from llama_index.embeddings.dashscope import (
    DashScopeEmbedding,
    DashScopeTextEmbeddingModels,
)


def configure_llm_and_embedding(
    llm_model: str = DashScopeGenerationModels.QWEN_MAX,
    embed_model: str = DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3,
    api_key: Optional[str] = None,
) -> None:
    api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY")

    Settings.llm = DashScope(model_name=llm_model, api_key=api_key)
    Settings.embed_model = DashScopeEmbedding(model_name=embed_model)


def configure_llm_only(
    llm_model: str = DashScopeGenerationModels.QWEN_MAX,
    api_key: Optional[str] = None,
) -> None:
    """仅配置 LLM，不修改嵌入模型。

    适用于你已有用 HuggingFace 等构建的向量索引，只想改用 DashScope 作为生成模型。
    """
    api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 DASHSCOPE_API_KEY")
    Settings.llm = DashScope(model_name=llm_model, api_key=api_key)

