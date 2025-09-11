from __future__ import annotations

import os
from typing import Any, Dict

from llama_index.core import Settings

# LLM providers
from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels
from llama_index.llms.huggingface import HuggingFaceLLM

# Embedding providers
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.dashscope import (
    DashScopeEmbedding,
    DashScopeTextEmbeddingModels,
)


def configure_models_from_config(cfg: Dict[str, Any]) -> None:
    """Configure LLM and Embedding from config and environment.

    Priority: explicit provider in cfg.models.{llm,embedding}.provider → env fallback
    """
    models_cfg = cfg.get("models", {})
    _configure_embedding(models_cfg.get("embedding", {}), cfg)
    _configure_llm(models_cfg.get("llm", {}), cfg)


def _configure_embedding(emb_cfg: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    provider = (emb_cfg.get("provider") or "env").lower()
    if provider == "env":
        provider = (os.getenv("EMBEDDING_PROVIDER") or ("dashscope" if os.getenv("DASHSCOPE_API_KEY") else "hf")).lower()

    if provider == "dashscope":
        model_name = emb_cfg.get("dashscope_model") or DashScopeTextEmbeddingModels.TEXT_EMBEDDING_V3
        Settings.embed_model = DashScopeEmbedding(model_name)
        Settings.embed_batch_size = int(os.getenv("EMBED_BATCH_SIZE", str(emb_cfg.get("batch_size", {}).get("dashscope", 10))))
    elif provider == "hf":
        model_name = emb_cfg.get("hf_model") or cfg.get("app", {}).get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        Settings.embed_model = HuggingFaceEmbedding(model_name=model_name)
        Settings.embed_batch_size = int(os.getenv("EMBED_BATCH_SIZE", str(emb_cfg.get("batch_size", {}).get("hf", 32))))
    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")


def _configure_llm(llm_cfg: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    provider = (llm_cfg.get("provider") or "env").lower()
    if provider == "env":
        # 优先环境变量 LLM_PROVIDER，否则按可用性推断（有 DashScope key 就 dashscope，否则 hf）
        provider = (os.getenv("LLM_PROVIDER") or ("dashscope" if os.getenv("DASHSCOPE_API_KEY") else "hf")).lower()

    if provider == "dashscope":
        model_name = llm_cfg.get("dashscope", {}).get("model") or DashScopeGenerationModels.QWEN_MAX
        api_key = os.getenv("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_PROVIDER=dashscope 但缺少 DASHSCOPE_API_KEY")
        Settings.llm = DashScope(model_name=model_name, api_key=api_key)
    elif provider == "hf":
        hf = llm_cfg.get("hf", {})
        Settings.llm = HuggingFaceLLM(
            context_window=4096,
            max_new_tokens=int(hf.get("max_new_tokens", 1024)),
            generate_kwargs={"temperature": float(hf.get("temperature", 0.0)), "do_sample": False},
            tokenizer_name=hf.get("tokenizer") or hf.get("model"),
            model_name=hf.get("model") or "Qwen/Qwen2-7B-Instruct",
            device_map=hf.get("device_map", "auto"),
        )
    elif provider == "openai":
        # 延迟导入避免强依赖
        from llama_index.llms.openai import OpenAI

        model_name = llm_cfg.get("openai", {}).get("model") or "gpt-4o-mini"
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("LLM_PROVIDER=openai 但缺少 OPENAI_API_KEY")
        Settings.llm = OpenAI(model=model_name)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


