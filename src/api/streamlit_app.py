from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

# 确保项目根目录在 sys.path 中（Streamlit 直接运行脚本时可能缺少项目根路径）
_CURRENT_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _CURRENT_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import chromadb
from dotenv import load_dotenv

from src.utils.config import load_yaml_config, ensure_directories
from src.utils.rag import get_query_engine
from src.utils.models import configure_models_from_config


def _get_paths_and_names(cfg):
    persist_dir = os.getenv("CHROMA_DIR", cfg["app"]["persist_dir"])  # type: ignore[index]
    data_dir = os.getenv("DATA_DIR", cfg["app"]["data_dir"])  # type: ignore[index]
    collection_name = os.getenv("COLLECTION_NAME", cfg["app"]["collection_name"])  # type: ignore[index]
    return persist_dir, data_dir, collection_name


def _has_existing_collection(persist_dir: str, collection_name: str) -> bool:
    try:
        client = chromadb.PersistentClient(path=persist_dir)
        collection = client.get_collection(name=collection_name)
        return collection.count() > 0
    except Exception:
        return False


def _extract_node_text(node_with_score) -> str:
    try:
        # LlamaIndex v0.10 NodeWithScore
        node = getattr(node_with_score, "node", None) or node_with_score
        if hasattr(node, "get_content"):
            return str(node.get_content() or "")
        return str(getattr(node, "text", ""))
    except Exception:
        return ""


def _extract_node_meta(node_with_score) -> dict:
    try:
        node = getattr(node_with_score, "node", None) or node_with_score
        meta = getattr(node, "metadata", {}) or {}
        if isinstance(meta, dict):
            return meta
        return {}
    except Exception:
        return {}


def init_engine():
    load_dotenv(override=False)
    cfg = load_yaml_config()

    persist_dir, data_dir, collection_name = _get_paths_and_names(cfg)
    ensure_directories(persist_dir, data_dir)

    # 统一从配置选择 LLM/Embedding
    try:
        configure_models_from_config(cfg)
    except Exception as e:
        st.warning(f"模型配置失败：{e}")

    # 仅当已存在非空集合时才加载引擎；否则返回 None，等待用户点击按钮构建
    if _has_existing_collection(persist_dir, collection_name):
        return get_query_engine(cfg, top_k=int(os.getenv("TOP_K", "4")), rebuild=False)
    return None


def main() -> None:
    st.set_page_config(page_title="LLM-RAG Chat", page_icon="💬", layout="wide")
    st.title("中医临床智能诊疗助手")

    with st.sidebar:
        st.header("知识库设置")
        data_dir = st.text_input("数据目录", value=os.getenv("DATA_DIR", "data/raw"))
        persist_dir = st.text_input("向量持久化目录", value=os.getenv("CHROMA_DIR", "storage/vectorstores/chroma"))
        top_k = st.slider("Top-K", min_value=1, max_value=20, value=int(os.getenv("TOP_K", "4")))
        rebuild = st.checkbox("从数据重建索引", value=False)
        use_basic_input = st.checkbox("使用基础输入框（兼容模式）", value=False)
        clear_clicked = st.button("🧹 清空对话/重新开始")
        apply_clicked = st.button("应用设置")
        build_clicked = st.button("构建/重建索引")
        load_clicked = st.button("仅加载现有索引")
        if clear_clicked:
            st.session_state["messages"] = []
            st.success("已清空对话")
            st.rerun()
        if apply_clicked:
            os.environ["DATA_DIR"] = data_dir
            os.environ["CHROMA_DIR"] = persist_dir
            os.environ["TOP_K"] = str(top_k)
            st.session_state["use_basic_input"] = use_basic_input
            st.session_state["engine"] = init_engine()
            if st.session_state["engine"] is None:
                st.info("未检测到现有向量库；如需使用请点击“构建/重建索引”按钮。")
            else:
                st.success("已加载现有向量库并初始化检索引擎。")

        if build_clicked:
            # 显式构建/重建索引
            try:
                configure_models_from_config(load_yaml_config())
            except Exception as e:
                st.warning(f"模型配置失败：{e}")
            st.session_state["engine"] = get_query_engine(load_yaml_config(), top_k=top_k, rebuild=True)
            st.success("已构建/重建索引并初始化检索引擎。")

        if load_clicked:
            # 仅加载既有索引（若不存在则提示）
            st.session_state["engine"] = init_engine()
            if st.session_state["engine"] is None:
                st.warning("未检测到可加载的向量库，请先点击“构建/重建索引”。")
            else:
                st.success("已加载现有向量库并初始化检索引擎。")

    if "engine" not in st.session_state:
        st.session_state["engine"] = init_engine()

    st.divider()
    if st.session_state.get("engine") is None:
        st.info("请先在侧边栏点击“构建/重建索引”或“仅加载现有索引”后再开始对话。")
        return

    if "messages" not in st.session_state:
        st.session_state["messages"] = []  # type: List[dict]

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 兼容：部分环境下 chat_input 未显示时，提供基础输入框（表单）
    prompt = None
    if st.session_state.get("use_basic_input", False):
        with st.form("basic_input_form", clear_on_submit=True):
            ti = st.text_input("问题", "")
            submitted = st.form_submit_button("发送")
        if submitted and ti.strip():
            prompt = ti.strip()
    else:
        prompt = st.chat_input("请输入你的问题...")

    if prompt:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            # 预取检索结果以便调试展示
            retrieved_nodes = []
            try:
                retriever = getattr(st.session_state["engine"], "retriever", None) or getattr(
                    st.session_state["engine"], "_retriever", None
                )
                if retriever is not None:
                    retrieved_nodes = retriever.retrieve(prompt)
            except Exception:
                retrieved_nodes = []

            contexts_preview: List[str] = []
            for i, nws in enumerate(retrieved_nodes[: top_k]):
                text = _extract_node_text(nws)
                meta = _extract_node_meta(nws)
                header = meta.get("file_path") or meta.get("source") or meta.get("filename") or ""
                snippet = text[:800]
                contexts_preview.append(f"[{i+1}] {header}\n{snippet}")

            llm_input_preview = (
                "Context:\n" + ("\n\n---\n\n".join(contexts_preview) if contexts_preview else "<无检索结果>") +
                f"\n\nQuestion:\n{prompt}"
            )

            debug_expander = st.expander("🔎 调试信息", expanded=False)
            with debug_expander:
                st.markdown("**用户输入**")
                st.code(prompt)
                st.markdown("**Embedding 检索结果 (Top-K 预览)**")
                if contexts_preview:
                    for c in contexts_preview:
                        st.code(c)
                else:
                    st.info("无检索结果或检索失败")
                st.markdown("**LLM 输入（构造预览）**")
                st.code(llm_input_preview)
                llm_out_placeholder = st.empty()

            message_placeholder = st.empty()
            answer = ""
            # 优先尝试流式输出（优先使用 stream_query，其次使用 response_gen）
            try:
                engine = st.session_state["engine"]
                if hasattr(engine, "stream_query"):
                    streaming_resp = engine.stream_query(prompt)
                    full_text = ""
                    for token in getattr(streaming_resp, "response_gen", []):
                        full_text += str(token)
                        message_placeholder.markdown(full_text)
                    answer = full_text if full_text else str(streaming_resp)
                else:
                    resp = engine.query(prompt)
                    gen = getattr(resp, "response_gen", None)
                    if gen:
                        full_text = ""
                        for token in gen:
                            full_text += str(token)
                            message_placeholder.markdown(full_text)
                        answer = full_text
                    else:
                        answer = str(resp)
                        message_placeholder.markdown(answer)
            except Exception as e:
                # 回退：非流式，同时打印实际异常信息
                print("回退：非流式=======", repr(e))
                with st.spinner("检索中..."):
                    resp = st.session_state["engine"].query(prompt)
                    answer = str(resp)
                    message_placeholder.markdown(answer)

            # 在调试面板输出最终模型结果
            with debug_expander:
                llm_out_placeholder.code(answer)
        st.session_state["messages"].append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()


