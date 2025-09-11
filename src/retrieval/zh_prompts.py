from __future__ import annotations

from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.llms.dashscope import DashScope, DashScopeGenerationModels

from src.utils.dashscope_cfg import configure_llm_and_embedding

"""中文 Prompt 模板替换（9 节）。"""

import argparse
import logging
import sys

from llama_index.core import (
    PromptTemplate,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.callbacks import LlamaDebugHandler, CallbackManager
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM


def main() -> None:
    parser = argparse.ArgumentParser(description="中文 Prompt 模板替换")
    parser.add_argument("--persist_dir", default="doc_emb")
    parser.add_argument("--hf_tokenizer", required=True)
    parser.add_argument("--hf_model", required=True)
    args = parser.parse_args()

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    SYSTEM_PROMPT = """你是一个医疗人工智能助手。"""
    query_wrapper_prompt = PromptTemplate(
        "[INST]<<SYS>>\n" + SYSTEM_PROMPT + "<</SYS>>\n\n{query_str}[/INST] "
    )

    qa_prompt_tmpl_str = (
        "上下文信息如下。\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "请根据上下文信息而不是先验知识来回答以下的查询。"
        "作为一个医疗人工智能助手，你的回答要尽可能严谨。\n"
        "Query: {query_str}\n"
        "Answer: "
    )
    qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

    refine_prompt_tmpl_str = (
        "原始查询如下：{query_str}"
        "我们提供了现有答案：{existing_answer}"
        "我们有机会通过下面的更多上下文来完善现有答案（仅在需要时）。"
        "------------"
        "{context_msg}"
        "------------"
        "考虑到新的上下文，优化原始答案以更好地回答查询。 如果上下文没有用，请返回原始答案。"
        "Refined Answer:"
    )
    refine_prompt_tmpl = PromptTemplate(refine_prompt_tmpl_str)

    llama_debug = LlamaDebugHandler(print_trace_on_end=True)
    Settings.callback_manager = CallbackManager([llama_debug])

    configure_llm_and_embedding()
    
    storage_context = StorageContext.from_defaults(persist_dir=args.persist_dir)
    index = load_index_from_storage(storage_context)
    query_engine = index.as_query_engine(similarity_top_k=5,streaming=True)

    prompts_dict = query_engine.get_prompts()
    print(list(prompts_dict.keys()))

    query_engine.update_prompts(
        {
            "response_synthesizer:text_qa_template": qa_prompt_tmpl,
            "response_synthesizer:refine_template": refine_prompt_tmpl,
        }
    )

    response = query_engine.query("不耐疲劳，口燥、咽干可能是哪些证候？")
    print(response)

    event_pairs = llama_debug.get_llm_inputs_outputs()
    if event_pairs:
        print(event_pairs[0][1].payload.get("formatted_prompt", ""))


if __name__ == "__main__":
    main()

