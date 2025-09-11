# LLM-RAG

基于 Python 与 LlamaIndex 的 RAG（Retrieval-Augmented Generation）样板工程，涵盖从数据到服务的最小可用链路：采集 → 预处理/切分 → 向量化 → 索引/检索 → 重排与生成，并提供命令行与 FastAPI 服务两种使用方式。

## 目录结构

```
src/
  api/           # FastAPI 服务端点
  utils/         # 工具与 RAG 复用逻辑
  configs/       # 配置文件（YAML）
  main.py        # 命令行最小示例入口
data/            # 原始/处理后数据
storage/         # 向量库与索引持久化
```

## 快速开始

1. 安装依赖

```bash
python -m venv .venv && .\.venv\Scripts\activate
pip install -r requirements.txt
```

2. 配置环境变量（可选）

复制 `.env.example` 为 `.env` 并按需填写：

```bash
cp .env.example .env
```

关键变量：
- `DEFAULT_EMBED_MODEL`：默认 HuggingFace 向量模型
- `CHROMA_DIR`：Chroma 持久化目录（默认 `storage/vectorstores/chroma`）
- `DATA_DIR`：文档目录（默认 `data/raw`，支持 .txt/.md）

3. 准备数据

将你的文档放入 `data/raw`，支持 `.txt`、`.md` 等常见文本格式。

4. 运行命令行示例

```bash
python -m src.main --question "请用一句话概述该项目" --top_k 4 --rebuild
```

参数说明：
- `--question`：问题文本
- `--top_k`：检索返回文档数量（默认 4）
- `--rebuild`：强制从 `data/` 重新构建索引

5. 启动 FastAPI 服务

```bash
uvicorn src.api.server:app --reload --host 0.0.0.0 --port 8000
```

调用接口：
- 健康检查：`GET /health`
- 查询：`POST /query`，示例请求体：

```json
{ "question": "介绍一下本项目", "top_k": 4 }
```

6. 启动 Streamlit 聊天界面

```bash
streamlit run src/api/streamlit_app.py
```

侧边栏可设置数据目录、向量持久化目录、Top-K，并支持重建索引。

热重载：已在 `.streamlit/config.toml` 启用 `runOnSave`，保存代码将自动刷新；若监听不稳定，可安装 `watchdog`（已在 requirements）。

## 操作步骤（工程化脚本）

- 构建索引并持久化（等同 Notebook 的读取/切分/建索引/保存）
```bash
python -m src.indexing.build_index --data_dir data/raw --persist_dir doc_emb
```

- 从持久化加载索引并查询
```bash
python -m src.retrieval.load_and_query --persist_dir doc_emb --question "不耐疲劳，口燥、咽干可能是哪些证候？" --top_k 5
```

- 追踪检索片段（打印召回的每个 chunk 内容）
```bash
python -m src.retrieval.track_contexts --persist_dir doc_emb --question "不耐疲劳，口燥、咽干可能是哪些证候？" --top_k 5
```

- 使用 Refine 合成器与相似度阈值后处理链
```bash
python -m src.retrieval.refine_chain --data_dir data/raw --similarity_top_k 5 --cutoff 0.6
```

- 中文 Prompt 模板替换（需本地/远程 HuggingFace 模型）
```bash
python -m src.retrieval.zh_prompts --persist_dir doc_emb --hf_tokenizer <你的tokenizer名或本地路径> --hf_model <你的模型名或本地路径>
```

环境与密钥说明：
- 若使用 DashScope（如 `refine_chain` 等脚本内通过 `configure_llm_and_embedding` 配置），在 `.env` 中设置 `DASHSCOPE_API_KEY`。
- 中文 Prompt 示例使用 HuggingFace LLM；默认嵌入模型为 HuggingFace，可按需在 `.env` 或代码中替换。

## 实现说明

- 向量化：默认使用 HuggingFace 模型 `sentence-transformers/all-MiniLM-L6-v2`
- 向量库：Chroma（持久化在 `storage/vectorstores/chroma`）
- 框架：LlamaIndex 构建/加载索引，FastAPI 提供 HTTP 服务

## 后续可扩展

- 接入重排模型（`src/rerank/`）
- 支持多格式解析（PDF/HTML/Docx）
- 混合检索（BM25 + 向量）
- 多路召回与加权融合
