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

## 实现说明

- 向量化：默认使用 HuggingFace 模型 `sentence-transformers/all-MiniLM-L6-v2`
- 向量库：Chroma（持久化在 `storage/vectorstores/chroma`）
- 框架：LlamaIndex 构建/加载索引，FastAPI 提供 HTTP 服务

## 后续可扩展

- 接入重排模型（`src/rerank/`）
- 支持多格式解析（PDF/HTML/Docx）
- 混合检索（BM25 + 向量）
- 多路召回与加权融合
