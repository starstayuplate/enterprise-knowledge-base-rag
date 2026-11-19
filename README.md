# Enterprise Knowledge Base RAG

一个面向企业制度问答的可核查 RAG 系统。它不仅生成回答，还把文档状态、适用范围、版本关系和冲突证据纳入检索与生成流程，并允许用户展开来源、查看原文。

## 核心能力

- 通用知识库：上传、删除和重建制度索引，保留多轮会话与来源回看。
- 差旅制度知识库：面向公开制度资料进行混合检索、追问、拒答与冲突提示。
- 证据治理：停用文档不进入普通问答候选；证据不足或制度冲突时保留回答边界。
- 可核查输出：回答附带来源编号、文档名称、原文片段和适用状态。

## 系统链路

```text
制度文档
  -> 解析与元数据治理
  -> 分块与向量化
  -> Dense + BM25 候选召回
  -> RRF 与受控重排
  -> 适用性 / 版本 / 冲突检查
  -> 受约束生成
  -> 来源引用与原文回看
```

主要技术：FastAPI、Streamlit、BGE、FAISS、BM25、RRF、Pydantic。

## 评估摘要

- 61 条开发集查询：Recall@5 从 90.36% 提升至 99.59%，MRR 从 92.40% 提升至 99.18%。
- 200 条模型回归问题：完整证据覆盖 159 / 162，严格端到端通过 176 / 200（88%）。

评估脚本与测试保留在 `app/evaluation/` 和 `tests/` 中，指标用于展示当前版本的受控测试结果，不代表所有真实业务场景。

## 本地运行

要求：Python 3.11。

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

另开终端启动界面：

```bash
streamlit run streamlit_app.py
```

- API: `http://127.0.0.1:8000`
- Streamlit: `http://127.0.0.1:8501`
- 内置 Web 页面: `http://127.0.0.1:8000/`

`.env.example` 只包含占位配置。使用模型生成前，请在本地 `.env` 中配置自己的密钥。

## Docker

```bash
docker compose up --build
```

容器会验证 `demo/portfolio-v1/source-corpus/` 中的公开演示语料并构建索引。API 与 UI 仅绑定本机回环地址。

## 数据边界

仓库只包含公开制度资料与演示数据，不包含企业内部制度、个人简历、真实发票、个人身份信息或本地开发环境文件。上传目录、运行时索引、日志和密钥文件均被 `.gitignore` 排除。

## 关联项目

差旅报销预审 Agent：<https://github.com/starstayuplate/travel-expense-precheck-agent>

