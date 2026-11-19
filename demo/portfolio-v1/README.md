# 差旅制度库演示来源白名单

本目录由构建脚本从冻结的32份公开制度快照中生成，只保留在线检索、引用和来源查看所需的文件。

## 收录内容

- `source-corpus/manifest.json`：32份来源的公开标题、URL、状态及输入文件哈希。
- `source-corpus/inputs/`：31份公开Markdown快照，以及1份由公开PDF文字层生成的脱敏Markdown快照。
- `source-corpus/source-blocks.json`：受控混合检索使用的结构化证据块。
- `whitelist-manifest.json`：上述文件的SHA-256和大小清单。

## 明确排除

- 原始 `raw/` 文件。
- 开发题、封存题和标准答案。
- 评测日志、运行索引与模型缓存。
- 联系人姓名、手机号、座机号和微信号。

## 重新生成与校验

在 `enterprise-knowledge-base-rag` 目录执行：

```powershell
.\.venv\Scripts\python.exe .\scripts\verify_portfolio_source_corpus.py
```

后续容器发布只允许复制本目录，不得复制本地运行数据、索引缓存或未审查的原始文件。
