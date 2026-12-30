# 架构与数据流

## 运行边界

```text
SillyTavern
  manifest.json → frontend/index.js → rag.js → models.js / index-files.js
                                       │  HTTP /api/*
                                       ▼
                  backend/main.py（单进程 FastAPI）
                      ├─ model_settings.py → base/config.py
                      ├─ index_files.py → ingestion.py → process_documents.py → document_loaders / text_spliter
                      └─ vector_store.py → collection_metadata.py → 本机服务配置
                              │          → embedding_provider.py → 本地 BGE-M3 或 model_api.py
                              │          → 本地 CrossEncoder 或 model_api.py
                              ├─ MilvusClient → Milvus
                              └─ sqlite_store.py → SQLite / sqlite_index.py → FAISS
```

根目录的 Windows、Linux 启动脚本通过 uv 创建独立 API 环境，调用 `backend/launcher.py` 检查依赖服务。完整本地环境仍可直接运行 `backend/main.py`。仅前端文件需要放入 SillyTavern。后端运行位置与网页静态目录分开，避免把配置、密钥、数据库和日志暴露给浏览器。

## 索引

1. 菜单收集后端相对路径、浏览器本机文件及 SillyTavern 资料库提取文本。选择入库时，后端把副本放在 `data/index_tmp` 的任务子目录中，内部编号用作文件名。任务清理不动原件。
2. 加载器提取文本。TXT 和 Markdown 保留原文，优先以 UTF-8 读取，失败时尝试 GB18030。PDF、Word、PowerPoint 和图片使用对应解析器，OCR 在本地执行。
3. `process_documents.py` 先分父块，再分子块。自动策略对 Markdown 使用专用切分器，其他文件使用中文递归。语义策略通过统一向量接口计算句间余弦距离，父子块复用同一页的结果。进度为子块起点的字符偏移除以本文件总字符数。
4. `VectorStore` 按 32 条组织写入批次，API 客户端再按厂商批量限制拆分。模型稀疏向量按 IP 检索，BM25 由 Milvus 中文分析器或 SQLite 的 Jieba 倒排表提供。重排无需参与建库。
5. 新集合使用默认模型创建。已有集合由 `collection_metadata.py` 解析绑定信息，后端复核索引、维度、模型和服务后才加载编码器。追加时语义切分和写入复用同一实例。
6. `ingestion.py` 在更新已有集合时先检查模型和索引，再解析和分块，避免无效更新触发语义计费。同名更新执行 upsert。子块主键保留历史内容哈希，同一次导入的重复文本使用位置相关的备用主键。不同导入任务中的相同正文可能覆盖原主键。HTTP 和命令行任务完成索引构建后回读主键和父块关系。失败时已提交的批次会保留。

## 存储与复制

`BaseStore` 共享向量化、文档主键、模型验证、父块去重与重排。HTTP 请求和命令行显式选择存储，旧调用默认 Milvus。浏览器按库记录集合选择，新安装默认 SQLite。后台任务接收提交时的存储类型。单次操作失败不会改发到另一库。

SQLite 采用每集合一文件，集中在 `backend/data/sqlite/`。文件名由后端从合法集合名生成，打开时复核库内集合名、版本、索引及模型记录。版本 1 使用 `collection`、`chunks`、`postings`、`cache` 四表。批次事务按子块主键更新，保留连续的内部行号，替换倒排记录并使稠密索引失效。进度预览按进度、主键排序取两端。连接按操作关闭。

- 稠密向量存为小端 float32。FAISS 以 IP 建立 FLAT、IVF_FLAT 或 HNSW，序列化后分片存回本文件。仅加载通过本机 `backend/data/faiss.key` 签名验证的缓存，校验失败或版本改变时按原向量重建。密钥与配置放在数据库目录之外。IVF 不足 128 行时使用 FLAT，后续追加到足够行数后重建 IVF。进度过滤导致近似索引返回不足时改用精确检索。
- 模型稀疏向量按词项计算内积。中文 BM25 用 Jieba 分词并在 SQL 中计算，参数 k1=1.2、b=0.75。词频统计覆盖整个集合。选择自建倒排表以支持中文短词、复用稀疏检索和控制评分。双路候选分别归一化后按权重合并，再按父块处理。分词和近似索引差异可能改变排序。
- `migration.py` 双向流式复制，按每批 64 条写入临时目标并回读核对每个主键、原文、父子信息、进度和向量摘要。Milvus 的 BM25 输出由目标端重建。校验通过后通过文件硬链接或 Milvus 集合重命名发布，不覆盖已有目标。源库保持只读。异常中断可能留下临时文件或集合。

## 集合模型绑定

新集合的 Milvus `description` 或 SQLite `collection.metadata` 是带 `app=st-rag` 与 `version=2` 的 JSON。每个集合只记录一份 `embedding` 和 `retrieval`，包括来源、模型名、维度、稀疏类型和 IP 度量。本地记录可选权重版本。API 记录服务标识以及协议、完整请求地址、模型名和维度的摘要。摘要用于发现配置变化，不能证明数据库可信。后端只向本机配置的服务发请求。密钥、地址原文、本地路径和设备均不写入集合。

历史 API 摘要按集合实际维度、已配置的服务、两种协议与候选模型名尝试匹配，要求唯一。历史本地标记按 BGE-M3 解析。无标记集合需要用户确认原模型。补全只写 `properties.st_rag_metadata` 并回读，保留原描述。补全值与原标记冲突时拒绝使用。仅 BM25 查询检查字段与物理索引后直接在选定库检索，不需要向量服务。

## 检索

扩展监听 `CHAT_COMPLETION_PROMPT_READY` 和 `GENERATE_AFTER_COMBINE_PROMPTS`。默认使用当前输入，带历史时只补充用户与助手消息。后端按集合和进度查询子块，双路模式用 Milvus WeightedRanker 或 SQLite 本地加权融合。相同父块只返回一次，进度取命中子块起点的最大值。重排开启且至少有两个不同父块时，按相关性降序取前 `candidate_m` 个。

扩展负责在字数预算内把资料加入提示词。开启召回后，实际聊天以及扩展主动抓取上下文时都可能请求模型。SillyTavern 在扩展预览之外触发的后台干跑会跳过召回。HTTP 召回不生成最终回答。命令行的 `rag/main.py` 另经 `RAGSystem` 调用策略选择、问题改写和聊天模型，与 HTTP 共享入库、向量化及重排逻辑。

## 聊天记忆

1. `chat-history.js` 按原始楼层拆分本轮、保留窗口和更早的消息。清单注册的 `generate_interceptor` 在世界书扫描和提示词组装前仅裁剪 ST 的生成副本，保留原聊天。记忆处理失败调用 `abort(true)`。ST 干跑跳过拦截器，因此查看器单独模拟窗口并标明预览范围。
2. `chat_memory.py` 以角色或群组、聊天文件 ID 和可用的完整性标识绑定集合。聊天库用起止楼层代替进度，SQLite 文档库仍为 v1，聊天库为 v2。每次按楼层、说话人、角色及文本摘要对账，先写入并校验变化块，再移除过期块。超长块分段编码，召回仍按父块计数。
3. 同步与记忆检索共用一次操作锁。文档召回随后执行。前端在独立预算内按相关性取舍、重叠楼层去重并按时间注入，切换聊天或停止生成时丢弃待用结果。

## 状态与并发

| 位置 | 内容 |
| --- | --- |
| 浏览器 localStorage | 连接地址、选中集合、召回开关、历史范围、注入模板及预算 |
| `backend/config.ini` | 版本控制内的默认设置 |
| `backend/data/config.ini` | 本地覆盖项，保存前校验并通过临时文件替换 |
| `backend/data/secrets.json` | 菜单保存的独立密钥，API 只返回各用途是否已保存 |
| SQLite 或 Milvus | 集合模型绑定、文档正文、父子关系、进度、向量和索引 |
| 后端进程 | 任务状态、操作锁、按路径和设备缓存的模型、HTTP 连接池。本地向量模型缓存还区分权重版本 |

每次检索重新打开集合并读取实际索引与服务凭据，完成后关闭数据库连接。切换集合或轮换密钥后不会复用旧的检索实例。检索模式兼容时保留，冲突时按物理索引选对应双路模式，只在本次请求生效。

检索、配置修改、密钥修改、删除集合及入库共用一把进程内互斥锁。进度预览单独只读，入库时暂停。多 worker 会破坏互斥与任务进度的一致性。重启不会恢复中断任务。仅文档召回失败时跳过注入，保留聊天流程。

部署和参数见[快速开始](quickstart.md)、[模型配置](models.md)、[接口规范](api.md)。
