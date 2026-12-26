# 模型配置与迁移

首次使用请按[快速开始](quickstart.md)从扩展面板应用阿里云预设，检查服务域名后保存密钥。向量化与重排可以独立选择。预设只填模型和维度，不改服务地址，也不自动打开重排。旧配置默认使用本地 BGE-M3，重排默认关闭。

### 密钥保存

在同机打开 SillyTavern 并连接本机后端，展开“模型与 API 密钥”。输入框留空会保留已存密钥，输入新值会替换，清除时只删除所选用途。先写密钥，再写模型配置。若第二步失败，修改模型参数后留空密钥重试即可。

密钥以**明文**保存在后端独立的 `backend/data/secrets.json`，由操作系统文件权限保护，已被 Git 忽略。浏览器只收到保存状态，不写入 localStorage，不读取或同步 SillyTavern 自身的密钥。共用同一后端的用户共享模型配置与额度。请勿把该文件放进公开目录、压缩包或问题报告。

向量化和重排分别按以下顺序选择凭据。

1. 菜单保存的对应用途专用密钥。
2. 专用环境变量 `embedding_env_key` 或 `rerank_env_key` 指定的**变量名**。指定后变量缺失会停止查找。
3. 后端本地 INI 的 `embedding_api_key` 或 `rerank_api_key`。
4. 菜单保存的共用密钥。只有向量、重排地址的协议、主机和端口都相同时才能共用。
5. 同源服务可使用旧版聊天配置中的 `dashscope_api_key` 或 `env_api_key` 指定的环境变量。仅当聊天地址与上述服务同源，或使用项目默认的阿里云聊天地址和北京网关组合时生效。

菜单密钥绑定保存时的服务来源。更换域名、协议或端口后，即使仍显示已保存，也需要为新服务重新保存对应密钥或清除旧项。地址和环境变量名只能在后端修改。下文示例请合并到 `backend/data/config.ini`，同名节只保留一次。手工改动后重启服务并重新连接。

## 方案一　兼容接口向量化 + BM25 + API 重排

如不使用菜单保存，可在启动后端的环境中设置 `AliApiKey`。已有 `DASHSCOPE_API_KEY` 时可将示例中的 `env_api_key` 改为该变量名。请先在模型服务控制台确认域名、地域、密钥权限及计费规则。

```ini
[model]
env_api_key = AliApiKey
embedding_provider = api
embedding_model = text-embedding-v4
embedding_base_url = https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1
embedding_dimensions = 1024
embedding_batch_size = 10
rerank_provider = api
rerank_model = qwen3-rerank
rerank_url = https://cn-beijing.maas.qianwenaiapi.com/compatible-api/v1/reranks
api_timeout = 30

[retrieval]
hybrid_mode = dense_bm25
rerank_enabled = true
retrieval_k = 8
candidate_m = 3
```

向量服务会收到文档子块和查询。语义切分还会发送原文语句。重排服务会收到查询及去重后的候选父块，其中可能有进度范围以外的文字。勾选聊天历史后，查询可能包含历史消息。启用前请确认这些内容允许发送给对应服务。

上面使用项目指定的北京网关。向量地址自动追加 `/embeddings`，重排地址按完整 URL 发送。网关返回 401 只能说明鉴权层可达。百炼官方示例使用业务空间域名，可按控制台给出的域名分别替换。见[阿里云文本向量 API](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api)和[文本排序 API](https://help.aliyun.com/zh/model-studio/text-rerank-api)。

```ini
embedding_base_url = https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
rerank_url = https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks
```

将 `{WorkspaceId}` 换成实际业务空间 ID。第三方网关也可分别指定，须支持 Bearer 认证和下表的请求与响应结构。

| 设置 | 请求 | 所需响应 |
| --- | --- | --- |
| `embedding_provider = api` | `model`、`input` 文本列表、`dimensions`、`encoding_format=float` | `data[]` 中的 `index` 和 `embedding` |
| `embedding_provider = dashscope` | `model`、`input.texts`、`parameters` 中的 `dimension`、`text_type`、`output_type` | `output.embeddings[]` 中的 `index` 或 `text_index`、`embedding` 和 `sparse_embedding` |
| `rerank_provider = api` | 扁平的 `model`、`query`、`documents`、`top_n`、`return_documents=false` | `results[]` 中的 `index` 和 `relevance_score` |

## 方案二　保留模型稀疏检索

在方案一的配置里改动两项。

```ini
[model]
embedding_provider = dashscope

[retrieval]
hybrid_mode = dense_sparse
```

此时使用 DashScope 原生 HTTP 接口。后端去掉基础地址末尾的 `/compatible-mode/v1` 或 `/api/v1`，追加 `/api/v1/services/embeddings/text-embedding/text-embedding`。选择支持 `dense&sparse` 的模型，例如 `text-embedding-v4`。入库和切分用 `document`，查询用 `query`。请核实网关已开通原生路径。

## 本地与混用配置

- 只用 API 重排时，保持 `embedding_provider = local`，设置 `rerank_provider = api` 并启用 `rerank_enabled`，原集合可继续使用。只用 API 向量时，重排可关闭或使用本地 CrossEncoder。
- 命令行问答的 `dashscope_base_url` 与 `dashscope_model` 单独配置。扩展的 HTTP 召回不调用聊天模型。前端只能读取模型名称、来源和配置状态，不能修改地址或读取密钥。
- 本地模式使用 `backend/rag/models/bge_m3` 与 `backend/rag/models/bge-reranker-large`，可用 `embedding_path` 和 `rerank_path` 改写。放置完整模型目录，BGE-M3 还需要 `sparse_linear.pt`。API 版不安装本地推理依赖，混用时需完整环境。

首次安装完整环境时，在仓库根目录先运行 `start.bat --check` 或 `sh start.sh --check` 准备数据库，再进入 `backend` 运行以下命令。已有定制 CUDA 环境时跳过同步，直接用现有解释器启动，避免替换 PyTorch。

```sh
uv sync --locked --python 3.11
uv run --no-sync python main.py
```

Windows 也可双击 `backend/start.bat`。仅使用 CPU 时，在本地配置的 `[device]` 节写入 `device = cpu`。用完后停止服务，再切换启动脚本，避免端口冲突。

在 `backend` 目录中可用 `uv run --no-sync python -m rag.main --data --dir "文档目录" --collection first_book` 入库。省略 `--data` 和 `--dir` 会进入问答模式，此时聊天模型需要另行配置，菜单密钥不会传给它。命令行和 HTTP 服务不共享进程锁，请勿同时写入同一集合。

## 入库与排障

1. 第一次切换向量模型、协议、地址或维度时，用**新集合名**重新导入原文。新集合标记向量来源，API 模式拒绝混用未标记的旧集合。旧集合仍可切回原本地模型使用。更换同一路径下的本地权重或服务端同名模型版本时，请主动重建。
2. 兼容 API 入库选 BM25，检索选“稠密 + BM25”或“仅稠密”。旧稀疏模式会自动按“稠密 + BM25”处理。仅 BM25 查询跳过向量服务，入库仍生成稠密向量。
3. 用两个以上内容不同的父块测试重排。只召回一个父块时不会请求重排。打开重排后，先对所有候选父块排序，再按 `candidate_m` 截取。
4. 连接成功只说明本地后端可用。401/403 检查密钥和模型权限，404 检查域名和路径，429 检查配额和频率。API 错误不会自动切换模型。查看任务状态确认写入结果，已完成批次不会自动回滚。
5. `api_timeout` 为每次 HTTP 操作的超时设置，范围 1–600 秒。前端召回等待 75 秒。向量批大小为 1–32，实际受服务限制。`text-embedding-v4` 每批最多 10 条，每条最多 8192 Token。重排一次提交所有不同父块。超长输入应缩小分块、历史或召回数，字符数和 Token 数不能直接等同。
