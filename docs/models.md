# 模型配置与迁移

首次使用请按[快速开始](quickstart.md)从扩展面板应用阿里云预设，检查服务域名后保存密钥。向量化与重排可以独立选择。预设只填模型和维度，不改服务地址，也不自动打开重排。旧配置默认使用本地 BGE-M3，重排默认关闭。

## 选择集合

向量默认设置用于新建集合。选中已有集合后，后端按建库时的协议、模型、服务与维度处理查询。追加资料时，语义分块和向量写入也采用目标集合的模型与索引。切换集合不会改写默认值。重排、召回数量、分块参数仍由用户设置。

| 已有集合的稀疏索引 | 可用检索方式 | 当前方式冲突时 |
| --- | --- | --- |
| 模型稀疏向量（IP） | 仅稠密、仅模型稀疏、稠密 + 模型稀疏 | 稠密 + 模型稀疏 |
| Milvus BM25 | 仅稠密、仅 BM25、稠密 + BM25 | 稠密 + BM25 |

切换前请留意当前集合的服务域名。即使新建默认模型是本地，使用云端集合仍会向对应服务发送查询或待追加的文档。**仅 BM25** 适用于 BM25 集合，跳过向量化且不要求向量密钥。启用 API 重排仍可能发送查询和候选正文。若希望完全避免远程调用，请核对当前集合、已保存的检索方式和重排开关。

## 密钥保存

在同机打开 SillyTavern 并连接本机后端，展开“新集合默认模型、重排与 API 密钥”。输入框留空会保留已存密钥，输入新值会替换，清除时只删除所选服务和用途。“仅保存密钥”保留模型默认值。“保存模型与密钥”先写密钥，再写模型配置。若第二步失败，修改模型参数后留空密钥重试即可。

密钥以**明文**保存在后端独立的 `backend/data/secrets.json`，由操作系统文件权限保护，已被 Git 忽略。浏览器只收到保存状态，不写入 localStorage，不读取或同步 SillyTavern 自身的密钥。共用同一后端的用户共享模型配置与额度。请勿把该文件放进公开目录、压缩包或问题报告。

默认服务 `default` 和重排分别按以下顺序选择凭据。

1. 菜单保存的对应用途专用密钥。
2. 专用环境变量 `embedding_env_key` 或 `rerank_env_key` 指定的**变量名**。指定后变量缺失会停止查找。
3. 后端本地 INI 的 `embedding_api_key` 或 `rerank_api_key`。
4. 菜单保存的共用密钥。只有向量、重排地址的协议、主机和端口都相同时才能共用。
5. 同源服务可使用旧版聊天配置中的 `dashscope_api_key` 或 `env_api_key` 指定的环境变量。仅当聊天地址与上述服务同源，或使用项目默认的阿里云聊天地址和北京网关组合时生效。

菜单密钥绑定保存时的服务来源。更换域名、协议或端口后，即使仍显示已保存，也需要为新服务重新保存对应密钥或清除旧项。地址和环境变量名只能在后端修改。下文示例请合并到 `backend/data/config.ini`，同名节只保留一次。手工改动后重启服务并重新连接。

## 使用多个向量服务

只用一个向量地址时可以跳过本节。阿里云北京地址由 `[model]` 中的 `embedding_base_url` 提供，服务标识为 `default`。要同时使用其他服务，在本机 `backend/data/config.ini` 追加独立配置节。以下地址为示例，请替换为实际可信服务。

```ini
[embedding_service:second]
base_url = https://example.com/v1
env_key = SECOND_EMBEDDING_KEY
models = old-model-a,old-model-b
```

1. 标识以英文字母开头，最多 64 个字符，可含英文、数字、下划线和短横线。只要求填写 `base_url`，选择接口协议的方法见下文。可选的 `models` 用于匹配旧版摘要，不限制新集合的模型名。
2. 重启后端并重新连接，选择“向量 API 服务”中的 `second`，核对域名。新增服务只使用该服务的向量专用密钥或 `env_key` 指定的环境变量，菜单密钥优先。即使同域也不会继承默认服务或聊天密钥。重排仍用全局配置。
3. 填写向量模型名和维度，点“保存模型与密钥”，之后新集合会记录该服务。也可在 `[model]` 设置 `embedding_service = second`。以后切回 `default` 不会影响已建集合。
4. 迁移机器时保留原服务标识和完整请求地址，在新机器配置凭据。缺失服务、地址变化或缺少凭据时，向量查询与写入会停止。请恢复原配置。需要更换服务或向量模型时，用新集合重新入库。

## 旧集合处理

| 界面状态 | 如何处理 |
| --- | --- |
| 已显示原模型 | 可直接使用。历史 BGE-M3 标记和唯一匹配的 API 摘要可点“补全集合模型信息”，减少今后对历史配置的依赖 |
| 无法唯一匹配旧 API 集合 | 保留原地址，给 `[model]` 的 `embedding_models` 或其他服务的 `models` 补充原模型名，英文逗号分隔。后端也会尝试当前模型名和 `text-embedding-v4`。多个服务匹配同一旧摘要时需先消除歧义 |
| 无标记 | 仅当确认原来使用本地 BGE-M3 且字段兼容、维度为 1024 时，点“确认旧集合使用 BGE-M3”。相同维度不能证明模型相同，无法核实时请用新集合重建 |
| 元数据损坏、索引冲突或不兼容 | 停止向量检索和更新。核对数据库备份或从原文新建集合，不要用修改模型标记代替重新向量化 |

补全操作只允许本机执行，确认后写入 Milvus 的 `st_rag_metadata` 自定义属性，保留旧描述和向量。旧版 Milvus 可能不支持，失败后刷新列表核对结果。原标记仍可按上表识别。没有进度字段的旧集合只支持全范围检索，无法追加。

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

1. 本地 BGE-M3 可在建库前填写 `[model]` 的 `embedding_local_revision`，最多 128 个英文字母、数字、下划线、点或短横线。该值由管理员维护。替换同路径权重时请更新标识、重启并重新建库。未设置标识时无法检测同路径权重变化，云端同名模型的内部变更也无法自动识别。
2. 兼容 API 入库选 BM25。仅 BM25 查询跳过向量服务，入库仍生成稠密向量。API 版后端没有本地推理依赖，要同时检索本地集合请按上面的步骤启动完整环境。
3. 用两个以上内容不同的父块测试重排。只召回一个父块时不会请求重排。打开重排后，先对所有候选父块排序，再按 `candidate_m` 截取。
4. 连接成功只说明本地后端可用。401/403 检查密钥和模型权限，404 检查域名和路径，429 检查配额和频率。API 错误不会自动切换模型。查看任务状态确认写入结果，已完成批次不会自动回滚。
5. `api_timeout` 为每次 HTTP 操作的超时设置，范围 1–600 秒。前端召回等待 75 秒。向量批大小为 1–32，实际受服务限制。`text-embedding-v4` 每批最多 10 条，每条最多 8192 Token。重排一次提交所有不同父块。超长输入应缩小分块、历史或召回数，字符数和 Token 数不能直接等同。
