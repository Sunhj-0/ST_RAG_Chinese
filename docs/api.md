# HTTP 接口规范

默认地址 `http://127.0.0.1:8001`。字段类型和完整结构见运行中服务的 [OpenAPI](http://127.0.0.1:8001/docs)。除密钥写入、文件上传之外，请求体使用 JSON。未声明的配置字段会被拒绝。

## 配置

| 请求 | 行为 |
| --- | --- |
| `GET /api/config` | 返回 `retrieval`、`device`、`rerank_available`、`models`。状态检查不发起计费请求 |
| `PUT /api/config?scope=all` | 提交上次读取的完整 `retrieval` 对象，可修改后再提交。返回更新后的配置 |
| `PUT /api/models` | 写入模型来源、模型名和维度。只允许本机管理 |
| `PUT /api/model-keys/{scope}` | 用 `text/plain` 提交密钥原文，保存或替换指定用途的密钥 |
| `DELETE /api/model-keys/{scope}` | 清除指定用途的菜单密钥。后端 INI、环境变量不受影响 |

模型管理和密钥写入、删除均需 `X-ST-RAG: models`，直连客户端及 Host 须为本机，浏览器 Origin 须为本机 HTTP(S) 来源。密钥用途为 `shared`、`embedding` 或 `rerank`。不提供密钥读取接口。模型地址与环境变量名只可通过后端配置设置。

`PUT /api/models` 的完整请求示例如下。

```json
{
  "embedding_provider": "api",
  "embedding_model": "text-embedding-v4",
  "embedding_dimensions": 1024,
  "rerank_provider": "api",
  "rerank_model": "qwen3-rerank"
}
```

向量来源支持 `local`、`api`、`dashscope`，重排支持 `local`、`api`。切到仅支持稠密的兼容 API 时，冲突的模型稀疏检索会改成 `dense_bm25`。选择缺少本地模型的本地重排会关闭重排。模型切换不迁移已有集合。

响应中的 `models` 包含上面的参数以及实际模型显示名 `embedding`、`rerank`，向量配置状态 `embedding_available`，服务域名 `embedding_host`、`rerank_host`，默认入库模式 `index_mode`、是否允许共用密钥 `shared_key_allowed` 和按用途标记已存密钥的布尔映射 `saved_keys`。API 可用状态只检查是否有适用密钥，本地检查依赖和模型文件或目录，无法证明服务授权或权重完整。

密钥为最多 2048 字节的可打印 ASCII，不含空格。两项服务不同源时，写入 `shared` 返回 422。更改服务来源后旧密钥仍可清除，但不会发送给新服务。各密钥优先级见[模型配置](models.md)。

### 检索参数

`scope=index` 只保存索引与分块，`scope=search` 只保存检索与重排，默认 `all` 保存两组。两种局部更新同样要提交完整对象。

| 参数 | 约束 |
| --- | --- |
| `dense_index` | FLAT、IVF_FLAT 或 HNSW。读取时使用集合已有索引 |
| `chunk_strategy` | auto、recursive、semantic |
| `parent_chunk_size`、`child_chunk_size`、`chunk_overlap` | 父子块各 1–16000 字，子块不超过父块，重叠非负且小于两者 |
| `hybrid_mode` | dense_sparse、dense_bm25、dense、sparse 或 bm25 |
| `retrieval_k`、`candidate_m` | 1–100，父块上限不超过子块召回数 |
| `dense_k`、`sparse_k` | 0–200，双路召回时 0 跟随 retrieval_k |
| `dense_weight`、`sparse_weight` | 各 0–1，不能同时为 0 |
| `nprobe`、`ef` | IVF_FLAT 为 1–128，HNSW 为 1–32768 |
| `sparse_drop_ratio` | 0 至小于 1，仅适用于模型稀疏向量 |
| `rerank_enabled` | 布尔值。启用时检查重排配置 |

## 集合与入库

集合名须匹配 `^[a-zA-Z_][a-zA-Z_0-9]{0,254}$`。除明确的入库操作外，不会自动创建集合。

- `GET /api/documents` 返回 `{"files":["小说/第一章.txt"]}`，路径相对后端文档目录。
- `GET /api/collections` 返回数据库名 `database`、集合名称数组 `names`、稠密索引映射 `indexes` 和集合信息 `details`。单个集合的行数、进度字段或稀疏度量可能缺失。
- `POST /api/index` 整目录入库，示例为 `{"collection":"book","mode":"dense_bm25"}`。模式也可为 `dense_sparse`，省略时使用 `models.index_mode`。
- `POST /api/index/selected` 使用 `multipart/form-data` 和 `X-ST-RAG: index`。表单 `options` 为 JSON 字符串，可在上述字段之外附加 `documents` 相对路径数组。可重复提交 `files` 本机文件和 `attachments` 资料库 TXT。三种来源至少选择一个文件。
- 两个入库接口更新已有集合都需附加 `"confirm_update":"book"`，名称必须与目标一致。响应 202 仅表示已受理。按主键更新会保留未覆盖的历史块。
- `GET /api/index` 轮询最近任务。响应含 `state`（idle、running、success、error）、`done`、`total`、`message`，任务开始后还含 `collection`。进度以写入的子块数计算，最终以 success 为准。
- `DELETE /api/collections/book?confirm=book` 永久删除对应集合。名称确认不能替代权限管理。请勿在此数据库存放无关业务集合。

## 召回与预览

`POST /api/recall` 的请求和响应示例如下。

```json
{"collection":"book","query":"星期三去哪？","progress_min":0,"progress_max":0.8}
```

```json
{"items":[{"text":"星期三约好在湖边散步。","source":"book","progress":0.32}]}
```

查询去除两端空白后为 1–4096 字。进度为可选的闭区间，默认 [0, 1]。按子块起点筛选，返回父块。旧集合仅支持完整范围，进度为 null。无结果返回空数组。

`POST /api/progress-preview` 使用相同请求去掉 `query`。返回 `left`、`right` 两个子块，各含 `text` 和 `progress`。空范围两端均为 null，只有一个命中时两端相同。

## 错误

`detail` 通常是中文消息，字段验证失败时也可能是数组。403 表示访问限制，404 表示未找到目标，409 表示互斥冲突或更新确认失效，422 表示请求或集合配置不兼容，502 表示模型 API 调用失败，503 表示依赖服务或文件操作失败。已受理的入库任务通过状态接口报告错误。
