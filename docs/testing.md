# 测试说明

开发环境使用 Python 3.11、uv 和 Node.js。请在独立工作副本中运行。测试前不要把用户的配置、密钥和文档复制到测试目录。完整环境含本地模型依赖，API 版环境用于确认未安装 torch 时仍能工作。

## 日常检查

在仓库根目录运行前端测试、Git 检查和 Compose 校验。

```sh
node --test tests/*.test.mjs
git diff --check
git diff --cached --check
docker compose -f backend/docker/docker-compose.yml config --quiet
```

在 `backend` 目录运行后端检查。全新环境先执行 `uv sync --locked --python 3.11`。

```sh
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

已有手工安装的 CUDA 版 PyTorch 时，普通同步可能替换它。可在完整环境使用下列命令，避免同步现有依赖。Linux 将解释器路径换成 `.venv/bin/python`。

```sh
uv run --no-sync --with ruff ruff check .
uv run --no-sync --with ruff ruff format --check .
uv run --no-sync --with pyright pyright --pythonpath .venv/Scripts/python.exe
uv run --no-sync --with pytest python -m pytest
```

| 测试 | 覆盖范围 |
| --- | --- |
| `test_config.py`、`test_setup.py` | 配置叠加、错误回滚、密钥保存与来源限制、静态目录保护、安装器和模拟首次启动 |
| `test_api.py` | IP 和跨域白名单、文件选择、临时文件清理、更新确认、互斥和写入校验 |
| `test_model_api.py` | 两种向量协议、分批、重排、序号、非法数值、超时、模型不匹配和错误脱敏 |
| `test_services.py`、`test_collection_metadata.py` | 服务与密钥隔离、同维度不同模型、配置重载、旧摘要歧义、手动补全、篡改检测、模式适配、语义追加和 BM25 跳过向量调用 |
| `test_rag.py` | 中文分块与进度、本地和混合检索、父块排序、CLI 策略和历史 |
| `test_sqlite.py` | 单文件隔离、离线入库、三种索引和五种模式、进度预览、回滚、索引重建、空集合、迁移失败清理与同名保护 |
| `test_chat_memory.py`、`tests/chat-memory.test.mjs` | 按消息增量更新、过期块清理、只读预览、独立检索、生成副本裁剪、重叠去重、预算、切换和失败中止 |
| `test_loaders.py` | 旋转灰度 PDF、DOCX 内嵌图片与表格、PPTX 按需加载 OCR |
| `tests/*.test.mjs` | 资料库路径、菜单状态、提示词注入、后台干跑、来源定位和离线降级 |

## 无 Milvus 测试

默认根脚本不启动 Docker。可在独立副本的 `backend/data/config.ini` 中把 `[milvus]` 的 `port` 设为不可达端口，运行根脚本加 `--check`，应报告仅使用 SQLite 并成功退出。在 `backend` 下使用 API 环境执行 `python -m unittest tests.test_sqlite`。测试使用临时目录，并禁止向量存储连接真实 Milvus。

## 集成测试

先在仓库根目录运行 `.\start.bat --check` 或 `sh start.sh --check`，准备独立 API 环境。以下测试需确认 Milvus 已就绪，必要时给根脚本增加 `--start-milvus`。测试使用所配置数据库中的随机集合，正常退出时清理所建集合。推荐在独立测试库执行。异常中断后按日志核对名称，不要按前缀批量删除。

在 `backend` 目录执行以下 Windows 命令。Linux 对应的解释器位于 `.venv/bin/python` 与 `.venv-api/bin/python`。

```powershell
.\.venv\Scripts\python.exe -m tests.index_smoke
.\.venv-api\Scripts\python.exe -m tests.api_smoke
.\.venv-api\Scripts\python.exe -m tests.browser_smoke
.\.venv\Scripts\python.exe -m tests.collection_smoke
```

- `index_smoke` 使用固定向量和真实 Milvus 验证新建、更新、三种索引、进度过滤及单路和双路检索。
- `api_smoke` 使用临时配置、模拟厂商和真实 Milvus。从 HTTP 保存合成密钥，导入两个测试文件，验证重排能改变结果顺序。
- `migration_smoke` 在 API 环境运行 `python -m tests.migration_smoke`。每种稀疏索引各 70 行，往返复制 SQLite → Milvus → SQLite，校验同名冲突和限定进度的召回，断言迁移不调用编码器。
- `browser_smoke` 使用独立浏览器配置、临时安装目录和本机随机端口。默认寻找 Chromium 或 Windows Edge，可通过 `ST_RAG_BROWSER` 指定可执行文件。测试页面模拟 SillyTavern 事件，实际加载扩展、请求后端、入库、切换本地默认模型、使用原 API 集合查询、注入、双向复制、同名切换并清除密钥。厂商响应使用与 `api_smoke` 相同的模拟接口。
- `collection_smoke` 需要完整环境和已配置的本地 BGE-M3 权重，使用 CPU、模拟 API 和两个临时集合。验证旧 API 摘要补全保留原描述、重载配置、同维度本地与 API 集合交替检索，以及在默认模型和索引均不同的情况下做语义追加。该测试要求 Milvus 支持自定义集合属性。
- 可选的 `python -m tests.milvus_smoke` 会读取**已配置文档目录**并使用实际模型。请事先将目录指向专用样例，确认模型配置。使用 API 可能上传文本和产生费用。

## 发布前人工验收

1. 从未安装扩展的 SillyTavern 开始，按[快速开始](quickstart.md)执行。检查首次启动、重启、重复安装、路径含空格和中文、Docker 未启动时可用 SQLite。Windows 与 Linux 分别验证。
2. 在授权的测试账户确认网关域名和权限，用两份无隐私的短文验证兼容接口和重排。切为原生向量接口后新建集合并验证模型稀疏检索。不要把真实密钥放进命令行、日志或截图。
3. 尝试更新不同向量模型创建的集合，应在语义切分前拒绝。切回原模型后仍可检索。清除菜单密钥后，确认是否有环境变量或本地配置继续提供密钥。
4. 分别验证聊天补全与文本补全。保留 3 条时发送新问题，核对请求中只有最近 3 条历史、本轮输入和单独的召回块，原聊天仍完整。切换角色后确认集合和附件来源。断开后端时，普通文档召回跳过，开启聊天记忆则停止本轮生成。
5. 对升级用户核对原索引、原文档和本地权重。新旧 Markdown 分块可能不同，迁移时用新集合比较召回结果。
