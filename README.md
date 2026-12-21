# ST RAG Chinese

SillyTavern 扩展，提供上下文查看、文档向量化和中文记忆召回。上下文查看器可独立使用。召回默认关闭，启用后会将当前用户消息发送给所选后端，并将检索结果加入发给聊天模型的提示词。

## 启动后端

准备好虚拟环境、模型并启动 Milvus 后，双击以下任一脚本即可启动后端。

- [start.bat](backend/start.bat) 在窗口实时显示后端输出。
- [start_log.bat](backend/start_log.bat) 将标准输出和错误输出写入 `backend/logs/backend_时间戳.log`，每次启动生成一个新文件，窗口会显示文件路径。

两种方式启动失败都会显示错误并暂停窗口。运行时按 Ctrl+C 停止服务。脚本只启动 Python 后端，应用自身的日志仍由配置文件控制。

首次准备环境或手动启动时，在仓库根目录运行以下 PowerShell 命令。

```powershell
docker compose -f backend/docker/docker-compose.yml up -d milvus
cd backend
uv sync --locked
cd ..
.\backend\.venv\Scripts\python.exe .\backend\main.py
```

- 需要 Python 3.11+、Milvus 和本地 BGE-M3 模型。首次使用请在 Milvus 创建 `strag` 数据库，将模型和稀疏权重放在 `backend/rag/models/bge_m3`。仅在向量化时按指定名称创建集合。基础设置见 `backend/config.ini`，本地覆盖文件为 `backend/data/config.ini`。
- 默认服务地址为 [http://127.0.0.1:8001](http://127.0.0.1:8001/docs)。可在启动前设置环境变量 `ST_RAG_HOST`、`ST_RAG_PORT`。单进程运行，任务进度和互斥锁保存在进程内。默认使用 CPU，CUDA 需要当前 Python 环境安装相应版本的 PyTorch 并将 `[device]` 中的 `device` 改为 `cuda`。
- 默认允许 localhost、127.0.0.1、[::1] 和 192.168.31.0/24 网段 IP 上任意端口的 HTTP(S) 网页跨域访问。其他可信 SillyTavern 来源可通过 `ST_RAG_ORIGINS` 指定，多个完整来源以空格分隔。局域网部署时，在启动前执行 `$env:ST_RAG_HOST = '0.0.0.0'`。跨域白名单仅限制浏览器读取响应，服务没有身份认证，请勿直接对公网开放。
- 在 SillyTavern 的 `public/scripts/extensions/third-party/ST_RAG_Chinese/` 下放置 **manifest.json 和 frontend 目录**，刷新页面。后端、文档和密钥应留在静态目录外。

通过主机名打开 SillyTavern 时，浏览器发送的是地址栏中的来源，IP 白名单不会匹配主机名。可在 `backend/data/config.ini` 的 `[app]` 节设置 `cors_origins = http://raspberrypi:8001`，多个来源用空格分隔，重启后端生效。

## 使用菜单

1. 点击悬浮按钮，顶部「查看上下文」进入原查看器。支持重新抓取、原始 JSON、复制、拖动和 Esc 关闭。点击「‹ 菜单」返回。
2. 首次打开菜单会连接已保存的地址。后端地址和端口分开填写，例如 `http://192.168.31.61` 和 `8001`。点击「连接并读取参数」后即保存有效地址，连接失败也会保留。切换后端会关闭数据召回并清空集合选择，连接成功并选择集合后可重新开启。服务器监听端口由启动配置决定。
3. 展开「数据向量化」，从下方三种来源勾选文件，可混选。填写集合名（英文、数字、下划线，不能以数字开头，最长 255 字符）。选择稀疏类型、稠密索引（FLAT、IVF_FLAT、HNSW）、父子块大小和重叠字数，点击「保存分块与索引并向量化」，核对文件数量、后端地址和目标集合。入库期间暂停检索和设置修改。同名集合需二次确认，兼容时按主键更新，保留未命中的旧块。改变分块、索引或稀疏类型时建议新建集合。
4. 展开「检索集合」会从 Milvus 的 `strag` 数据库刷新集合列表，显示集合名、统计行数和可读取的索引类型。选择一个实际存在的集合后才能测试和开启聊天召回。切换检索方式或向量化到另一个集合都不会改变检索目标。原集合消失后，刷新列表会清空选择并关闭召回。稠密检索可用于两种稀疏类型的集合，其他检索方式须匹配对应稀疏类型。删除会永久移除所选集合的全部数据，包括其他应用的集合，请核对名称。后端没有身份验证，请仅在可信网络中使用。
5. 在「检索设置」选择模式并保存检索参数，再测试召回。模式、分块、索引和召回参数对所有连接生效。IVF_FLAT 可调 nprobe，HNSW 的 ef 至少取稠密召回数。重排需要本地模型。选择的检索集合、进度范围和「上下文注入」前后提示词仅保存在当前浏览器。
6. 进度按单个文件中子块起点的字符偏移除以提取文本总字符数计算，两端均包含。旧集合只支持 0%–100%，要启用筛选需换新名称重新入库。返回完整父块，可能包含范围外的文字，不适合严格防剧透。
7. 输入问题并点击「测试」可直接查看召回片段。勾选「数据召回」后，聊天补全在最后一条用户消息前插入系统消息，文本补全在提示词前附加资料。干跑预览也会触发召回。连接失败时保留原提示词。注入预算按字符计算，需给模型上下文预留空间。
8. 连接地址、端口、注入字数和开关保存在当前浏览器的本地存储中。手动测试独立于开关。

### 选择向量化文件

| 来源 | 选择方法 |
| --- | --- |
| SillyTavern 资料库 | 列出全局、当前角色和当前聊天的附件，并标明已停用项。勾选后使用资料库已提取的文本。切换聊天或角色后，点击「刷新列表」重新选择。 |
| 后端文档目录 | 递归列出 `[data] data_dir` 指定目录中的支持文件，默认是 `backend/data/documents`。按相对路径选择，跳过符号链接和目录联接。 |
| 本机文件 | 点击「选择文件」打开浏览器所在设备的系统选择器。可多选，也可多次添加。浏览器不需要提供本机绝对路径。 |

后端目录和本机文件沿用现有解析器，支持 TXT、Markdown、PDF、DOCX、PPT/PPTX、JPG/JPEG 和 PNG。刷新列表会清空该来源的勾选，重新连接后端会清空所有选择。

确认后，浏览器把所选资料库文本和本机文件上传到已连接的后端，后端目录文件由服务直接复制。每次任务在 `backend/data/index_tmp/` 下使用独立子目录，完成入库校验或遇到错误后清理该目录，原文件保留。若后端进程被强制终止，可能留下临时文件。清理副本不会回滚已写入 Milvus 的数据。

## 接口与测试

从旧版升级时，在 `backend` 目录运行 `uv sync --locked` 安装文件上传依赖，重启 ST RAG 后端并刷新 SillyTavern。若接口返回 404，请核对端口和正在运行的后端版本。命令行入库或检索需传入 `--collection 集合名`。

交互文档见 [/docs](http://127.0.0.1:8001/docs)。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | /api/config | 读取可调参数、设备和重排模型状态 |
| PUT | /api/config | 提交 GET 返回的完整 retrieval 对象，可用 `?scope=index` 或 `?scope=search` 限定更新范围 |
| GET | /api/documents | 返回后端文档目录中的相对路径列表 `{"files":["小说/第一章.txt"]}` |
| POST | /api/index/selected | 菜单混选入库。使用 `multipart/form-data` 和请求头 `X-ST-RAG: index`。字段 `options` 是 JSON 字符串，例如 `{"collection":"book","documents":["小说/第一章.txt"]}`。可重复提交 `files`（本机文件）和 `attachments`（资料库 TXT）。三种来源合计至少一个文件。 |
| POST | /api/index | 兼容旧版整目录入库。新建示例 `{"collection":"book","mode":"dense_bm25"}`。两个入库接口更新同名集合都需额外传入 `"confirm_update":"book"`，名称不符返回 409 |
| GET | /api/collections | 实时读取数据库名称、集合名称、统计行数、稠密索引、稀疏度量和进度字段支持情况 |
| DELETE | /api/collections/{name}?confirm={name} | 确认名称后永久删除 |
| GET | /api/index | 查看任务状态、进度和错误 |
| POST | /api/recall | 传入 `{"query":"唐三的武魂是什么？","collection":"book"}`，`collection` 必填，返回结果中的 `source` 为实际集合名。可选 `progress_min` 和 `progress_max`（0–1） |

```powershell
node --test tests/*.mjs
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
