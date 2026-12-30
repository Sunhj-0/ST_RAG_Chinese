# ST RAG Chinese

SillyTavern 扩展，提供上下文查看、文档向量化和中文记忆召回。上下文查看器可独立使用。召回默认关闭，启用后会将当前用户消息发送给所选后端，并将检索结果加入发给聊天模型的提示词。

## 启动后端

默认使用 SQLite，无需 Docker。安装 uv 后运行仓库根目录的 `start.bat` 或 `sh start.sh`，详见[快速开始与双向复制](docs/quickstart.md#选择存储方式与迁移)。每个集合单独保存在 `backend/data/sqlite/`。若使用 Milvus，可连接已有服务，或给根脚本加 `--start-milvus` 主动调用 Compose。

使用完整本地环境时，准备好虚拟环境和模型后，双击以下任一脚本即可启动后端。

- [start.bat](backend/start.bat) 在窗口实时显示后端输出。
- [start_log.bat](backend/start_log.bat) 将标准输出和错误输出写入 `backend/logs/backend_时间戳.log`，每次启动生成一个新文件，窗口会显示文件路径。

两种方式启动失败都会显示错误并暂停窗口。运行时按 Ctrl+C 停止服务。脚本只启动 Python 后端，应用自身的日志仍由配置文件控制。

首次准备环境或手动启动时，在仓库根目录运行以下 PowerShell 命令。

```powershell
cd backend
uv sync --locked
cd ..
.\backend\.venv\Scripts\python.exe .\backend\main.py
```

Windows 下，`uv sync --locked` 会安装 CPU 版 PyTorch。若显卡和驱动支持 CUDA 13.0，可在首次同步后、启动服务前进入 `backend` 目录，运行以下命令安装对应的 [PyTorch CUDA 版](https://pytorch.org/get-started/previous-versions/#v2121)。

```powershell
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu130 --no-deps "torch==2.12.1+cu130"
```

后续在 `backend` 目录同步其他依赖时，使用 `uv sync --locked --inexact --no-install-package torch` 保留已安装的 CUDA 版。日常使用启动脚本无需重新同步。

- 本地模型方式需要 Python 3.11+ 和 BGE-M3。手动使用 Milvus 时先创建 `strag` 数据库。将本地模型和稀疏权重放在 `backend/rag/models/bge_m3`。仅在向量化时按指定名称创建集合。基础设置见 `backend/config.ini`，本地覆盖文件为 `backend/data/config.ini`。
- 默认服务地址为 [http://127.0.0.1:8001](http://127.0.0.1:8001/docs)。可在启动前设置环境变量 `ST_RAG_HOST`、`ST_RAG_PORT`。单进程运行，任务进度和互斥锁保存在进程内。
- BGE-M3 和重排模型默认优先使用 CUDA。当前 Python 环境中的 PyTorch 检测不到可用的 CUDA 设备时，后端自动使用 CPU。可在 `backend/data/config.ini` 的 `[device]` 节设置 `device = cpu` 强制使用 CPU。`GET /api/config` 返回实际使用的设备。
- 默认仅接受本机回环连接，允许来自 `localhost`、`127.0.0.1` 和 `[::1]` 任意端口的 HTTP(S) 网页跨域访问。服务没有身份认证，请仅向可信设备开放。
- 在 SillyTavern 的 `public/scripts/extensions/third-party/ST_RAG_Chinese/` 下放置 **manifest.json 和 frontend 目录**，刷新页面。后端、文档和密钥应留在静态目录外。

如需允许 `192.168.31.0/24` 网段访问，在 `backend/data/config.ini` 中配置以下内容并重启后端。

```ini
[app]
listen_host = 0.0.0.0
allowed_clients = 192.168.31.0/24
cors_origins = http://raspberrypi:8001 192.168.31.0/24
```

- `listen_host` 指定监听地址。`0.0.0.0` 监听所有 IPv4 接口，环境变量 `ST_RAG_HOST` 优先。
- `allowed_clients` 允许额外的直连客户端 IP 或 CIDR 网段，多个条目用空格分隔。通过 `main.py` 启动时忽略转发头，使用反向代理时需在代理端限制客户端访问。
- `cors_origins` 限制浏览器跨域来源，可用环境变量 `ST_RAG_ORIGINS` 追加。单个 IP 和 CIDR 网段允许 HTTP(S) 任意端口。通过主机名打开 SillyTavern 时，请填写地址栏中的完整来源，包含协议和非默认端口，省略路径。

## 使用菜单

1. 点击悬浮按钮，顶部「查看上下文」进入原查看器。支持重新抓取、原始 JSON、复制、拖动和 Esc 关闭。点击「‹ 菜单」返回。
2. 首次打开菜单会连接已保存的地址。后端地址和端口分开填写，例如 `http://192.168.31.61` 和 `8001`。点击「连接并读取参数」后即保存有效地址，连接失败也会保留。切换后端会关闭数据召回并清空集合选择，连接成功并选择集合后可重新开启。服务器监听端口由启动配置决定。
3. 展开「数据向量化」，从下方三种来源勾选文件，可混选。填写集合名（英文、数字、下划线，不能以数字开头，最长 255 字符）。选择稀疏类型、稠密索引（FLAT、IVF_FLAT、HNSW）、父子块大小和重叠字数，点击「保存分块与索引并向量化」，核对文件数量、后端地址和目标集合。入库期间暂停检索和设置修改。同名集合需二次确认，兼容时按主键更新，保留未命中的旧块。改变分块、索引或稀疏类型时建议新建集合。
4. 展开「检索集合」可选择 SQLite 或已连接的 Milvus，刷新所选数据库的集合列表，显示集合名、统计行数和可读取的索引类型。选择一个实际存在的集合后才能测试和开启聊天召回。切换检索方式或向量化到另一个集合都不会改变检索目标。原集合消失后，刷新列表会清空选择并关闭召回。稠密检索可用于两种稀疏类型的集合，其他检索方式须匹配对应稀疏类型。删除会永久移除所选集合的全部数据，包括其他应用的集合，请核对名称。后端没有身份验证，请仅在可信网络中使用。
5. 在「检索设置」选择模式并保存检索参数，再测试召回。模式、分块、索引和召回参数对所有连接生效。IVF_FLAT 可调 nprobe，HNSW 的 ef 至少取稠密召回数。重排需要本地模型。选择的检索集合、进度范围和「上下文注入」前后提示词仅保存在当前浏览器。
6. 进度按单个文件中子块起点的字符偏移除以提取文本总字符数计算，两端均包含。滑条下方分别预览范围内起点最早、最晚的子块，显示实际进度和前 100 字，可展开全文。多文件集合统一比较各自进度，两端可能来自不同文件。旧集合缺少进度时只支持 0%–100%，无法预览。返回的父块可能包含范围外的文字，不适合严格防剧透。
7. 输入问题并点击「测试」可直接查看召回片段。勾选「数据召回」后，聊天补全在最后一条用户消息前插入系统消息，文本补全在提示词前附加资料。干跑预览也会触发召回。连接失败时保留原提示词。注入预算按字符计算，需给模型上下文预留空间。
8. 连接地址、端口、注入字数和开关保存在当前浏览器的本地存储中。手动测试独立于开关。

### 聊天检索与位置提示词

「检索设置 → 聊天检索内容」默认仅发送当前用户输入。选择「用户输入及最近 N 条消息」后，先按时间顺序加入此前的用户和助手消息（默认 4 条），再加入当前输入。系统消息不参与检索。超过 4096 字时从开头截去多余部分。手动测试仅发送测试框中的问题。

「上下文注入」中可分别编辑以下两段提示词，留空可省略。它们与聊天检索内容设置均在当前浏览器自动保存。

| 位置 | 默认提示词 |
| --- | --- |
| 召回资料开头，在语块前提示词之前 | 下方语料在原文中有先后顺序，出现位置均已标注，数字较大说明靠后出现。 |
| 每个父块正文前 | 目标子块在原文中出现的位置约为{progress}。 |

同一父块命中多个子块时，`{progress}` 取这些子块起点的最大值，保留 5 位小数。例如 0.7% 显示为 `0.00700`，缺少进度时显示「未知」。父块仍按检索或重排结果排列。字数上限只计算注入的资料正文，提示词另占上下文空间。

### 切块策略

在「数据向量化」中选择策略，或在后端 `[retrieval]` 节配置 `chunk_strategy`。更换策略后需重新向量化，建议使用新集合名，避免混入旧块。

| 配置值 | 父块和子块的切分方式 |
| --- | --- |
| `auto`（默认） | Markdown 使用专用切分器，其他文件使用中文递归切分。 |
| `recursive` | 所有格式统一按段落、换行、中文标点等逐级递归切分。 |
| `semantic` | 复用 BGE-M3 编码句子。在需要分块时，优先在字数上限后半段中选择相邻句子语义变化最大的位置，没有可用分界时按字数截断。保留配置的重叠，向量化耗时会增加。 |

### 选择向量化文件

| 来源 | 选择方法 |
| --- | --- |
| SillyTavern 资料库 | 列出全局、当前角色和当前聊天的附件，并标明已停用项。勾选后使用资料库已提取的文本。切换聊天或角色后，点击「刷新列表」重新选择。 |
| 后端文档目录 | 递归列出 `[data] data_dir` 指定目录中的支持文件，默认是 `backend/data/documents`。按相对路径选择，跳过符号链接和目录联接。 |
| 本机文件 | 点击「选择文件」打开浏览器所在设备的系统选择器。可多选，也可多次添加。浏览器不需要提供本机绝对路径。 |

后端目录和本机文件沿用现有解析器，支持 TXT、Markdown、PDF、DOCX、PPT/PPTX、JPG/JPEG 和 PNG。刷新列表会清空该来源的勾选，重新连接后端会清空所有选择。

确认后，浏览器把所选资料库文本和本机文件上传到已连接的后端，后端目录文件由服务直接复制。每次任务在 `backend/data/index_tmp/` 下使用独立子目录，完成入库校验或遇到错误后清理该目录，原文件保留。若后端进程被强制终止，可能留下临时文件。清理副本不会回滚已写入数据库的数据。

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
| POST | /api/recall | 传入 `{"query":"唐三的武魂是什么？","collection":"book"}`，`collection` 必填。可选 `progress_min` 和 `progress_max`（0–1）。每项返回父块正文 `text`、集合名 `source` 和最大命中进度 `progress`（缺失为 `null`） |
| POST | /api/progress-preview | 传入 `{"collection":"book","progress_min":0.2,"progress_max":0.8}`，返回 `left` 和 `right`，各含子块全文 `text` 和实际进度 `progress`，范围内没有子块时两项都为 `null` |

```powershell
node --test tests/*.mjs
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
