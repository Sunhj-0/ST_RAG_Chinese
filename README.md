# ST RAG Chinese

SillyTavern 扩展，提供上下文查看、文档向量化和中文记忆召回。上下文查看器可独立使用。召回默认关闭，启用后会将当前用户消息发送给所选后端，并将检索结果加入发给聊天模型的提示词。

## 启动后端

在仓库根目录运行以下 PowerShell 命令。已有虚拟环境和运行中的 Milvus 时可直接执行最后一行。

```powershell
docker compose -f backend/docker/docker-compose.yml up -d milvus
cd backend
uv sync --locked
cd ..
.\backend\.venv\Scripts\python.exe .\backend\main.py
```

- 需要 Python 3.11+、Milvus 和本地 BGE-M3 模型。首次使用请在 Milvus 创建 `strag` 数据库，将模型和稀疏权重放在 `backend/rag/models/bge_m3`。集合由服务自动创建。基础设置见 `backend/config.ini`，本地覆盖文件为 `backend/data/config.ini`。
- 默认服务地址为 [http://127.0.0.1:8001](http://127.0.0.1:8001/docs)。可在启动前设置环境变量 `ST_RAG_HOST`、`ST_RAG_PORT`。单进程运行，任务进度和互斥锁保存在进程内。默认使用 CPU，CUDA 需要当前 Python 环境安装相应版本的 PyTorch 并将 `[device]` 中的 `device` 改为 `cuda`。
- 默认允许 localhost、127.0.0.1、[::1] 和 192.168.31.0/24 网段 IP 上任意端口的 HTTP(S) 网页跨域访问。其他可信 SillyTavern 来源可通过 `ST_RAG_ORIGINS` 指定，多个完整来源以空格分隔。局域网部署时，在启动前执行 `$env:ST_RAG_HOST = '0.0.0.0'`。跨域白名单仅限制浏览器读取响应，服务没有身份认证，请勿直接对公网开放。
- 在 SillyTavern 的 `public/scripts/extensions/third-party/ST_RAG_Chinese/` 下放置 **manifest.json 和 frontend 目录**，刷新页面。后端、文档和密钥应留在静态目录外。

通过主机名打开 SillyTavern 时，浏览器发送的是地址栏中的来源，IP 白名单不会匹配主机名。可在 `backend/data/config.ini` 的 `[app]` 节设置 `cors_origins = http://raspberrypi:8001`，多个来源用空格分隔，重启后端生效。

## 使用菜单

1. 点击悬浮按钮，顶部「查看上下文」进入原查看器。支持重新抓取、原始 JSON、复制、拖动和 Esc 关闭。点击「‹ 菜单」返回。
2. 首次打开菜单会连接已保存的地址。后端地址和端口分开填写，例如 `http://192.168.31.61` 和 `8001`。点击「连接并读取参数」后即保存有效地址，连接失败也会保留。切换后端会关闭数据召回并清空集合选择，连接成功后可重新开启。服务器监听端口由启动配置决定。
3. 将文档放到 `backend/data/documents`。支持 TXT、Markdown、PDF、DOCX、PPT/PPTX、JPG 和 PNG。所有子目录的文档都写入同一个指定集合。展开「数据向量化」，填写集合名（英文、数字、下划线，不能以数字开头，最长 255 字符），留空用对应默认集合。选择稀疏类型、稠密索引（FLAT、IVF_FLAT、HNSW）、父子块大小和重叠字数，点击「保存分块与索引并向量化」。期间暂停检索和设置修改。按主键更新会保留旧块，改变分块、索引或稀疏类型时建议新建集合。
4. 在「集合管理」的「检索集合（来源）」中选择向量化时填写的 Milvus 集合名。测试和聊天召回均检索该集合，不按子目录过滤。BGE-M3 和 BM25 分别支持单路及与稠密混合检索，单独稠密可用于两种集合。默认情况下仅稠密使用 BGE-M3 对应集合。删除会永久移除所选集合的全部数据，包括其他应用的集合，请核对名称。后端没有身份验证，请仅在可信网络中使用。
5. 在「检索设置」选择模式并保存检索参数，再测试召回。模式、分块、索引和召回参数对所有连接生效。IVF_FLAT 可调 nprobe，HNSW 的 ef 至少取稠密召回数。重排需要本地模型。选择的检索集合、进度范围和「上下文注入」前后提示词仅保存在当前浏览器。
6. 进度按单个文件中子块起点的字符偏移除以提取文本总字符数计算，两端均包含。旧集合只支持 0%–100%，要启用筛选需换新名称重新入库。返回完整父块，可能包含范围外的文字，不适合严格防剧透。
6. 输入问题并点击「测试」可直接查看召回片段。勾选「数据召回」后，聊天补全在最后一条用户消息前插入系统消息，文本补全在提示词前附加资料。干跑预览也会触发召回。连接失败时保留原提示词。注入预算按字符计算，需给模型上下文预留空间。
7. 连接地址、端口、注入字数和开关保存在当前浏览器的本地存储中。手动测试独立于开关。

## 接口与测试

交互文档见 [/docs](http://127.0.0.1:8001/docs)。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | /api/config | 读取可调参数、设备和重排模型状态 |
| PUT | /api/config | 提交 GET 返回的完整 retrieval 对象，可用 `?scope=index` 或 `?scope=search` 限定更新范围 |
| POST | /api/index | 可传 `{"collection":"book","mode":"dense_bm25"}`，`{}` 使用默认设置 |
| GET | /api/collections | 列出集合、稠密索引和默认集合 |
| DELETE | /api/collections/{name}?confirm={name} | 确认名称后永久删除 |
| GET | /api/index | 查看任务状态、进度和错误 |
| POST | /api/recall | 传入 `{"query":"唐三的武魂是什么？","collection":"book"}`，省略集合名使用模式默认集合。`source` 是 `collection` 的别名，返回结果中的 `source` 为实际集合名。可选 `progress_min` 和 `progress_max`（0–1） |

```powershell
node --test tests/*.mjs
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
