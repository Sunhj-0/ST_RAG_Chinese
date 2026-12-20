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
- 默认允许本机 localhost、127.0.0.1、[::1] 上的网页跨域访问。其他可信 SillyTavern 来源可通过 `ST_RAG_ORIGINS` 指定，多个完整来源以空格分隔。服务没有身份认证，请勿直接对公网开放。
- 在 SillyTavern 的 `public/scripts/extensions/third-party/ST_RAG_Chinese/` 下放置 **manifest.json 和 frontend 目录**，刷新页面。后端、文档和密钥应留在静态目录外。

## 使用菜单

1. 点击悬浮按钮，顶部「查看上下文」进入原查看器。支持重新抓取、原始 JSON、复制、拖动和 Esc 关闭。点击「‹ 菜单」返回。
2. 首次打开菜单会连接已保存的地址。修改地址、端口后点击「连接并读取参数」。这只改变浏览器连接的目标，服务器监听端口由启动配置决定。
3. 将文档放到 `backend/data/documents`。支持 TXT、Markdown、PDF、DOCX、PPT/PPTX、JPG 和 PNG。子目录可按 `valid_sources` 中的来源名或 `来源名_data` 命名。点击「开始向量化」，等待主键和父块校验完成。入库期间暂停检索和设置修改，失败可重试。进度只表示本次服务启动以来的任务。
4. 展开「检索与分块参数」可调整混合模式、两路数量与权重、探测聚类数、稀疏丢弃比例、父子块大小和重叠字数。点击「保存后端参数」写入本地覆盖文件，对所有连接生效。重排需要本地重排模型。返回父块数不能大于混合召回数。
5. BGE-M3 稀疏和 BM25 使用独立集合，切换后要确保目标集合已入库。修改分块设置后需要重新向量化。入库按主键更新，不会清理删除文件或重新切分后遗留的旧块。需要彻底重建时请先在配置中指定新集合并重启。
6. 输入问题并点击「测试」可直接查看召回片段。勾选「数据召回」后，聊天补全在最后一条用户消息前插入系统消息，文本补全在提示词前附加资料。干跑预览也会触发召回。连接失败时保留原提示词。注入预算按字符计算，需给模型上下文预留空间。
7. 连接地址、端口、来源、注入字数和开关保存在当前浏览器的本地存储中。手动测试独立于开关。

## 接口与测试

交互文档见 [/docs](http://127.0.0.1:8001/docs)。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | /api/config | 读取可调参数、来源、设备和重排模型状态 |
| PUT | /api/config | 提交 GET 返回的完整 retrieval 对象 |
| POST | /api/index | 发送空 JSON 对象 `{}`，后台处理配置目录 |
| GET | /api/index | 查看任务状态、进度和错误 |
| POST | /api/recall | 传入 `{"query":"唐三的武魂是什么？","source":"memory"}`，省略来源可查全部 |

```powershell
node --test tests/*.mjs
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
