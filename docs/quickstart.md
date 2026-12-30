# SillyTavern 用户快速开始

推荐先用 API 版验证一篇短文。只使用上下文查看器时，复制前端即可，后端和 Docker 均可省略。

## Windows

1. 把项目解压到独立目录，例如 `D:\Apps\ST_RAG_Chinese`。**整个仓库不要放入 SillyTavern 的 public、扩展目录或其他静态网站目录**，其中可能含密钥、文档和数据库。
2. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Docker Desktop](https://www.docker.com/products/docker-desktop/)，启动 Docker Desktop 并使用 Linux 容器。已有可用的 Milvus 时可跳过 Docker。安装 uv 后请重新打开终端。
3. 双击项目根目录的 `start.bat`。首次运行会准备 Python 3.11 和独立环境 `backend/.venv-api`。出现提示时，将 SillyTavern 根目录拖进窗口，按回车。脚本只复制 `manifest.json` 和 `frontend` 内的 JS、CSS 文件。已安装可直接回车。
4. 等待窗口显示 Milvus 和 Uvicorn 已就绪，保持窗口开启。默认后端为 `http://127.0.0.1:8001`。刷新 SillyTavern 页面。

若没有安装提示，可在项目根目录用 PowerShell 重新指定安装位置。

```powershell
.\start.bat --install "D:\Apps\SillyTavern"
```

手动安装的目标目录为 `SillyTavern/public/scripts/extensions/third-party/ST_RAG_Chinese/`。确认其中直接包含 `manifest.json` 与 `frontend/index.js`。安装器遇到不同版本的文件会停止。升级时备份并移走旧前端，再重新安装。

## Linux

安装 uv、Docker Engine 和 Compose 插件，确保当前用户能访问 Docker。仓库根目录下运行以下命令。已有前端时可省略 `--install` 及路径。

```sh
sh start.sh --install "$HOME/SillyTavern"
```

## 第一次召回

1. 用 `localhost` 或 `127.0.0.1` 打开同机 SillyTavern。点右下角悬浮按钮，连接本机后端。展开“新集合默认模型、重排与 API 密钥”，点击“应用阿里云预设”。
2. 确认显示的域名获准接收你的密钥和文档。选择“向量与重排共用”，填入密钥并点“保存模型与密钥”。保存后只显示是否已存。接口域名与控制台不同时，先按[模型配置](models.md)修改后端地址。保存本身不发起推理请求。
3. 在“数据向量化”里勾选一份 UTF-8 TXT，例如含有“星期三约好在湖边散步”的短文。填写集合名 `first_book`，保留 BM25，点击“保存参数并向量化”，核对后确认。
4. 等待“已入库并校验”，在“检索集合”选择 `first_book`。检查集合下方的向量模型、服务域名、维度和密钥状态。初始设置会自动适配为“稠密 + BM25”。需要重排时勾选“重排父块”，保存检索参数。先测试“星期三去哪？”，确认出现湖边的原文后再勾选“数据召回”。
5. 聊天时查看上下文即可核对注入内容。开启召回后，预览也可能发送输入框里尚未发出的草稿。使用 API 时，文档、问题和选中的聊天历史会按模型用途发送到相应服务，可能产生费用。只需本地模型时参见[本地与混用配置](models.md)。

## 切换和追加资料

直接选择目标集合即可。比如把新建默认模型改成本地 BGE-M3，之前用阿里云入库的 `first_book` 仍会向原服务发送向量查询。追加资料时填写原集合名，核对界面显示的原模型与索引，再确认更新。只想换密钥时可用“仅保存密钥”。

本地和云端集合混用时，请用完整后端并放好本地权重。如果旧集合提示没有模型标记，先核实原模型，再按[旧集合处理](models.md#旧集合处理)操作。无需逐个迁移已识别的集合。

## 启动和维护

- 每日使用运行同一个根目录脚本。它复用现有 Milvus。本机默认端口不可达时通过 Compose 启动 Milvus，首次自动创建本机默认库 `strag`。自定义主机或库名请先自行准备。旧版 `backend/start.bat` 与 `start_log.bat` 继续使用完整的 `backend/.venv`，可用于本地模型。
- 执行 `.\start.bat --check` 或 `sh start.sh --check` 可准备环境、检查 Milvus 后退出。遇到连接问题先检查 [FastAPI 文档](http://127.0.0.1:8001/docs)、端口和浏览器跨域提示。已有其他程序占用 8001 时可设置 `ST_RAG_PORT`，再修改菜单端口。
- 按 Ctrl+C 停止后端。若使用本项目的 Docker 服务，可在项目根目录执行 `docker compose -f backend/docker/docker-compose.yml stop milvus`。这会影响连接该容器的其他客户端。
- 升级前备份 `backend/data`、本地模型和 Milvus 数据。默认 Compose 挂载目录为 `backend/docker/volumes/milvus`。备份时先停写并使用一致的数据库备份。不要把含密钥的目录复制进前端。
- 启动器不会重建现有容器。迁移前请在 Docker 中检查实际的挂载路径和端口。新建容器默认只绑定本机，已有容器会保留原来的网络设置。旧版 Markdown 解析可能去掉标记，新版保留原文。更新此类文档时建议换集合名重建，避免混合旧分块。
- 远程访问需同时配置 `[app]` 的 `listen_host`、`allowed_clients` 和 `cors_origins`，再重启后端。服务没有账户认证，只适合可信环境。密钥管理需要在后端本机操作，远程用户可通过后端环境变量配置。不要将管理接口转发到公网。

更多内容见[接口](api.md)、[需求](requirements.md)、[架构](architecture.md)、[测试](testing.md)和[进度](progress.md)。
