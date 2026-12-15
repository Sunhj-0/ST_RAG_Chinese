# 上下文查看器（Context Inspector）

本插件仍在开发测试中。
一个纯前端的 [SillyTavern](https://sillytavern.app/) UI 扩展。

在 SillyTavern 界面右下角增加一个**悬浮按钮**，点击后弹出**悬浮面板**，直接查看
**下一次发送消息时将会发送的上下文内容**（系统提示、角色卡、世界书、聊天历史等最终拼装结果），
不需要真的把消息发出去。

> 当前版本为 0.1.0，以「跑通接口、验证基本功能」为目标，只做上下文查看，不统计 token。

---

## 功能

- 右下角悬浮按钮，点击打开/关闭悬浮面板；面板可拖动、可用 `Esc` 关闭。
- 打开面板时自动做一次「干跑」（`Generate(..., dryRun=true)`），只组装 prompt、不请求模型，
  因此显示的就是**下一次**要发送的内容。
- 同时监听真实生成时的事件，作为兜底与对照：
  - Chat Completion：`CHAT_COMPLETION_PROMPT_READY`、`GENERATE_AFTER_DATA`
  - Text Completion：`GENERATE_AFTER_COMBINE_PROMPTS`、`GENERATE_AFTER_DATA`
- 面板顶部显示：角色名、当前 API/模型、消息条数、上下文上限、抓取方式（干跑/已发送）、抓取时间。
- 按角色（system / user / assistant / tool）分组显示每条消息，可切换「原始 JSON」查看完整结构。
- 一键复制全部上下文；切换聊天时自动清空并按需重新抓取。

---

## 安装

### 方式一：通过仓库链接安装（推荐）

1. 把本目录（`manifest.json`、`index.js`、`style.css`、`README.md`、`LICENSE`）
   作为**仓库根目录**推送到 GitHub 等 Git 托管平台，并确保仓库可公开访问。
   > 仓库名建议就用 `st-context-inspector`：SillyTavern 会把仓库克隆到
   > `data/<用户>/extensions/st-context-inspector`，扩展文件夹名即仓库名。
2. 修改 `manifest.json` 里的 `homePage` 为你的真实仓库地址（可选，仅用于展示）。
3. 打开 SillyTavern → 顶栏「扩展」（Extensions）→ **Install extension**。
4. 在输入框填入仓库地址，例如：

   ```
   https://github.com/<你的用户名>/st-context-inspector
   ```

5. 点击安装，然后**刷新页面**（`F5`）。
6. 页面右下角出现蓝色悬浮按钮，即安装成功。

> 安装依赖服务器端的 `git` 与网络访问 GitHub。若你的网络无法直连，可在
> ST 的 `config.yaml` 中配置 `extensions.installUrl` / 代理，或改用方式二。

### 方式二：本地安装（「Install for all users」）

1. 把本目录整个复制到 SillyTavern 的：

   ```
   public/scripts/extensions/third-party/st-context-inspector
   ```

2. 重启 SillyTavern 或刷新页面，在「扩展」列表中确认「上下文查看器」已启用。

---

## 使用

1. 打开任意角色聊天。
2. 点击右下角悬浮按钮（图标为三层堆叠）。
3. 面板标题栏下方即为**下次发送的上下文**：
   - 顶部一行是概要信息（角色 / API / 条数 / 上限 / 抓取方式 / 时间）。
   - 主体部分是逐条消息，带 role 徽标与字数。
   - 勾选「原始 JSON」可以看完整的事件载荷。
4. 「重新抓取」= 再干跑一次（改完世界书、预设、聊天后点它即可刷新）。
5. 「复制」把当前内容按 `===== role =====` 分段复制到剪贴板。
6. 面板标题栏可拖动；`Esc` 或右上角 × 关闭。

---

## 实现原理

SillyTavern 在组装 prompt 时会依次发出几个事件，扩展监听这些事件即可拿到「真正要发出去的东西」：

| 事件 | 触发时机 | 载荷 |
| --- | --- | --- |
| `CHAT_COMPLETION_PROMPT_READY` | 聊天补全请求发出前 | `{ chat, dryRun }` |
| `GENERATE_AFTER_COMBINE_PROMPTS` | 文本补全 prompt 合并完成后 | `{ prompt, dryRun }` |
| `GENERATE_AFTER_DATA` | 请求数据构造完成后 | `generate_data, dryRun` |

「查看下次上下文」通过 `context.generate('normal', {}, true)` 实现：
`Generate` 的第三个参数是 `dryRun`，为 `true` 时只组装 prompt、不真正请求模型，
过程中同样会发出上面的事件，于是可以拿到**尚未发送**的上下文。

这份实现刻意做了兼容处理：事件载荷既可能是数组、也可能是 `{ chat }` / `{ prompt }` 对象，
监听器对三种形态都能解析；若某版本干跑时没有发出任何事件，则回退显示最近一次真实发送的内容，
并在面板底部用红字提示。

---

## 兼容性说明

- 需要 SillyTavern 支持 `getContext()`、`eventTypes` 以及 `Generate(type, options, dryRun)`；
  近两年的版本（1.12+）均可，建议 1.13 及以上。
- 纯前端扩展，不修改 `config.yaml`，不需要开启服务器插件（`enableServerPlugins`）。
- 不同版本的事件载荷细节可能略有差异；若面板显示「没有捕获到上下文事件」，
  打开浏览器控制台查看 `[context-inspector]` 开头的日志即可定位。

---

## 文件结构

```
st-context-inspector/
├── manifest.json   # 扩展元信息（ST 读取入口）
├── index.js        # 入口脚本：悬浮按钮 + 面板 + 事件抓取 + 干跑
├── style.css       # 悬浮按钮与面板样式（跟随 ST 主题变量）
├── README.md
└── LICENSE
```

---

## 已知限制

- 不统计 token（按需求「暂时不用计算」），只显示字数与上下文上限。
- 干跑会走一遍世界书扫描等流程，超大上下文下可能有一两秒延迟；超时上限 20 秒。
- 若同时开着其他会修改 prompt 的扩展，显示结果以最终事件载荷为准（这正是它的价值）。

---

## License

以文件为准，见 [LICENSE](./LICENSE)。
