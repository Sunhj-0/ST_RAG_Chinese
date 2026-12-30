/**
 * 上下文查看器 (Context Inspector)
 * ---------------------------------------------------------------------------
 * SillyTavern UI 扩展，可连接本地 RAG 服务。
 *
 * 功能：
 *   在界面右下角添加一个悬浮按钮，点击后打开悬浮面板，
 *   查看“下次发送消息时将会发送的上下文内容”。
 *
 * 实现思路：
 *   1. 监听 SillyTavern 生成流程里的事件，抓取真正的 prompt / messages：
 *        - Chat Completion : CHAT_COMPLETION_PROMPT_READY / GENERATE_AFTER_DATA
 *        - Text Completion : GENERATE_AFTER_COMBINE_PROMPTS / GENERATE_AFTER_DATA
 *   2. 打开面板时调用 Generate('normal', {}, true) 做一次“干跑”(dryRun)：
 *      不发起聊天补全，开启数据召回后可能调用向量与重排模型。
 *   3. 如果当前版本没有提供可用的干跑事件，则退回显示最近一次真实生成的上下文。
 *
 * 依赖：SillyTavern 的全局对象 `SillyTavern.getContext()`，不依赖任何 npm 包。
 */

import { collectSources, splitSources, editSource } from './sources.js';
import { mountMenu, injectRecall, getConnection, refreshHistory } from './rag.js';
import { createMemoryController, previewMemory } from './chat-memory.js';
import { chatIdentity } from './chat-history.js';

const memory = createMemoryController(notify);
globalThis.stRagChatMemory = memory.intercept;
let previewController;

let activeEntries = [];
const EXTENSION_NAME = 'context-inspector';
const REFRESH_TIMEOUT_MS = 90000; // 包含召回接口最长 75 秒的等待时间。
const AUTO_REFRESH_MAX_AGE_MS = 15000;

/** @type {object|null} SillyTavern 上下文对象 */
let ctx = null;

/** 扩展运行时状态 */
const state = {
    open: false,
    busy: false,
    showRaw: false,
    /** @type {Capture|null} 干跑抓取到的上下文 */
    dry: null,
    /** @type {Capture|null} 最近一次真实生成时的上下文 */
    real: null,
    /** @type {string} 出错信息 */
    error: '',
};

/** DOM 引用 */
const dom = {
    root: null,
    fab: null,
    panel: null,
    header: null,
    meta: null,
    body: null,
    footer: null,
    refreshBtn: null,
    copyBtn: null,
    rawToggle: null,
    closeBtn: null,
};

/**
 * @typedef {Object} Capture
 * @property {Array<{role: string, name: string, content: string}>|null} messages
 * @property {string|null} prompt
 * @property {boolean} dryRun
 * @property {number} at
 * @property {string} event
 */

// ---------------------------------------------------------------------------
// 事件抓取
// ---------------------------------------------------------------------------

/**
 * 把 ST 发出的事件参数解析成统一的 Capture 结构。
 * 兼容三种形式：
 *   - (messages: Array)
 *   - (payload: { chat, dryRun } | { prompt, dryRun } | { messages, dryRun })
 *   - (data, dryRun: boolean)
 * @param {any[]} args
 * @returns {Capture|null}
 */
function parseCaptureArgs(args) {
    const first = Array.isArray(args) ? args[0] : undefined;
    const second = Array.isArray(args) ? args[1] : undefined;

    let messages = null;
    let prompt = null;
    let dryRun = typeof second === 'boolean' ? second : false;

    const readObject = (obj) => {
        if (!obj || typeof obj !== 'object') return;
        if (typeof obj.dryRun === 'boolean') dryRun = obj.dryRun;
        if (Array.isArray(obj.chat)) {
            messages = obj.chat;
            return;
        }
        if (Array.isArray(obj.messages)) {
            messages = obj.messages;
            return;
        }
        if (typeof obj.prompt === 'string') {
            prompt = obj.prompt;
            return;
        }
        if (typeof obj.content === 'string') {
            prompt = obj.content;
        }
    };

    if (Array.isArray(first)) {
        messages = first;
    } else if (typeof first === 'string') {
        prompt = first;
    } else {
        readObject(first);
    }

    if (!messages && !prompt) {
        return null;
    }

    return {
        messages: messages ? normalizeMessages(messages) : null,
        prompt: typeof prompt === 'string' ? prompt : null,
        dryRun,
        at: Date.now(),
        event: '',
    };
}

/**
 * 把各种形态的消息数组统一成 { role, name, content }。
 * @param {any[]} list
 */
function normalizeMessages(list) {
    return list.map((item, index) => {
        const source = item ?? {};
        const role = typeof source.role === 'string'
            ? source.role
            : (source.is_user ? 'user' : 'assistant');

        let content = source.content ?? source.mes ?? '';
        if (Array.isArray(content)) {
            content = content
                .map((part) => (typeof part === 'string' ? part : (part?.text ?? JSON.stringify(part))))
                .join('\n');
        }
        if (typeof content !== 'string') {
            content = JSON.stringify(content, null, 2);
        }

        return {
            role,
            name: typeof source.name === 'string' ? source.name : '',
            content,
            index,
        };
    });
}

/**
 * 记录一次抓取结果。
 * @param {string} eventName
 * @param {any[]} args
 */
function capture(eventName, args) {
    let parsed = null;
    try {
        parsed = parseCaptureArgs(args);
    } catch (error) {
        console.warn(`[${EXTENSION_NAME}] 解析 ${eventName} 失败`, error);
        return;
    }

    if (!parsed) {
        return;
    }

    parsed.event = eventName;
    try {
        const current = SillyTavern.getContext();
        const sources = collectSources(current, activeEntries, document.querySelector('#send_textarea')?.value);
        parsed.chatId = current.chatId;
        parsed.sections = (parsed.messages ?? [{ content: parsed.prompt }])
            .map(message => splitSources(message.content, sources));
    } catch (error) {
        console.warn('[上下文查看器] 来源识别失败', error);
    }
    if (parsed.dryRun) {
        state.dry = parsed;
    } else {
        state.real = parsed;
    }

    if (state.open) {
        render();
    }
}

/** 取得当前应显示的上下文：取最新的那份。 */
function getSnapshot() {
    const dry = state.dry;
    const real = state.real;
    if (!dry) return real;
    if (!real) return dry;
    return dry.at >= real.at ? dry : real;
}

// ---------------------------------------------------------------------------
// 主动抓取（干跑）
// ---------------------------------------------------------------------------

/**
 * 触发一次 dry run，让 SillyTavern 组装出“下次发送”的上下文。
 * dryRun 为 Generate 的第三个参数，仅跳过聊天补全。
 */
async function refresh() {
    if (state.busy || !ctx) {
        return;
    }

    state.busy = true;
    state.error = '';
    setBusy(true);

    const previousDry = state.dry;
    state.dry = null;

    const controller = previewController = new AbortController();
    try {
        const target = getConnection();
        if (target.memory.enabled) {
            const context = SillyTavern.getContext();
            const identity = chatIdentity(context);
            const draft = document.querySelector('#send_textarea')?.value;
            const data = await previewMemory(context, draft, target, controller.signal);
            controller.signal.throwIfAborted();
            await injectRecall(data, context, draft, notify, true);
            controller.signal.throwIfAborted();
            if (target === getConnection() && identity === chatIdentity(SillyTavern.getContext())) {
                capture('聊天记忆预览（仅含聊天和已入库的召回内容，不含角色卡、世界书与预设）', [data]);
            }
            return;
        }
        if (typeof ctx.generate !== 'function') {
            throw new Error('当前 SillyTavern 版本没有暴露 generate() 接口');
        }

        let timer = null;
        const timeout = new Promise((_resolve, reject) => {
            timer = setTimeout(() => reject(new Error('抓取超时')), REFRESH_TIMEOUT_MS);
        });

        try {
            await Promise.race([Promise.resolve(ctx.generate('normal', {}, true)), timeout]);
        } finally {
            clearTimeout(timer);
        }

        if (!state.dry) {
            state.dry = previousDry;
            if (!state.real) {
                state.error = '没有捕获到上下文事件。可能当前版本不支持干跑预览。';
            } else {
                state.error = '本次干跑未捕获到上下文，下面显示的是最近一次发送时的内容。';
            }
        }
    } catch (error) {
        if (controller.signal.aborted) return;
        state.dry = previousDry;
        state.error = `抓取失败：${error?.message ?? error}`;
        console.warn(`[${EXTENSION_NAME}] 干跑抓取失败`, error);
    } finally {
        previewController = null;
        state.busy = false;
        setBusy(false);
        render();
    }
}

// ---------------------------------------------------------------------------
// 界面
// ---------------------------------------------------------------------------

/** 向页面注入悬浮按钮与悬浮面板。 */
function injectUi() {
    if (document.getElementById('ci-root')) {
        return;
    }

    const root = document.createElement('div');
    root.id = 'ci-root';
    root.innerHTML = `
        <button id="ci-fab" type="button" title="打开 RAG 菜单" aria-label="打开 RAG 菜单">
            <i class="fa-solid fa-layer-group"></i>
        </button>
        <section id="ci-panel" class="ci-hidden" aria-label="RAG 与上下文">
            <header id="ci-header">
                <button id="ci-back" type="button">‹ 菜单</button>
                <span class="ci-tab">上下文</span>
                <span id="ci-meta"></span>
                <button id="ci-close" type="button" title="关闭"><i class="fa-solid fa-xmark"></i></button>
            </header>
            <form id="ci-menu"></form>
            <div id="ci-toolbar">
                <button id="ci-refresh" type="button" title="重新组装上下文，启用召回后可能调用模型 API">
                    <i class="fa-solid fa-rotate"></i> <span>重新抓取</span>
                </button>
                <button id="ci-actual" type="button" hidden>最近生成</button>
                <button id="ci-copy" type="button" title="复制全部内容">
                    <i class="fa-solid fa-copy"></i> <span>复制</span>
                </button>
                <label class="ci-check" title="显示原始 JSON">
                    <input id="ci-raw" type="checkbox" /> 原始 JSON
                </label>
            </div>
            <div id="ci-body"></div>
            <footer id="ci-footer"></footer>
        </section>
    `;

    document.body.append(root);

    dom.root = root;
    dom.fab = root.querySelector('#ci-fab');
    dom.panel = root.querySelector('#ci-panel');
    dom.header = root.querySelector('#ci-header');
    dom.meta = root.querySelector('#ci-meta');
    dom.body = root.querySelector('#ci-body');
    dom.footer = root.querySelector('#ci-footer');
    dom.refreshBtn = root.querySelector('#ci-refresh');
    dom.actualBtn = root.querySelector('#ci-actual');
    dom.copyBtn = root.querySelector('#ci-copy');
    dom.rawToggle = root.querySelector('#ci-raw');
    dom.closeBtn = root.querySelector('#ci-close');

    let firstOpen = true;
    const connect = mountMenu(root.querySelector('#ci-menu'), openPanel, () => {
        previewController?.abort();
        state.dry = state.real = null;
    });
    function showMenu() {
        state.open = true;
        dom.panel.classList.remove('ci-hidden');
        dom.panel.classList.add('ci-menu-open');
        dom.header.querySelector('.ci-tab').textContent = 'ST RAG';
        panelPlacement.layout();
        if (firstOpen) {
            firstOpen = false;
            void connect();
        }
    }
    root.querySelector('#ci-back').onclick = showMenu;
    dom.fab.addEventListener('click', () => (state.open ? closePanel() : showMenu()));
    dom.closeBtn.addEventListener('click', closePanel);
    dom.refreshBtn.addEventListener('click', () => void refresh());
    dom.actualBtn.onclick = () => {
        state.dry = null;
        state.error = '';
        render();
    };
    dom.copyBtn.addEventListener('click', () => void copyAll());
    dom.rawToggle.addEventListener('change', () => {
        state.showRaw = dom.rawToggle.checked;
        renderBody();
    });

    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && state.open) {
            closePanel();
        }
    });

    fabPlacement = makeDraggable(dom.fab, dom.fab, 'fab');
    panelPlacement = makeDraggable(dom.panel, dom.header, 'panel');
    const layout = () => {
        fabPlacement.layout();
        if (state.open) panelPlacement.layout();
    };
    layout();
    window.addEventListener('resize', layout);
    window.visualViewport?.addEventListener('resize', layout);
    window.visualViewport?.addEventListener('scroll', layout);
    window.addEventListener('pagehide', fabPlacement.save);
    render();
}

/** 打开面板，必要时自动抓取一次。 */
function openPanel() {
    state.open = true;
    dom.panel.classList.remove('ci-menu-open');
    dom.header.querySelector('.ci-tab').textContent = '上下文';
    dom.panel.classList.remove('ci-hidden');
    panelPlacement.layout();

    const snapshot = getSnapshot();
    const isFresh = snapshot && Date.now() - snapshot.at < AUTO_REFRESH_MAX_AGE_MS;

    render();
    if (!isFresh && !(getConnection().memory.enabled && snapshot === state.real && snapshot)) {
        void refresh();
    }
}

function closePanel() {
    if (!state.open) return;
    panelPlacement.stop();
    panelPlacement.save();
    fabPlacement.save();
    state.open = false;
    dom.panel.classList.add('ci-hidden');
}

function setBusy(busy) {
    if (!dom.refreshBtn) return;
    dom.refreshBtn.disabled = busy;
    dom.refreshBtn.classList.toggle('ci-busy', busy);
    const label = dom.refreshBtn.querySelector('span');
    if (label) {
        label.textContent = busy ? '抓取中…' : '重新抓取';
    }
}

/** 整体渲染。 */
function render() {
    if (!dom.panel) {
        return;
    }

    dom.actualBtn.hidden = !(state.real && state.dry && getSnapshot() === state.dry);
    renderMeta();
    renderBody();
    renderFooter();
}

function renderMeta() {
    if (!dom.meta) return;
    const snapshot = getSnapshot();
    const parts = [];

    if (ctx?.name2) {
        parts.push(String(ctx.name2));
    }
    parts.push(describeApi());

    if (snapshot?.messages?.length) {
        parts.push(`${snapshot.messages.length} 条消息`);
    } else if (snapshot?.prompt) {
        parts.push(`${snapshot.prompt.length} 字符`);
    }

    if (typeof ctx?.maxContext === 'number' && ctx.maxContext > 0) {
        parts.push(`上限 ${ctx.maxContext}`);
    }

    if (snapshot) {
        parts.push(snapshot.dryRun ? '干跑' : '已发送');
        parts.push(new Date(snapshot.at).toLocaleTimeString());
    }

    dom.meta.textContent = parts.join(' · ');
}

function renderBody() {
    if (!dom.body) return;
    dom.body.replaceChildren();

    const snapshot = getSnapshot();

    if (!snapshot) {
        dom.body.append(createHint('还没有可显示的上下文。点击「重新抓取」，或者先发送一条消息。'));
        return;
    }

    if (state.showRaw) {
        const pre = document.createElement('pre');
        pre.className = 'ci-raw';
        pre.textContent = JSON.stringify(
            {
                event: snapshot.event,
                dryRun: snapshot.dryRun,
                messages: snapshot.messages,
                prompt: snapshot.prompt,
            },
            null,
            2,
        );
        dom.body.append(pre);
        return;
    }

    if (snapshot.messages?.length) {
        for (const message of snapshot.messages) {
            dom.body.append(renderMessage(message, snapshot));
        }
        return;
    }

    if (typeof snapshot.prompt === 'string') {
        dom.body.append(renderMessage({ role: '完整提示词', content: snapshot.prompt, index: 0 }, snapshot));
        return;
    }

    dom.body.append(createHint('上下文内容为空。'));
}

/** 渲染单条消息。 */
function renderMessage(message, snapshot) {
    const wrap = document.createElement('article');
    wrap.className = 'ci-msg';

    const head = document.createElement('div');
    head.className = 'ci-msg-head';

    const role = document.createElement('span');
    const roleKey = String(message.role || 'unknown').toLowerCase();
    role.className = `ci-role ci-role-${roleKey.replace(/[^a-z]/g, '') || 'unknown'}`;
    role.textContent = roleLabel(roleKey);
    head.append(role);

    if (message.name) {
        const name = document.createElement('span');
        name.className = 'ci-name';
        name.textContent = message.name;
        head.append(name);
    }

    const length = document.createElement('span');
    length.className = 'ci-len';
    length.textContent = `${message.content.length} 字`;
    head.append(length);

    wrap.append(head);
    const parts = snapshot.sections?.[message.index] ?? [{ text: message.content, label: '来源未识别' }];
    for (const part of parts) {
        const bar = document.createElement('div');
        bar.className = 'ci-source';
        const label = document.createElement('span');
        label.textContent = part.label;
        bar.append(label);
        if (part.target) {
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = '编辑来源';
            button.setAttribute('aria-label', '编辑来源 ' + part.label);
            button.addEventListener('click', async () => {
                button.disabled = true;
                try {
                    await editSource(part, snapshot.chatId);
                    closePanel();
                } catch (error) {
                    notify(error.message, 'warning');
                } finally {
                    button.disabled = false;
                }
            });
            bar.append(button);
        }
        const text = document.createElement('div');
        text.className = 'ci-msg-text';
        text.textContent = part.text;
        wrap.append(bar, text);
    }
    return wrap;
}

function roleLabel(role) {
    switch (role) {
        case 'system':
            return 'system 系统';
        case 'user':
            return 'user 用户';
        case 'assistant':
            return 'assistant 助手';
        case 'tool':
            return 'tool 工具';
        default:
            return role;
    }
}

function createHint(text) {
    const hint = document.createElement('div');
    hint.className = 'ci-hint';
    hint.textContent = text;
    return hint;
}

function renderFooter() {
    if (!dom.footer) return;

    const snapshot = getSnapshot();
    const parts = [];

    if (snapshot) {
        parts.push(`来源事件：${snapshot.event}`);
    }
    if (state.error) {
        parts.push(state.error);
    }

    dom.footer.textContent = parts.join(' ｜ ');
    dom.footer.classList.toggle('ci-error', Boolean(state.error));
}

/** 简单描述当前使用的 API。 */
function describeApi() {
    try {
        const mainApi = ctx?.mainApi ?? ctx?.main_api;
        if (mainApi === 'openai') {
            const settings = ctx?.chatCompletionSettings ?? {};
            const model = ctx?.getChatCompletionModel?.(settings) || settings.openai_model || '';
            return model ? `Chat Completion · ${model}` : 'Chat Completion';
        }
        return String(mainApi ?? '未知 API');
    } catch {
        return '未知 API';
    }
}

// ---------------------------------------------------------------------------
// 复制
// ---------------------------------------------------------------------------

function snapshotToText(snapshot) {
    if (snapshot?.messages?.length) {
        return snapshot.messages
            .map((message) => `===== ${message.role}${message.name ? ` (${message.name})` : ''} =====\n${message.content}`)
            .join('\n\n');
    }
    return snapshot?.prompt ?? '';
}

async function copyAll() {
    const snapshot = getSnapshot();
    if (!snapshot) {
        notify('没有可复制的内容', 'warning');
        return;
    }

    const text = snapshotToText(snapshot);
    try {
        if (navigator.clipboard?.writeText) {
            await navigator.clipboard.writeText(text);
        } else {
            fallbackCopy(text);
        }
        notify('已复制到剪贴板');
    } catch (error) {
        console.warn(`[${EXTENSION_NAME}] 复制失败`, error);
        fallbackCopy(text);
    }
}

function fallbackCopy(text) {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.append(textarea);
    textarea.select();
    try {
        document.execCommand('copy');
        notify('已复制到剪贴板');
    } catch {
        notify('复制失败，请手动选择文本', 'error');
    } finally {
        textarea.remove();
    }
}

function notify(message, level = 'info') {
    const toastr = globalThis.toastr;
    if (toastr && typeof toastr[level] === 'function') {
        toastr[level](message, '上下文查看器');
    } else {
        console.log(`[${EXTENSION_NAME}] ${message}`);
    }
}

// ---------------------------------------------------------------------------
// 拖动
// ---------------------------------------------------------------------------

let fabPlacement;
let panelPlacement;

function readPosition(key) {
    try {
        const pos = JSON.parse(localStorage.getItem(key));
        if (Number.isFinite(pos?.x) && Number.isFinite(pos?.y)) return pos;
    } catch {
        // Missing or invalid storage falls back to the center.
    }
    return null;
}

function makeDraggable(element, handle, name) {
    const key = `${EXTENSION_NAME}:${name}-position`;
    const isButton = element === dom.fab;
    let position = readPosition(key);
    let drag = null;
    let suppressClick = false;

    function save() {
        try {
            localStorage.setItem(key, JSON.stringify(position));
        } catch {
            // Keep the in-memory position when storage is unavailable.
        }
    }

    // Coordinates are relative to the visible viewport, including during pinch zoom.
    function layout(next = position) {
        const viewport = window.visualViewport;
        const width = viewport?.width ?? document.documentElement.clientWidth;
        const height = viewport?.height ?? document.documentElement.clientHeight;
        const style = element.style;
        style.maxWidth = `${Math.max(0, width - 16)}px`;
        style.maxHeight = `${Math.max(0, height - 16)}px`;
        const rect = element.getBoundingClientRect();
        const gapX = width - rect.width;
        const gapY = height - rect.height;
        const x = Math.max(8, Math.min(next?.x ?? gapX / 2, gapX - 8));
        const y = Math.max(8, Math.min(next?.y ?? gapY / 2, gapY - 8));
        position = { x, y };
        style.left = `${x + (viewport?.offsetLeft ?? 0)}px`;
        style.top = `${y + (viewport?.offsetTop ?? 0)}px`;
    }

    handle.addEventListener('pointerdown', (event) => {
        if (drag || event.button !== 0 || (!isButton && event.target.closest('button'))) return;
        suppressClick = false;
        handle.setPointerCapture(event.pointerId);
        drag = { id: event.pointerId, x: event.clientX, y: event.clientY, origin: position };
        if (!isButton) event.preventDefault();
    });

    handle.addEventListener('pointermove', (event) => {
        if (drag?.id !== event.pointerId) return;
        const dx = event.clientX - drag.x;
        const dy = event.clientY - drag.y;
        if (isButton && !suppressClick && Math.hypot(dx, dy) < 5) return;
        suppressClick = true;
        layout({ x: drag.origin.x + dx, y: drag.origin.y + dy });
    });

    if (isButton) {
        // Swallow the click generated after dragging, preserving keyboard activation.
        handle.addEventListener('click', (event) => {
            if (suppressClick && event.detail > 0) {
                event.stopImmediatePropagation();
                event.preventDefault();
            }
            suppressClick = false;
        }, true);
    }

    function stop(event) {
        if (!drag || (event && drag.id !== event.pointerId)) return;
        drag = null;
        if (isButton && suppressClick) save();
    }
    handle.addEventListener('pointerup', stop);
    handle.addEventListener('pointercancel', stop);
    handle.addEventListener('lostpointercapture', stop);
    return { layout, save, stop };
}

// ---------------------------------------------------------------------------
// 初始化
// ---------------------------------------------------------------------------

function bindEvents() {
    const events = ctx?.eventSource;
    const types = ctx?.eventTypes ?? ctx?.event_types;

    if (!events || !types) {
        console.warn(`[${EXTENSION_NAME}] 无法获取 eventSource / eventTypes，事件抓取不可用`);
        return;
    }

    if (types.GENERATION_STARTED) {
        events.on(types.GENERATION_STARTED, (_type, _options, dryRun) => {
            if (!dryRun) {
                memory.reset();
                previewController?.abort();
            }
            activeEntries = [];
        });
    }
    for (const name of ['GENERATION_STOPPED', 'GENERATION_ENDED']) {
        if (types[name]) events.on(types[name], memory.reset);
    }
    for (const name of ['MESSAGE_SENT', 'MESSAGE_RECEIVED', 'MESSAGE_EDITED', 'MESSAGE_UPDATED',
        'MESSAGE_DELETED', 'MESSAGE_SWIPED', 'MESSAGE_SWIPE_DELETED', 'CHARACTER_FIRST_MESSAGE_SELECTED']) {
        if (types[name]) events.on(types[name], refreshHistory);
    }
    document.querySelector('#send_textarea')?.addEventListener?.('input', refreshHistory);
    if (types.WORLDINFO_SCAN_DONE) {
        events.on(types.WORLDINFO_SCAN_DONE, data => {
            activeEntries = Array.from(data?.activated?.entries?.values?.() ?? []);
        });
    }
    if (types.WORLD_INFO_ACTIVATED) {
        events.on(types.WORLD_INFO_ACTIVATED, entries => {
            if (Array.isArray(entries)) activeEntries = entries;
        });
    }
    for (const name of ['CHAT_COMPLETION_PROMPT_READY', 'GENERATE_AFTER_COMBINE_PROMPTS']) {
        if (!types[name]) continue;
        events.on(types[name], async (...args) => {
            // SillyTavern 也会为提示词管理器自动干跑，避免后台计数时发送草稿或产生 API 费用。
            const dryRun = args[0]?.dryRun ?? (args[1] === true);
            if (dryRun && (!state.busy || getConnection().memory.enabled)) return;
            const context = SillyTavern.getContext();
            // OpenAI 也会先生成一份随后丢弃的文本提示词，不能在这一步消耗本轮召回。
            if (name === 'GENERATE_AFTER_COMBINE_PROMPTS' && context.mainApi === 'openai') return;
            if (!dryRun) memory.inject(args[0], context);
            await injectRecall(args[0], context, document.querySelector('#send_textarea')?.value,
                notify, dryRun);
            capture(name, args);
        });
    }
    if (types.GENERATE_AFTER_DATA) {
        events.on(types.GENERATE_AFTER_DATA, (...args) => {
            const dryRun = args[0]?.dryRun ?? (args[1] === true);
            if (dryRun && (!state.busy || getConnection().memory.enabled)) return;
            capture('GENERATE_AFTER_DATA', args);
        });
    }

    if (types.CHAT_CHANGED) {
        events.on(types.CHAT_CHANGED, () => {
            memory.reset();
            previewController?.abort();
            refreshHistory();
            activeEntries = [];
            state.dry = null;
            state.real = null;
            state.error = '';
            if (state.open && !dom.panel.classList.contains('ci-menu-open')) {
                render();
                void refresh();
            }
        });
    }
}

function init() {
    try {
        ctx = SillyTavern.getContext();
    } catch (error) {
        console.error(`[${EXTENSION_NAME}] 获取 SillyTavern 上下文失败`, error);
        return;
    }

    injectUi();
    bindEvents();
    console.log(`[${EXTENSION_NAME}] 已加载`);
}

function boot() {
    const tryBoot = (attempt = 0) => {
        if (globalThis.SillyTavern?.getContext) {
            init();
            return;
        }
        if (attempt >= 30) {
            console.warn(`[${EXTENSION_NAME}] SillyTavern 全局对象始终不可用，扩展未初始化`);
            return;
        }
        setTimeout(() => tryBoot(attempt + 1), 500);
    };

    try {
        const context = globalThis.SillyTavern?.getContext?.();
        const types = context?.eventTypes ?? context?.event_types;
        if (context?.eventSource && types?.APP_READY) {
            context.eventSource.on(types.APP_READY, init);
        } else {
            tryBoot();
        }
    } catch (error) {
        console.warn(`[${EXTENSION_NAME}] 初始化入口异常，改用轮询`, error);
        tryBoot();
    }
}

boot();
