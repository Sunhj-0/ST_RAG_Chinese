import { chatIdentity, memoryTurn, role, turnEnd } from './chat-history.js';
import { api, getConnection, reportMemoryStatus } from './rag.js';

// 后端只返回楼层范围，正文始终取本次请求的窗口外快照。
// 先给相关性高的块分配预算，再把去重后的消息按时间放回提示词。
export function memoryBlock(items, messages, settings) {
    const selected = new Map();
    let remaining = settings.budget;
    for (const { start_floor, end_floor } of items.slice(0, settings.search.candidate_m)) {
        if (!Number.isSafeInteger(start_floor) || !Number.isSafeInteger(end_floor) || end_floor < start_floor) {
            throw new Error('聊天记忆楼层无效');
        }
        for (const m of messages) {
            if (remaining <= 0 || m.floor > end_floor) break;
            if (m.floor < start_floor || selected.has(m.floor)) continue;
            const chars = Array.from(m.text).slice(0, remaining);
            selected.set(m.floor, '#' + m.floor + ' ' + m.name + '：' + chars.join(''));
            remaining -= chars.length;
        }
    }
    if (!selected.size) return '';
    const lines = [...selected.keys()].sort((a, b) => a - b).map(floor => selected.get(floor));
    return [settings.prefix, ...lines, settings.suffix].filter(Boolean).join('\n') + '\n';
}

function retainedCopy(copy, original, type, retained) {
    if (!Array.isArray(copy) || copy === original) throw new Error('未取得独立的生成消息副本');
    // ST 的 index 是过滤后的序号。按原始顺序映射，避免误删经正则、附件等处理的消息。
    const dialog = m => role(m) === 'user' || role(m) === 'assistant';
    const end = turnEnd(original, type);
    let floor = 0;
    const next = () => {
        while (floor < end && !dialog(original[floor])) floor++;
        return floor;
    };
    const kept = copy.filter(m => {
        if (!dialog(m)) return true;
        if (next() >= end || role(m) !== role(original[floor])) {
            throw new Error('生成消息与原聊天顺序不一致，请检查其他历史处理扩展');
        }
        return floor++ >= retained[0].floor;
    });
    if (next() < end) throw new Error('生成消息不完整，请检查其他历史处理扩展');
    return kept;
}

function insert(data, block) {
    if (!block) return;
    const messages = Array.isArray(data) ? data : data?.chat ?? data?.messages;
    if (Array.isArray(messages)) {
        const index = messages.findLastIndex(m => role(m) === 'user');
        messages.splice(index < 0 ? messages.length : index, 0, { role: 'system', content: block });
    } else if (typeof data?.prompt === 'string') {
        data.prompt = block + data.prompt;
    }
}

async function recall(turn, target, signal) {
    const result = await api('chat-memory', 'POST', turn.body, target, signal);
    if (!Array.isArray(result?.items)) throw new Error('聊天记忆响应无效，请检查后端版本');
    const block = memoryBlock(result.items, turn.body.messages, target.memory);
    return { result, block };
}

// 真正的生成才经过 ST 拦截器。只在这里裁剪副本，失败时调用 ST 的 abort(true)。
export function createMemoryController(notify) {
    let pending;
    function reset() {
        pending?.controller.abort();
        pending = null;
    }
    async function intercept(copy, _limit, abort, type) {
        reset();
        const target = getConnection();
        if (!target.memory.enabled) return;
        const controller = new AbortController();
        const task = pending = { controller };
        try {
            const context = SillyTavern.getContext();
            const turn = memoryTurn(context, '', target, 'recall', type);
            const kept = turn.body.messages.length ? retainedCopy(copy, context.chat, type, turn.retained) : null;
            const { result, block } = await recall(turn, target, controller.signal);
            if (task !== pending) return abort(true);
            const now = SillyTavern.getContext();
            if (target !== getConnection() || chatIdentity(now) !== turn.body.chat_id ||
                JSON.stringify(memoryTurn(now, '', target, 'recall', type)) !== JSON.stringify(turn)) {
                throw new Error('等待期间聊天或设置已改变');
            }
            task.identity = turn.body.chat_id;
            task.block = block;
            reportMemoryStatus(result);
            if (kept) copy.splice(0, copy.length, ...kept);
        } catch (error) {
            abort(true);
            if (pending !== task) return;
            reset();
            notify('聊天记忆处理失败，已停止生成。' + error.message + '。请检查设置后重新生成。', 'error');
        }
    }
    function inject(data, context) {
        if (!pending?.identity || pending.identity !== chatIdentity(context)) return;
        insert(data, pending.block);
        reset();
    }
    return { reset, intercept, inject };
}

// ST 干跑跳过拦截器。查看器模拟保留窗口与只读召回，不在扁平化后的提示词里猜测删除范围。
export async function previewMemory(context, draft, target, signal) {
    const turn = memoryTurn(context, draft, target, 'preview');
    const { block } = await recall(turn, target, signal);
    const chat = turn.retained.map(({ name, role, text }) => ({ name, role, content: text }));
    insert(chat, block);
    return { chat, dryRun: true };
}
