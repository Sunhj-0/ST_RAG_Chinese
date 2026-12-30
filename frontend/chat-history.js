// ST 楼层是原 chat 下标。过滤系统消息后仍保留这个下标，不能用文本匹配同名或重复消息。
export function messageText(message) {
    const content = message?.content ?? message?.mes;
    if (Array.isArray(content)) {
        return content.map(p => typeof p === 'string' ? p : p?.text).filter(Boolean).join(' ').trim();
    }
    return typeof content === 'string' ? content.trim() : '';
}

export function role(message) {
    if (!message || message.is_system) return;
    return message.role ?? (message.is_user === true ? 'user' : message.is_user === false ? 'assistant' : undefined);
}

export function chatIdentity(context) {
    const id = context.chatId ?? context.getCurrentChatId?.();
    if (!id) return '';
    // 群聊内轮流发言不会切换记忆。角色列表的数字下标则可能随排序变化。
    const owner = context.groupId != null ? ['group', String(context.groupId)]
        : ['character', context.characters?.[context.characterId]?.avatar ?? ''];
    return JSON.stringify([...owner, String(id), context.chatMetadata?.integrity ?? '']);
}

function entries(chat, end = chat.length, limit = Infinity) {
    const messages = [];
    // 编辑草稿时只扫描预览用的末尾几条，无需反复复制整段聊天。
    for (let floor = end - 1; floor >= 0 && messages.length < limit; floor--) {
        const message = chat[floor];
        const speaker = role(message);
        if (speaker !== 'user' && speaker !== 'assistant') continue;
        const text = messageText(message);
        if (!text) continue;
        const name = message.name?.trim() || (speaker === 'user' ? '用户' : '助手');
        messages.push({ floor, role: speaker, name, text });
    }
    return messages.reverse();
}

// 合计 4096 个 Unicode 字符，优先本次输入，再从近至远补历史，最后按时间排列。
function query(current, history, target) {
    if (!current) return '';
    const input = Array.from(current).slice(-4096);
    let remaining = 4096 - input.length;
    const parts = [input.join('')];
    if (target.queryMode === 'history') {
        for (let i = history.length - 1; i >= 0 && parts.length <= target.historyCount && remaining > 1; i--) {
            const text = Array.from(history[i].text).slice(1 - remaining);
            parts.push(text.join(''));
            remaining -= text.length + 1;
        }
    }
    return parts.reverse().join('\n');
}

export function retrievalQuery(messages, index, context, draft, target) {
    // 只在没有原始聊天时使用补全消息，避免把示例、附件或系统提示当作聊天历史。
    const chat = context.chat?.length ? context.chat : messages ?? [];
    const last = chat.findLastIndex(m => role(m) === 'user');
    const recorded = last === chat.length - 1 && chat[last]?.is_user === true;
    const previous = messageText(chat[last]);
    const current = draft || (recorded ? previous : messageText(messages?.[index]) || previous);
    if (!current) return '';
    const pending = draft ? current !== previous || last < chat.length - 1
        : current !== previous && last < chat.length - 1;
    const end = last < 0 || pending ? chat.length : last;
    return query(current, target.queryMode === 'history' ? entries(chat, end, target.historyCount) : [], target);
}

// ST 在拦截前已经从本次生成副本弹出待重写的回答。
export function turnEnd(chat, type) {
    return type === 'swipe' ? Math.max(0, chat.findLastIndex(m => !m.is_system)) : chat.length;
}

function splitTurn(context, draft, type, limit) {
    const chat = context.chat ?? [];
    const history = entries(chat, turnEnd(chat, type), limit);
    const tail = history.at(-1);
    const input = draft?.trim();
    const recorded = tail?.role === 'user' && (!input || input === tail.text);
    const current = recorded ? history.pop() : input ? { role: 'user', name: context.name1, text: input } : null;
    return { history, current };
}

export function historyPreview(context, draft, target) {
    const { history } = splitTurn(context, draft, 'normal', target.historyCount + 1);
    return history.slice(-target.historyCount).map(m => m.name + '：' + m.text).join('\n');
}

export function memoryTurn(context, draft, target, action, type = 'normal') {
    const chat_id = chatIdentity(context);
    if (!chat_id || !Array.isArray(context.chat)) throw new Error('请先打开聊天记录');
    const { keep, chunk_size, overlap, search } = target.memory;
    if (!Number.isInteger(keep) || keep < 1 || keep > 10000) throw new Error('请检查保留消息条数');
    const { history, current } = splitTurn(context, draft, type);
    const messages = history.slice(0, -keep);
    const retained = history.slice(-keep);
    if (current) retained.push(current);
    const body = { storage: target.storage, action, chat_id, messages, chunk_size, overlap, search };
    if (action !== 'sync') {
        // 续写、代写和群聊的自动发言可能没有新的用户输入。
        const lastUser = history.findLastIndex(m => m.role === 'user');
        const text = current?.text ?? history[lastUser]?.text;
        body.query = query(text, current ? history : history.slice(0, lastUser), target.memory);
    }
    return { body, retained };
}

export function memoryRequest(context, draft, target, action) {
    return memoryTurn(context, draft, target, action).body;
}
