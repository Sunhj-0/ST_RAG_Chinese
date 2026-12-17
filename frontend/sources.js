const cardFields = [
    ['description', '描述', 'description_textarea'],
    ['personality', '性格', 'personality_textarea'],
    ['scenario', '场景', 'scenario_pole'],
    ['mes_example', '示例对话', 'mes_example_textarea'],
    ['system_prompt', '系统提示', 'system_prompt_textarea'],
    ['post_history_instructions', '历史后指令', 'post_history_instructions_textarea'],
    ['depth_prompt', '深度提示', 'depth_prompt_prompt'],
];

export function collectSources(context, entries, input) {
    const sources = new Map();
    function add(raw, label, target) {
        if (typeof raw !== 'string' || !raw.trim()) return;
        // 只替换常见名字，避免再次执行带副作用的宏。
        const text = raw.trim().replace(/{{(user|char)}}/gi, (match, key) =>
            (key.toLowerCase() === 'user' ? context.name1 : context.name2) ?? match);
        if (!text) return;
        if (!sources.has(text)) sources.set(text, []);
        sources.get(text).push({ label, target, raw });
    }

    for (const entry of entries) {
        const { world, uid, comment } = entry;
        add(entry.content, `世界书 · ${world} / ${comment || entry.key?.[0] || '未命名'} #${uid}`,
            world && Number.isInteger(uid) ? { kind: 'world', world, uid } : null);
    }
    const card = context.characters?.[context.characterId];
    if (card) {
        for (const [key, title, id] of cardFields) {
            const raw = key === 'depth_prompt' ? card.data?.extensions?.depth_prompt?.prompt : card.data?.[key] ?? card[key];
            if (context.chatMetadata?.[key]) {
                add(context.chatMetadata[key], '聊天覆盖 · ' + title);
            } else {
                add(raw, `角色卡 · ${card.name} / ${title}`, context.groupId ? null : { kind: 'card', id, avatar: card.avatar });
            }
        }
    }
    add(context.powerUserSettings?.persona_description, '用户设定 · ' + context.name1, { kind: 'persona' });
    add(context.chatMetadata?.note_prompt, '作者注释 · 当前聊天', { kind: 'note' });
    if (context.mainApi === 'openai') {
        for (const prompt of context.chatCompletionSettings?.prompts ?? []) {
            if (!prompt.marker) add(prompt.content, '预设 · ' + prompt.name, { kind: 'preset', id: prompt.identifier });
        }
    }
    add(input, '当前输入', { kind: 'input' });
    context.chat?.forEach((message, index) => {
        const kind = message.is_user ? '用户输入' : message.is_system ? '系统消息' : '角色回复';
        add(message.mes, `${kind} · ${message.name || '聊天记录'} #${index}`, { kind: 'chat', index, message });
    });
    return sources;
}

// 先匹配完整消息。合并文本从左向右取最长匹配，短文本必须独占一行。
export function splitSources(text, sources) {
    const whole = sources.get(text.trim());
    if (whole) return [section(text, whole)];
    const matches = [];
    for (const [value, candidates] of sources) {
        let start = text.indexOf(value);
        while (start >= 0) {
            const end = start + value.length;
            const lineStart = !start || text[start - 1] === '\n' || /[:：] $/.test(text.slice(Math.max(0, start - 2), start));
            if (value.length >= 6 || (lineStart && (end === text.length || /[\r\n]/.test(text[end])))) {
                matches.push({ start, end, candidates });
            }
            start = text.indexOf(value, end);
        }
    }
    matches.sort((a, b) => a.start - b.start || b.end - a.end);
    const parts = [];
    let offset = 0;
    function gap(end) {
        const value = text.slice(offset, end);
        if (!value.trim() && parts.length) parts.at(-1).text += value;
        else if (value) parts.push({ text: value, label: '来源未识别' });
    }
    for (const { start, end, candidates } of matches) {
        if (start < offset) continue;
        const prefix = text.slice(offset, start);
        if (prefix.trim()) gap(start);
        parts.push(section(text.slice(prefix.trim() ? start : offset, end), candidates));
        offset = end;
    }
    gap(text.length);
    return parts;
}

function section(text, candidates) {
    if (candidates.length === 1) return { ...candidates[0], text };
    return { text, label: '来源不唯一 · ' + candidates.map(item => item.label).join(' 或 ') };
}

async function waitFor(find) {
    for (let i = 0; i < 60; i++) {
        const result = find();
        if (result) return result;
        await new Promise(resolve => setTimeout(resolve, 50));
    }
    throw new Error('未找到对应编辑框，请检查宿主版本或重新抓取');
}

const query = selector => document.querySelector(selector);
function openDrawer(selector) {
    query(selector + '.closedIcon')?.click();
}

async function openEntry({ world, uid }) {
    const wi = await import('/scripts/world-info.js');
    if (!wi.world_names.includes(world)) throw new Error('世界书已移除');
    const data = await wi.loadWorldInfo(world);
    if (!data?.entries?.[uid]) throw new Error('条目已移除');
    const pager = window.jQuery('#world_info_pagination');
    const previous = pager.data('pagination');
    wi.openWorldInfoEditor(world);
    const page = await waitFor(() => {
        const current = pager.data('pagination');
        return current !== previous && current?.model?.pageSize;
    });
    const index = wi.sortWorldInfoEntries(Object.values(data.entries)).findIndex(entry => entry.uid === uid);
    if (index >= page) {
        await waitFor(() => query('#world_popup_entries_list .world_entry'));
        pager.pagination(Math.floor(index / page) + 1);
    }
    const selector = `#world_popup_entries_list .world_entry[uid="${uid}"]`;
    const row = await waitFor(() => query(selector));
    if (Number(query('#world_editor_select').value) !== wi.world_names.indexOf(world)) throw new Error('世界书已切换');
    row.querySelector('.inline-drawer-icon')?.click();
    return '#world_entry_content_' + uid;
}

export async function editSource({ target, raw }, chatId) {
    const context = SillyTavern.getContext();
    const changed = new Error('来源已变化，请重新抓取');
    if (context.chatId !== chatId) throw changed;
    let selector;
    switch (target.kind) {
        case 'world':
            selector = await openEntry(target);
            break;
        case 'card':
            if (context.groupId || context.characters[context.characterId]?.avatar !== target.avatar) throw changed;
            openDrawer('#rightNavDrawerIcon');
            if (!query('#description_textarea')?.getClientRects().length) query('#rm_button_selected_ch')?.click();
            if (target.id !== 'description_textarea' && !query('#character_popup.open')) query('#advanced_div')?.click();
            selector = '#' + target.id;
            break;
        case 'chat': {
            if (context.chat[target.index] !== target.message || target.message.mes !== raw) throw changed;
            const row = `#chat .mes[mesid="${target.index}"]`;
            if (!query(row)) {
                const { showMoreMessages } = await import('/script.js');
                await showMoreMessages(context.chat.length - target.index);
            }
            selector = row + ' .edit_textarea';
            if (query('#chat .edit_textarea') && !query(selector)) throw new Error('请先完成正在编辑的消息');
            if (!query(selector)) query(row + ' .mes_edit')?.click();
            break;
        }
        case 'input':
            selector = '#send_textarea';
            if (query(selector)?.value !== raw) throw changed;
            break;
        case 'persona':
            if (context.powerUserSettings.persona_description !== raw) throw changed;
            openDrawer('#persona-management-button .drawer-icon');
            selector = '#persona_description';
            break;
        case 'note':
            if (context.chatMetadata.note_prompt !== raw) throw changed;
            selector = '#extension_floating_prompt';
            if (!query('#floatingPrompt')?.getClientRects().length) query('#option_toggle_AN')?.click();
            else if (!query(selector)?.getClientRects().length) query('#ANBlockToggle')?.click();
            break;
        case 'preset': {
            if (!context.chatCompletionSettings.prompts.some(p => p.identifier === target.id && p.content === raw)) throw changed;
            const button = query(`#completion_prompt_manager [data-pm-identifier="${CSS.escape(target.id)}"] .prompt-manager-edit-action`);
            if (!button) throw new Error('当前预设未列出该提示词');
            openDrawer('#leftNavDrawerIcon');
            button.click();
            selector = '#completion_prompt_manager_popup_entry_form_prompt';
            break;
        }
    }
    const field = await waitFor(() => {
        const element = query(selector);
        return element?.getClientRects().length && element;
    });
    field.scrollIntoView({ block: 'center' });
    field.focus();
}
