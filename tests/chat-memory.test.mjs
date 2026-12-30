import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chatIdentity, memoryTurn, memoryRequest, historyPreview } from '../frontend/chat-history.js';
import { memoryDefaults } from '../frontend/chat-menu.js';

const target = { host: 'localhost', port: 8001, storage: 'sqlite', memory: memoryDefaults };
const history = () => Array.from({ length: 101 }, (_, i) => ({
    name: i % 2 ? '助手' : '我', is_user: !(i % 2), mes: '正文' + i,
}));

test('保留窗口和召回查询独立，楼层不随过滤而变化，当前输入仅占本轮', () => {
    const context = { chatId: 'A', chat: history() };
    const { body, retained } = memoryTurn(context, '', target, 'recall');
    assert.equal(body.query, '正文98\n正文99\n正文100');
    assert.deepEqual(body.messages.map(m => m.floor), Array.from({ length: 90 }, (_, i) => i));
    assert.deepEqual(retained.map(m => m.floor), [90,91,92,93,94,95,96,97,98,99,100]);
    assert.equal(body.chunk_size, 1);
    assert.equal(body.overlap, 0);
    assert.equal(body.search.candidate_m, 5);
    context.chat[2].is_system = true;
    context.chat[3].mes = '';
    context.chat[4].swipes = ['其他回复', '正文4'];
    context.chat.push({ is_user: false, mes: '回答' });
    const sync = memoryRequest(context, '未发送', target, 'sync');
    assert.equal(sync.query, undefined);
    assert.equal(sync.messages.at(-1).floor, 91);
    assert.deepEqual(sync.messages.slice(0, 3).map(m => m.floor), [0,1,4]);
    assert.equal(sync.messages[2].text, '正文4');
    assert.ok(!JSON.stringify(sync).includes('未发送'));
    const preview = memoryRequest(context, '🌱'.repeat(4100), target, 'preview');
    assert.equal(preview.query, '🌱'.repeat(4096));
    assert.equal(historyPreview(context, '新问题', memoryDefaults), '我：正文100\n助手：回答');
    const swipe = memoryTurn(context, '', target, 'recall', 'swipe');
    assert.equal(swipe.body.query, body.query);
    assert.deepEqual(swipe.retained, retained);
    const inputOnly = { ...target, memory: { ...memoryDefaults, queryMode: 'input' } };
    assert.equal(memoryRequest(context, '草稿', inputOnly, 'preview').query, '草稿');
});

test('同名对话在不同角色、群聊与不同聊天文件间隔离，群聊换发言人仍绑定原集合', () => {
    const ctx = { chatId: '同名', characters: [{ avatar: 'a.png' }, { avatar: 'b.png' }], characterId: 0 };
    assert.notEqual(chatIdentity(ctx), chatIdentity({ ...ctx, characterId: 1 }));
    assert.notEqual(chatIdentity(ctx), chatIdentity({ ...ctx, chatMetadata: { integrity: 'new' } }));
    assert.notEqual(chatIdentity(ctx), chatIdentity({ ...ctx, groupId: 'a.png' }));
    assert.equal(chatIdentity({ ...ctx, groupId: 1 }), chatIdentity({ ...ctx, groupId: 1, characterId: 1 }));
    assert.throws(() => memoryRequest({}, '', target, 'sync'), /打开聊天/);
});

// 通过清单中注册的拦截器和 ST 的事件顺序验证最终请求，包括 OpenAI 先经过的临时文本提示词。
test('只裁剪本次生成，文档和聊天记忆按独立预算串行注入，失败、切换及停止时取消生成', async t => {
    const handlers = {};
    const names = ['APP_READY', 'GENERATION_STARTED', 'GENERATION_STOPPED', 'GENERATE_AFTER_COMBINE_PROMPTS',
        'CHAT_COMPLETION_PROMPT_READY', 'GENERATE_AFTER_DATA', 'CHAT_CHANGED'];
    const context = {
        chatId: 'a', mainApi: 'openai', chat: history(),
        eventTypes: Object.fromEntries(names.map(n => [n,n])),
        eventSource: { on: (n, fn) => { handlers[n] = fn; } },
    };
    context.chat[1].is_system = true;
    context.chat[1].mes = '不可发送';
    const original = structuredClone(context.chat);
    const errors = [];
    const settings = {
        enabled: true, collection: 'docs', budget: 1, storage: 'sqlite',
        memory: { enabled: true, budget: 7, prefix: '记忆开头', suffix: '记忆结束' },
    };
    globalThis.localStorage = { getItem: () => JSON.stringify(settings) };
    globalThis.SillyTavern = { getContext: () => context };
    globalThis.document = { getElementById: () => ({}), querySelector: () => ({ value: '未发送草稿' }) };
    globalThis.toastr = { error: message => errors.push(message) };
    const manifest = JSON.parse(readFileSync(new URL('../manifest.json', import.meta.url)));
    t.after(() => {
        for (const key of ['SillyTavern','document','localStorage','toastr',manifest.generate_interceptor]) delete globalThis[key];
    });
    const requests = [];
    const items = [{ start_floor: 3, end_floor: 4 }, { start_floor: 2, end_floor: 3 }];
    let failure, hold;
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        requests.push(JSON.parse(options.body));
        if (url.endsWith('/recall')) return Response.json({ items: [{ text: '文章内容' }] });
        assert.ok(url.endsWith('/chat-memory'));
        assert.equal(options.headers['X-ST-RAG'], 'index');
        if (failure) return Response.json({ detail: '后端繁忙' }, { status: 409 });
        if (hold) await hold.promise;
        return Response.json({ chunks: 89, updated: 0, collection: 'chat_a', items });
    });
    await import('../frontend/index.js');
    handlers.APP_READY();
    const intercept = globalThis[manifest.generate_interceptor];
    let aborted = 0;
    const abort = immediate => { assert.equal(immediate, true); aborted++; };
    const chatCopy = () => structuredClone(context.chat.filter(m => !m.is_system));
    const run = async (copy, type = 'normal') => {
        handlers.GENERATION_STARTED(type, {}, false);
        await intercept(copy, 4096, abort, type);
    };
    const copy = chatCopy();
    copy.at(-1).mes = '附件和经过正则处理的问题';
    await run(copy);
    assert.equal(aborted, 0);
    assert.equal(copy.length, 11);
    assert.equal(copy[0].mes, '正文90');
    assert.equal(copy.at(-1).mes, '附件和经过正则处理的问题');
    assert.deepEqual(context.chat, original);
    assert.equal(requests[0].query, '正文98\n正文99\n正文100');
    assert.equal(requests[0].messages.at(-1).floor, 89);
    assert.ok(!JSON.stringify(requests[0]).includes('不可发送'));
    await handlers.GENERATE_AFTER_COMBINE_PROMPTS({ prompt: '中间文本' });
    await handlers.CHAT_COMPLETION_PROMPT_READY({ chat: [], dryRun: true });
    assert.equal(requests.length, 1);
    const data = { chat: [{ role: 'system', content: '角色卡和世界书' }, { role: 'user', content: '示例' },
        ...copy.map(m => ({ role: m.is_user ? 'user' : 'assistant', content: m.mes }))] };
    await handlers.CHAT_COMPLETION_PROMPT_READY(data);
    await handlers.CHAT_COMPLETION_PROMPT_READY(data);
    assert.equal(data.chat.length, 15);
    assert.equal(requests.length, 2);
    assert.equal(requests[1].query, '正文100');
    assert.equal(data.chat[0].content, '角色卡和世界书');
    assert.equal(data.chat.at(-3).content, '记忆开头\n#2 我：正\n#3 助手：正文3\n#4 我：正文4\n记忆结束\n');
    assert.match(data.chat.at(-2).content, /\n文\n/);
    assert.equal(data.chat.at(-1).content, copy.at(-1).mes);
    context.mainApi = 'textgenerationwebui';
    await run(chatCopy());
    const text = { prompt: '系统与本轮文本' };
    await handlers.GENERATE_AFTER_COMBINE_PROMPTS(text);
    assert.match(text.prompt, /记忆开头[\s\S]*记忆结束\n系统与本轮文本$/);
    assert.equal(requests.length, 4);
    const { previewMemory, memoryBlock } = await import('../frontend/chat-memory.js');
    const preview = await previewMemory(context, '新草稿', target);
    assert.equal(preview.chat.at(-1).content, '新草稿');
    assert.equal(requests.at(-1).action, 'preview');
    assert.equal(requests.at(-1).messages.at(-1).floor, 90);
    assert.equal(memoryBlock([{ start_floor: 90, end_floor: 100 }], requests[0].messages, memoryDefaults), '');
    assert.equal(memoryBlock([], requests[0].messages, memoryDefaults), '');
    failure = true;
    const failed = chatCopy();
    await run(failed);
    assert.equal(aborted, 1);
    assert.match(errors[0], /后端繁忙/);
    assert.deepEqual(failed, chatCopy());
    failure = false;
    await run(context.chat);
    assert.equal(aborted, 2);
    assert.deepEqual(context.chat, original);
    for (const event of ['CHAT_CHANGED', 'GENERATION_STOPPED']) {
        hold = Promise.withResolvers();
        const waiting = run(chatCopy());
        handlers[event]();
        hold.resolve();
        await waiting;
    }
    assert.equal(aborted, 4);
    assert.deepEqual(context.chat, original);

    hold = Promise.withResolvers();
    const edited = chatCopy();
    const pending = run(edited);
    context.chat[0].mes = '编辑后的开场白';
    hold.resolve();
    await pending;
    assert.equal(aborted, 5);
    assert.match(errors.at(-1), /聊天或设置已改变/);
    assert.equal(edited.length, 100);
    context.chat[0].mes = original[0].mes;
    context.chat.push({ is_user: false, mes: '正在切换的回复' });
    const swipe = chatCopy().slice(0, -1);
    await run(swipe, 'swipe');
    assert.equal(aborted, 5);
    assert.equal(swipe.length, 11);
    assert.equal(swipe.at(-1).mes, '正文100');
    assert.equal(requests.at(-1).messages.at(-1).floor, 89);
    context.chat.pop();
    assert.deepEqual(context.chat, original);
    const before = requests.length;
    const { getConnection } = await import('../frontend/rag.js');
    getConnection().memory.enabled = false;
    const disabled = chatCopy();
    await run(disabled);
    assert.equal(requests.length, before);
    assert.deepEqual(disabled, chatCopy());
});
