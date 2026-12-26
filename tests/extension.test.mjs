import test from 'node:test';
import assert from 'node:assert/strict';

test('SillyTavern 后台干跑不发送草稿，真实生成仍召回', async t => {
    const handlers = {};
    const context = {
        eventTypes: { APP_READY: 'ready', CHAT_COMPLETION_PROMPT_READY: 'chat', GENERATE_AFTER_COMBINE_PROMPTS: 'text' },
        eventSource: { on: (type, fn) => { handlers[type] = fn; } },
        chat: [{ is_user: true, mes: '已发送' }],
    };
    globalThis.SillyTavern = { getContext: () => context };
    globalThis.document = { getElementById: () => ({}), querySelector: () => ({ value: '未发送' }) };
    globalThis.localStorage = { getItem: () => JSON.stringify({ enabled: true, collection: 'book' }) };
    t.after(() => {
        delete globalThis.SillyTavern;
        delete globalThis.document;
        delete globalThis.localStorage;
    });
    const requests = [];
    t.mock.method(globalThis, 'fetch', async (_, options) => {
        requests.push(JSON.parse(options.body).query);
        return Response.json({ items: [{ text: '召回段落' }] });
    });
    await import('../frontend/index.js');
    handlers.ready();
    const chat = [{ role: 'user', content: '附件内容\n用户：已发送' }];
    await handlers.chat({ chat, dryRun: true });
    await handlers.text({ prompt: '提示词' }, true);
    assert.deepEqual(requests, []);
    await handlers.chat({ chat, dryRun: false });
    assert.deepEqual(requests, ['已发送']);
    assert.match(chat[0].content, /召回段落/);
    context.chat[0].mes = '';
    await handlers.chat({ chat: [{ role: 'user', content: '仅附件正文' }], dryRun: false });
    assert.deepEqual(requests, ['已发送']);
});
