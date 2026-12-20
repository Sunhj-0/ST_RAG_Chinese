import test from 'node:test';
import assert from 'node:assert/strict';
import { endpoint } from '../frontend/rag.js';

test('校验后端地址和端口', () => {
    assert.equal(endpoint({ host: 'localhost', port: 8001 }), 'http://localhost:8001');
    assert.equal(endpoint({ host: 'https://example.org/', port: 443 }), 'https://example.org');
    for (const host of ['ftp://localhost', 'http://user@localhost', 'localhost:8080', 'localhost/path']) {
        assert.throws(() => endpoint({ host, port: 8001 }));
    }
    assert.throws(() => endpoint({ host: 'localhost', port: 65536 }));
});

test('默认关闭；启用后注入两种提示词，限制字数、去重并容忍后端离线', async t => {
    const config = { enabled: true, budget: 2, source: 'memory' };
    globalThis.localStorage = { getItem: () => JSON.stringify(config) };
    t.after(() => { delete globalThis.localStorage; });
    const disabled = await import('../frontend/rag.js');
    const enabled = await import('../frontend/rag.js?enabled');
    const fetch = t.mock.method(globalThis, 'fetch', async (_, options) => {
        assert.deepEqual(JSON.parse(options.body), { query: '问题', source: 'memory' });
        return Response.json({ items: [{ text: '资料多余' }] });
    });
    const chat = [{ role: 'user', content: '问题' }];
    await disabled.injectRecall({ chat }, {});
    assert.equal(fetch.mock.callCount(), 0);
    await enabled.injectRecall({ chat }, {});
    await enabled.injectRecall({ chat }, {});
    assert.equal(chat.length, 2);
    assert.equal(chat[0].role, 'system');
    assert.match(chat[0].content, /\n资料\n/);
    const data = { prompt: '原文', dryRun: true };
    await enabled.injectRecall(data, {}, '问题');
    assert.equal(data.prompt, chat[0].content + '原文');
    assert.equal(fetch.mock.callCount(), 2);
    fetch.mock.mockImplementation(() => { throw new Error('离线'); });
    const original = { prompt: '原文', dryRun: true };
    const report = t.mock.fn();
    await enabled.injectRecall(original, {}, '问题', report);
    assert.equal(report.mock.callCount(), 1);
    assert.equal(original.prompt, '原文');
});
