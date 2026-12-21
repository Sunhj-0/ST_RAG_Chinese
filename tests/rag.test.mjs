import test from 'node:test';
import assert from 'node:assert/strict';
import { endpoint, visibleFields } from '../frontend/rag.js';

test('校验后端地址和端口', () => {
    assert.equal(endpoint({ host: 'localhost', port: 8001 }), 'http://localhost:8001');
    assert.equal(endpoint({ host: 'https://example.org/', port: 443 }), 'https://example.org');
    for (const host of ['ftp://localhost', 'http://user@localhost', 'localhost:8080', 'localhost/path']) {
        assert.throws(() => endpoint({ host, port: 8001 }));
    }
    assert.throws(() => endpoint({ host: 'localhost', port: 65536 }));
});

test('默认关闭；启用后注入两种提示词，限制字数、去重并容忍后端离线', async t => {
    const config = { host: '192.168.31.61', port: 18001, enabled: true, budget: 2, collection: 'book', source: 'memory' };
    globalThis.localStorage = { getItem: () => JSON.stringify(config) };
    t.after(() => { delete globalThis.localStorage; });
    const disabled = await import('../frontend/rag.js');
    const enabled = await import('../frontend/rag.js?enabled');
    const fetch = t.mock.method(globalThis, 'fetch', async (url, options) => {
        assert.equal(url, 'http://192.168.31.61:18001/api/recall');
        assert.deepEqual(JSON.parse(options.body), { query: '问题', collection: 'book' });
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

test('单路隐藏融合参数，按索引和模型显示高级设置', () => {
    const common = ['retrieval_k', 'candidate_m'];
    assert.deepEqual(visibleFields('bm25', 'HNSW'), common);
    assert.deepEqual(visibleFields('dense', 'FLAT'), common);
    assert.deepEqual(visibleFields('dense', 'IVF_FLAT'), [...common, 'nprobe']);
    assert.deepEqual(visibleFields('sparse', 'HNSW'), [...common, 'sparse_drop_ratio']);
    assert.deepEqual(visibleFields('dense_bm25', 'HNSW'),
        [...common, 'dense_k', 'sparse_k', 'dense_weight', 'sparse_weight', 'ef']);
});

test('自定义提示词和集合进度用于聊天注入', async t => {
    const settings = { enabled: true, prefix: '开始', suffix: '结束', collection: 'book', lower: 20, upper: 75 };
    globalThis.localStorage = { getItem: () => JSON.stringify(settings) };
    t.after(() => { delete globalThis.localStorage; });
    const rag = await import('../frontend/rag.js?custom');
    t.mock.method(globalThis, 'fetch', async (_, options) => {
        assert.deepEqual(JSON.parse(options.body), { query: '问题', collection: 'book',
            progress_min: 0.2, progress_max: 0.75 });
        return Response.json({ items: [{ text: '段落' }] });
    });
    const chat = [{ role: 'user', content: '问题' }];
    await rag.injectRecall(chat, {});
    assert.equal(chat[0].content, '开始\n段落\n结束\n');
});

test('没有明确集合时不发起召回，也不使用旧来源或预设', async t => {
    globalThis.localStorage = { getItem: () => JSON.stringify({ enabled: true, source: 'memory' }) };
    t.after(() => { delete globalThis.localStorage; });
    const rag = await import('../frontend/rag.js?noCollection');
    const fetch = t.mock.method(globalThis, 'fetch', async () => Response.json({ items: [] }));
    await rag.injectRecall([{ role: 'user', content: '问题' }], {});
    assert.equal(fetch.mock.callCount(), 0);
});

test('展开集合栏重新读取实际列表，切换模式不换集合，同名写入需确认', async t => {
    let settings = { collection: 'missing', enabled: true };
    let names = ['book'];
    const requests = [];
    const answers = [];
    globalThis.localStorage = {
        getItem: () => JSON.stringify(settings),
        setItem: (_, value) => { settings = JSON.parse(value); },
    };
    globalThis.Option = class {
        constructor(text, value) { Object.assign(this, { text, value }); }
    };
    globalThis.confirm = () => answers.shift();
    t.after(() => {
        delete globalThis.localStorage;
        delete globalThis.Option;
        delete globalThis.confirm;
    });
    const { mountMenu } = await import('../frontend/rag.js?menu');
    const nodes = {};
    const node = name => nodes[name] ??= {
        value: '', style: {}, parentElement: { firstChild: {}, style: { setProperty() {} } },
        get valueAsNumber() { return Number(this.value); },
        reportValidity() { return true; },
        replaceChildren(...options) { this.options = options; this.value = ''; },
    };
    const form = {
        elements: new Proxy({}, { get: (_, name) => node(name) }),
        querySelector: node,
    };
    const config = { retrieval: { hybrid_mode: 'dense_sparse', dense_index: 'FLAT' }, rerank_available: true };
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        const path = new URL(url).pathname;
        if (path === '/api/config') return Response.json(config);
        if (path === '/api/collections') return Response.json({ database: 'strag', names, indexes: {} });
        if (options.method === 'POST') requests.push(JSON.parse(options.body));
        return Response.json({ state: 'idle', message: '' });
    });
    await mountMenu(form, () => {}, () => {})();
    assert.equal(settings.collection, '');
    assert.equal(settings.enabled, false);
    assert.equal(node('#ci-test').disabled, true);
    names = ['book', 'book2'];
    node('#ci-catalog').open = true;
    await node('#ci-catalog').ontoggle();
    assert.deepEqual(node('collection').options.map(option => option.value), names);
    node('collection').value = 'book';
    node('collection').onchange();
    node('hybrid_mode').value = 'bm25';
    node('hybrid_mode').onchange();
    assert.equal(settings.collection, 'book');
    node('destination').value = 'book2';
    node('kind').value = 'dense_sparse';
    answers.push(true, false);
    await node('#ci-index').onclick();
    assert.equal(requests.length, 0);
    answers.push(true, true);
    await node('#ci-index').onclick();
    assert.deepEqual(requests, [{ collection: 'book2', mode: 'dense_sparse', confirm_update: 'book2' }]);
    assert.equal(settings.collection, 'book');
});
