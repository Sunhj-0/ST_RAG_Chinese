import test from 'node:test';
import assert from 'node:assert/strict';
import { endpoint, visibleFields } from '../frontend/rag.js';
import { bankEntries, indexForm, mountFilePicker } from '../frontend/index-files.js';

test('本机可分批添加和取消勾选，重连后忽略旧后端返回的列表', async t => {
    const nodes = new Map();
    const element = () => ({
        children: [],
        append(...items) { this.children.push(...items); },
        replaceChildren() { this.children = []; },
    });
    const find = key => {
        if (!nodes.has(key)) nodes.set(key, element());
        return nodes.get(key);
    };
    globalThis.document = { createElement: element };
    t.after(() => { delete globalThis.document; });
    const pending = Promise.withResolvers();
    const picker = mountFilePicker(find, () => pending.promise);
    const reading = find('documents-reload').onclick();
    for (const name of ['a.txt', 'b.PDF']) {
        find('picker').files = [new File(['file'], name)];
        find('picker').onchange();
    }
    const first = find('local-list').children[0].children[0];
    first.checked = false;
    first.onchange();
    assert.deepEqual(picker.selection().selected.local.map(row => row.file.name), ['b.PDF']);
    find('picker').files = [new File(['file'], 'invalid.exe')];
    find('picker').onchange();
    assert.match(find('progress').textContent, /不支持/);
    find('picker').files = [new File(['file'], '旧版.ppt')];
    find('picker').onchange();
    assert.match(find('progress').textContent, /不支持.*旧版.ppt/);
    picker.reset();
    pending.resolve({ files: ['a.txt'] });
    await reading;
    find('documents-all').onclick();
    assert.throws(() => picker.selection(), /至少选择/);
});

test('混选资料库、后端子目录、本机文件，按资料库实际文本格式上传', async t => {
    const entries = {
        global: [{ name: '全局.pdf', url: '/user/files/1_1.txt' }],
        character: [{ name: '角色', url: '/files/2_2.txt' }],
        chat: [{ name: '聊天', url: '/files/3_3.txt' }],
    };
    const bank = bankEntries({
        getDataBankAttachmentsForSource: (source, all) => source === 'character' && !all ? [] : entries[source],
    });
    assert.deepEqual(bank.map(item => item.label), ['全局 · 全局.pdf', '当前角色（已停用） · 角色', '当前聊天 · 聊天']);
    globalThis.location = { origin: 'https://tavern.example' };
    t.after(() => { delete globalThis.location; });
    const fetch = t.mock.method(globalThis, 'fetch', async path => {
        assert.equal(path, '/user/files/1_1.txt');
        return new Response('已提取文本');
    });
    const selection = {
        documents: [{ label: '目录/a.txt' }], local: [{ file: new File(['内容'], '本机.txt') }], bank: [bank[0]],
    };
    const body = await indexForm({ collection: 'book' }, selection, () => bank);
    assert.deepEqual(JSON.parse(body.get('options')), { collection: 'book', documents: ['目录/a.txt'] });
    assert.equal(body.get('files').name, '本机.txt');
    assert.equal(body.get('attachments').name, '1_1.txt');
    assert.equal(await body.get('attachments').text(), '已提取文本');
    await assert.rejects(indexForm({}, selection, () => []), /会话已变化/);
    for (const url of ['https://other.example/files/a.txt', '/api/config', '/files/../secret.txt']) {
        bank[0].url = url;
        await assert.rejects(indexForm({}, selection, () => bank), /地址无效/);
    }
    assert.equal(fetch.mock.callCount(), 1);
});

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
    assert.ok(chat[0].content.startsWith('下方语料在原文中有先后顺序，出现位置均已标注，数字较大说明靠后出现。\n'));
    assert.match(chat[0].content, /目标子块在原文中出现的位置约为未知。/);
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
    const settings = { enabled: true, prefix: '开始', suffix: '结束', collection: 'book', lower: 20, upper: 75,
        progressIntro: '顺序说明', progressTemplate: '位置 {progress}' };
    globalThis.localStorage = { getItem: () => JSON.stringify(settings) };
    t.after(() => { delete globalThis.localStorage; });
    const rag = await import('../frontend/rag.js?custom');
    t.mock.method(globalThis, 'fetch', async (_, options) => {
        assert.deepEqual(JSON.parse(options.body), { query: '问题', collection: 'book',
            progress_min: 0.2, progress_max: 0.75 });
        return Response.json({ items: [{ text: '段落', progress: 0.234568 }, { text: '后文', progress: 0.7 }] });
    });
    const chat = [{ role: 'user', content: '问题' }];
    await rag.injectRecall(chat, {});
    assert.equal(chat[0].content, '顺序说明\n开始\n位置 0.23457\n段落\n\n位置 0.70000\n后文\n结束\n');
});

test('检索按时间取最近消息，跳过系统消息，草稿和本次输入仅加入一次', async t => {
    const settings = { enabled: true, collection: 'book', queryMode: 'history', historyCount: 2 };
    globalThis.localStorage = { getItem: () => JSON.stringify(settings) };
    t.after(() => { delete globalThis.localStorage; });
    const rag = await import('../frontend/rag.js?history');
    const queries = [];
    t.mock.method(globalThis, 'fetch', async (_, options) => {
        queries.push(JSON.parse(options.body).query);
        return Response.json({ items: [{ text: '段落', progress: 0.007 }] });
    });
    const chat = [{ role: 'assistant', content: '早先' }, { role: 'user', content: '前问' },
        { role: 'system', content: '隐藏' }, { role: 'assistant', content: [{ text: '前答' }] },
        { role: 'user', content: '当前' }];
    await rag.injectRecall(chat, {});
    assert.ok(chat.at(-2).content.includes('目标子块在原文中出现的位置约为0.00700。\n段落'));
    const context = { chat: [{ is_user: true, mes: '前问' }, { is_user: false, mes: '前答' },
        { is_system: true, is_user: false, mes: '隐藏' }] };
    await rag.injectRecall({ prompt: '', dryRun: true }, context, '草稿');
    await rag.injectRecall({ messages: [{ role: 'user', content: '新问题' }] }, context);
    context.chat.push({ is_user: true, mes: '当前' });
    await rag.injectRecall({ prompt: '' }, context);
    await rag.injectRecall({ prompt: '', dryRun: true }, context, '当前');
    await rag.injectRecall({ prompt: '', dryRun: true }, context, '🌺'.repeat(4096));
    assert.deepEqual(queries, ['前问\n前答\n当前', '前问\n前答\n草稿', '前问\n前答\n新问题',
        '前问\n前答\n当前', '前问\n前答\n当前', '🌺'.repeat(4096)]);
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
    globalThis.location = { hostname: 'localhost' };
    globalThis.localStorage = {
        getItem: () => JSON.stringify(settings),
        setItem: (_, value) => { settings = JSON.parse(value); },
    };
    globalThis.Option = class {
        constructor(text, value) { Object.assign(this, { text, value }); }
    };
    globalThis.confirm = () => answers.shift();
    globalThis.document = { createElement: () => ({
        children: [], append(...children) { this.children.push(...children); }, setAttribute() {},
    }) };
    let preview;
    t.mock.method(globalThis, 'setTimeout', fn => { preview = fn; });
    const firstPreview = Promise.withResolvers();
    t.after(() => {
        delete globalThis.document;
        delete globalThis.localStorage;
        delete globalThis.Option;
        delete globalThis.confirm;
        delete globalThis.location;
    });
    const { mountMenu } = await import('../frontend/rag.js?menu');
    const nodes = {};
    const node = name => nodes[name] ??= {
        value: '', style: {}, parentElement: { firstChild: {}, style: { setProperty() {} } },
        get valueAsNumber() { return Number(this.value); },
        reportValidity() { return true; },
        append() {},
        replaceChildren(...options) { this.options = options; this.value = ''; },
    };
    const form = {
        elements: new Proxy({}, { get: (_, name) => node(name) }),
        querySelector: node,
    };
    const config = { retrieval: { hybrid_mode: 'dense_sparse', dense_index: 'FLAT' }, rerank_available: true };
    const modelSaves = [];
    let failSave = false;
    node('kind').options = [{ value: 'dense_sparse' }, { value: 'dense_bm25' }];
    node('hybrid_mode').options = ['dense_sparse', 'sparse', 'bm25', 'dense_bm25', 'dense'].map(value => ({ value }));
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        const path = new URL(url).pathname;
        if (path.startsWith('/api/model')) {
            modelSaves.push({ path, ...options });
            if (path === '/api/model-keys/shared') config.models.saved_keys.shared = options.method === 'PUT';
            if (path === '/api/models' && failSave) return Response.json({ detail: '模型错误' }, { status: 422 });
            if (path === '/api/models') Object.assign(config.models, JSON.parse(options.body));
            return Response.json(config);
        }
        if (path === '/api/config') return Response.json(config);
        if (path === '/api/collections') return Response.json({ database: 'strag', names, indexes: {} });
        if (path === '/api/documents') return Response.json({ files: ['子目录/书.txt'] });
        if (path === '/api/progress-preview') {
            const body = JSON.parse(options.body);
            if (body.progress_min === 0) return firstPreview.promise;
            assert.equal(body.progress_min, 0.3);
            return Response.json({ left: { text: '🌺'.repeat(101), progress: 0.302 },
                right: { text: '末段', progress: 0.94 } });
        }
        if (options.method === 'POST') {
            assert.equal(path, '/api/index/selected');
            assert.equal(options.headers['X-ST-RAG'], 'index');
            requests.push(JSON.parse(options.body.get('options')));
        }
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
    assert.equal(node('queryMode').value, 'input');
    assert.equal(node('historyCount').value, 4);
    node('queryMode').value = 'history';
    node('queryMode').onchange();
    assert.equal(settings.queryMode, 'history');
    const slow = preview();
    node('lower').value = 30;
    node('lower').oninput();
    await preview();
    firstPreview.resolve(Response.json({ left: null, right: null }));
    await slow;
    const [left, right] = node('#ci-preview').options;
    const [heading, content, toggle] = left.children;
    assert.equal(heading.textContent, '左端 · 30.200%');
    assert.equal(content.textContent, '🌺'.repeat(100) + '…');
    toggle.onclick();
    assert.equal(content.textContent, '🌺'.repeat(101));
    toggle.onclick();
    assert.equal(toggle.textContent, '展开全文');
    assert.equal(right.children.length, 2);
    assert.equal(right.children[1].textContent, '末段');
    node('hybrid_mode').value = 'bm25';
    node('hybrid_mode').onchange();
    assert.equal(settings.collection, 'book');
    node('destination').value = 'book2';
    node('kind').value = 'dense_sparse';
    await node('#ci-index').onclick();
    assert.match(node('#ci-progress').textContent, /至少选择/);
    await node('#ci-documents-reload').onclick();
    node('#ci-documents-all').onclick();
    assert.match(node('#ci-documents-count').textContent, /1 \/ 1/);
    answers.push(true, false);
    await node('#ci-index').onclick();
    assert.equal(requests.length, 0);
    answers.push(true, true);
    await node('#ci-index').onclick();
    assert.deepEqual(requests, [{ collection: 'book2', mode: 'dense_sparse', confirm_update: 'book2',
        documents: ['子目录/书.txt'] }]);
    assert.equal(settings.collection, 'book');
    node('host').oninput();
    assert.equal(node('#ci-documents-count').textContent, '未选择');
    config.models = { embedding_provider: 'api', embedding: 'text-embedding-v4', embedding_available: true,
        rerank_provider: 'api', rerank: 'qwen3-rerank', index_mode: 'dense_bm25' };
    await node('#ci-connect').onclick();
    assert.equal(node('kind').value, 'dense_bm25');
    assert.equal(node('hybrid_mode').value, 'dense_bm25');
    assert.deepEqual(node('hybrid_mode').options.map(o => o.disabled), [true, true, false, false, false]);
    assert.match(node('#ci-providers').textContent, /text-embedding-v4.*保存新的检索参数/);
    assert.match(node('#ci-model').textContent, /qwen3-rerank/);
    config.models.embedding_provider = 'dashscope';
    await node('#ci-connect').onclick();
    assert.equal(node('kind').options[0].disabled, false);
    assert.equal(node('hybrid_mode').value, 'dense_sparse');
    config.models.saved_keys = { shared: false, embedding: false, rerank: false };
    node('key_scope').value = 'shared';
    location.hostname = '192.168.0.8';
    await node('#ci-connect').onclick();
    assert.equal(node('#ci-model-settings').hidden, true);
    location.hostname = 'localhost';
    await node('#ci-connect').onclick();
    assert.equal(node('#ci-model-settings').hidden, false);
    await node('#ci-documents-reload').onclick();
    node('#ci-documents-all').onclick();
    node('#ci-aliyun').onclick();
    node('rerank_model').value = 'invalid name';
    node('model_secret').value = 'mock-password';
    await node('#ci-save-models').onclick();
    assert.equal(modelSaves.length, 0);
    node('#ci-aliyun').onclick();
    node('model_secret').value = 'mock-password';
    await node('#ci-save-models').onclick();
    assert.equal(node('model_secret').value, '');
    assert.equal(modelSaves[0].body, 'mock-password');
    assert.equal(modelSaves[0].headers['X-ST-RAG'], 'models');
    assert.equal(modelSaves[0].headers['Content-Type'], 'text/plain');
    assert.equal(JSON.parse(modelSaves[1].body).embedding_model, 'text-embedding-v4');
    assert.equal(modelSaves[1].body.includes('mock-password'), false);
    assert.equal(JSON.stringify(settings).includes('mock-password'), false);
    assert.match(node('model_secret').placeholder, /已保存/);
    assert.match(node('#ci-documents-count').textContent, /1 \/ 1/);
    assert.equal(node('kind').options[0].disabled, true);
    node('model_secret').value = 'replacement';
    failSave = true;
    await node('#ci-save-models').onclick();
    assert.match(node('#ci-model-result').textContent, /密钥已保存.*模型错误/);
    assert.equal(node('model_secret').value, '');
    failSave = false;
    config.models.shared_key_allowed = false;
    await node('#ci-connect').onclick();
    assert.equal(node('model_secret').disabled, true);
    assert.equal(node('#ci-remove-key').disabled, false);
    node('key_scope').value = 'embedding';
    node('key_scope').onchange();
    assert.equal(node('model_secret').disabled, false);
    node('key_scope').value = 'shared';
    node('key_scope').onchange();
    answers.push(true);
    await node('#ci-remove-key').onclick();
    assert.equal(modelSaves.at(-1).method, 'DELETE');
    assert.equal(node('#ci-remove-key').disabled, true);
    node('model_secret').value = 'pending';
    node('host').oninput();
    assert.equal(node('model_secret').value, '');
    assert.equal(node('#ci-model-settings').hidden, true);
});
