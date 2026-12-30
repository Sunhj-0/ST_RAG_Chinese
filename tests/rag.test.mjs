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

async function menuFixture(t, initial = { collection: 'missing', enabled: true }) {
    let settings = initial;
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
    t.after(() => {
        delete globalThis.document;
        delete globalThis.localStorage;
        delete globalThis.Option;
        delete globalThis.confirm;
        delete globalThis.location;
    });
    const { mountMenu, refreshHistory, getConnection } = await import('../frontend/rag.js?menu=' + encodeURIComponent(t.name));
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
    node('kind').options = [{ value: 'dense_sparse' }, { value: 'dense_bm25' }];
    node('hybrid_mode').options = ['dense_sparse', 'sparse', 'bm25', 'dense_bm25', 'dense'].map(value => ({ value }));
    node('memory_hybrid_mode').options = structuredClone(node('hybrid_mode').options);
    node('key_scope').options = ['shared', 'embedding', 'rerank'].map(value => ({ value }));
    node('key_scope').value = 'shared';
    return { node, answers, refreshHistory, getConnection, get settings() { return settings; }, preview: () => preview(),
        connect: mountMenu(form, () => {}, () => {}) };
}

test('双份最近消息预览仅在本地显示，按整段 100 个字符折叠并随记录和聊天更新', async t => {
    const text = '🌷'.repeat(120);
    const context = { chatId: '甲', chat: [
        { is_user: false, mes: '开场' }, { is_user: true, name: '我', mes: '早' },
        { is_system: true, mes: '忽略' }, { is_user: false, name: '她', mes: text },
        { is_user: true, mes: '本轮' },
    ] };
    globalThis.SillyTavern = { getContext: () => context };
    t.after(() => { delete globalThis.SillyTavern; });
    const fetch = t.mock.method(globalThis, 'fetch', () => assert.fail('预览不应发起请求'));
    const menu = await menuFixture(t, { memory: { search: { ef: 321 } } });
    const { node } = menu;
    assert.equal(menu.getConnection().memory.search.ef, 321);
    assert.equal(node('memory_candidate_m').value, 5);
    assert.equal(node('#ci-history').hidden, true);
    const [, content, toggle] = node('#ci-memory_history').options[0].children;
    assert.equal(content.textContent, '我：早\n她：' + '🌷'.repeat(94) + '…');
    toggle.onclick();
    assert.equal(content.textContent, '我：早\n她：' + text);
    toggle.onclick();
    assert.equal(toggle.textContent, '展开全文');
    node('queryMode').value = 'history';
    node('queryMode').onchange();
    assert.equal(node('#ci-history').hidden, false);
    assert.match(node('#ci-history').options[0].children[1].textContent, /^助手：开场/);
    node('historyCount').value = 1;
    node('historyCount').onchange();
    context.chat[3].mes = '<修改>';
    menu.refreshHistory();
    assert.equal(node('#ci-history').options[0].children[1].textContent, '她：<修改>');
    assert.equal(node('#ci-memory_history').options[0].children[1].textContent, '我：早\n她：<修改>');
    node('memory_queryMode').value = 'input';
    node('memory_queryMode').onchange();
    assert.equal(node('#ci-memory_history').hidden, true);
    context.chatId = '乙';
    context.chat = [];
    menu.refreshHistory();
    assert.match(node('#ci-history').options[0].children[1].textContent, /暂无/);
    assert.equal(menu.settings.queryMode, 'history');
    assert.equal(menu.settings.memory.queryMode, 'input');
    assert.equal(fetch.mock.callCount(), 0);
});

test('展开集合栏重新读取实际列表，切换模式不换集合，同名写入需确认', async t => {
    const menu = await menuFixture(t);
    const { node, answers, preview } = menu;
    const firstPreview = Promise.withResolvers();
    let names = ['book'];
    const requests = [];
    const config = { retrieval: { hybrid_mode: 'dense_sparse', dense_index: 'FLAT' }, rerank_available: true };
    const modelSaves = [];
    let failSave = false;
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
    await menu.connect();
    assert.equal(menu.settings.collection, '');
    assert.equal(menu.settings.enabled, false);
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
    assert.equal(menu.settings.queryMode, 'history');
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
    assert.equal(menu.settings.collection, 'book');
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
    assert.equal(menu.settings.collection, 'book');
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
    assert.equal(JSON.stringify(menu.settings).includes('mock-password'), false);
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

function modelConfig() {
    return {
        retrieval: { hybrid_mode: 'dense_sparse', dense_index: 'FLAT', retrieval_k: 8,
            dense_k: 0, sparse_k: 0, candidate_m: 3, dense_weight: 0.5, sparse_weight: 0.5,
            ef: 100, sparse_drop_ratio: 0, rerank_enabled: false },
        models: {
            embedding_provider: 'api', embedding_model: 'default-model', embedding_dimensions: 1024,
            embedding_service: 'default', embedding_available: true, index_mode: 'dense_bm25',
            rerank_provider: 'api', rerank_model: 'qwen3-rerank', shared_key_allowed: true,
            saved_keys: { shared: true, embedding: false, rerank: false },
            embedding_services: { default: { host: 'main.test' }, second: { host: 'second.test', saved_key: false } },
        },
    };
}

test('聊天单独同步窗口外消息，设置和集合与资料隔离，复制同名，切换存储暂停记忆', async t => {
    const context = { chatId: '甲', chat: [
        { is_user: false, mes: '开场' }, { is_system: true, mes: '隐藏' }, { is_user: true, mes: '旧问' },
        { is_user: false, mes: '旧答' }, { is_user: true, mes: '近问' }, { is_user: false, mes: '近答' },
        { is_user: true, mes: '本轮' },
    ] };
    const original = structuredClone(context);
    globalThis.SillyTavern = { getContext: () => context };
    t.after(() => { delete globalThis.SillyTavern; });
    const config = { ...modelConfig(), storage_types: ['milvus', 'sqlite'], chat_memory: true, rerank_available: true };
    const menu = await menuFixture(t, { storage: 'sqlite', collection: 'book' });
    const { node, answers } = menu;
    const requests = [];
    const details = { book: { mode: 'dense_bm25' }, chat_abc: { kind: 'chat', mode: 'dense_bm25' } };
    t.mock.method(globalThis, 'fetch', async (address, options) => {
        const path = new URL(address).pathname;
        if (options.method !== 'GET') requests.push({ path, body: JSON.parse(options.body), headers: options.headers });
        if (path === '/api/config') return Response.json(config);
        if (path === '/api/storage') return Response.json({ milvus: true });
        if (path === '/api/collections') return Response.json({
            database: 'strag', names: Object.keys(details), details, indexes: {},
        });
        if (path === '/api/chat-memory') return Response.json({ collection: 'chat_abc', chunks: 2, updated: 2, items: [] });
        return Response.json({ state: 'idle' });
    });
    await menu.connect();
    assert.deepEqual(node('collection').options.map(o => o.value), ['book']);
    assert.deepEqual(node('memory_collection').options.map(o => o.value), ['chat_abc']);
    assert.equal(node('memory_enabled').checked, false);
    assert.equal(node('memory_keep').value, 10);
    assert.equal(node('memory_historyCount').value, 2);
    assert.equal(node('memory_chunk_size').value, 1);
    assert.equal(node('memory_overlap').value, 0);
    assert.equal(node('memory_budget').value, 2400);
    const sparseOption = node('memory_hybrid_mode').options.find(o => o.value === 'dense_sparse');
    assert.equal(sparseOption.disabled, true);
    config.models.embedding_provider = 'local';
    config.models.index_mode = 'dense_sparse';
    await menu.connect();
    assert.equal(sparseOption.disabled, false);
    assert.equal(node('memory_hybrid_mode').value, 'dense_bm25');
    node('memory_enabled').checked = true;
    node('memory_enabled').onchange();
    function change(key, value) {
        node(key).value = value;
        return node(key).onchange();
    }
    change('memory_keep', 2);
    change('memory_candidate_m', 12);
    change('memory_retrieval_k', 9);
    assert.equal(node('memory_retrieval_k').value, 12);
    change('memory_budget', 123);
    change('memory_hybrid_mode', 'bm25');
    node('memory_rerank_enabled').checked = true;
    node('memory_rerank_enabled').onchange();
    assert.equal(menu.settings.memory.search.rerank_enabled, true);
    assert.equal(menu.settings.memory.search.hybrid_mode, 'bm25');
    assert.equal(menu.settings.memory.search.candidate_m, 12);
    assert.equal(menu.settings.memory.budget, 123);
    assert.equal(menu.settings.budget, 2400);
    assert.equal(node('hybrid_mode').value, 'dense_bm25');
    assert.equal(node('rerank_enabled').checked, false);
    assert.equal(menu.settings.memory.enabled, true);
    assert.equal(menu.settings.enabled, false);
    node('#ci-picker').files = [new File(['文件'], 'book.txt')];
    node('#ci-picker').onchange();
    change('indexSource', 'chat');
    assert.equal(node('#ci-file-inputs').hidden, true);
    assert.equal(node('#ci-chat-inputs').hidden, false);
    change('memory_chunk_size', 2);
    change('memory_overlap', 2);
    assert.equal(node('memory_overlap').value, 0);
    change('memory_overlap', 1);
    change('memory_chunk_size', 1);
    assert.equal(node('memory_chunk_size').value, 2);
    answers.push(false, true);
    await node('#ci-index').onclick();
    assert.equal(requests.length, 0);
    await node('#ci-index').onclick();
    assert.equal(requests.length, 1);
    const { path, body, headers } = requests[0];
    assert.equal(path, '/api/chat-memory');
    assert.equal(headers['X-ST-RAG'], 'index');
    assert.equal(body.action, 'sync');
    assert.equal(body.storage, 'sqlite');
    assert.equal(body.chunk_size, 2);
    assert.equal(body.overlap, 1);
    assert.equal(body.search.hybrid_mode, 'bm25');
    assert.deepEqual(body.messages.map(m => m.floor), [0, 2, 3]);
    assert.equal(body.query, undefined);
    assert.doesNotMatch(JSON.stringify(menu.settings), /开场|旧问|本轮/);
    assert.deepEqual(context, original);
    assert.match(node('#ci-memory-status').textContent, /上次同步 2 块/);
    assert.match(node('memory_collection').options[0].text, /^【当前聊天】/);
    change('indexSource', 'files');
    assert.equal(node('#ci-file-inputs').hidden, false);
    node('destination').value = 'chat_abc';
    await node('#ci-index').onclick();
    assert.match(node('#ci-progress').textContent, /聊天集合不接受文档/);
    change('memory_collection', 'chat_abc');
    answers.push(true);
    await node('#ci-memory-copy').onclick();
    assert.deepEqual(requests[1].body, { storage: 'sqlite', collection: 'chat_abc', target: 'chat_abc', confirm: 'chat_abc' });
    assert.equal(menu.settings.collection, 'book');
    await change('storage', 'milvus');
    assert.equal(menu.settings.memory.enabled, false);
    assert.equal(node('memory_enabled').checked, false);
    assert.equal(menu.settings.memory.keep, 2);
});

test('选择集合只改变有效模式，手动测试直接可用，更新沿用目标索引和向量配置', async t => {
    const { node, answers, connect } = await menuFixture(t);
    const config = modelConfig();
    const local = { provider: 'local', model: 'BAAI/bge-m3', dimensions: 1024, available: true };
    const remote = { provider: 'api', model: 'remote-model', service_id: 'second', host: 'second.test',
        dimensions: 2048, available: true };
    const details = {
        local: { metadata: 'legacy_local', mode: 'dense_sparse', embedding: local },
        api: { metadata: 'v2', mode: 'dense_bm25', embedding: remote },
        legacy: { metadata: 'unmarked', error: '请确认原模型', mode: 'dense_sparse' },
    };
    const writes = [];
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        const { pathname } = new URL(url);
        if (options.method !== 'GET') writes.push({ pathname, ...options });
        if (pathname === '/api/config') {
            if (options.method === 'PUT') config.retrieval = JSON.parse(options.body);
            return Response.json(config);
        }
        if (pathname === '/api/collections') return Response.json({
            database: 'strag', names: Object.keys(details), indexes: { local: 'HNSW', api: 'FLAT' }, details,
        });
        if (pathname === '/api/recall') return Response.json({ items: [{ source: 'api', text: '命中' }] });
        if (pathname === '/api/documents') return Response.json({ files: ['书.txt'] });
        if (pathname === '/api/collections/legacy/metadata') details.legacy = { ...details.local, metadata: 'v2' };
        return Response.json({ state: 'idle', message: '' });
    });
    await connect();
    const choose = name => {
        node('collection').value = name;
        node('collection').onchange();
    };
    choose('local');
    assert.equal(node('hybrid_mode').value, 'dense_sparse');
    assert.match(node('#ci-description').textContent, /BAAI\/bge-m3.*HNSW/);
    assert.deepEqual(node('hybrid_mode').options.map(o => o.disabled), [false, false, true, true, false]);
    choose('api');
    assert.equal(node('hybrid_mode').value, 'dense_bm25');
    assert.match(node('#ci-description').textContent, /second.test.*remote-model.*2048 维.*密钥已配置/);
    assert.match(node('#ci-description').textContent, /发送.*\n.*自动切换/);
    assert.equal(writes.length, 0);
    node('query').value = '查询';
    await node('#ci-test').onclick();
    assert.match(node('#ci-result').textContent, /命中/);
    assert.deepEqual(JSON.parse(writes.pop().body), { query: '查询', collection: 'api' });
    node('hybrid_mode').value = 'bm25';
    node('hybrid_mode').onchange();
    assert.match(node('#ci-description').textContent, /把查询发送[\s\S]*尚未保存/);
    await node('#ci-save').onclick();
    assert.equal(JSON.parse(writes.pop().body).hybrid_mode, 'bm25');
    assert.match(node('#ci-description').textContent, /不调用向量模型/);
    assert.doesNotMatch(node('#ci-description').textContent, /把查询发送/);
    choose('local');
    assert.equal(node('hybrid_mode').value, 'dense_sparse');
    choose('api');
    assert.equal(node('hybrid_mode').value, 'bm25');
    node('destination').value = 'local';
    node('destination').oninput();
    assert.ok(node('dense_index').parentElement.hidden);
    assert.match(node('#ci-destination-info').textContent, /BAAI\/bge-m3.*HNSW/);
    await node('#ci-documents-reload').onclick();
    node('#ci-documents-all').onclick();
    answers.push(true, true);
    await node('#ci-index').onclick();
    assert.equal(JSON.parse(writes.shift().body).dense_index, 'FLAT');
    assert.deepEqual(JSON.parse(writes.shift().body.get('options')), {
        collection: 'local', confirm_update: 'local', mode: 'dense_sparse', documents: ['书.txt'],
    });
    choose('legacy');
    assert.equal(node('#ci-metadata').hidden, false);
    answers.push(false, true);
    await node('#ci-metadata').onclick();
    assert.equal(writes.length, 0);
    await node('#ci-metadata').onclick();
    assert.equal(writes[0].pathname, '/api/collections/legacy/metadata');
    assert.equal(writes[0].method, 'PUT');
    assert.equal(writes[0].headers['X-ST-RAG'], 'models');
    assert.deepEqual(JSON.parse(writes[0].body), { confirm: 'legacy' });
    assert.equal(node('#ci-metadata').hidden, true);
});

test('切换向量服务清空未提交的密钥，专用密钥可独立管理', async t => {
    const menu = await menuFixture(t);
    const { node, answers, connect } = menu;
    const config = modelConfig();
    const writes = [];
    t.mock.method(globalThis, 'fetch', async (url, options) => {
        const { pathname, search } = new URL(url);
        if (options.method !== 'GET') writes.push({ pathname, search, ...options });
        if (pathname === '/api/collections') return Response.json({ database: 'strag', names: [], indexes: {} });
        if (pathname === '/api/index') return Response.json({ state: 'idle', message: '' });
        if (pathname === '/api/model-keys/embedding') config.models.embedding_services.second.saved_key = options.method === 'PUT';
        return Response.json(config);
    });
    await connect();
    assert.equal(node('#ci-service').hidden, false);
    node('model_secret').value = 'old-key';
    node('embedding_service').value = 'second';
    node('embedding_service').onchange();
    assert.equal(node('model_secret').value, '');
    assert.equal(node('key_scope').value, 'embedding');
    assert.ok(node('key_scope').options[0].disabled);
    assert.match(node('#ci-model-hosts').textContent, /second.test/);
    node('model_secret').value = 'second-key';
    await node('#ci-save-key').onclick();
    assert.equal(writes.length, 1);
    assert.equal(writes[0].pathname + writes[0].search, '/api/model-keys/embedding?service=second');
    assert.equal(writes[0].body, 'second-key');
    assert.equal(node('#ci-remove-key').disabled, false);
    assert.ok(!JSON.stringify(menu.settings).includes('second-key'));
    answers.push(true);
    await node('#ci-remove-key').onclick();
    assert.equal(writes[1].search, '?service=second');
    assert.equal(writes[1].method, 'DELETE');
    assert.equal(node('#ci-remove-key').disabled, true);
    node('#ci-aliyun').onclick();
    await node('#ci-save-models').onclick();
    assert.equal(JSON.parse(writes[2].body).embedding_service, 'second');
});

test('Milvus 断连时停用召回，同名 SQLite 集合不自动接管，恢复后分别记住选择', async t => {
    const menu = await menuFixture(t);
    const { node } = menu;
    let online = false;
    const requests = [];
    t.mock.method(globalThis, 'fetch', async (address, options) => {
        const url = new URL(address);
        if (url.pathname === '/api/config') return Response.json({
            ...modelConfig(), storage_types: ['milvus', 'sqlite'],
        });
        if (url.pathname === '/api/storage') return Response.json({ milvus: online });
        if (url.pathname === '/api/collections') {
            const storage = url.searchParams.get('storage');
            assert.ok(storage === 'sqlite' || (storage === 'milvus' && online));
            return Response.json({ database: storage, names: ['book', 'other'], indexes: {} });
        }
        if (url.pathname === '/api/recall') {
            requests.push(JSON.parse(options.body));
            return Response.json({ items: [] });
        }
        return Response.json({ state: 'idle' });
    });
    await menu.connect();
    assert.equal(node('storage').value, 'sqlite');
    assert.ok(node('#ci-milvus').disabled);
    assert.equal(menu.settings.enabled, false);
    const select = name => {
        node('collection').value = name;
        node('collection').onchange();
    };
    const switchTo = async value => {
        node('storage').value = value;
        await node('storage').onchange();
    };
    select('other');
    node('query').value = '湖边';
    await node('#ci-test').onclick();
    assert.equal(requests[0].storage, 'sqlite');
    await switchTo('milvus');
    assert.equal(menu.settings.storage, 'sqlite');
    online = true;
    await node('#ci-collections').onclick();
    assert.ok(!node('#ci-milvus').disabled);
    await switchTo('milvus');
    select('book');
    await switchTo('sqlite');
    assert.equal(menu.settings.collection, 'other');
    await switchTo('milvus');
    assert.equal(menu.settings.collection, 'book');
    node('enabled').checked = true;
    await node('enabled').onchange();
    online = false;
    await node('#ci-collections').onclick();
    assert.equal(menu.settings.storage, 'sqlite');
    assert.equal(menu.settings.collection, '');
    assert.equal(menu.settings.enabled, false);
    assert.ok(node('#ci-milvus').disabled);
    assert.ok(node('#ci-copy-collection').hidden);
});
