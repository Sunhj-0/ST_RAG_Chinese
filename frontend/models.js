export const modelPanel = `
    <details id="ci-model-settings" hidden>
        <summary>新集合默认模型、重排与 API 密钥</summary>
        <small>检索和更新已有集合时自动使用该集合的向量模型。重排设置供所有集合使用。</small>
        <label id="ci-service" hidden>向量 API 服务<select name="embedding_service"></select></label>
        <small id="ci-model-hosts"></small>
        <button type="button" id="ci-aliyun">应用阿里云预设</button>
        <div class="ci-grid">
            <label>向量化<select name="embedding_provider">
                <option value="local">本地 BGE-M3</option>
                <option value="api">API · 兼容接口</option>
                <option value="dashscope">API · DashScope 原生</option>
            </select></label>
            <label>重排模型<select name="rerank_provider">
                <option value="local">本地 CrossEncoder</option>
                <option value="api">API · 兼容接口</option>
            </select></label>
            <label>向量 API 模型<input name="embedding_model" maxlength="160" required></label>
            <label>重排 API 模型<input name="rerank_model" maxlength="160" required></label>
            <label>向量维度<input type="number" name="embedding_dimensions" min="2" max="32768" required></label>
            <label>密钥用途<select name="key_scope">
                <option value="shared">向量与重排共用</option>
                <option value="embedding">仅向量化</option>
                <option value="rerank">仅重排</option>
            </select></label>
        </div>
        <label>API 密钥<input name="model_secret" type="password" autocomplete="new-password"
            maxlength="2048" spellcheck="false" placeholder="留空保留现有密钥"></label>
        <small id="ci-key-status"></small>
        <button type="button" id="ci-save-models">保存模型与密钥</button>
        <div class="ci-grid">
            <button type="button" id="ci-save-key">仅保存密钥</button>
            <button type="button" id="ci-remove-key">清除所选密钥</button>
        </div>
        <small>密钥保存在本机后端。仅默认向量服务与重排服务同源时可共用密钥，专用密钥优先。新服务地址由后端管理员配置。重排开关在检索设置中。</small>
        <output id="ci-model-result" role="status"></output>
    </details>`;

const providers = ['embedding_provider', 'rerank_provider', 'embedding_model', 'rerank_model', 'embedding_dimensions'];

const localHosts = ['localhost', '127.0.0.1', '[::1]'];

export function mountModels(el, find, api, updateStatus) {
    const panel = find('model-settings');
    const result = find('model-result');
    const save = find('save-models');
    const keyOnly = find('save-key');
    const remove = find('remove-key');
    let models;
    let target;

    function serviceId() {
        return models?.embedding_services ? el.embedding_service.value : 'default';
    }
    function hasSavedKey(scope) {
        return scope === 'embedding' && serviceId() !== 'default'
            ? models.embedding_services[serviceId()]?.saved_key : models?.saved_keys?.[scope];
    }
    function showKey() {
        el.model_secret.value = '';
        const service = models.embedding_services?.[serviceId()];
        find('model-hosts').textContent = `向量 · ${service?.host ?? models.embedding_host}　重排 · ${models.rerank_host}`;
        const custom = serviceId() !== 'default';
        if (custom && el.key_scope.value === 'shared') el.key_scope.value = 'embedding';
        if (el.key_scope.options) el.key_scope.options[0].disabled = custom;
        const separate = el.key_scope.value === 'shared' && models?.shared_key_allowed === false;
        const saved = hasSavedKey(el.key_scope.value);
        remove.disabled = !saved;
        el.model_secret.disabled = separate;
        if (separate) {
            el.model_secret.placeholder = '请切换到专用密钥';
            find('key-status').textContent = '两项服务不同源，请分别保存向量和重排密钥。' + (saved ? '已有共用密钥可清除。' : '');
            return;
        }
        el.model_secret.placeholder = saved ? '••••••••  已保存，输入新值可替换' : '留空保留当前设置';
        find('key-status').textContent = saved
            ? '所选密钥已保存，无法回读。' : '菜单未保存此项。后端配置或环境变量仍可提供密钥。';
    }
    el.key_scope.onchange = showKey;
    el.embedding_service.onchange = () => {
        el.key_scope.value = 'embedding';
        result.textContent = '';
        showKey();
    };
    find('aliyun').onclick = () => {
        el.embedding_provider.value = el.rerank_provider.value = 'api';
        el.embedding_model.value = 'text-embedding-v4';
        el.embedding_dimensions.value = 1024;
        el.rerank_model.value = 'qwen3-rerank';
        result.textContent = '已填入预设。请核对服务域名，填写密钥后保存。';
    };

    function busy(value) {
        for (const control of [save, keyOnly, el.key_scope, el.embedding_service, find('aliyun')]) {
            control.disabled = value;
        }
    }

    async function submit(clear, onlyKey = false) {
        const current = target;
        if (!current || panel.hidden || save.disabled) return;
        const scope = el.key_scope.value;
        if (clear && (!hasSavedKey(scope) || !confirm('清除所选的后端密钥？已有配置文件和环境变量将继续生效。'))) return;
        if (!clear && !onlyKey && providers.some(name => !el[name].reportValidity())) return;
        const options = clear || onlyKey ? undefined : Object.fromEntries(providers.map(name => [name,
            name === 'embedding_dimensions' ? el[name].valueAsNumber : el[name].value.trim()]));
        if (options && models.embedding_services) options.embedding_service = serviceId();
        if (options && ![options.embedding_model, options.rerank_model].every(name => /^[a-zA-Z0-9_./:@+-]+$/.test(name))) {
            result.textContent = '请填写有效的 API 模型名，不能包含空格。';
            return;
        }
        const secret = el.model_secret.disabled ? '' : el.model_secret.value.trim();
        if (onlyKey && !secret) {
            result.textContent = '请选择可用的密钥用途并输入密钥。';
            return;
        }
        el.model_secret.value = '';
        busy(true);
        remove.disabled = true;
        result.textContent = '正在保存…';
        let info;
        try {
            if (clear || secret) {
                const service = scope === 'embedding' && serviceId() !== 'default' ? '?service=' + encodeURIComponent(serviceId()) : '';
                info = await api('model-keys/' + scope + service, clear ? 'DELETE' : 'PUT', clear ? undefined : secret, current);
                if (target !== current) return;
            }
            if (options) {
                info = await api('models', 'PUT', options, current);
                if (target !== current) return;
            }
            result.textContent = clear ? '已清除所选密钥。' : onlyKey ? '已保存密钥，默认模型保持不变。' : info.models.embedding_available
                ? '已保存。可在下方选择文件入库。' : '已保存。入库前请先配置向量 API 密钥或本地模型。';
        } catch (error) {
            if (target === current) result.textContent = (info ? '密钥已保存，模型设置未确认。' : '') + error.message;
        } finally {
            if (target === current) {
                if (info) models = info.models;
                busy(false);
                showKey();
                if (info) await updateStatus(info);
            }
        }
    }
    save.onclick = () => submit(false);
    keyOnly.onclick = () => submit(false, true);
    remove.onclick = () => submit(true);

    return (info, connection) => {
        models = info;
        target = connection;
        result.textContent = '';
        el.model_secret.value = '';
        const host = connection?.host ?? '';
        panel.hidden = !info?.saved_keys || !localHosts.includes(location.hostname) || !localHosts.includes(
            new URL(host.includes('://') ? host : 'http://' + host).hostname);
        if (panel.hidden) return;
        busy(false);
        for (const name of providers) el[name].value = info[name];
        const services = Object.entries(info.embedding_services ?? {});
        find('service').hidden = services.length < 2;
        el.embedding_service.replaceChildren(...services.map(([id, service]) =>
            new Option(`${id === 'default' ? '默认' : id} · ${service.host}`, id)));
        el.embedding_service.value = info.embedding_service ?? 'default';
        showKey();
    };
}
