const extensions = ['.txt', '.md', '.pdf', '.docx', '.ppt', '.pptx', '.jpg', '.jpeg', '.png'];
const groups = { bank: 'SillyTavern 资料库', documents: '后端文档目录', local: '本机文件' };

export const filePickerHtml = Object.entries(groups).map(([key, label]) => `
    <details class="ci-files" id="ci-${key}">
        <summary>${label} · <span id="ci-${key}-count">未选择</span></summary>
        ${key === 'local'
            ? `<input type="file" id="ci-picker" hidden multiple accept="${extensions.join(',')}">
               <button type="button" id="ci-add-files">选择文件</button>`
            : `<button type="button" id="ci-${key}-reload">刷新列表</button>`}
        <button type="button" id="ci-${key}-all">全选</button>
        <button type="button" id="ci-${key}-clear">清空</button>
        <div class="ci-file-list" id="ci-${key}-list"></div>
    </details>`).join('');

export function bankEntries({ getDataBankAttachmentsForSource }) {
    const result = [];
    const seen = new Set();
    for (const [source, label] of [['global', '全局'], ['character', '当前角色'], ['chat', '当前聊天']]) {
        const enabled = new Set(getDataBankAttachmentsForSource(source, false).map(file => file.url));
        for (const { name, url } of getDataBankAttachmentsForSource(source, true)) {
            if (!url || seen.has(url)) continue;
            seen.add(url);
            result.push({ url, source, label: `${label}${enabled.has(url) ? '' : '（已停用）'} · ${name}` });
        }
    }
    return result;
}

async function readBank() {
    const chats = await import('/scripts/chats.js');
    if (!chats.getDataBankAttachmentsForSource) throw new Error('当前 SillyTavern 版本不支持读取资料库');
    return bankEntries(chats);
}

export async function indexForm(options, { bank, documents, local }, getBank = readBank) {
    const body = new FormData();
    body.append('options', JSON.stringify({ ...options, documents: documents.map(item => item.label) }));
    for (const { file } of local) body.append('files', file);
    if (bank.length) {
        const current = await getBank();
        for (const { source, url, label } of bank) {
            if (!current.some(item => item.source === source && item.url === url && item.label === label)) {
                throw new Error('资料库或会话已变化，请刷新资料库后重新选择');
            }
            // 资料库保存的是转换后的文本，显示名称可能仍是 PDF 等原文件名。
            const path = new URL(url, location.origin);
            if (path.origin !== location.origin || !/^\/(?:user\/)?files\/[\w.-]+\.txt$/i.test(path.pathname) || path.search || path.hash) {
                throw new Error('资料库文件地址无效：' + label);
            }
            const response = await fetch(path.pathname, {
                cache: 'no-store', redirect: 'error', mode: 'same-origin', signal: AbortSignal.timeout(600000),
            });
            if (!response.ok) throw new Error('无法读取资料库文件：' + label);
            body.append('attachments', await response.blob(), path.pathname.split('/').pop());
        }
    }
    return body;
}

export function mountFilePicker(find, getDocuments) {
    const entries = { bank: [], documents: [], local: [] };
    const revisions = { bank: 0, documents: 0 };
    const picker = find('picker');
    function count(key) {
        const rows = entries[key];
        find(key + '-count').textContent = rows.length
            ? `已选 ${rows.filter(row => row.checked).length} / ${rows.length}` : '未选择';
    }
    function render(key, message = '') {
        const list = find(key + '-list');
        list.replaceChildren();
        if (!entries[key].length) list.textContent = message;
        for (const row of entries[key]) {
            const label = document.createElement('label');
            const box = document.createElement('input');
            box.type = 'checkbox';
            box.checked = !!row.checked;
            box.onchange = () => { row.checked = box.checked; count(key); };
            label.append(box, row.label);
            list.append(label);
        }
        count(key);
    }
    async function reload(key) {
        const revision = ++revisions[key];
        entries[key] = [];
        render(key, '正在读取…');
        try {
            const rows = key === 'bank' ? await readBank() : (await getDocuments()).files.map(label => ({ label }));
            if (revision !== revisions[key]) return;
            entries[key] = rows;
            render(key, '没有可选文件');
        } catch (error) {
            if (revision === revisions[key]) render(key, '读取失败：' + error.message);
        }
    }
    for (const key of Object.keys(groups)) {
        if (key !== 'local') {
            find(key).ontoggle = () => {
                if (find(key).open && !entries[key].length) return reload(key);
            };
            find(key + '-reload').onclick = () => reload(key);
        }
        find(key + '-all').onclick = () => {
            for (const row of entries[key]) row.checked = true;
            render(key);
        };
        find(key + '-clear').onclick = () => {
            if (key === 'local') entries.local = [];
            for (const row of entries[key]) row.checked = false;
            render(key);
        };
    }
    find('add-files').onclick = () => picker.click();
    picker.onchange = () => {
        const files = Array.from(picker.files);
        picker.value = '';
        const unsupported = files.find(file => !extensions.some(ext => file.name.toLowerCase().endsWith(ext)));
        if (unsupported) {
            find('progress').textContent = '未添加本批文件，不支持的格式：' + unsupported.name;
            return;
        }
        for (const file of files) {
            entries.local.push({ file, label: file.name, checked: true });
        }
        render('local');
    };
    return {
        reset() {
            for (const key of Object.keys(groups)) {
                if (key !== 'local') revisions[key]++;
                entries[key] = [];
                find(key).open = false;
                render(key);
            }
            picker.value = '';
        },
        selection() {
            const selected = {};
            const summary = [];
            for (const [key, label] of Object.entries(groups)) {
                selected[key] = entries[key].filter(row => row.checked);
                if (selected[key].length) summary.push(label + ' ' + selected[key].length + ' 个');
            }
            if (!summary.length) throw new Error('请至少选择一个需要向量化的文件');
            return { selected, summary: summary.join('、') };
        },
    };
}
