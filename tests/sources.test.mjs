import test from 'node:test';
import assert from 'node:assert/strict';
import { collectSources, splitSources, editSource } from '../frontend/sources.js';

const context = {
    chatId: 'a', name1: '小明', name2: '小白', characterId: 0,
    characters: [{ name: '小白', description: '{{char}}来自南方。' }],
    chat: [{ mes: '你好', is_user: true }, { mes: '收到' }, { mes: '收到' }],
};
const entries = [{ world: '地图', uid: 0, comment: '港口', content: '南边有海。' }];
const sources = collectSources(context, entries, '未发送');

test('合并提示词保留换行和未知部分，世界书 UID 可以为 0', () => {
    const text = '前缀\n南边有海。\r\n小白来自南方。\n小明: 你好\n';
    const parts = splitSources(text, sources);
    assert.equal(parts.map(p => p.text).join(''), text);
    assert.deepEqual(parts.map(p => p.target?.kind), [undefined, 'world', 'card', undefined, 'chat']);
    assert.match(parts[1].label, /地图.*港口.*#0/);
});

test('重复消息和跨来源同文都没有编辑按钮', () => {
    const [duplicate] = splitSources('收到', sources);
    assert.match(duplicate.label, /来源不唯一.*#1.*#2/);
    assert.equal(duplicate.target, undefined);
    const mixed = collectSources(context, entries, '南边有海。');
    assert.equal(splitSources('南边有海。', mixed)[0].target, undefined);
});

test('短文本不会误匹配句子中的单词', () => {
    assert.equal(splitSources('未发送的草稿', sources)[0].label, '来源未识别');
    assert.equal(splitSources(' 未发送 ', sources)[0].target.kind, 'input');
});

test('切换聊天或替换消息后拒绝跳转', async () => {
    globalThis.SillyTavern = { getContext: () => ({ ...context, chat: [] }) };
    const [part] = splitSources('你好', sources);
    await assert.rejects(editSource(part, 'b'), /来源已变化/);
    await assert.rejects(editSource(part, 'a'), /来源已变化/);
});

test('输入和聊天消息的编辑操作会聚焦到正确的文本框', async () => {
    globalThis.SillyTavern = { getContext: () => context };
    const focused = [];
    const field = name => ({ value: '未发送', getClientRects: () => [1], scrollIntoView() {}, focus: () => focused.push(name) });
    const row = '#chat .mes[mesid="0"]';
    const elements = {
        '#send_textarea': field('input'),
        [row]: {},
        [row + ' .mes_edit']: { click() { elements[row + ' .edit_textarea'] = field('chat'); } },
    };
    globalThis.document = { querySelector: selector => elements[selector] };
    await editSource(splitSources('未发送', sources)[0], 'a');
    await editSource(splitSources('你好', sources)[0], 'a');
    assert.deepEqual(focused, ['input', 'chat']);
});
