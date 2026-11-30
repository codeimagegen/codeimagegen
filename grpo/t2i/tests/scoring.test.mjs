import { test } from 'node:test';
import assert from 'node:assert/strict';
import { validatePrismResponse, prismMessages, combinePrism } from '../scoring.mjs';

test('valid zero and ten are retained; malformed judge outputs never become zero reward', () => {
  assert.equal(validatePrismResponse('{"score":0,"justification":"no subject"}').score, 0);
  assert.equal(validatePrismResponse('```json\n{"score":10,"justification":"accurate",}\n```').score, 10);
  for (const text of ['{}', '{"score":null,"justification":"x"}', '{"score":"8","justification":"x"}',
    '{"score":11,"justification":"x"}', 'server error']) assert.throws(() => validatePrismResponse(text));
});

test('a backslash JSON does not allow is read literally; valid escapes are unchanged', () => {
  const bad = '{\n"justification": "a spelling error (\'On-time Ma\\intenance\' instead of \'On-time Maintenance\')",\n"score": 2\n}';
  assert.throws(() => JSON.parse(bad));
  const r = validatePrismResponse(bad);
  assert.equal(r.score, 2); assert.ok(r.justification.includes('Ma\\intenance'));
  // an escaped backslash next to a stray one: only the stray one is doubled
  assert.equal(validatePrismResponse('{"score":3,"justification":"C:\\\\x and \\q \\"ok\\""}').justification, 'C:\\x and \\q "ok"');
  assert.throws(() => validatePrismResponse('{"score":3,"justification":"\\q" oops}'));
});

test('official rubric formatting preserves image prompt and does not mutate shared templates', () => {
  const templates = { alignment: { style: [{ role: 'system', content: 'help' }, { role: 'user', content: [
    { type: 'text', text: '{{"score": …}}\ntext prompt: {text_prompt}' }] }] } };
  const messages = prismMessages(templates, { category: 'style', prompt: 'Paint {two} ships' }, 'alignment', Buffer.from('image'));
  assert.equal(messages[1].content[0].text, '{"score": …}\ntext prompt: Paint {two} ships');
  assert.equal(messages[1].content[1].image_url.url, 'data:image/png;base64,aW1hZ2U=');
  assert.equal(templates.alignment.style[1].content.length, 1);
});

test('a prompt is inserted verbatim, its own doubled braces and $ patterns included (as str.format)', () => {
  const templates = { alignment: { style: [{ role: 'system', content: 'help' }, { role: 'user', content: [
    { type: 'text', text: '{{"score": …}}\ntext prompt: {text_prompt}' }] }] } };
  for (const prompt of ['a sign reading {{HELLO}}', 'a price tag: $& and $1', 'a {text_prompt} sticker']) {
    const messages = prismMessages(templates, { category: 'style', prompt }, 'alignment', Buffer.from('i'));
    assert.equal(messages[1].content[0].text, `{"score": …}\ntext prompt: ${prompt}`);
  }
});

test('a prompt that is not a non-empty string, or a rubric without the slot, is refused', () => {
  const templates = { alignment: { style: [{ role: 'system', content: 'help' }, { role: 'user', content: [
    { type: 'text', text: 'text prompt: {text_prompt}' }] }] },
    aesthetic: [{ role: 'system', content: 'help' }, { role: 'user', content: [{ type: 'text', text: 'no slot' }] }] };
  const chat = [{ role: 'system', content: 'Write JavaScript' }, { role: 'user', content: 'Paint two ships' }];
  for (const prompt of [chat, '', '  ', undefined]) {
    assert.throws(() => prismMessages(templates, { category: 'style', prompt }, 'alignment', Buffer.from('i')), /non-empty string/);
  }
  assert.throws(() => prismMessages(templates, { category: 'style', prompt: 'Paint two ships' }, 'aesthetic', Buffer.from('i')), /no \{text_prompt\} slot/);
});

test('PRISM combined score averages its two real components and rejects missing values', () => {
  assert.deepEqual(combinePrism(2, 8), { alignment: 2, aesthetic: 8, combined: 5 });
  assert.throws(() => combinePrism(2, null));
});
