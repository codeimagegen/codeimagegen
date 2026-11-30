import { createHash } from 'node:crypto';

export const sha256 = data => createHash('sha256').update(data).digest('hex');

export function validatePrismResponse(text) {
  const stripped = String(text).trim().replace(/^```(?:json)?\s*/, '').replace(/\s*```$/, '');
  const body = stripped.replace(/,\s*([}\]])/g, '$1');
  // A backslash JSON does not allow (GPT-4.1 quoting a misspelt "Ma\intenance" from an image) is read as a literal one.
  // Only text that does not parse as it is takes this path, so no reply that parsed before reads differently now.
  let data;
  try { data = JSON.parse(body); }
  catch (error) {
    try { data = JSON.parse(body.replace(/\\(["\\/bfnrtu])|\\/g, (m, ok) => ok ? m : '\\\\')); } catch { throw error; }
  }
  if (!Number.isFinite(data.score) || data.score < 0 || data.score > 10 || typeof data.justification !== 'string') {
    throw new Error('Malformed PRISM judgement: finite score in [0,10] and justification required');
  }
  return data;
}

export function prismMessages(templates, prompt, kind, image) {
  const messages = structuredClone(kind === 'alignment' ? templates.alignment[prompt.category] : templates.aesthetic);
  if (!messages) throw new Error(`Missing official rubric for ${prompt.category}`);
  // A chat-message list here becomes '[object Object],...' and the judge scores without a prompt.
  if (typeof prompt.prompt !== 'string' || !prompt.prompt.trim()) throw new Error('PRISM text prompt must be a non-empty string');
  if (!messages[1].content[0].text.includes('{text_prompt}')) throw new Error(`Rubric has no {text_prompt} slot: ${kind}`);
  // Python str.format interprets doubled literal braces in the upstream rubric. One pass over the template, as format
  // does: unescaping after the substitution also turned a prompt's own "{{" into "{".
  messages[1].content[0].text = messages[1].content[0].text.replace(/\{\{|\}\}|\{text_prompt\}/g,
    m => (m === '{{' ? '{' : m === '}}' ? '}' : prompt.prompt));
  messages[1].content.push({ type: 'image_url', image_url: { url: `data:image/png;base64,${image.toString('base64')}` } });
  return messages;
}

export function combinePrism(alignment, aesthetic) {
  for (const x of [alignment, aesthetic]) {
    if (!Number.isFinite(x) || x < 0 || x > 10) throw new Error('Invalid component judgement');
  }
  return { alignment, aesthetic, combined: (alignment + aesthetic) / 2 };
}
