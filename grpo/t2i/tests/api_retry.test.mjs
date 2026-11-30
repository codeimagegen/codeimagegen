import test from 'node:test';
import assert from 'node:assert/strict';
import { APIConnectionError, APIConnectionTimeoutError } from 'openai';
import { withRateLimitRetry, isTransientApiError } from '../api_retry.mjs';

const fail = (message, status) => Object.assign(new Error(message), { status });
const noSleep = async () => {};

test('retries explicit 429 and returns successful response', async () => {
  let n = 0, logged = 0;
  const v = await withRateLimitRetry(async () => {
    if (++n < 3) throw fail('rate', 429);
    return 7;
  }, { sleep: noSleep, onRateLimit: async () => logged++ });
  assert.equal(v, 7);
  assert.equal(n, 3);
  assert.equal(logged, 2);
});

test('does not retry ambiguous network errors or authentication failures', async () => {
  for (const status of [undefined, 401, 500]) {
    let n = 0;
    await assert.rejects(withRateLimitRetry(async () => { n++; throw fail('failure', status); }, { sleep: noSleep }));
    assert.equal(n, 1);
  }
});

test('stops when retry budget is exhausted', async () => {
  let n = 0;
  await assert.rejects(withRateLimitRetry(async () => { n++; throw fail('rate', 429); }, { maxAttempts: 2, sleep: noSleep }));
  assert.equal(n, 2);
});

test('retries a transient error only when the caller allows it, within its budget', async () => {
  const transient = e => e.status >= 500;
  let n = 0, logged = 0;
  const v = await withRateLimitRetry(async () => {
    if (++n < 3) throw fail('bad gateway', 502);
    return 7;
  }, { sleep: noSleep, transientAttempts: 3, isTransient: transient, onTransient: async () => logged++ });
  assert.equal(v, 7);
  assert.equal(n, 3);
  assert.equal(logged, 2);

  n = 0;
  await assert.rejects(withRateLimitRetry(async () => { n++; throw fail('bad gateway', 502); },
    { sleep: noSleep, transientAttempts: 2, isTransient: transient }));
  assert.equal(n, 3);

  n = 0;
  await assert.rejects(withRateLimitRetry(async () => { n++; throw fail('bad request', 400); },
    { sleep: noSleep, transientAttempts: 3, isTransient: transient }));
  assert.equal(n, 1);
});

test('isTransientApiError: connection errors, timeouts, 408 and 5xx', () => {
  for (const e of [new APIConnectionError({ message: 'reset' }), new APIConnectionTimeoutError(), fail('t', 408), fail('s', 500), fail('s', 503)]) {
    assert.equal(isTransientApiError(e), true, e.message);
  }
});

test('isTransientApiError: not a status-less bug, an unreadable reply, 4xx or 429', () => {
  for (const e of [new TypeError('x is undefined'), new SyntaxError('Unexpected token'), fail('b', 400), fail('a', 401), fail('r', 429)]) {
    assert.equal(isTransientApiError(e), false, e.message);
  }
});
