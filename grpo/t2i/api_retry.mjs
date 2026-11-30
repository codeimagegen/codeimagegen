// 429s are retried up to maxAttempts. Anything else only when the caller marks it transient (isTransient, at most
// transientAttempts times, waiting transientWaitMs doubling up to transientMaxWaitMs): an ambiguous failure may have been
// billed, so by default it is never re-sent.
import { APIConnectionError } from 'openai';

// The failures worth re-sending: dropped connections and timeouts (APIConnectionTimeoutError is an APIConnectionError),
// 408 and 5xx. Anything without a status that is not a connection error (a bug, an unreadable reply) is not one.
export const isTransientApiError = e => e instanceof APIConnectionError || e.status === 408 || e.status >= 500;
export async function withRateLimitRetry(call, {
  maxAttempts = 10,
  sleep = ms => new Promise(r => setTimeout(r, ms)),
  onRateLimit = async () => {},
  transientAttempts = 0,
  isTransient = () => false,
  onTransient = async () => {},
  transientWaitMs = 2000,
  transientMaxWaitMs = 30000,
} = {}) {
  for (let limited = 0, transient = 0; ;) {
    try {
      return await call();
    } catch (error) {
      if (error.status === 429) {
        await onRateLimit(error, ++limited);
        if (limited === maxAttempts) throw error;
        await sleep(Math.min(30000, 1000 * 2 ** (limited - 1)));
      } else if (transient < transientAttempts && isTransient(error)) {
        await onTransient(error, ++transient);
        await sleep(Math.min(transientMaxWaitMs, transientWaitMs * 2 ** (transient - 1)));
      } else {
        throw error;
      }
    }
  }
}
