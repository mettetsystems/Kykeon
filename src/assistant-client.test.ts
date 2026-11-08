import { afterEach, expect, it, vi } from 'vitest';
import { academicLink, assistantRequest } from './assistant-client';
afterEach(() => vi.unstubAllGlobals());
it('links only HTTPS arXiv abstracts', () => {
  expect(academicLink('https://arxiv.org/abs/2106.09685')).toBe('https://arxiv.org/abs/2106.09685');
  for (const url of ['javascript:alert(1)', 'https://evil.test/abs/1', 'https://arxiv.org@evil.test/abs/1', 'http://arxiv.org/abs/1']) expect(academicLink(url)).toBeUndefined();
});
it('sends Q&A through same-origin backend with mutation header and abort signal', async () => {
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ answer: 'Hello' }) });
  vi.stubGlobal('fetch', fetcher);
  const signal = new AbortController().signal;
  await assistantRequest('ask', signal, { question: 'Why LoRA?' });
  expect(fetcher).toHaveBeenCalledWith('/api/v1/assistant/ask', expect.objectContaining({ method: 'POST', signal, headers: expect.objectContaining({ 'X-Kykeon-Request': '1' }), body: '{"question":"Why LoRA?"}' }));
});
it('surfaces unavailable backend errors', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 503, json: async () => ({ detail: 'Maya unavailable' }) }));
  await expect(assistantRequest('ask', new AbortController().signal, {})).rejects.toThrow('Maya unavailable');
});
