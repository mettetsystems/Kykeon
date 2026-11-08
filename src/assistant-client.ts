export interface AssistantStatus {
  available: boolean; endpoint: string; model: string | null; reason: string;
}
export interface AssistantSource {
  id: string; title: string; url: string; published: string; kind: string;
}
export interface AssistantAnswer {
  answer: string; model: string; sources: AssistantSource[]; warnings: string[];
}
export interface AssistantTurn { role: 'user' | 'assistant'; content: string }
export async function assistantRequest<T>(path: 'status' | 'refresh' | 'ask', signal: AbortSignal, body?: unknown): Promise<T> {
  const response = await fetch(`/api/v1/assistant/${path}`, {
    method: path === 'status' ? 'GET' : 'POST', signal,
    headers: { 'Content-Type': 'application/json', 'X-Kykeon-Request': '1' },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : typeof data?.error === 'string' ? data.error : `Q&A request failed (${response.status}). Check the backend and retry.`);
  if (!data) throw new Error('The Q&A backend returned an unreadable response.');
  return data as T;
}
export function academicLink(url: string): string | undefined {
  try {
    const parsed = new URL(url);
    if (parsed.protocol === 'https:' && parsed.hostname === 'arxiv.org' && !parsed.username && !parsed.password && /^\/abs\/[\w./-]+$/.test(parsed.pathname)) return parsed.href;
  } catch { /* Invalid citation URLs are rendered without a link. */ }
  return undefined;
}
