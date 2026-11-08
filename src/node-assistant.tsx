import { useEffect, useRef, useState } from 'react';
import { academicLink, assistantRequest, type AssistantAnswer, type AssistantStatus, type AssistantTurn } from './assistant-client';

export function NodeAssistant({ id, name, description }: { id: string; name: string; description: string }) {
  const [status, setStatus] = useState<AssistantStatus | null>(null);
  const [question, setQuestion] = useState('');
  const [search, setSearch] = useState(true);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(true);
  const [error, setError] = useState('');
  const [answer, setAnswer] = useState<AssistantAnswer | null>(null);
  const history = useRef<AssistantTurn[]>([]);
  const controller = useRef(new AbortController());
  useEffect(() => {
    const abort = new AbortController(); controller.current = abort;
    assistantRequest<AssistantStatus>('status', abort.signal).then(setStatus).catch(() => {
      if (!abort.signal.aborted) setError('Q&A needs the Kykeon backend. Start it with make start, then retry detection.');
    }).finally(() => { if (!abort.signal.aborted) setChecking(false); });
    return () => abort.abort();
  }, []);
  async function refresh() {
    setChecking(true); setError('');
    try { setStatus(await assistantRequest<AssistantStatus>('refresh', controller.current.signal)); }
    catch (e) { if (!controller.current.signal.aborted) setError((e as Error).message); }
    finally { if (!controller.current.signal.aborted) setChecking(false); }
  }
  async function ask() {
    if (busy || !question.trim()) return;
    setBusy(true); setError(''); setAnswer(null);
    try {
      const result = await assistantRequest<AssistantAnswer>('ask', controller.current.signal, {
        question: question.trim(), node_id: id, node_name: name,
        node_description: description.slice(0, 5000), search, history: history.current,
      });
      setAnswer(result);
      history.current = [...history.current, { role: 'user' as const, content: question.trim() }, { role: 'assistant' as const, content: result.answer.slice(0, 4000) }].slice(-6);
    } catch (e) { if (!controller.current.signal.aborted) setError((e as Error).message); }
    finally { if (!controller.current.signal.aborted) setBusy(false); }
  }
  return <section className="node-assistant" aria-label="Node Q&A">
    <h4>Ask about this tool</h4>
    <p>{checking ? 'Checking Maya…' : status?.available ? `Maya · ${status.model}` : status?.reason || 'Q&A backend unavailable.'}</p>
    <button onClick={refresh} disabled={checking || busy}>Retry Maya detection</button>
    <label>Question about {name}<textarea value={question} onChange={e => setQuestion(e.target.value)} maxLength={2000} rows={3} placeholder="When should I use this tool, and what are its tradeoffs?" disabled={busy} /></label>
    <label className="assistant-search"><input type="checkbox" checked={search} onChange={e => setSearch(e.target.checked)} disabled={busy} />Allow academic web search</label>
    <p className="assistant-note">Search terms may be sent to arXiv. Results are abstracts of preprints, not full-paper reviews. Q&A cannot run workflows or modify models.</p>
    <button onClick={ask} disabled={busy || checking || !status?.available || !question.trim()}>{busy ? 'Maya is answering…' : 'Ask Maya'}</button>
    <div aria-live="polite">
      {error && <p className="assistant-error" role="alert">{error}</p>}
      {answer && <><p className="assistant-answer">{answer.answer}</p>
        {answer.warnings.map((warning, i) => <p className="assistant-note" key={i}>{warning}</p>)}
        {answer.sources.length > 0 && <div><h4>Retrieved academic sources</h4>{answer.sources.map(source => <p key={source.id}>
          <a href={academicLink(source.url)} target="_blank" rel="noopener noreferrer">[{source.id}] {source.title}</a><br /><small>{source.published} · {source.kind}</small>
        </p>)}</div>}
        <p className="assistant-note">AI-generated explanation · {answer.model}. Verify claims against the sources.</p></>}
    </div>
  </section>;
}
