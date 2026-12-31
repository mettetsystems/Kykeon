# Maya node Q&A

Kykeon discovers the externally managed Project Maya server at
`http://127.0.0.1:8080` and selects its advertised model as the default for
**Ask about this tool**, in the selected node's inspector on every tab.
This is educational Q&A, not a new workflow execution engine. Simulation remains
the default; existing local execution adapters are unchanged.

## Startup and availability

Start Maya yourself, then run `make start`. Before launching the app services,
the supervisor runs a bounded metadata probe and logs its result in
`.kykeon/logs/supervisor.log`. The backend also probes during its startup, so
starting it directly works too. Neither probe generates text, loads checkpoints,
starts Maya, or downloads a model. `make stop` does not stop Maya.

The integration expects Maya's OpenAI-compatible `GET /v1/models`,
`GET /props`, and `POST /v1/chat/completions` APIs. The model alias in `/props`
must match an advertised model ID, with at least 16,384 context tokens.
The model must support function tool calls for academic retrieval. Discovery
checks metadata, not whether generation will succeed. Offline or incompatible
Maya does not prevent Kykeon from starting. Static node documentation and
workflows remain usable. Start/fix Maya, then click **Retry Maya detection**;
there is no periodic discovery or silent fallback to another model.

Select a node, enter a question, and click **Ask Maya**. Follow-up context retains
up to six messages in memory for that selection. Selecting another node clears
that context and stops waiting for the prior response in the browser; it does
not guarantee cancellation of an already-running Maya generation. Questions
and answers are not stored in browser local storage or workflow exports.

## Academic web search and privacy

**Allow academic web search** is enabled by default and can be unchecked before
asking. With it enabled, Maya can call the read-only `academic_search` tool.
The backend queries only the [official arXiv API](https://github.com/arXiv/arxiv-docs/blob/develop/source/help/api/user-manual.md).
This is a focused academic web search, not general browsing. It retrieves up to
three paper metadata records and abstracts per call, with at most two searches
and three model requests per answer. Search requests are spaced at least three
seconds apart and cached in memory for five minutes (maximum 64 queries).

Search keywords chosen by Maya leave the machine for `export.arxiv.org`;
keywords can reflect information in your question. Disable search for questions
whose contents must stay local. The local model receives the question, static
node documentation/capability labels, and short conversation history. The UI
does not automatically send workflow values, model paths, checkpoint contents,
or custom-node code. Maya's own logging/retention is controlled separately.

Retrieved sources appear as numbered links `[S1]` with dates and a preprint
label. These are abstracts, not full papers or evidence of peer review. Answers
are AI-generated explanations, not measured performance or verified advice.
Check the linked sources. If the model chooses not to search, no papers match,
or search fails, the panel displays a warning. It never substitutes fabricated
source cards. Model-written citation text itself is not independently verified.

The tool cannot execute code, browse arbitrary URLs, inspect files, run workflows,
or modify models. Model-requested tools other than academic search are rejected.
Search output is bounded and treated as untrusted reference text. API requests
use the backend's existing loopback/origin protections and mutation header.
Only one Q&A answer runs at a time; Q&A does not reserve Kykeon's execution GPU.

## Configuration

Export variables before `make start` (restart Kykeon after changing them):

| Variable | Default | Meaning |
| --- | --- | --- |
| `KYKEON_QA_ENABLED` | `1` | Set `0` to disable discovery and Q&A. |
| `KYKEON_MAYA_URL` | `http://127.0.0.1:8088` | Loopback HTTP origin only; optional trailing `/v1` is normalized. Default is vLLM Junction. |
| `KYKEON_QA_MODEL` | `junctions/auto` | Chat model id. Must be advertised by `GET /v1/models`. |
| `KYKEON_QA_PROBE_TIMEOUT` | `3` | Discovery deadline, seconds, clamped to 0.1–10. |
| `KYKEON_QA_TIMEOUT` | `120` | Entire answer deadline including searches, seconds, clamped to 5–300. |

Model requests use `reasoning_effort: low`, temperature 0.3, and up to 4,096 output
tokens. Truncated or malformed completions are reported as errors, not successful
answers. No endpoint authentication or remote/cloud endpoint is supported.

## API and troubleshooting

- `GET /api/v1/assistant/status`: last discovery result; does not trigger network access.
- `POST /api/v1/assistant/refresh`: retry discovery.
- `POST /api/v1/assistant/ask`: question, node_id, node_name, node_description,
  search boolean, optional history with user/assistant roles. POSTs require
  `X-Kykeon-Request: 1`.

A 503 means no compatible model was discovered; 409 means an answer is already
running; 422 means invalid input; 502 means a failed/timed-out or incomplete model
response. Check Maya's own logs, shorten the question, or increase the answer
timeout. arXiv failures may result in a useful answer with an explicit warning.
With only `npm run dev` and no backend, static help and simulation still work,
but Q&A requires the backend. Do not expose the development services publicly.

## Verification on this checkout

The automated suite covers discovery without generation, offline/malformed or
mismatched metadata, disabled/remote endpoints, native tool-call round trips,
source-link filtering, search caching/failures, malformed/truncated answers,
request validation, origin protections, and timeout/lock recovery. Frontend
checks cover request routing, abort signals, backend errors and citation URLs.

Live startup and browser checks detected `glm-5.3-flash` on the requested Maya
endpoint and displayed it in the selected-node inspector. In the verification
session, the live arXiv request timed out and the full Maya Q&A request did not
complete within the 120-second limit. Thus live end-to-end answer/retrieval
success is **not verified**; the mocked tool flow passes. Diagnose those external
services before relying on Q&A. These failures do not prevent app startup or
workflow use.
