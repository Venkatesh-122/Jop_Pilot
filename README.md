# JobPilot

**Live demo: https://jop-pilot.onrender.com** (free hosting: the first visit can take about a
minute while the server wakes up). It runs in offline mode, a keyword search without an LLM.

A conversational job-search agent. You chat with it; an LLM (Claude) decides which tools to
call - search jobs, read a posting, save a job, list saved jobs, update your profile - and
answers with a validated JSON reply. Jobs live in PostgreSQL with full-text search.

Stack: Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2 (async) + Alembic, PostgreSQL 16,
pytest, Docker.

## Architecture

```mermaid
flowchart LR
    client([Client]) -->|"POST /chat"| api["FastAPI<br/>request id · error envelope · turn deadline"]
    api --> chat["ChatService<br/>one turn, commit points"]
    chat -->|"last 10 messages + profile"| memory[("Memory")]
    chat --> loop["AgentLoop<br/>≤ 6 LLM calls · repair · step limit"]
    loop -->|LLMRequest| llm{{"LLMClient interface"}}
    llm --> retry["RetryingLLMClient<br/>backoff + full jitter"] --> claude["AnthropicLLMClient"] --> anthropic[("Claude API")]
    llm -.-> offline["OfflineLLMClient<br/>(no key needed)"]
    llm -.-> fake["FakeLLMClient<br/>(tests)"]
    loop -->|tool calls| registry["ToolRegistry<br/>Pydantic validation · user check · SAVEPOINT"]
    registry --> tools["search_jobs · get_job_details · save_job<br/>list_saved_jobs · update_profile"]
    tools --> search{{"SearchService interface"}} --> fts["PostgresFullTextSearch<br/>tsvector + GIN · filters · skill boost"]
    tools --> repos["Repositories"]
    chat --> repos
    fts --> pg[("PostgreSQL 16")]
    repos --> pg
```

One turn:

```mermaid
sequenceDiagram
    participant C as Client
    participant S as ChatService
    participant L as AgentLoop
    participant M as LLM
    participant T as Tools
    participant DB as Postgres
    C->>S: POST /chat {user_id, message}
    S->>DB: load profile + last 10 messages, store user message (commit)
    S->>L: system prompt (rebuilt from profile), history
    loop at most 6 LLM calls
        L->>M: messages + tool schemas
        M-->>L: tool calls
        L->>T: validate args (Pydantic), run in SAVEPOINT
        T->>DB: query / write (commit with audit row)
        T-->>L: result (or structured error, one retry)
    end
    M-->>L: final JSON {message, job_ids, follow_up_question}
    L->>L: validate; one repair attempt if invalid
    S->>DB: store assistant reply (commit)
    S-->>C: reply + meta
```

## Quick start (Docker)

```powershell
Copy-Item .env.example .env
docker compose up -d --build
docker compose run --rm api python scripts/seed.py --csv data/jobs.csv
Invoke-RestMethod http://127.0.0.1:8000/health
```

`docker compose up` starts three services: `db` (Postgres), `migrate` (runs
`alembic upgrade head` once, then exits) and `api` (starts only after the migrations
succeeded). Then open http://127.0.0.1:8000 for the web page, or http://127.0.0.1:8000/docs
for the API docs.

Without an API key the stack runs on the **offline** stand-in (a fixed search-and-list
reply, no LLM). To use Claude, set in `.env`:

```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=...
```

(On the host, `ant auth login` also works instead of a key; containers can't see that
login, so Docker needs the key.)

## Local development

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
docker compose up -d db
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe scripts/seed.py --csv data/jobs.csv
.\.venv\Scripts\python.exe -m uvicorn jobpilot.api.app:create_app --factory --port 8000
```

Chat from the terminal: `.\.venv\Scripts\python.exe scripts/chat_cli.py --provider offline`

## Web page

`jobpilot/web/` holds one page in plain HTML, CSS and JavaScript (no framework, no build
step), served by the API at `/`. It chats with the agent, shows the jobs in each reply, opens
the full posting, and saves or removes jobs. There is no login: the page asks `/demo-user`
who it is, so every visitor shares the seeded demo user.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | One turn. Body: `user_id`, `message`, optional `conversation_id` (omit to start a new one). |
| GET | `/users/{id}/saved-jobs` | Saved jobs, newest first (`limit` 1-50, `offset`). |
| PUT | `/users/{id}/saved-jobs/{job_id}` | Save a job. Safe to repeat. 409 if the job is closed. |
| DELETE | `/users/{id}/saved-jobs/{job_id}` | Remove a saved job. Safe to repeat. |
| GET | `/jobs/{id}` | One job posting in full. |
| GET | `/demo-user` | The demo user the web page acts as. |
| GET | `/health` | Database check (never calls the LLM). 503 if the database is down. |

Every error has one shape, and every response carries `X-Request-ID`:

```json
{"error": {"code": "llm_rate_limited", "message": "..."}, "request_id": "3f2a..."}
```

LLM failures map to 503 + `Retry-After` (rate limit), 504 (timeout) and 502 (overloaded).
Provider details are logged, never returned.

## Example conversations

**Real output, offline mode** (`docker compose up`, no key):

```
POST /chat {"user_id": 4, "message": "remote python backend jobs"}

{"reply": {"message": "Offline mode (no LLM): 301 jobs matched. Top results:
  - Backend Engineer at Silverpine Data (remote)
  - Associate Backend Developer at Pinecove Software Services (remote)
  - Junior Backend Developer at Saffronleaf Health (remote)",
  "job_ids": [401, 214, 261],
  "follow_up_question": "Want other results? Send another job title or skill."},
 "meta": {"outcome": "answered", "steps": 2, "tool_calls": 1}}
```

**Illustrative, with Claude** (the flow the agent follows; exact wording varies):

```
you> Find remote Python backend jobs paying at least 12 LPA
     -> search_jobs(query="python backend", filters={work_modes:[remote], min_salary:1200000, salary_currency:INR})
bot> {"message": "3 remote roles match: ...", "job_ids": [...], "follow_up_question": "Any preferred company size?"}

you> Save the second one
     -> save_job(user_id=4, job_id=<second id from the previous reply, kept in memory>)
bot> {"message": "Saved ... to your list.", "job_ids": [...], "follow_up_question": null}

you> I also know Kubernetes, remember that
     -> update_profile(user_id=4, fields={skills: [..., "Kubernetes"]})
     (the next turn's system prompt is rebuilt from the updated profile)
```

## Tests

```powershell
docker compose up -d db
.\.venv\Scripts\python.exe -m pytest                # 108 tests, no network
.\.venv\Scripts\python.exe -m pytest -m "not db"    # unit tests only, no database
```

Unit tests drive the agent loop with a scripted `FakeLLMClient`. Integration tests use the
`jobpilot_test` database, which is rebuilt from the migrations on every run.

## Key design decisions

- **Provider-neutral LLM interface** (`jobpilot/llm/llm_client.py`): the agent never imports an SDK; Claude, offline and fake clients are interchangeable.
- **Tool schemas come from Pydantic models**: one source of truth for what the model sees and what is validated. Invalid arguments go back to the model once; a second failure blocks the tool for that turn.
- **The model can only cite job ids that tools returned** (or that are in remembered replies); the reply is validated and repaired once, then sanitized or replaced by a fixed reply.
- **Commit points**: user message before the LLM call, each tool call with its audit row, reply at the end, so no transaction is held while the model thinks.
- **Search behind `SearchService`**: Postgres full-text search today, replaceable by hybrid vector search without touching callers.
- **One retry layer** (SDK retries off), full-jitter backoff, `Retry-After` as a floor.

## Known limitations

- No authentication: `user_id` comes from the request body (in production, from the auth token).
- No idempotency key on `POST /chat`; concurrent turns on one conversation are not serialized.
- Dependencies are ranges in `pyproject.toml`, not a lock file.
- Docker health checks write an access log line every 10 s.
