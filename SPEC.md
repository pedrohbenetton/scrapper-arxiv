# PaperBot — Specification (`SPEC.md`)

Personal scientific paper monitoring bot that fetches daily papers (starting with arXiv), filters them against a natural-language research profile, scores and summarizes relevant papers in Brazilian Portuguese (PT-BR) via an LLM, and delivers them via WhatsApp (or Telegram) with full-text links.

---

## 1. End-to-End Pipeline Flow

```text
config.yaml + .env + interests.md
        │
        ▼
[1. Fetch] ──────────► Source.fetch(categories, max_results)
        │              (arXiv API / RSS, >= 3.0s rate limit between requests)
        ▼
[2. Deduplicate] ────► Canonicalize arxiv_id; dedup in-batch + Storage.filter_unprocessed()
        │
        ▼
[3. Pre-filter] ─────► Cheap keyword filter (exclude_keywords / include_keywords)
        │
        ▼
[4. Score & Rank] ───► LLMClient scores 0..10 + short justification against interests.md
        │              Keep score >= filter.min_score, sort desc, cap at filter.max_per_day
        ▼
[5. Summarize PT-BR] ► LLMClient generates 3–4 line PT-BR summary (problem, approach, result)
        │
        ▼
[6. Format & Chunk] ─► Render digest or per_paper messages; chunk <= notifier.max_chars
        │
        ▼
[7. Notify] ─────────► --dry-run? ──yes──► print messages to stdout; STOP (no send, no DB write)
        │
        no
        ▼
    Notifier.send(messages)
        │
        ▼
[8. Persist] ────────► Storage.mark_processed(summarized_papers) in SQLite
```

### Fault Isolation & CLI Behavior
- **CLI Entrypoint**: `paperbot.main:cli` (and `python -m paperbot` via `paperbot.__main__`).
  - Flags: `--config <path>` (default: `config.yaml`), `--dry-run` (boolean flag).
- **Per-category / per-source isolation**: If a single category fetch fails after retries, log a structured error and continue fetching the remaining categories/sources. If all sources fail or raise fatal configuration errors, exit non-zero.
- **Per-paper LLM isolation**: If scoring or summarizing an individual paper fails (API error or malformed LLM output after retries), log a structured error and skip that paper rather than aborting the batch. Skipped papers are **not** marked as processed in SQLite.
- **Empty results**: If 0 papers pass deduplication/filtering/scoring, log an info event and exit `0` without sending an empty notification.
- **`--dry-run` mode**:
  - Executes steps 1–6 normally (fetch, deduplicate, pre-filter, score, summarize, format & chunk).
  - Prints each formatted message chunk to `stdout`.
  - **Skips** `notifier.send(messages)`.
  - **Does NOT** call `storage.mark_processed(...)` so papers remain eligible for real delivery later.

---

## 2. Canonical arXiv ID Normalization

Function: `paperbot.models.normalize_arxiv_id(raw_id: str) -> str`

Rules applied in order:
1. Strip leading/trailing whitespace.
2. Strip URL prefixes (`https?://arxiv.org/(abs|pdf)/`), `arXiv:`, and `oai:arXiv.org:` prefixes.
3. Strip trailing `.pdf` suffix (case-insensitive).
4. Strip version suffix matching `v\d+$` (e.g., `2501.01234v2` -> `2501.01234`, `hep-th/9901001v1` -> `hep-th/9901001`).
5. Strip any query string or fragment (`?...`, `#...`) before steps 3–4.

Examples:
- `http://arxiv.org/abs/2501.01234v2` -> `2501.01234`
- `https://arxiv.org/pdf/2501.01234v1.pdf` -> `2501.01234`
- `arXiv:2501.01234v3` -> `2501.01234`
- `https://arxiv.org/abs/hep-th/9901001v2` -> `hep-th/9901001`

---

## 3. Configuration (`config.yaml`) & Environment (`.env`)

### `config.yaml` Schema
```yaml
sources:
  arxiv:
    enabled: true                         # bool, default true
    categories:                           # list[str]
      - cs.LG
      - cs.AI
      - cs.CL
      - stat.ML
    max_results_per_category: 25          # int > 0
    request_interval_seconds: 3.0         # float >= 3.0 (arXiv rate limit)

interests_file: interests.md              # path to natural-language profile (relative to config or CWD)

filter:
  include_keywords: []                    # list[str]; empty = no inclusion gate
  exclude_keywords: []                    # list[str]; any match drops paper before LLM
  min_score: 7                            # float/int in [0, 10]
  max_per_day: 5                          # int > 0
  batch_size: 20                          # int >= 1 (papers per LLM scoring batch)

llm:
  provider: gemini                        # gemini | openai | anthropic | openai_compat
  model: gemini-flash-lite-latest         # provider model name
  temperature: 0.2                        # float in [0.0, 2.0]
  request_interval_seconds: 13.0          # float >= 0 (pacing between Gemini requests)
  # base_url: http://localhost:11434/v1   # optional, used by openai / openai_compat

notifier:
  provider: callmebot                     # callmebot | evolution_api | whatsapp_cloud_api | telegram
  mode: digest                            # digest | per_paper

storage:
  db_path: data/paperbot.db               # SQLite database file path
```

### Environment Variables (`.env`)
Loaded via `python-dotenv` (`load_dotenv()`). Secrets must never be committed to `config.yaml`.

| Variable | Provider | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | `gemini` | Google Gemini API key |
| `OPENAI_API_KEY` | `openai` / `openai_compat` | OpenAI (or local compatible server) API key |
| `ANTHROPIC_API_KEY` | `anthropic` | Anthropic Claude API key |
| `CALLMEBOT_PHONE` | `callmebot` | Destination WhatsApp phone number (e.g. `+5511999999999`) |
| `CALLMEBOT_APIKEY` | `callmebot` | CallMeBot API key |
| `EVOLUTION_BASE_URL` | `evolution_api` | Evolution API server base URL |
| `EVOLUTION_APIKEY` | `evolution_api` | Evolution API key |
| `EVOLUTION_INSTANCE` | `evolution_api` | Evolution instance name |
| `EVOLUTION_TO` | `evolution_api` | Recipient phone/JID |
| `WHATSAPP_CLOUD_TOKEN` | `whatsapp_cloud_api` | Meta Cloud API bearer token |
| `WHATSAPP_CLOUD_PHONE_NUMBER_ID` | `whatsapp_cloud_api` | Meta Cloud sender phone number ID |
| `WHATSAPP_CLOUD_TO` | `whatsapp_cloud_api` | Recipient phone number |
| `WHATSAPP_CLOUD_TEMPLATE` | `whatsapp_cloud_api` | Optional approved template name |
| `TELEGRAM_BOT_TOKEN` | `telegram` | Telegram Bot API token |
| `TELEGRAM_CHAT_ID` | `telegram` | Target Telegram chat ID |

---

## 4. Data Models (`paperbot.models`)

All core types are standard Python `@dataclass` definitions in `src/paperbot/models.py`:

- `Paper`:
  - `arxiv_id: str` — canonical ID (normalized)
  - `title: str`
  - `abstract: str`
  - `authors: list[str]`
  - `categories: list[str]`
  - `published_at: datetime`
  - `abs_url: str` — `https://arxiv.org/abs/<arxiv_id>`
  - `pdf_url: str` — `https://arxiv.org/pdf/<arxiv_id>`
  - `source: str = "arxiv"`
  - `raw_id: str | None = None`
- `ScoredPaper`:
  - `paper: Paper`
  - `score: float`
  - `reason: str`
- `SummarizedPaper`:
  - `paper: Paper`
  - `score: float`
  - `reason: str`
  - `summary_pt: str`
- Config dataclasses:
  - `ArxivSourceConfig(enabled: bool = True, categories: list[str], max_results_per_category: int = 25, request_interval_seconds: float = 3.0)`
  - `SourcesConfig(arxiv: ArxivSourceConfig)`
  - `FilterConfig(include_keywords: list[str], exclude_keywords: list[str], min_score: float = 7.0, max_per_day: int = 5, batch_size: int = 1)`
  - `LLMConfig(provider: str = "gemini", model: str = "gemini-flash-lite-latest", temperature: float = 0.2, base_url: str | None = None, request_interval_seconds: float = 0.0)`
  - `NotifierConfig(provider: str = "callmebot", mode: str = "digest")`
  - `StorageConfig(db_path: str = "data/paperbot.db")`
  - `AppConfig(sources: SourcesConfig, interests_file: str, filter: FilterConfig, llm: LLMConfig, notifier: NotifierConfig, storage: StorageConfig)`

---

## 5. Plugin ABCs

- **`paperbot.sources.base.Source(ABC)`**
  - `name: str`
  - `@abstractmethod def fetch(self, categories: list[str], max_results: int) -> list[Paper]`
- **`paperbot.llm.base.LLMClient(ABC)`**
  - `@abstractmethod def complete(self, prompt: str, system: str | None = None, temperature: float = 0.2) -> str`
- **`paperbot.notifiers.base.Notifier(ABC)`**
  - `name: str`
  - `max_chars: int`
  - `@abstractmethod def send(self, messages: list[str]) -> None`

---

## 6. Shared Utility Contracts & Module Signatures

### HTTP Retry (`paperbot.http`)
```python
def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> httpx.Response: ...
```
- **Retryable failures**: `httpx.TransportError`, `httpx.TimeoutException`, and HTTP status codes `429` or `5xx` (`500 <= status_code < 600`).
- **Non-retryable failures**: Other `4xx` responses (e.g. `400`, `401`, `403`, `404`) must raise `httpx.HTTPStatusError` immediately without retrying.
- **Backoff**: Up to `max_retries` retries after the initial attempt (total attempts = `1 + max_retries`). Delay for retry attempt `attempt` (`0`-indexed) is `base_delay * (2 ** attempt)` (honoring numeric `Retry-After` header if larger on `429`/`503`). Calls `sleep_fn(delay)` between attempts.
- On exhausted retries: re-raises the last `TransportError` / `TimeoutException`, or calls `response.raise_for_status()` for `429`/`5xx`.

### Structured Logging (`paperbot.logging_utils`)
```python
def get_logger(name: str) -> logging.Logger: ...
def log_event(logger: logging.Logger, level: int | str, event: str, **fields: Any) -> None: ...
```
- `get_logger(name)` returns a `logging.Logger` configured to emit single-line JSON logs (without duplicate handlers across repeated calls).
- `log_event(logger, level, event, **fields)` emits a JSON object containing at least `timestamp` (UTC ISO-8601), `level`, `logger`, `event`, plus all `fields`.

### Config Loader (`paperbot.config`)
```python
def load_config(config_path: str | Path = "config.yaml") -> AppConfig: ...
```
- Calls `dotenv.load_dotenv()` (without overriding already-set process env vars).
- Parses YAML at `config_path`, applies defaults for omitted optional keys, validates constraints (e.g., valid `notifier.mode` in `{"digest", "per_paper"}`, `min_score` in `[0, 10]`, `max_per_day > 0`, `request_interval_seconds >= 0`), and returns `AppConfig`.

### Storage (`paperbot.storage`)
```python
class Storage:
    def __init__(self, db_path: str | Path) -> None: ...
    def init_db(self) -> None: ...
    def is_processed(self, arxiv_id: str) -> bool: ...
    def filter_unprocessed(self, papers: list[Paper]) -> list[Paper]: ...
    def mark_processed(self, papers: Sequence[Paper | SummarizedPaper]) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> "Storage": ...
    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: ...
```
- Creates parent directories of `db_path` if needed (unless `:memory:`).
- `is_processed` and `mark_processed` normalize `arxiv_id` via `normalize_arxiv_id`.
- `filter_unprocessed` preserves order, excludes papers already in SQLite, and deduplicates duplicate `arxiv_id`s within the input list.
- `mark_processed` uses `INSERT OR IGNORE` (or `ON CONFLICT(arxiv_id) DO NOTHING`) inside a transaction with UTC ISO-8601 `processed_at`.

#### SQLite Schema
```sql
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    score REAL,
    processed_at TEXT NOT NULL
);
```

---

## 7. Filtering, Summarization & Formatting

### Pre-filter (`paperbot.filter`)
- Case-insensitive matching against `f"{paper.title}\n{paper.abstract}"`.
- Drops papers matching any term in `exclude_keywords`.
- If `include_keywords` is non-empty, keeps only papers matching at least one term.

### LLM Scoring (`paperbot.filter`)
- Evaluates `(paper.title, paper.abstract)` against `interests.md` content.
- Requests structured JSON response `{"score": <0..10>, "reason": "<short justification>"}`.
- Filters `score >= min_score`, sorts by `score` descending (tie-breaker `published_at` descending), and slices `[:max_per_day]`.

### Summarization (`paperbot.summarizer`)
- Produces `summary_pt` in **PT-BR** (3–4 lines) covering:
  1. What problem is addressed (`Qual problema`)
  2. What approach/method is proposed (`Qual abordagem`)
  3. What main result was achieved (`Qual resultado principal`)

### Message Formatting & Chunking (`paperbot.formatting`)
- **Author abbreviation**:
  - 1 author: `"A. Silva"` (first initial(s) + last name)
  - 2 authors: `"A. Silva & B. Souza"`
  - 3+ authors: `"A. Silva et al."`
  - Empty list: `"Autor desconhecido"`
- **Per-paper block content** (both modes):
  - Title + relevance score (e.g., `8.5/10` or `8/10`)
  - Abbreviated authors
  - Relevance justification (`reason`)
  - 3–4 line PT-BR summary (`summary_pt`)
  - Both links on dedicated lines:
    - `https://arxiv.org/abs/<arxiv_id>`
    - `https://arxiv.org/pdf/<arxiv_id>`
- **Modes**:
  - `digest`: single daily header (date + paper count) followed by numbered paper blocks, packed into as few chunks as possible within `max_chars`.
  - `per_paper`: one message per paper (chunked only if a single paper exceeds `max_chars`).
- **Provider character limits (`Notifier.max_chars`)**:
  - `callmebot`: `1500`
  - `evolution_api`: `4096`
  - `whatsapp_cloud_api`: `4096`
  - `telegram`: `4096`
- **Chunking rules**:
  - Every returned string MUST satisfy `len(chunk) <= max_chars`.
  - Never split inside a URL (`https://...`).
  - Prefer splitting between paper blocks; if a single paper block exceeds `max_chars`, split at line breaks (or whitespace boundaries if a single non-URL line exceeds `max_chars`).
