# Dispatcher Agent — implementation plan

An agent app on LangGraph for a small dispatch/freight company.
LangGraph orchestrates the process; each agent owns its part. An agent runs on one of two runtimes: `langchain` (`create_agent`, any model, including a local one) or `anthropic` (our own loop on the Anthropic SDK for Claude).
The old prototype is in `dispatcher_project/`. We do not copy it into the new code; we use it only as a source of logic and test data.

Written on: 2026-12-08. Library versions as of that date (checked by installing them):
`langchain 1.5.2`, `langgraph 1.2.25`, `anthropic 2.18`, `langgraph-checkpoint-postgres 3.2.1`, `langchain-core 1.9.2`.

---

## 0. Decisions made

| Question | Decision |
|---|---|
| Business model | **Both directions.** (a) *Brokered*: a tender from a shipper → find a carrier through a load board → vetting → booking. (b) *Carrier / dispatch service*: our own trucks or owner-operators → find loads → negotiate with the broker → rate con → trip. |
| Data storage | **The main business DB is swappable:** the client picks one through a single repository interface. Technical data (graph state, approval queue, audit, idempotency) always lives in Postgres (SQLite in dev), see §2.3. |
| Storage options | **An adapter for each option**, chosen in settings: Postgres, MySQL, SQLite, Google Sheets, Excel (Microsoft 365 through Graph, and a local .xlsx), Airtable, Notion, Smartsheet, monday.com, TMS (Rose Rocket, Alvys, AscendTMS, McLeod, Tai, and others). |
| Integration classes | All four: load boards and rates; carrier vetting; tracking and ELD; accounting, factoring and EDI. |
| Access to paid APIs | **Unknown for now.** First we build the adapter layer with mocks based on public docs. We connect real providers as we get access. From day one, only the free APIs work for real (FMCSA QCMobile, OSRM). |
| Autonomy | **Configurable policies:** each action type gets `auto`, `approve` or `deny`, plus thresholds. At the start, everything external goes through `approve`. |
| Interfaces | A Telegram bot (notifications, approvals, chat with the assistant) and a web dashboard (FastAPI + Next.js). |
| Scale | One company first, but ready for SaaS: `tenant_id` everywhere, settings and secrets stored separately for each tenant. Deployment: Docker on Cloud Run or a VPS. |
| LLM | **The user picks the model.** `langchain` runtime: any provider through `init_chat_model`, including a local one; Alibaba Cloud (Qwen), Z.ai (GLM), Xiaomi MiMo, Venice, DeepSeek, Mistral, OpenRouter and Meta have presets (model + key in `.env`, a default address, overridden by `base_url`). `anthropic` runtime: Claude (Opus 5.5 by default) directly through the Anthropic SDK, without a LangChain wrapper, to use adaptive thinking, effort, server-side fallback and prompt caching as they are. The runtime and model are set per company and separately per agent (`agent_runtime`, `agent_runtime_overrides`). You decide whether to move agents to cheaper models, after measuring on evals. |
| Framework | **LangGraph is the only orchestrator; agents on `create_agent` or on the Anthropic SDK inside graph nodes.** The core of the task is a long stateful business process: a load lives for days, waits for external events and approvals, must survive restarts and must not repeat actions. That is exactly what LangGraph gives: a checkpointer, `interrupt`/`resume`, threads, a deterministic graph plus agents in nodes, middleware for HITL, retries and limits. LlamaIndex is strong in RAG and document parsing, but RAG is barely needed here, and Claude reads PDFs itself. If needed, LlamaParse/LlamaExtract plugs in as a tool inside Extraction, with no framework change. The alternative for very strict reliability requirements is Temporal + PydanticAI: more reliable, but more infrastructure and less ready-made for agents. |

---

## 1. What we take from the old project and what we throw away

**We take (as logic and fixtures):**
- `partial/parser.py`: the regex parser for the AB InBev tender. It becomes a **template parser** (a deterministic plugin) with a golden test.
- `partial/out/1964573addc0627c.txt`: a sample tender. We anonymize it and put it in `tests/fixtures/emails/`.
- `partial/sheets_client.py` and `abs_sheets_client.py`: **two different column layouts**. We turn them into two mapping presets for the Google Sheets adapter.
- `partial/pdf_generator.py` and `templates/LOAD_TEMPLATE.pdf`: filling a PDF form; we move it to `pypdf`.
- `partial/distributor_*.py`: round-robin hand-out to dispatchers; it becomes an assignment rule in the Telegram bot.
- `post_shipment.html`: the field set of a load board form (pickup date and hours, origin, destination, capacity, equipment V/F/R, weight, rate, reference, commodity, contact, comments). We use it as the minimal `LoadPosting` contract.

**We do not carry over:**
- Filling the form with Selenium: it was a local mock. Real boards only through their APIs (see §6).
- `oauth2client` (deprecated) and `pickle` in the `token.json` file → `google-auth`; tokens are encrypted and stored in the DB.
- Hard-coded `SPREADSHEET_ID`, paths and passwords → tenant config and secrets.
- Processing "all emails, indiscriminately" without deduplication → idempotency by `Message-ID`.

**⚠️ Security, do before the start:** `dispatcher_project/` holds an OAuth client secret, a service account key (from a different project, at that) and `token.json` with Gmail refresh tokens.
1. Revoke the refresh tokens; rotate the service account key and the OAuth secret.
2. Do not copy these files into the new repository. Add `.gitignore` before the first commit.
3. The sample emails contain real addresses, phone numbers and an MC number. Only anonymized versions go into fixtures.

---

## 2. Architecture

### 2.1 Overall diagram

```mermaid
flowchart LR
  subgraph Inbound
    MAIL[Mail: Gmail / Graph / IMAP] --> WH[Webhooks + poller]
    TG_IN[Telegram / SMS replies] --> WH
    TRK[Tracking / ELD events] --> WH
    EDI_IN[EDI 204/214] --> WH
  end
  WH --> Q[(Task queue<br/>Postgres)]
  Q --> IG[inbound graph]
  IG --> LL[load_lifecycle graph<br/>1 thread = 1 load]
  Q --> TD[truck_dispatch graph<br/>1 thread = 1 truck]
  LL <--> AG[Agents<br/>runtime: langchain / anthropic]
  TD <--> AG
  AG --> TOOLS[Generic tools]
  TOOLS --> POL{Policy engine}
  POL -->|auto| ADP[Adapters]
  POL -->|approve| APR[Approval queue<br/>interrupt]
  APR --> TGB[Telegram bot]
  APR --> WEB[Web dashboard]
  ADP --> EXT[(Storage / Load boards / Vetting /<br/>Tracking / Accounting / EDI)]
  ASSIST[Dispatcher Assistant<br/>supervisor] --> AG
  TGB --> ASSIST
  WEB --> ASSIST
```

### 2.2 Layers

| Layer | What is inside | Rule |
|---|---|---|
| `domain/` | Pydantic models and the load status machine | No I/O and no LangChain |
| `ports/` | `Protocol` interfaces: `LoadRepository`, `MailProvider`, `LoadBoard`, `RateProvider`, `CarrierVetting`, `TrackingProvider`, `EldProvider`, `AccountingProvider`, `FactoringProvider`, `EdiProvider`, `Messenger`, `MileageProvider`, `DocumentRenderer` | Contract plus a `capabilities` declaration |
| `adapters/` | An implementation of each port for each provider, including `mock` | All adapters of one port pass a shared **contract test suite** |
| `registry` | Builds adapters from the tenant config | Agents know nothing about specific providers |
| `tools/` | Neutral tools on top of the ports (`save_load`, `post_load`, `vet_carrier`…): a typed async function + a pydantic argument schema | Names and arguments are stable and depend on neither the provider nor the runtime |
| `policies/` | Policy engine: `auto`, `approve`, `deny`, thresholds | Applied in the tool layer's code, not in the prompt |
| `prompts/` | Agents' system prompts (`*.md`) | Shared by both runtimes |
| `flows/` | Neutral process steps and agent descriptions (`AgentSpec`: prompt, tools, limits) plus the LangGraph `StateGraph` | Agents make the decisions that involve uncertainty; the graph sets the order of steps. One graph for both runtimes |
| `runtime_langchain/` | `create_agent`, `init_chat_model`, policy middleware | Nothing provider-specific |
| `runtime_anthropic/` | The agent loop on the Anthropic SDK; an unfinished turn is kept in the graph state, approval is a separate node with `interrupt()` | No run storage and no orchestration of its own |
| `api/`, `bots/`, `web/` | FastAPI (webhooks and REST), an aiogram bot, Next.js | — |

**The key idea of choosing a provider, "as with storage".** An agent calls, for example, `post_load(load_id, boards=None)`. The registry expands the call, by the tenant config, into one or more adapters (`dat`, `truckstop`, `mock`…). Each adapter declares `capabilities` (`post_load`, `search_trucks`, `search_loads`, `book_now`, `rate_lookup`…). **An agent's tool list is built dynamically:** the agent sees only what the connected providers can do. Changing a provider is done in settings and touches neither the prompt nor the graph.

### 2.3 Two storage levels

1. **Business data** (loads, stops, carriers, trucks, drivers, documents, invoices) is stored in **the chosen main DB** through `LoadRepository` and related ports. This is where the choice of Sheets, Excel, Airtable, Postgres, TMS, etc. applies.
2. **Technical data** always lives in Postgres:
   - the LangGraph checkpointer (`PostgresSaver`) and `PostgresStore`: without them, approval pauses and restart resilience do not work;
   - tenants, connections, encrypted secrets, policies, column mappings;
   - the task queue, the outbox of external actions, idempotency keys, the audit log;
   - the approval queue.

Without this split, a spreadsheet as the main DB gives neither reliable approval pauses nor protection from duplicates.

### 2.4 Quarantine of untrusted input

Emails, attachments, and replies from carriers and brokers are **untrusted input** (risk of prompt injection and fraud).
- Agents that read raw input (Intake, Extraction) **have no tools with external side effects**. Their only output is a structured result that follows a schema.
- External actions run only through tools wrapped in policies. The tool allowlist is set separately for each agent.
- Recipients, amounts and payment details in outgoing actions come from the DB and verified fields, not from the email text.
- Booking an unvetted carrier is forbidden by a policy (`deny`), not by a request in the prompt.

---

## 3. Domain model

Main entities (Pydantic v2):
- `Load`: `id`, `tenant_id`, `direction` (`brokered` | `carrier`), `customer` (shipper or broker), `refs` (shipment_id, PO, pymt ref, trip#, gate check-in#), `equipment` (V, R, F, + length), `commodity`, `weight`, `stops[]`, `rates` (linehaul, fuel, accessorials, buy and sell, margin), `response_required_by`, `status`, `assigned_dispatcher`, `source` (message_id and attachments), `field_confidence`.
- `Stop`: `type` (pickup | delivery), `seq`, `facility` (account#, name), `address` (normalized, geo), `appointment` (window, **tz-aware**: tenders contain both EASTERN and CENTRAL TIME), `contact`, `notes`.
- `Party` / `Carrier`: MC, DOT, authority, insurance, safety, vetting status, contacts, lane preferences.
- `Truck`, `Driver`: equipment, home base, availability, HOS (from ELD), preferences.
- `Offer` / `Quote`: rate, who offered it, channel, expiry.
- `Document`: type (load sheet, rate con, BOL, POD, invoice), file, link to the load.
- `Invoice`, `Payment`, `TrackingEvent`, `ApprovalRequest`, `AuditEntry`.

**Load status machine** (shared by both directions; the domain validates transitions):

```
NEW → PARSED → PRICED → (TENDER_ACCEPTED | TENDER_DECLINED)
    → POSTED → OFFERS → CARRIER_VETTED → BOOKED → DISPATCHED
    → AT_PICKUP → IN_TRANSIT → AT_DELIVERY → DELIVERED → POD_RECEIVED
    → INVOICED → PAID
(+ CANCELLED / ON_HOLD from any state)
```

For `direction=carrier`, the steps `TENDER_*`, `POSTED`, `OFFERS` and `CARRIER_VETTED` are replaced by `NEGOTIATING → BOOKED`. The source of `BOOKED` is the broker's rate con.

---

## 4. Agents

### 4.1 Roster

| # | Agent | Responsibility | Key tools | Output (`response_format`) | External actions |
|---|---|---|---|---|---|
| 1 | **Intake** | Classifies incoming messages (tender, rate con, broker offer, carrier reply, status, POD or BOL, invoice or payment, cancellation or change, spam) and links them to an existing load | `get_message`, `list_attachments`, `find_load_by_ref`, `find_thread` | `TriageResult` | none (quarantine) |
| 2 | **Extraction** | Extracts `Load`, `RateCon`, `POD` data from the email body and PDFs. Template parsers first, an LLM if they fail. Confidence for each field | `run_template_parsers`, `read_pdf`, `normalize_address`, `lookup_zip`, `resolve_timezone` | `ExtractedLoad` with `field_confidence` | none (quarantine) |
| 3 | **Records** | Upsert into the main DB, deduplication, reconciling with manual edits in the spreadsheet, answers to data queries. Column mapping wizard when a spreadsheet is connected | `save_load`, `find_loads`, `update_load`, `get_schema`, `propose_mapping` | `UpsertResult` / answer | write to the main DB (`auto`) |
| 4 | **Pricing** | Market rate, miles, lane history. Buy and sell rate, margin. An "accept or decline the tender" recommendation and evaluation of broker offers ($/mile, deadhead) | `get_market_rate`, `get_miles`, `lane_history`, `fuel_index` | `PriceRecommendation` | none |
| 5 | **Shipper Desk** | Reply to the tender (email or EDI 990) before the `response_required_by` deadline, communication with the shipper | `draft_reply`, `send_email`, `send_edi_990` | `TenderDecision` | sending (`approve`) |
| 6 | **Load Board** | Brokered: posting, updating and removing a load. Carrier: searching loads for a truck and ranking them | `post_load`, `update_posting`, `remove_posting`, `search_loads`, `search_trucks` | `PostingResult` / `LoadShortlist` | posting (`approve` → later `auto`) |
| 7 | **Carrier Vetting** | Authority, insurance, safety, fraud signals (double brokering, a new MC, changed contacts), onboarding packet | `fmcsa_lookup`, `vet_carrier`, `request_onboarding_packet`, `carrier_history` | `VettingReport` (pass, warn, fail + reasons) | packet request (`approve`) |
| 8 | **Negotiation / Booking** | Correspondence with carriers and brokers (email, Telegram, SMS), negotiation within policy, booking, sending the rate con | `send_message`, `make_offer`, `accept_offer`, `book_load`, `generate_rate_con` | `NegotiationStep` | all sends and booking (`approve`) |
| 9 | **Truck Dispatch** | Carrier side: truck and driver availability (HOS from ELD), picking the next load and reload, driver instructions | `list_available_trucks`, `get_hos`, `search_loads`, `dispatch_driver` | `DispatchPlan` | message to the driver (`approve`) |
| 10 | **Documents** | Load sheet, rate confirmation, BOL, invoice PDFs from templates; storing them and attaching them to the load | `render_document`, `store_file`, `attach_to_load` | `DocumentRef` | none (other agents do the sending) |
| 11 | **Tracking** | Trip monitoring (Macropoint, Trucker Tools, ELD), check calls, ETA forecast and late risk, status updates to the shipper and broker (EDI 214) | `start_tracking`, `get_position`, `get_eta`, `send_status_update`, `send_edi_214` | `TrackingAssessment` | notifications (`auto` for routine ones, `approve` for escalations) |
| 12 | **Billing** | After POD: invoice (QuickBooks or Xero), EDI 210, submission to factoring, carrier payment, payment tracking | `create_invoice`, `send_edi_210`, `submit_to_factoring`, `record_payment` | `BillingResult` | invoice and factoring (`approve`) |
| 13 | **Dispatcher Assistant** | A supervisor for dispatchers in Telegram and on the web: answers questions, starts processes, explains decisions. The other agents are connected to it as tools (the subagents pattern) | `ask_<agent>`, `start_flow`, `list_pending_approvals` | text | through policies |

If an agent has no area of uncertainty, its logic runs as a **deterministic graph node**, without an LLM. Example: the Records upsert inside the pipeline. The same agent, with an LLM, is used by the assistant and the mapping wizard. This is cheaper and more predictable.

### 4.2 Two agent runtimes

The LangGraph graph is the same for all tenants. An agent node takes an `AgentSpec` (prompt, tools, limits) and runs it on the runtime from the config:

```yaml
agent_runtime: langchain                       # default for all agents
agent_runtime_overrides: {shipper_desk: anthropic}
langchain:
  agents:
    default: {model: "ollama:qwen3:8b", base_url: "http://localhost:11434"}
anthropic:
  agents:
    default: {model: claude-opus-5-5, effort: medium}
    shipper_desk: {effort: high}
```

| | `langchain` | `anthropic` |
|---|---|---|
| Agent loop | `create_agent` | our own loop on `AsyncAnthropic` (streaming, tool use) |
| Models | any, through `init_chat_model` | Claude |
| Policies | `PolicyGuardMiddleware` + `HumanInTheLoopMiddleware` → `interrupt()` inside the agent's subgraph | a check in the loop; pending calls are saved in the graph state, the `<agent>_approval` node calls `interrupt()` |
| Extraction (no tools) | one `with_structured_output` call: `auto \| provider \| tool` | one call with `output_format` (native JSON schema) |
| Offline tests | a scripted chat model | the real client against a scripted Messages API |

Pause, restart and resume in both cases rely on the LangGraph checkpointer. The dispatcher's answer (`approve | edit | reject`) is the same; the graph converts it into the format of the runtime in use. Edited arguments go through the same `deny_if` check.

#### The `langchain` runtime

Agents with tools (shipper_desk, loadboard and the ones after them) are built with `create_agent`. Extraction without tools is one `with_structured_output` call: `create_agent` without tools sends `tools: []`, and Alibaba Cloud rejects such a request (checked live).

```python
agent = create_agent(
    model=build_chat_model(cfg.langchain.model_for("shipper_desk")),  # init_chat_model(...)
    tools=registry.tools_for("shipper_desk", tenant),  # dynamically, by capabilities
    system_prompt=load_prompt("shipper_desk"),
    middleware=[
        *policy_middleware(tenant.policies),         # DENY guard, idempotency, HITL → interrupt()
        ToolRetryMiddleware(...), ModelRetryMiddleware(...),
        ModelFallbackMiddleware(...), ModelRefusalMiddleware(),
        ModelCallLimitMiddleware(...), ToolCallLimitMiddleware(...),  # cost limits
    ],
    context_schema=AgentContext,                     # tenant_id, load_id, user, ...
    name="shipper_desk",
)
```

#### The `anthropic` runtime (Claude Opus 5.5)

- **Adaptive thinking only**; `effort` is set explicitly for each agent (`output_config.effort`). Guideline: Intake `low`, Extraction `medium`, Negotiation and Pricing `high`.
- **We do not pass `temperature`, `top_p`, `top_k`**, and we do not force `tool_choice`: on Opus 5.5 these return a 400.
- **Structured output** through `output_format` (native JSON schema).
- **History is append-only**; thinking blocks are sent back unchanged; `thinking.block_binding.prefix_mismatch_behavior: drop_block` guards against errors.
- **Streaming** with `eager_input_streaming` on tools; tool inputs are validated on the client before they run; `stop_reason` (`refusal`, `max_tokens`) is checked before actions.
- **Model refusals:** server-side fallback by default (`server-side-fallback-2026-07-01`, `fallbacks: "default"`); when a response falls back mid-output, the blocks before the marker are dropped. Turned off with `refusal_fallback: false`.
- **Prompt caching:** automatic `cache_control`; system prompts and the tool list are stable, changing data goes into the messages.

---

## 5. Orchestration graphs

| Graph | Thread | Steps |
|---|---|---|
| `inbound` | one message | idempotency check → Intake → routing by type → Extraction → (low confidence → approval "check the fields") → Records upsert → start or resume `load_lifecycle` |
| `load_lifecycle` (brokered) | `tenant:load_id` | Pricing → Shipper Desk (tender decision, approve) → Documents (load sheet) → Load Board (post) → waiting for offers (`interrupt`, resume on an event) → Vetting → Negotiation and Booking (approve) → rate con → Tracking → POD → Billing |
| `load_lifecycle` (carrier) | `tenant:load_id` | created from a broker's rate con or from `truck_dispatch` → Documents → dispatch to the driver → Tracking → POD → Billing |
| `truck_dispatch` | `tenant:truck_id` | truck is free (ELD, manual mark) → Load Board search → Pricing (ranking) → Negotiation with the broker → BOOKED → hand-off to `load_lifecycle` |
| `assistant` | `tenant:user_id` | Dispatcher Assistant with `SummarizationMiddleware` |
| periodic jobs | — | fallback mail polling, tender deadline monitor, refreshing and removing postings, check calls, syncing manual edits from spreadsheets, payment tracking |

Waiting for external events (a carrier reply, an approval, tracking) works through `interrupt()` and `Command(resume=...)`. A webhook puts the event in the queue; a worker resumes the right thread. State survives restarts thanks to `PostgresSaver`.

---

## 6. Integrations: adapter catalog

Statuses: **Real**: we connect it right away (free or open API). **Mock→Real**: a mock based on public docs; the real provider after we get access and keys.

### 6.1 Storage (the `LoadRepository` port and related ones)

| Provider | Method | Status | Wave |
|---|---|---|---|
| PostgreSQL, MySQL, SQLite | SQLAlchemy 2 + Alembic | Real | 1 |
| Google Sheets | `gspread` + `google-auth`, column mapping, presets from the old code | Real | 1 |
| Excel (Microsoft 365) | Microsoft Graph Workbook API (`msgraph-sdk`) | Real (needs an M365 tenant) | 2 |
| Excel / CSV (file) | `openpyxl`, file locking | Real | 2 |
| Airtable | `pyairtable` | Real | 2 |
| Notion | `notion-client` (data sources API) | Real | 3 |
| Smartsheet | `smartsheet-python-sdk` | Real | 3 |
| monday.com | GraphQL API | Real | 3 |
| TMS: Rose Rocket, Alvys, AscendTMS, McLeod, Tai, Turvo… | The specific TMS's REST API | Mock→Real (the client has the access) | 4 |

For spreadsheet backends (Sheets, Excel, Airtable, Notion, Smartsheet, monday):
- **Field mapping** is stored in the tenant config (domain field → column, a formatter such as `to_12h`). The mapping wizard (the Records agent) proposes it from the headers of an existing spreadsheet.
- **Key column** `load_id` for upsert. **Optimistic locking** through the `version` and `updated_at` columns.
- **Batching and backoff** for API limits (Sheets has per-minute read and write quotas).
- **Syncing manual edits:** a periodic diff of the spreadsheet against the last snapshot. Changes become domain events; conflicts go to approval.
- Related entities (stops, carriers) live on separate sheets or tables; this is configurable in the adapter.

### 6.2 Mail (`MailProvider`)
Gmail API (push through Pub/Sub `watch` with a fallback to history polling, "processed" labels), Microsoft Graph (subscriptions), IMAP IDLE. Sending goes through the same provider so replies stay in the thread.

### 6.3 Freight platforms

| Port | Providers | Status |
|---|---|---|
| `LoadBoard` (post, search loads and trucks, book) | DAT, Truckstop, 123Loadboard, Direct Freight | Mock→Real (contract and subscription) |
| `RateProvider` | DAT RateView, Truckstop Rate Insights, Greenscreens, history from the DB | Mock→Real; history: Real |
| `MileageProvider` | OSRM (free), Google Routes API, PC*MILER | OSRM: Real, the rest Mock→Real |
| `CarrierVetting` | **FMCSA QCMobile API** (free webKey), Highway, MyCarrierPackets, RMIS, Carrier Assure | FMCSA: Real, the rest Mock→Real |
| `TrackingProvider` | Macropoint, Trucker Tools, project44, FourKites | Mock→Real |
| `EldProvider` (position and HOS of our own trucks) | Motive, Samsara, Geotab | Mock→Real (the client's key) |
| `AccountingProvider` | QuickBooks Online (sandbox available for free), Xero | Real (sandbox) |
| `FactoringProvider` | RTS, Triumph, OTR Solutions, and others | Mock→Real (check whether an API exists) |
| `EdiProvider` (204 in, 990, 214, 210 out) | Orderful, Stedi | Mock→Real |
| `Messenger` | Telegram Bot API, Twilio SMS and WhatsApp, email | Telegram and email: Real |
| `DocumentRenderer` | filling PDF forms (`pypdf`), HTML→PDF (WeasyPrint) | Real |

Rules for each adapter: `capabilities`, retries with backoff, normalizing errors into domain exceptions, writing external calls to the audit log, **idempotency** (key `tenant:load:action:attempt`), a contract test and record/replay fixtures. We do not do browser automation of the boards: their terms of use usually forbid it, and the risk of the client's account being banned is high.

---

## 7. Policies and Human-in-the-loop

- Policies are stored in YAML or in the DB, separately for each tenant. Rules are structural: a comparison of a tool argument (`eq ne lt lte gt gte in not_in exists missing`), no `eval`. Order: `deny_if` → `auto_if` (all conditions, only with `mode: approve`) → `mode`.
  ```yaml
  policies:
    default_external: approve     # everything that goes outside
    default_internal: auto
    actions:
      accept_tender:   {mode: approve}
      post_load:
        mode: approve
        deny_if: [{arg: rate, op: gt, value: 10000}]
      book_carrier:
        mode: approve
        deny_if: [{arg: vetting_verdict, op: ne, value: pass}]
      make_offer:
        mode: approve
        auto_if: [{arg: rate_to_target, op: lte, value: 1.05}]   # the tool computes this argument itself
      create_invoice:  {mode: approve}
      tracking_notify: {mode: auto}
  ```
- The middleware chain (built in phase 0): the built-in `HumanInTheLoopMiddleware` (`interrupt_mode="per_call"`, the `when` predicate from the policies) → `PolicyGuardMiddleware` (`deny` and a second check of the arguments after an edit) → `IdempotencyMiddleware` (key `thread_id:tool_call_id`). `deny` returns a refusal with a reason to the agent. `approve` pauses the graph through `interrupt`: what, why, arguments; the decisions are "approve", "edit", "reject".
- Approvals come from Telegram (inline buttons) or from the web queue. After the decision the graph resumes; the dispatcher's edit is put into the tool arguments.
- An external action goes through the **outbox**: record the intent → execute → mark it done. Retries and resumes do not create duplicate emails or postings.
- The approval log shows where the agent is always right. That is the basis for moving specific actions to `auto`.

---

## 8. Interfaces

**Telegram bot (aiogram 3):**
- A new load card to the assigned dispatcher. Assignment is round-robin (as in the old `distributor_telegram.py`) or by lane or client.
- Approval requests with buttons, alerts (tender deadline, late risk, fraud flag).
- Chat with the Dispatcher Assistant: "show reefer for tomorrow from NY", "post 30100001 at $1,250".
- Receiving POD and BOL photos from drivers; they go to Extraction.

**Web dashboard (FastAPI + Next.js):**
- A kanban of loads by status, a load card (event history, documents, correspondence, agent decisions with reasoning).
- Approval queue.
- **Connections:** choosing the main DB and connecting providers by class, OAuth flows (Google, Microsoft, QuickBooks), a connection check.
- Column mapping editor, policy editor, audit log, LLM spend.
- Chat with the assistant.

---

## 9. Repository structure

```
dispatcher-agent/
  pyproject.toml  uv.lock  .env.example  .gitignore  docker-compose.yml  Makefile  .github/workflows/
  src/dispatch/
    domain/          models.py  status.py  events.py
    ports/           storage.py mail.py loadboard.py rates.py vetting.py tracking.py eld.py
                     accounting.py factoring.py edi.py messaging.py mileage.py documents.py
    adapters/
      storage/       postgres/ sqlite/ mysql/ gsheets/ excel_graph/ excel_file/ airtable/
                     notion/ smartsheet/ monday/ tms_rose_rocket/ tms_alvys/ ... mock/
      mail/          gmail/ msgraph/ imap/ mock/
      loadboards/    dat/ truckstop/ lb123/ directfreight/ mock/
      rates/ mileage/ vetting/ tracking/ eld/ accounting/ factoring/ edi/ messaging/ documents/
    registry.py      # tenant config → adapter instances, capabilities → tools
    extraction/      # schema.py (ExtractedLoad), mapping.py (→ Load),
                     # templates/ — deterministic template parsers (ab_tender.py, ...)
    tools/           # neutral tools on top of the ports (pydantic argument schemas)
    policies/        # rule engine, YAML schemas
    prompts/         # intake.md extraction.md shipper_desk.md loadboard.md vetting.md ... (shared)
    flows/           # neutral steps and AgentSpec + graphs: tender, inbound, load_lifecycle,
                     # truck_dispatch, assistant
    runtime_langchain/  # create_agent, init_chat_model, policy middleware
    runtime_anthropic/  # agent loop on the Anthropic SDK, extraction through output_format
    infra/           # settings, db (system tables), secrets (encryption), queue, scheduler,
                     # outbox, audit, idempotency, tracing
    api/             # FastAPI: webhooks/, rest/, auth
    bots/telegram/
  web/               # Next.js
  tests/
    unit/  contract/ (shared suites for each port)  integration/  e2e/
    fixtures/emails/ (anonymized)
    evals/ (golden set for Intake and Extraction)
  dispatcher_project/   # old prototype — for reference only, delete the secrets
```

Stack: Python 3.12, `uv`, Pydantic 2, SQLAlchemy 2 + Alembic, FastAPI, aiogram 3, `httpx` + `tenacity`, `procrastinate` (queue and periodic jobs on top of Postgres, no Redis), `pypdf`, WeasyPrint, LangSmith or Langfuse for tracing, `ruff`, `mypy`, `pytest`.

---

## 10. Phases

Timelines are rough, for one full-time developer. Phases 6 and 7 can run in parallel with 2–5.

### Phase 0 — Foundation and spikes (≈1 week)
- Clean the secrets out of the old folder (§1), `git init`, `.gitignore`, repository skeleton, linters, CI.
- `docker-compose`: Postgres, api, worker. Settings through `pydantic-settings`.
- Domain models and the status machine, with unit tests.
- All `ports/`, `registry`, **mock adapters for each port**, a tool generator driven by capabilities.
- **Spike:** a tender graph with agents on both runtimes (`create_agent` on any model; Claude through the Anthropic SDK) + policies → `interrupt` → process restart → `Command(resume)` with `PostgresSaver`.
- Anonymized fixtures, golden set format.

**Done when:** `make test` is green; the spike graph pauses, survives a restart and continues after approval.

**Status (2026-12-08): done**, with differences from the plan:
- docker-compose has only Postgres for now. The worker arrived in phase 1 (`dispatch-spike worker`); the image and api will come with the dashboard.
- Besides the mock adapters, the `sqlite` storage is built. The `LoadRepository` contract test is shared by `memory` and `sqlite`.
- The spike is built as `flows/tender_graph.py` with the CLI `dispatch-spike --runtime langchain|anthropic`. Agents: extraction, shipper_desk and loadboard. One graph, two agent runtimes, which can be mixed per agent. The same e2e tests on both runtimes and in mixed mode; restart checked on SQLite and Postgres.
- Offline mode: a scripted chat model for `langchain` and a scripted Messages API for `anthropic` (the real client through httpx MockTransport); the scenarios are shared (`dispatch/testing/`). Tests and the demo run without a key. Wire tests check requests to the Anthropic API without a network.
- Linters: ruff and mypy (instead of pyright). CI: GitHub Actions.
- Not done yet: cleaning the secrets in `dispatcher_project/`. The folder is excluded from git; the owner must revoke the keys.

### Phase 1 — Inbound pipeline MVP, parity with the old project (≈2 weeks)
- Mail: Gmail (OAuth, push and polling, labels), IMAP. Idempotency by `Message-ID`.
- Intake and Extraction agents. The AB InBev template parser is ported from `parser.py`, with an LLM as the fallback, plus PDF attachments.
- Wave 1 storage: Postgres, SQLite, Google Sheets (mapping and presets) with contract tests.
- Records upsert and deduplication. Documents: load sheet PDF.
- Telegram bot: load card, assignment to a dispatcher, approvals. Policies v1 (everything external is `approve`).
- The `inbound` graph.

**Done when:** a tender email becomes a load in the chosen DB within a minute (switching Postgres ↔ Sheets by config only), the PDF is created, the card arrives in Telegram. Processing the email again does not create a duplicate. Extraction accuracy on the golden set is at or above the agreed threshold (I propose 95% by field).

**Status (2026-12-09): done.** Checked live on Gmail, SQLite and Telegram: in half a minute a tender email
becomes a load, a PDF and a card; the buttons take the run through to the reply to the shipper. Differences from the plan:
- Mail: Gmail through REST (httpx) and user OAuth, polling every 30 s, label `Dispatch/Processed`; IMAP + SMTP. Push through Pub/Sub is postponed: it needs a public HTTPS address and a topic in GCP, and polling fits within a minute.
- Which emails are read (the `inbox` section and CLI flags): by default the whole inbox, optionally one label or folder. The `new` mode reads only emails that arrive after the first run. The `recent` mode takes the last few days and checks the window once an hour: it picks up missed emails, failed runs and cards that did not arrive.
- The `inbound` graph is the extended tender graph (one thread per email): intake → extract → assign → documents → notify → price → shipper_desk → loadboard. There is no separate graph with a thread hand-off; the `start/resume/status` API is unchanged, and `process` is added (reprocessing is safe).
- Deduplication in two layers. The same email (`Message-ID`) is not processed twice. The same load in a new email (shipment number and company) does not create a second load: until the tender is answered, the load is updated and gets a new load sheet and a "Load updated" card; after the reply it stays as agreed, and people hear only about real discrepancies (a value was there and became different; notes and additions do not count).
- Telegram: our own minimal Bot API client on httpx instead of aiogram (it needs 6 methods, long polling and its own retries). Approval cards say in words what "Approve" will do ("Accept tender X?", "Post load X to load boards?"); editing arguments from Telegram comes later (for now through the CLI `resume --decision edit`).
- The load sheet is drawn from scratch (fpdf2): the old `LOAD_TEMPLATE.pdf` has no form fields and contains real data.
- Attachments: PDF text through pypdf; screenshots and scans are read by a model with image input (qwen3.6-plus, Claude) or by local OCR (RapidOCR, Tesseract) for text-only models.
- Documents are stored locally (`DISPATCH_DOCUMENTS_DIR`); Drive/S3 later, through the same interface.
- Golden set: 5 extraction cases, including a synthetic screenshot and scan, and intake labels. The 95% field threshold is met (`dispatch-spike eval`, live tests).

Postgres was checked on a real server (16): contract tests of the storage and the technical DB, restart from checkpoints, and the whole pipeline with the switch done by config only (load, both approvals, `posted`; checkpoints and the technical DB in the same place).

Google Sheets was checked on a real spreadsheet (the service account from the old project, the owner's test spreadsheet in `DISPATCH_TEST_SHEET_ID`): a live test (write, read, version conflict, search by shipment, leading zeros) and the whole pipeline with the switch done by config only, on a temporary tab (a row in the `tender_full` layout, 28 columns, status `posted`). Both temporary tabs are deleted; the worker's loads stay in SQLite.

IMAP was checked on Gmail (an app password in `.env`; the old project had only placeholders), read-only: login, search over 7 days, a label as a folder, downloading an unread email without marking it "read". Gmail allows its own IMAP keywords, so marking processed emails works without a separate folder. Marking and sending through SMTP were not run live: they change the mailbox and send an email.

Still to do: golden set cases from real mail, once anonymized emails are available.

### Phase 2 — Brokered flow: covering the tender (≈3 weeks)
- Pricing: OSRM miles, lane history, mock market rates.
- Shipper Desk: tender decision, draft reply, deadline monitor.
- Load Board: posting, updating and removing through the port (mock; the first real provider comes once there is access).
- Carrier Vetting: **FMCSA for real**; Highway, MCP and RMIS are mocks.
- Negotiation and Booking: carrier replies (email and Telegram), offers within policy, booking, rate con PDF.
- `load_lifecycle` (brokered) up to `DISPATCHED`, outbox, audit.

**Done when:** an E2E on mocks goes through "tender → pricing → accepted (approval) → posted → offers → vetting → booking (approval) → rate con sent". Every external action is in the audit log; a repeated resume does not repeat actions.

**Status (2026-12-12): done on mocks and run live**; the criterion is met: `tests/e2e/test_brokered_flow.py` goes all the way to `DISPATCHED` on both runtimes, on SQLite and Postgres, with two worker restarts in the middle. Every external action is in the audit log exactly once; repeated button presses and redelivered emails repeat nothing. Differences from the plan:
- `load_lifecycle` is a separate thread per load (`tenant:load:<id>`, `flows/lifecycle_graph.py`): price → shipper_desk → loadboard → waits for offers → vetting → negotiation → waits for the signature → dispatched. The waits are `interrupt` without a card; events (an offer, a signed rate con, `/dispatched`) go through the `events` queue in the technical DB. The inbound graph only creates the load and starts its thread.
- Outbox: the intent is recorded before the action. An action cut off in the middle is marked "in doubt"; Telegram gets one message about it, and the action itself is not repeated. Emails get a stable Message-ID; replies to them find the load through the `mail_links` table (which also holds the Message-ID that Gmail assigned).
- Pricing: miles from OSRM (the public FOSSGIS server by default, `base_url` for your own), coordinates offline from Census files (ZIP and city); without a server, a straight line × 1.18, flagged as such. Lane history from our own loads; the market is a mock. Code computes the price, without a model: target buy, max buy, margin, accept | decline | review. The margin thresholds in `pricing:` are placeholders; the real values are up to the owner.
- Deadline monitor: one reminder before the tender reply deadline, a message after the deadline. There is no automatic decline.
- Load Board: posting, rate change and removal through the port, mock only (the real provider once there is access). Posts are removed on booking and on the day after pickup.
- Offers: carrier emails (an MC/DOT and amount pattern, otherwise the `offer_intake` model) and `/offer` from dispatchers in Telegram. The amount, MC/DOT and address are stored in the offer, and the negotiation agent takes them only from there; from the email it sees only the carrier's terms in a few words, and the prompt tells it to treat them as data.
- Vetting: an FMCSA QCMobile adapter built on the documented fields. The live check waits for a key (`FMCSA_WEBKEY`); until then, a mock; the live test will flag fields that are not in the docs. Highway, MCP and RMIS are not built. Carriers are cached in memory and SQL storage; with Sheets they are vetted again each time.
- Negotiation: code picks the next step (`negotiation.py`): one counteroffer to the carrier (at the target buy, or at the max buy when the offer is above it), then booking or waiting. Both the counteroffer and the booking need approval. The example policies forbid a counteroffer above max buy and a booking without a `pass` verdict. Code computes the facts for the policies (`vetting_verdict`, `rate_to_max_buy`).
- Negotiation modes (`negotiation.mode`). `rules` (the default): the step runs without a model, through the same policies and cards. `agent`: the negotiation agent runs it, and the rules serve as the reference: each move is judged (audit `negotiation.judged`: right, missed, wrong_action, wrong_args, extra), a mismatch goes to the dispatcher, and `/negotiate` retries. `dispatch-spike eval negotiation` measures a model on 16 fixed cases (actions blocked by policy); `--recorded` summarizes the verdicts of live runs.
- Why: in the first live run, qwen-plus as the negotiation agent judged $900 against a max buy of $805 as "within limits", wrote that it had offered $732, and did not call a single tool. Nothing went out, but the dispatcher learned nothing either. Since then code computes the step, and the model is checked against it.
- Booking: a carrier snapshot in the load, `buy_rate`, the rate con PDF (without the shipper's rate) emailed to the carrier, removal from the boards; each action has its own outbox key. `DISPATCHED` comes from a reply with an attachment in the rate con thread or from `/dispatched`.

Live run (2026-12-12): our own Gmail (label mode `dispatch-test`) and Telegram, mock board and market, the owner's second address as the carrier, qwen-plus models, rule-based negotiation. The tender was accepted and posted ($732 target, $805 max), an offer of $900 → a counteroffer of $805 by email → reply "OK" → booked at $805, the rate con PDF by email, the posting removed → a signed reply with a PDF → `DISPATCHED`. Every external action ran once (outbox and audit), four cards were approved, no errors in the log. What the run found and what was fixed:
- The negotiation agent pretended it had done the step (see above): now code picks the step, and the default mode is rules.
- When sending through the API, Gmail replaces our Message-ID with its own (`…@mail.gmail.com`), and the reply refers to that one. Now the adapter reads the actual Message-ID after sending, and both are linked to the load. Before the fix, a reply without the load number in the subject got lost.
- In single-label mode (`--label`), carrier replies arrived without the label, and in Gmail you cannot put it on a single reply (only on the whole conversation, together with our email). Now the worker searches for its last 40 sent emails by Message-ID (`rfc822msgid:… OR …`) and reads new incoming emails from their conversations. Our own emails are not read in the process. This costs two extra list requests per poll when there are sent emails. IMAP still reads only the folder.

Still to do:
- FMCSA live, once there is a key.
- A booking or counteroffer that the dispatcher rejected will be proposed again by the rules on the next offer for the load (or on `/negotiate`).
- The negotiation agent is so far no better than the rules: it is needed once there are decisions the rules do not cover (carrier terms from emails). Turn on `agent` only after `eval negotiation` on the chosen model.

### Phase 3 — Carrier flow (dispatch service) (≈2 weeks)
- Fleet: trucks, drivers, availability. ELD port (Motive and Samsara as mocks; real providers with the client's key).
- Truck Dispatch: load search, ranking (RPM, deadhead, HOS, reload), evaluating broker offers.
- A broker's rate con becomes a load with `direction=carrier` through Extraction. Dispatch instructions to the driver.

**Done when:** for a free truck, the agent produces a ranked shortlist with reasons. Booking goes through approval; the load is created from the broker's rate con.

**Status (2026-12-14): done on mocks and run live**; the criterion is met. `tests/e2e/test_carrier_flow.py` goes through "`/free` → ranked shortlist with reasons → bid to the broker (approval) → broker's rate con → a `direction=carrier` load in BOOKED on the truck → driver instructions → DISPATCHED" with two worker restarts. Run variants: SQLite and Postgres; both instruction modes; fleet from config, from the DB and from Google Sheets; `rules` and `agent` modes on both runtimes. Every external action is in the audit log exactly once; repeated presses and emails repeat nothing. Differences from the plan:
- Dispatch service: several carrier clients with their own MC/DOT; our own fleet is one client. A load carries a `TruckAssignment` (truck, driver, client). Carrier loads are kept apart from brokered ones: duplicate checks tell the direction apart, carrier offers attach only to brokered loads, and only a rate con starts a carrier load's run.
- Fleet; the `DISPATCH_FLEET_SOURCE` flag picks the source:
  - `config`: trucks in YAML with no people; names and Telegram ids in `.env` (`CARRIERS`, `DRIVERS`); YAML with a name or email is rejected;
  - `storage`: a `fleet` table in SQLite/Postgres (`dispatch-spike fleet import`) or a denormalized `Fleet` tab in Google Sheets. The tab has one row per truck; unreadable rows are left out of the fleet, and `/fleet` names them.
  
  `/free` and `/busy` marks are stored in the technical DB in both modes: one open mark per truck, and it expires after 48 h.
- Truck Dispatch: code ranks, without a model (`truck_dispatch.py`). Deadhead is computed offline, plus RPM and all-in, market, HOS, reload for the top options, and a broker check by rules for brokers (authority active, not out of service). Not `vet()`: that one fails brokers without cargo insurance. Excluded loads come with a reason; code computes the bid.
- `agent` mode: the agent picks options from the same facts, without the rules' scores, and the rules judge the choice (audit `truck_dispatch.judged`). `eval truck_dispatch` on 9 fixed cases: the offline scripted agent scores 9/9; an agent that takes the highest-paying loads gets caught (1/9).
- Booking with the broker: by email (two presses: the option, then a card with the exact email and amount; policy `bid_load`) or by phone (`/booked`). The load is created from the broker's rate con. The truck is found by the bid thread, by the client's MC, by a bid to the same broker for the same city and day, or by a phone booking; otherwise a "Which truck?" card arrives.
- Driver instructions: code builds the text from the rate con; the rate is included only with `show_rate`. The `DISPATCH_DRIVER_MESSAGES` flag:
  - `driver`: the bot messages the driver after approval; the chat id goes into neither the thread, nor the audit log, nor the cards;
  - `dispatcher`: the text goes to the dispatcher, who forwards it and presses "Sent".
- Boards and ELD are mocks. The board mock makes up loads between real cities or takes seeded ones (`matches`); the ELD mock returns positions and HOS from its options. For a trial run, `broker_email_env` sends bids to your own mailbox from `.env`.
- In the Google Sheets loads tab, the Carrier column is filled in after booking: the carrier, and for a carrier load also the truck.

Live run (2026-12-14):
- Setup: the owner's Gmail (label mode `dispatch-test`) and Telegram, the mock board and ELD, the owner's second mailbox as the broker (`broker_email_env`), the owner's Telegram as the driver (`DISPATCH_DRIVER_MESSAGES=driver`). Rules mode; models qwen-plus and qwen3.6-plus.
- `/free 101 Savannah, GA`: the board gave 25 loads. The card showed 5 picks; 11 loads were set aside with reasons.
- Bid #1 (Savannah, GA → Memphis, TN, 647 mi, $1,950) was approved, and one email went to the "broker".
- The broker replied in the bid's thread with a rate con PDF. The load was booked on truck 101 ("an answer to our bid"), and the availability closed. Stops, appointments (each in its stop's time zone), weight and rate matched the PDF.
- The driver's message was approved, the bot wrote to the driver, and the load became DISPATCHED.
- Each outside action ran once (outbox and audit), nothing was in doubt, both runs finished, and the log had no errors. The model was called twice: intake and the rate con's extraction.

What the run showed:
- The pickup and delivery numbers (PU-…, DL-…) went to the load's PO list instead of their stops. The driver sees "PO: PU-77410, DL-33019" rather than each number at its stop.
- The trailer length in "53' Dry Van" was not extracted (the golden case has the same gap).
- The broker's terms for the carrier ("sign and return this confirmation") reach the driver among the notes.

Still to do:
- Per-stop pickup and delivery numbers from a rate con, and notes for the driver kept apart from terms for the carrier.
- Live boards (DAT, Truckstop) and ELD (Motive, Samsara), with the client's keys.
- `eval truck_dispatch` live on the chosen model, before turning on `agent`.
- Left out of the phase:
  - broker emails offering loads, as shortlist candidates;
  - "load already covered" replies;
  - signing the rate con and returning it to the broker (the instructions card is a reminder);
  - a warning when two trucks bid on the same load;
  - editing the bid amount from Telegram.

### Phase 4 — Tracking and trip documents (≈2 weeks)
- Tracking: Macropoint, Trucker Tools and ELD ports (mocks; real providers once there is access), check call schedule, ETA risk, notifications, EDI 214 (mock).
- POD and BOL from the driver through Telegram → Extraction → `POD_RECEIVED`.

**Done when:** simulated tracking events take a load to `DELIVERED`; a late risk raises an alert.

### Phase 5 — Billing and EDI (≈2 weeks)
- Billing: QuickBooks (sandbox, for real), Xero, factoring (mocks), carrier payment, payment tracking.
- EDI port: Orderful and Stedi (mocks): 204 in, 990, 214, 210.

**Done when:** a load with a POD becomes a draft invoice in the QuickBooks sandbox (after approval), and payment status is tracked.

### Phase 6 — Storage expansion (in parallel, ≈2–3 weeks in total)
- Wave 2: Excel (Graph and file), Airtable. Wave 3: Notion, Smartsheet, monday.com. Wave 4: TMS adapters as access comes in.
- Mapping wizard, syncing manual edits, and conflict resolution.

**Done when:** every adapter passes the shared `LoadRepository` contract suite, and the whole phase 2 E2E is green on any backend.

### Phase 7 — Web dashboard and assistant (in parallel, ≈3 weeks)
- FastAPI REST and authentication, Next.js: kanban, load card, approvals, connections, policies, mapping, audit, spend.
- Dispatcher Assistant in Telegram and on the web.

### Phase 8 — Production hardening (≈1–2 weeks)
- Tracing, metrics, alerts. LLM cost limits, backups, secret rotation, rate limiting of webhooks.
- Evals in CI, a load test on historical mail. Deploy to Cloud Run or a VPS, runbook.
- Check the multi-tenant groundwork: isolation by `tenant_id` in all queries and in thread_id.

---

## 11. Testing and quality evaluation

- **Unit:** domain, status machine, policies, template parsers, mapping formatters.
- **Contract suites:** one test set per port, parametrized over all adapters (mock, Postgres, a Sheets emulator, etc.).
- **Integration:** record/replay HTTP (`respx` or `vcrpy`) for external APIs, a separate Sheets test sheet, and the QuickBooks sandbox.
- **Graph E2E:** on mocks, with scenarios for approval, rejection, edit, and a restart in the middle of the process.
- **Evals:** a golden set of 30–50 anonymized emails from different shippers and brokers (needed from the client). Metrics: Intake classification accuracy, Extraction accuracy by field, the share that goes to HITL. Run in CI when prompts or the model change.

---

## 12. Observability, cost, security

- Tracing of every graph and agent run (LangSmith or Langfuse) with `tenant_id`, `load_id`, cost.
- `ModelCallLimitMiddleware` and `ToolCallLimitMiddleware` limits per agent and per run, a spend report in the dashboard.
- Connection secrets are encrypted (Fernet or KMS); OAuth scopes are minimal (for example, `spreadsheets` instead of full `drive`).
- PII in logs is masked (`PIIMiddleware` or our own redactor).
- Quarantine of untrusted input (§2.4), a tool allowlist per agent, mandatory carrier vetting before booking.

---

## 13. Risks

| Risk | Mitigation |
|---|---|
| No access to paid APIs (DAT, Truckstop, Highway, Macropoint…) | Mock adapters and contract tests; a real provider plugs in with no changes to the agents; ask the client for access early |
| A spreadsheet as the main DB: concurrent edits, limits, no transactions | Optimistic locking, batching, backoff, edit sync with conflicts going to approval; the technical layer in Postgres |
| Extraction errors on emails in new formats | Template parsers, per-field confidence, HITL on low confidence, golden set |
| Prompt injection and fraud (double brokering, fake MCs) | Quarantine, policies in code, mandatory vetting, fraud flags in Vetting |
| LLM cost under a stream of emails | Deterministic nodes where an LLM is not needed; `effort` per agent; limits; measuring on evals before deciding on cheaper models |
| Varied or closed TMS APIs | A separate wave 4, only with real access from the client |
| Time zones in tenders | tz-aware dates, normalization by ZIP or city, tests for EASTERN and CENTRAL |

---

## 14. Open questions (they do not block phase 0)

1. The company's mail: Google Workspace or Microsoft 365? (We build Gmail first, as in the old code.)
2. Dispatcher assignment rule: round-robin, by lane or by client?
3. 30–50 anonymized sample emails: tenders from different shippers, broker offers, rate cons, POD.
4. Which load boards and services does the company subscribe to, and who will request API access?
5. Starting policy thresholds: target margin, maximum rate deviation, working hours.
6. Is `LOAD_TEMPLATE.pdf` still current? Are branded rate cons and invoices needed?
7. Which TMSs are actually in use (at the company or at potential clients)?
