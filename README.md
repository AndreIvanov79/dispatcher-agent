# dispatch-agent

An agent application on LangGraph for a small freight dispatch company. It works both ways:
brokered coverage of shippers' tenders, and a dispatch service for client carriers' trucks. Each
agent owns its part of the flow. Storage and outside platforms plug in as adapters and can be
swapped; outside actions go through configurable policies with a dispatcher's approval.

**One orchestrator, two agent runtimes.** The flow is always a LangGraph graph: state,
checkpoints, a pause for approval and a resume from another process. Each agent in the graph
runs on one of two runtimes:

| Runtime | How the agent works | Models |
|---|---|---|
| `langchain` (default) | `create_agent` + policy middleware | any: cloud (Qwen on Alibaba Cloud, DeepSeek, GLM, MiMo, Mistral, Meta, Venice, OpenRouter, OpenAI, Gemini…) or local (Ollama, vLLM, LM Studio) |
| `anthropic` | its own agent loop on the Anthropic SDK, no LangChain model layer | Claude (Opus 5.5 by default): adaptive thinking, effort, server-side fallback, prompt caching, streamed tool input |

Tools, policies, adapters, prompts and the graph are shared. The runtime is chosen for the whole
company or per agent.

The full plan is in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Done:
- **phase 0**: the foundation, the tender graph on both runtimes;
- **phase 1**: the inbound pipeline (email → load in the chosen database → PDF → card in
  Telegram → approvals by button), checked live on Gmail (API and IMAP), SQLite, Postgres,
  Google Sheets and Telegram;
- **phase 2**: the brokered flow (tender → price → posting → carriers' offers → vetting →
  negotiation → booking → rate con → dispatched), run live;
- **phase 3**: the carrier flow for client trucks (free truck → shortlist → bid to the broker →
  the broker's rate con → booking → driver instructions → dispatched), run live on mock load
  boards and ELD.

Details are in the plan's status notes.

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make install        # uv sync
make check          # ruff + mypy + pytest (offline: no network, no key)
```

### Spike: tender → load → price → accept (approval) → post (approval)

Offline mode makes no API calls: `langchain` gets scripted chat models, `anthropic` a real
`AsyncAnthropic` client against a scripted Messages API. Both run the same scenarios.

```bash
uv run dispatch-spike run tests/fixtures/emails/tender_starred_anon.txt --offline
uv run dispatch-spike --runtime anthropic run tests/fixtures/emails/tender_starred_anon.txt --offline
```

`--runtime langchain|anthropic` overrides the config's runtime for every agent; give it to
`resume` as well.

The graph stops at `accept_tender` and prints the thread id. The decision can come from
**another process**: the paused state lives in the checkpointer, not in memory.

```bash
uv run dispatch-spike resume --thread <id> --decision approve --offline
```

Next the graph stops at `post_load`. The rate can be changed before posting:

```bash
uv run dispatch-spike resume --thread <id> --decision edit --args '{"rate": 700}' --offline
```

```bash
uv run dispatch-spike show --thread <id>     # the thread's state and the load's status
```

Other options: `--decision reject --message "reason"`; `-v` prints audit events. Sending the
same email again does not make a second load. `make clean-data` removes the demo data.

### Your own model (`langchain` runtime)

The model is set in `config/tenant.yaml` (copy it from `config/tenant.example.yaml`; the file is
local and stays out of git), the key in `.env` (copy it from `.env.example`). Popular providers
have presets: the API address and the key's variable are known, only the model and the key are
needed.

| Provider | `model` | Key in `.env` | Install |
|---|---|---|---|
| Alibaba Cloud (Qwen) | `alibaba:qwen-plus` | `DASHSCOPE_API_KEY` | `uv sync --extra openai` |
| Z.ai (GLM) | `zai:glm-5.1` | `ZAI_API_KEY` | `uv sync --extra openai` |
| Xiaomi MiMo | `mimo:mimo-v2.5-pro` | `MIMO_API_KEY` | `uv sync --extra openai` |
| Venice | `venice:<model>` | `VENICE_API_KEY` | `uv sync --extra openai` |
| DeepSeek | `deepseek:deepseek-chat` | `DEEPSEEK_API_KEY` | `uv sync --extra deepseek` |
| Mistral | `mistralai:mistral-large-latest` | `MISTRAL_API_KEY` | `uv sync --extra mistral` |
| OpenRouter | `openrouter:<vendor>/<model>` | `OPENROUTER_API_KEY` | `uv sync --extra openrouter` |
| Meta (Meta Model API) | `meta:<model>` | `MODEL_API_KEY` | `uv sync --extra meta` |

Providers rename their models; take the names from the provider's model list. The OpenRouter
preset sends `provider.require_parameters: true`, so a request goes only to models that support
tools and structured output. Without it the `openrouter/free` router sent the request to a 1.7B
model that ignores tools. Free models are slow (tens of seconds per call) and unstable: good for
a try, not for work.

```yaml
# config/tenant.yaml
agent_runtime: langchain
langchain:
  agents:
    default: {model: "alibaba:qwen-plus"}
    extraction: {model: "deepseek:deepseek-chat"}   # an agent may have its own provider
```

```bash
# .env
DASHSCOPE_API_KEY=sk-...
DEEPSEEK_API_KEY=sk-...
```

`base_url` in the config overrides the preset's address: another Alibaba Cloud region (each
region has its own key), the GLM China address, Coding Plan or Token Plan. `api_key_env`
overrides the variable's name, e.g. for two accounts of one provider. The address options are
listed in `config/tenant.example.yaml`.

Anything that is not a preset goes to `init_chat_model` as is: `ollama:qwen3:8b` with `base_url`
(local, no key), `openai:<model>` with `base_url` and `api_key_env` (vLLM, LM Studio),
`openai:gpt-5`, `google_genai:...`, `groq:...`.

**Structured output** is needed by the extraction step. It is one model call without tools
(`with_structured_output`), not an agent. Providers differ in what they accept:
`structured_output: provider` is a JSON schema, `tool` a forced tool call, `auto` the preset's
choice (a JSON schema for Alibaba) or the integration's default. If a provider rejects the
request, switch the mode. Provider-specific fields go into `options`, e.g.
`options: {extra_body: {enable_thinking: false}}` for Qwen thinking models. The qwen3.6-plus
model takes a JSON schema for plain JSON mode and does not follow the schema: it needs
`structured_output: tool` (an error about `json_object` says the same).

### Screenshots and scans

A tender often comes as a picture: a screenshot in the email body, a photo or a PDF scan without
a text layer. Such pictures are read one of two ways, chosen per agent:

| The agent's model | What happens | Setting |
|---|---|---|
| reads images (qwen3.6-plus, Qwen-VL, GPT, Gemini, Claude) | the images go to the model with the email's text | `reads_images: true` (the `anthropic` runtime always reads them) |
| text only (qwen-plus, DeepSeek, local ones) | local OCR turns the image into text, a table becomes lines `a \| b \| c` | `ocr.engine: rapidocr` (default) or `tesseract` |

```yaml
langchain:
  agents:
    default: {model: alibaba:qwen-plus}                # sorting mail: text, OCR when needed
    extraction:
      model: alibaba:qwen3.6-plus                      # reads images, $0.5/$3 per 1M tokens
      reads_images: true
      structured_output: tool
      options: {temperature: 0, extra_body: {enable_thinking: false}}
ocr:
  engine: rapidocr        # uv sync --extra ocr; tesseract: apt install tesseract-ocr + --extra tesseract
```

- Signature logos (images in the body under 300×300) are skipped. Up to 8 images are read, and
  up to 4 pages of each scan. Images are re-encoded as JPEG, at most 3000 px on the long side.
- Intake looks at images only when the email has almost no text (an email that is just a
  screenshot). That is enough to tell the email's type and costs no extra tokens.
- OCR runs on this machine: pages cost nothing and do not leave it at this step. It takes about
  2–10 seconds per image on a CPU; the RapidOCR (PP-OCR) models ship with the package. OCR
  renders tables worse than a model that sees the image. With neither, the image is marked in
  the model's text as unread.
- Checked on a synthetic screenshot and scan of a tender from the golden set
  (`tender_screenshot_anon`, `tender_scan_anon`). Field accuracy: qwen3.6-plus on the image
  97–100%, qwen-plus on RapidOCR's text 100%.

Check a provider with a real key (paid calls):

```bash
DISPATCH_TEST_MODEL=alibaba:qwen-plus uv run pytest -q -m live -k langchain
```

### Claude (`anthropic` runtime)

Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`, then run the commands without
`--offline` with `--runtime anthropic` (or `agent_runtime: anthropic` in the config). Effort is
set per agent in the `anthropic.agents` section. The calls are paid.

### Mixed mode

```yaml
agent_runtime: langchain                 # a local model reads the emails
agent_runtime_overrides:
  shipper_desk: anthropic                # tender decisions and posting: Claude
  loadboard: anthropic
```

With `--prefer-llm` the template parsers are skipped and the model does the extraction. Live
tests: `make test-live` (Claude when `ANTHROPIC_API_KEY` is set, any other model when
`DISPATCH_TEST_MODEL` is set, e.g. `alibaba:qwen-plus`).

> The `ant` command on this machine is Apache Ant, not the Anthropic CLI. The key is set in
> `.env` or an environment variable.

## Service: email → load → Telegram

```
email → intake (email type) → extraction (text, PDF, screenshots and scans) → load in the database
      → dispatcher round-robin → load sheet PDF → card in Telegram
      (the same shipment in a new email → the same load: an update or a list of differences)

each brokered load has its own run (waits days for events, survives restarts):
  price (miles, market, own history) → "accept?" → "post?" → waits for offers
  → a carrier's email or /offer → carrier vetting → negotiation: "counter?" or
    "book?" → rate con PDF to the carrier, load taken off the boards
  → the signed rate con in reply or /dispatched → dispatched
```

What to set up: settings go in `config/tenant.yaml`, and every token, password, person and their
ids only in `.env` (commented examples: `config/tenant.example.yaml`, `.env.example`). The config
without `.env` can be handed to anyone: it holds nothing personal, and the system refuses
dispatcher ids in the YAML.

1. **Load storage** (`storage`): `sqlite`, `postgres` or `gsheets`. Switched by the config
   alone. Google Sheets: `uv sync --extra sheets`, a service account key in
   `GOOGLE_APPLICATION_CREDENTIALS`, the spreadsheet shared with the account's email,
   `DISPATCH_SHEET_ID`. Columns: the `tender_full` / `dispatcher_board` presets from the old
   project, or your own. The system leaves people's own columns and hand-typed rows alone.
2. **Mail** (`providers.mail`):

   **Which emails are read** (the `inbox` section in `config/tenant.yaml`; the `worker` and
   `mail check` flags override it):

   | Setting | Flag | What it does |
   |---|---|---|
   | no `label` (default) | `--all-mail` | the whole inbox: senders label nothing, the mailbox is a work one |
   | `label: Load Tenders` | `--label NAME` | only emails with this Gmail label / in this IMAP folder (a trial on a personal mailbox, your own mail filter). Replies to our emails (counter, rate con) are read without the label too: Gmail cannot put it on a single reply. IMAP reads only the folder |
   | `scan: new` (default) | `--scan new` | only emails that arrive after the worker first starts; older ones stay with people, no cards for tenders already answered |
   | `scan: recent`, `recent_days: 7` | `--scan recent --days 7` | the last days' emails as well, and every `check_minutes` (60) a check of that window |

   The check in `recent` mode compares the window's list of emails with the worker's records.
   Only emails that need work are downloaded. It picks up:
   - an email that was never processed (e.g. marked in the mailbox, but with no record);
   - a run stopped by an error: it goes on from the failed step;
   - an approval card that never reached Telegram: it is sent again.

   If anything is found, one summary comes to Telegram. Emails set aside after 3 failed
   attempts were already reported to people and are not touched again.
   `uv run dispatch-spike mail check` shows what the worker will read, changing nothing.

   Every email in the work mailbox is sorted. Rules first; if they cannot tell, one call to a
   cheap model (qwen-plus, a fraction of a cent per email), and the email's text goes to that
   model's provider.

   - Gmail: `uv sync --extra gmail`, an OAuth client of type "Desktop app" in Google Cloud
     Console, then `uv run dispatch-spike mail auth --client-secret path/to/client_secret.json`:
     after the sign-in in the browser it writes `GMAIL_CLIENT_ID`, `GMAIL_CLIENT_SECRET` and
     `GMAIL_REFRESH_TOKEN` to `.env` (keep the client JSON outside the project; the access token
     lives only in memory). Processed emails get the `Dispatch/Processed` label. It shows in the
     label list, but not on every email; read status does not change.
     How long the consent lasts: for Google Workspace choose the "Internal" type, and the token
     does not expire; with "External" in "Testing" status Google revokes the refresh token
     after 7 days, and `mail auth` has to be repeated (or publish the app: the sign-in keeps an
     "app not verified" warning). When the token is revoked, the worker does not crash: it
     writes to Telegram once, buttons keep working, and mail is checked every 5 minutes until
     `mail auth` is run again (no restart needed).
   - IMAP (any mail): the host in the config, `IMAP_USERNAME` and an app password
     `IMAP_PASSWORD` in `.env`. Processed emails get the `$DispatchProcessed` flag (or are moved
     to a folder).
   - A check without side effects (marks nothing, creates nothing):
     `uv run dispatch-spike mail check`.
3. **Telegram** (`providers.messaging: telegram`): a bot from @BotFather, its token in `.env`
   (`TELEGRAM_BOT_TOKEN`). Check: `uv run dispatch-spike telegram me`. Each dispatcher writes
   `/start` to the bot; `uv run dispatch-spike telegram ids` prints ready lines for `.env`
   (`DISPATCHERS`, and `TELEGRAM_GROUP_CHAT_ID` if someone wrote `/id` in the group), confirming
   nothing. A group is optional: new loads' cards go there too, and without a group the first
   dispatcher gets the system messages.
4. **Dispatchers** (`.env`: `DISPATCHERS=Anna:111111111,Boris:222222222`): new loads go to them
   round-robin. Any dispatcher on the list may press the buttons; a decision is taken once. A
   carrier's offer by phone is entered in the bot: `/offer 30100001 MC123456 2100 [email]` (or
   `DOT1234567`); carriers' emails with a price for a posted load are read on their own (by the
   load number in the email, or as a reply to our email). Every carrier is vetted, then the code
   picks the next step: book, one counter by email, or wait (rules in
   `src/dispatch/negotiation.py`). The counter and the booking go through approval; a policy
   forbids booking a carrier that failed vetting. The rate con PDF goes to the carrier by
   email. A signed reply with an attachment, or `/dispatched 30100001`, makes the load
   dispatched. `/negotiate 30100001` looks at the offers again (e.g. after a card rejected by
   mistake).

   Negotiation (`negotiation.mode`): `rules` by default, the step runs without a model. In
   `agent` mode the negotiation agent carries it out on its model, and the rules are the
   reference: every move of the agent is judged (audit `negotiation.judged`), and when it
   differs from the rules (missed the step, another tool, another amount) the dispatcher gets a
   message. Measure the model before switching:

   ```bash
   uv run dispatch-spike eval negotiation             # 16 cases, the model against the rules (paid)
   uv run dispatch-spike eval negotiation --offline   # the same with scripted models
   uv run dispatch-spike eval negotiation --recorded  # verdicts on live loads, no calls
   ```

   In the eval, counters and bookings are blocked by policy: nothing goes out.
5. **Miles and carrier vetting** (`providers.mileage`, `providers.vetting`; mocks by default):
   - `mileage: [{provider: osrm}]`: road miles from an OSRM server. The default is the public
     FOSSGIS server: free, best effort and not for commercial load; for work, run your own
     (`base_url`). Places are found offline by ZIP or "City, ST", and only two coordinates go
     to the server. Server down: the straight line × 1.18, marked as an estimate.
   - `vetting: [{provider: fmcsa}]`: FMCSA QCMobile, the `FMCSA_WEBKEY` key in `.env`. Fail: not
     allowed to operate, inactive authority, out of service, an unsatisfactory rating, no
     insurance; warn: authority younger than 90 days, a conditional rating, an email unlike
     FMCSA's. A fresh check (a day) comes from the carrier cache in SQLite or Postgres.

Running it:

```bash
uv run dispatch-spike worker            # mail every 30 s + Telegram long polling
uv run dispatch-spike worker --once     # one pass over the mail (cron, debugging)
uv run dispatch-spike worker --offline  # no model calls (scripted models)
```

Reliability: an email is claimed in the system database by its `Message-ID` (across workers and
restarts); each email has its own graph run, and so does each load. Outside actions (the reply
to the shipper, posting, emails to the carrier, removing from the boards) go through an outbox:
what was done is not repeated, and what broke off midway is not silently repeated either: it is
reported once in Telegram. Every outside action and approval decision is in the system
database's audit. A failed run goes on from the failed step; after three failures the email is
set aside and a message comes to Telegram. If the worker process is killed in the middle of an
email, the claim expires after 10 minutes and the email is picked up again. Delivering an email
again makes neither a second load nor a second card.

The same load in a new email (forwarded, a reminder, a corrected tender) is recognized by the
shipment number and the company, and there is no second load:
- until the tender is answered, the load takes the new values (empty fields in the email do not
  erase old ones). Telegram gets a list of changes and a "Load updated" card with a new load
  sheet. Our price (`buy_rate`) and waiting buttons stay;
- after the answer (accepted, declined, later) the load stays as agreed, and people hear only
  about real differences: the load had one value and the new email another (a time, an
  address, the weight, the rate). Changing what was agreed is for them and the shipper to
  decide. What the email only adds (a company missing from the first email) and notes do not
  count as differences: two readings of one email never word free text the same way;
- nothing new: one line, "came again, nothing new".

Accuracy on the golden set (paid: one model call per case):

```bash
uv run dispatch-spike eval extraction   # field accuracy, target 95%
uv run dispatch-spike eval intake       # classification accuracy
uv run dispatch-spike eval negotiation  # the negotiation agent's moves against the rules, target 95%
uv run dispatch-spike eval truck_dispatch  # the agent's picks for a free truck against the rules
```

### Postgres for the technical state

By default checkpoints are written to `data/checkpoints.sqlite`. For Postgres:

```bash
make db-up          # docker compose: postgres:16 on 127.0.0.1:5433
make test-postgres  # the "pause → restart → resume" test on AsyncPostgresSaver
```

To run the spike on Postgres, set
`DISPATCH_CHECKPOINTER_URL=postgresql://dispatch:dispatch@localhost:5433/dispatch` in `.env`.
For docker, the user must be in the `docker` group.

## Client trucks: free truck → load → driver

The dispatch service runs trucks for several client carriers: owner-operators with their own
MC/DOT. Your own fleet is a single client.

```
/free 101 Savannah, GA → loads from the boards → shortlist (code; or an agent judged by the rules)
  → "✉️ Bid #n" → card with the email to the broker (approval) → email to the broker
  → the broker's rate con in reply (or /booked after a call) → load BOOKED on truck 101
  → driver instructions: the bot writes to the driver (approval) or the dispatcher forwards them
  → dispatched
```

Each "free" mark has its own run (`tenant:truck:<av_id>`), and a load has its own after the
booking, like brokered loads. Outside actions go through the outbox and the audit. Load boards
and ELD are mocks for now: live DAT/Truckstop and Motive/Samsara need the client's contracts
and keys.

1. **Fleet** (`DISPATCH_FLEET_SOURCE` in `.env`):

   | Source | Trucks and clients | People (names, Telegram ids) |
   |---|---|---|
   | `config` (default) | `fleet:` in `config/tenant.yaml`: MC/DOT, units, equipment, length, home base, ELD ids, the truck's own limits | `.env`: `CARRIERS="MC:Name"`, `DRIVERS="Name:telegram_id:unit"` |
   | `storage` + SQLite/Postgres | the `fleet` table of the main database, filled once: `uv run dispatch-spike fleet import` (from the config and `.env`, with the same ids) | the same place |
   | `storage` + Google Sheets | the `Fleet` tab (`fleet_worksheet`), kept by people | the same place |

   The config refuses a name or an email in `fleet:`: people go only to `.env` or your
   database. `uv run dispatch-spike fleet show` prints the fleet as the worker sees it, without
   Telegram ids.

   **The Fleet tab.** One row per truck:
   - the truck's columns: Unit, Equipment, Length ft, Home, Max deadhead mi, Min RPM, Avoid
     states, ELD vehicle;
   - then the client's: Client, MC, DOT, Client email, Client phone;
   - then the driver's: Driver, Driver phone, Driver Telegram id, ELD driver.

   A client with three trucks repeats on three rows. A client or driver with no truck gets a
   row of their own. Rows can be typed by hand, without ids: a truck is `tr_<unit>`, a client
   `cr_mc<MC>`, a driver `dr_<unit>`. The system leaves people's own columns and their order
   alone.

   A row that cannot be read is left out of the fleet, and `/fleet` names it by row and column.
   For example: an unknown equipment, a home that is not "City, ST", a Telegram id that is not
   digits, one truck on two rows. The tab is made on the first save. In the loads tab, the
   Carrier column shows the carrier once a load is booked, and for a load our truck hauls the
   truck as well ("…, truck 101").
2. **Marks** (Telegram commands, for dispatchers only):
   - `/free 101 Savannah, GA [12/15 [08:00]]`: the truck is free at this place from this time.
     Without a place, the ELD position is used. The mark expires after `free_for_hours` (48 h).
   - `/busy 101`: take the mark off.
   - `/fleet`: clients, trucks, drivers, which trucks are free where, unreadable fleet rows.

   A driver writes `/start` to the bot once, and the bot tells them their id. Without that,
   Telegram does not let the bot write to the driver.
3. **Shortlist** (the `truck_dispatch` section). The code searches the boards for loads that fit
   the truck's equipment, within the empty-miles radius, on the pickup days. For each load it
   computes:
   - empty miles: offline, the straight line × 1.18; with `road_miles: true`, by road for the
     best ones;
   - loaded miles, $/loaded mile and all-in, the rate against market;
   - whether the driver makes the pickup and the delivery on their hours (HOS from the ELD);
   - reloads out of the delivery city, for the best ones only;
   - the broker: authority active, not out of service.

   Loads that break a rule are set aside with the reason. The rules: length, weight, an avoided
   state, too far, cannot make it, too little $/mile, the broker. The card goes to whoever
   marked the truck free: the picks with their reasons and the bid amount (the code computes
   it), and the buttons "✉️ Bid #n", "🔄 Refresh", "✖ Done". After a refresh, the old card's
   buttons no longer work.

   `truck_dispatch.mode: agent`: the `truck_dispatch` agent picks the loads and their order on
   its model. It sees the same facts, but not the rules' points. The rules judge its list: the
   first pick must be among the rules' top three, nothing set aside, only known loads. The
   verdict goes to the audit as `truck_dispatch.judged`, and the dispatcher gets a message when
   it differs. The bid is always the code's. If the model is down, the card shows the rules'
   list. Measure the model before switching:

   ```bash
   uv run dispatch-spike eval truck_dispatch             # 9 cases on the seeded board (paid)
   uv run dispatch-spike eval truck_dispatch --offline   # with scripted models
   uv run dispatch-spike eval truck_dispatch --recorded  # verdicts of live runs, no calls
   ```
4. **Bid to the broker.** "Bid #n" brings an approval card: the exact email, the address and the
   amount. Then one email goes to the broker with the unit, equipment, place, date and the
   client's MC. The `bid_load` policy can send without a card (`mode: auto`) or forbid on the
   facts the code computed (`rate_to_min_rpm`, `deadhead_miles`, `market_pct`,
   `broker_check`).
   - A load with no email gets a hint to call. Agreed by phone: `/booked 101 #2 1850` (truck,
     number on the shortlist, rate).
   - A broker's answer that is not a rate con goes to the dispatcher.
5. **Rate con → booking.** The broker's rate con looks for its truck, most certain first:
   1. a reply in our bid's thread;
   2. the client's MC/DOT in the email or an attachment;
   3. a bid to this broker on the same pickup city and day ±1;
   4. a load booked by phone.

   If none is found, a "Which truck?" card comes with the trucks and a "Not ours" button. The
   `direction=carrier` load goes to BOOKED with the truck, the driver and the client, and the
   truck's mark closes. A corrected rate con updates the stops and refs; a different rate is a
   message to the dispatcher.
6. **Driver instructions** (`DISPATCH_DRIVER_MESSAGES` in `.env`). The code writes the text from
   the rate con: stops with addresses, windows and refs, equipment, weight, the broker's numbers
   and notes. The rate is added only with `show_rate: true`.
   - `dispatcher` (default): the dispatcher gets a card with the text to forward and a reminder
     to sign the rate con back to the broker. "✅ Sent" or `/dispatched` → dispatched.
   - `driver`: an approval card with the exact message, then the bot writes to the driver →
     dispatched (the `dispatch_driver` policy). The driver's Telegram id appears neither in the
     cards nor in the audit. If the message did not go out (rejected, no id, the driver never
     wrote to the bot), the dispatcher gets the text to forward with the reason.

   A load booked by phone waits for its rate con before the instructions: the board gives only
   the city.

**A trial run on the mock board.** The mock makes up loads between real cities around the truck,
and their brokers are made up too: a bid to their `.example` addresses goes nowhere. The mock's
`broker_email_env: DISPATCH_TRIAL_BROKER_EMAIL` option sends every bid to your second mailbox,
named in `.env`. You can answer such a bid with your own rate con.

## How it is built

```
src/dispatch/
  domain/        models (Load, Stop, Rates, Offer, Carrier...), the status machine, time
                 zones, the load's repeats in new emails (repeats.py), the price check (pricing.py)
  ports/         Protocol interfaces: storage, fleet, mail, loadboard, rates, mileage, vetting,
                 tracking, eld, accounting, factoring, edi, messaging, documents
  adapters/      mock/ for every port; storage/ (sqlite, postgres, gsheets + the Fleet tab), mail/
                 (gmail, imap + a shared MIME parser), messaging/telegram, documents/pdf (load
                 sheet, rate con), mileage/osrm, vetting/fmcsa. Registration: @register(port, provider)
  geo/           offline coordinates by ZIP and city (Census data), straight-line distance
  pricing.py     a load's price: miles, market, own lane history → target buy and max buy
  postings.py    posting to the boards: change the rate, remove
  offers.py      carriers' offers: from emails (template, then a model) and from /offer
  negotiation.py the next negotiation step by the rules (book, counter, wait) and judging the
                 agent's moves by them (judge)
  fleet.py       where the fleet comes from (config + .env, or the main database), fleet import
  availability.py /free marks: parsing the command, the place and the time
  truck_dispatch.py finding and ranking loads for a free truck, the bid, judging the agent's
                 picks (judge_picks)
  driver_messages.py driver instructions from the rate con
  vetting.py     carrier vetting by every provider, a cache, the worst verdict
  registry.py    the tenant config → adapter instances; capabilities → which tools are available
  tools/         neutral tools over the ports (typed async + a pydantic argument schema)
  policies/      the auto | approve | deny rule engine with structured conditions
  prompts/       the agents' system prompts (*.md), shared by both runtimes
  intake/        email categories (Triage), rules before the model
  extraction/    the ExtractedLoad schema, mapping to Load, template parsers (templates/),
                 attachment text (PDF), images and scans (images.py), local OCR (ocr.py),
                 field accuracy scoring (scoring.py)
  flows/
    tender.py        deterministic tender steps and agent descriptions (neutral)
    inbound.py       steps around extraction: assignment, documents, cards (neutral)
    structured.py    a single structured call (intake, extraction) on either runtime
    tender_graph.py  the inbound graph: intake → extract → assign → documents → notify → the load's run
    lifecycle_graph.py  the load's run: price → shipper_desk → loadboard → waits for offers →
                     vetting → negotiation → waits for the signature → dispatched; a carrier
                     load: waits for a truck → booking → driver instructions → dispatched
    truck_graph.py   a free truck's run: shortlist → card → bid (approval)
                     → waits for a rate con or /booked
    ratecon.py       the broker's rate con: which truck it is, the load's booking
    agent_steps.py   an agent step with approvals, shared by both runtimes
  notify.py      load and approval cards (Telegram)
  worker.py      the service: mail polling, graph runs, buttons → resume, load events,
                 tender deadlines, commands /offer, /negotiate, /dispatched, /free, /busy,
                 /fleet, /booked
  evals.py       `dispatch-spike eval`: the golden set, negotiation and free-truck cases on the
                 tenant's models
  runtime_langchain/ create_agent, init_chat_model, policy middleware (HITL, DENY, idempotency)
  runtime_anthropic/ the agent loop on the Anthropic SDK: streaming, adaptive thinking, effort,
                     fallback, tool input validation, append-only history; the approval node with interrupt()
  infra/         checkpointer, system database (emails, outbox, audit, load events, email-to-load
                 links, counters, approval cards), SQLAlchemy, Google OAuth, document storage
  testing/       scenarios, a scripted chat model, a scripted Messages API (httpx MockTransport),
                 a seeded board and fleet around Savannah, GA (boards.py)
config/tenant.example.yaml   storage, providers, policies, runtimes and the agents' models
```

Key decisions:

- **LangGraph is the only orchestrator.** The pause for approval is `interrupt()` in the graph,
  and the paused state is in the checkpointer (SQLite/Postgres). In the `anthropic` runtime an
  unfinished agent turn (the message history, calls waiting for approval) lives in the graph's
  state; the approval node only calls `interrupt()`, so repeating the node after a resume is
  safe. There is no separate store of runs.
- **The `langchain` runtime.** Nothing provider-specific: the model from the config through
  `init_chat_model`, structured output `auto | provider | tool`.
- **The `anthropic` runtime.** Claude Opus 5.5 (`claude-opus-5-5`), adaptive thinking, effort set
  explicitly per agent. Structured output through `output_format`. No forced `tool_choice` and no
  sampling parameters. The history is append-only; thinking blocks go back unchanged. The
  server-side fallback on a classifier refusal is **on** by default and is turned off with
  `anthropic.agents.<name>.refusal_fallback: false`.
- **Quarantine.** The extraction agent reads the email's untrusted text and has no tools. Only
  agents that receive an already validated load take actions.
- **Policies.** Each tool gets `auto | approve | deny` in the YAML, plus structured rules on its
  arguments (`deny_if`, `auto_if`), without `eval`. A dispatcher's edit goes through the same
  `deny_if` check before it runs again.
- **Two levels of storage.** Business data lives in the tenant's chosen database. The technical
  state (checkpoints, approvals, audit, outbox, events) is always in Postgres or SQLite.
- **The code computes money and checks, not the model.** The price (target buy, max buy,
  margin), the vetting verdict, the next negotiation step, amounts and addresses come from
  stored data. Policies see these facts (`price_decision`, `rate_to_max_buy`, `vetting_verdict`,
  `rate_to_min_rpm`), and the model cannot replace them. The same goes for a truck's shortlist
  and the bid to the broker. Where a model does act (the negotiation and free-truck agents in
  `agent` mode), its move is checked against the rules.

## Tests

| Suite | What it checks |
|---|---|
| `tests/unit` | statuses, models, template extraction, policies, the registry and tools |
| `tests/contract` | the shared `LoadRepository` contract for memory, sqlite, postgres and gsheets (new adapters plug in here); the fleet: config, memory, sqlite, postgres and gsheets give one snapshot |
| `tests/integration` | the inbound graph and the tender on each runtime and in mixed mode, a restart with SQLite and Postgres; the whole worker (mail → cards → buttons) on a fake Telegram; Gmail and IMAP on fake servers; Sheets on an in-memory spreadsheet; PDF; screenshots and scans (images to the model or OCR, the wire format of OpenAI-compatible and Anthropic APIs); policy middleware; the Anthropic wire format (all without network) |
| `tests/e2e` | the whole brokered path on mocks, both runtimes, negotiation by the agent and by the rules, SQLite and Postgres, two worker restarts: tender → posting → two carriers (one fails vetting) → counter → booking → signed rate con → dispatched; the carrier path: /free → shortlist from the seeded board → bid (approval) → the broker's rate con → the truck's booking → instructions (to the dispatcher or the driver) → dispatched, with the fleet from the config, the database and Sheets, rules and agent on both runtimes; nothing outside was repeated, everything is in the audit |
| `tests/live` | real models: extraction and accuracy on the golden set, intake; a real Google spreadsheet, OSRM, FMCSA (`-m live`) |
| `tests/evals` | the extraction golden set (with a dispatch service rate con) and intake labels |

## Security

The `dispatcher_project/` folder (the old prototype) is entirely in `.gitignore`. It holds an
OAuth client secret, a service account key and Gmail refresh tokens. **Those keys must be
revoked and reissued** in Google Cloud Console. The email fixtures are anonymized.
