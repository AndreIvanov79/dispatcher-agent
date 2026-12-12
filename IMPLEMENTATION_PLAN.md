# Dispatcher Agent — план имплементации

Агентское приложение на LangGraph для небольшой диспетчерской/фрайт-компании.
LangGraph оркестрирует процесс, каждый агент отвечает за свою часть. Агент работает на одном из двух рантаймов: `langchain` (`create_agent`, любая модель, в том числе локальная) или `anthropic` (свой цикл на Anthropic SDK для Claude).
Старый прототип лежит в `dispatcher_project/`. В новый код его не копируем, используем только как источник логики и тестовых данных.

Дата составления: 2026-12-08. Версии библиотек на эту дату (проверены установкой):
`langchain 1.5.2`, `langgraph 1.2.25`, `anthropic 2.18`, `langgraph-checkpoint-postgres 3.2.1`, `langchain-core 1.9.2`.

---

## 0. Принятые решения

| Вопрос | Решение |
|---|---|
| Бизнес-модель | **Оба направления.** (а) *Brokered*: тендер от шиппера → поиск перевозчика через load board → проверка → бронирование. (б) *Carrier / dispatch service*: свои траки или owner-operators → поиск грузов → торг с брокером → rate con → рейс. |
| Хранение данных | **Основная бизнес-БД сменная:** клиент выбирает одну через единый интерфейс репозитория. Технические данные (состояние графов, очередь одобрений, аудит, идемпотентность) всегда хранятся в Postgres (в dev — SQLite), см. §2.3. |
| Набор хранилищ | **Адаптер для каждого варианта**, выбор в настройках: Postgres, MySQL, SQLite, Google Sheets, Excel (Microsoft 365 через Graph и локальный .xlsx), Airtable, Notion, Smartsheet, monday.com, TMS (Rose Rocket, Alvys, AscendTMS, McLeod, Tai и др.). |
| Классы интеграций | Все четыре: load boards и ставки, проверка перевозчиков, трекинг и ELD, бухгалтерия, факторинг и EDI. |
| Доступ к платным API | **Пока неизвестен.** Сначала строим адаптерный слой с моками по публичной документации. Реальные провайдеры подключаем по мере получения доступа. С первого дня реально работают только бесплатные API (FMCSA QCMobile, OSRM). |
| Автономия | **Настраиваемые политики:** для каждого типа действия задаётся `auto`, `approve` или `deny`, плюс пороги. На старте всё внешнее идёт через `approve`. |
| Интерфейсы | Telegram-бот (уведомления, одобрения, чат с ассистентом) и веб-дашборд (FastAPI + Next.js). |
| Масштаб | Сначала одна компания, но с заделом под SaaS: `tenant_id` везде, настройки и секреты хранятся отдельно для каждого тенанта. Развёртывание: Docker на Cloud Run или VPS. |
| LLM | **Модель выбирает пользователь.** Рантайм `langchain`: любой провайдер через `init_chat_model`, в том числе локальный; для Alibaba Cloud (Qwen), Z.ai (GLM), Xiaomi MiMo, Venice, DeepSeek, Mistral, OpenRouter и Meta есть пресеты (модель + ключ в `.env`, адрес по умолчанию, переопределяется `base_url`). Рантайм `anthropic`: Claude (по умолчанию Opus 5.5) напрямую через Anthropic SDK, без LangChain-обёртки, чтобы использовать adaptive thinking, effort, server-side fallback и prompt caching как есть. Рантайм и модель задаются на компанию и отдельно для агента (`agent_runtime`, `agent_runtime_overrides`). Перевод агентов на более дешёвые модели решаете вы, после замеров на evals. |
| Фреймворк | **LangGraph — единственный оркестратор; агенты на `create_agent` или на Anthropic SDK внутри узлов графа.** Ядро задачи — длинный stateful бизнес-процесс: груз живёт днями, ждёт внешних событий и одобрений, должен переживать рестарты и не дублировать действия. Это ровно то, что даёт LangGraph: чекпоинтер, `interrupt`/`resume`, threads, детерминированный граф плюс агенты в узлах, middleware для HITL, ретраев и лимитов. LlamaIndex силён в RAG и парсинге документов, но здесь RAG почти не нужен, а PDF Claude читает сам. При необходимости LlamaParse/LlamaExtract подключается как tool внутри Extraction, без смены фреймворка. Альтернатива на случай очень жёстких требований к надёжности — Temporal + PydanticAI: надёжнее, но больше инфраструктуры и меньше готового для агентов. |

---

## 1. Что берём из старого проекта и что выбрасываем

**Берём (как логику и фикстуры):**
- `partial/parser.py`: regex-парсер тендера AB InBev. Становится **шаблонным парсером** (детерминированный плагин) с golden-тестом.
- `partial/out/1964573addc0627c.txt`: образец тендера. Анонимизируем и кладём в `tests/fixtures/emails/`.
- `partial/sheets_client.py` и `abs_sheets_client.py`: **две разные раскладки колонок**. Превращаем их в два пресета маппинга для адаптера Google Sheets.
- `partial/pdf_generator.py` и `templates/LOAD_TEMPLATE.pdf`: заполнение PDF-формы, переносим на `pypdf`.
- `partial/distributor_*.py`: round-robin раздача диспетчерам, превращается в правило назначения в Telegram-боте.
- `post_shipment.html`: набор полей формы load board (pickup date и hours, origin, destination, capacity, equipment V/F/R, weight, rate, reference, commodity, contact, comments). Используем как минимальный контракт `LoadPosting`.

**Не переносим:**
- Selenium-заполнение формы: это был локальный мок. Реальные площадки только через API (см. §6).
- `oauth2client` (устарел) и `pickle` в файле `token.json` → `google-auth`, токены шифруются и хранятся в БД.
- Захардкоженные `SPREADSHEET_ID`, пути и пароли → конфиг тенанта и секреты.
- Обработку «всех писем подряд» без дедупликации → идемпотентность по `Message-ID`.

**⚠️ Безопасность, сделать до старта:** в `dispatcher_project/` лежат OAuth client secret, ключ сервисного аккаунта (причём из другого проекта) и `token.json` с refresh-токенами Gmail.
1. Отозвать refresh-токены, ротировать ключ сервисного аккаунта и OAuth-секрет.
2. Не копировать эти файлы в новый репозиторий. Добавить `.gitignore` до первого коммита.
3. Образцы писем содержат реальные адреса, телефоны и MC-номер. В фикстуры кладём только анонимизированные версии.

---

## 2. Архитектура

### 2.1 Общая схема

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

### 2.2 Слои

| Слой | Что внутри | Правило |
|---|---|---|
| `domain/` | Pydantic-модели и статусная машина груза | Без I/O и без LangChain |
| `ports/` | `Protocol`-интерфейсы: `LoadRepository`, `MailProvider`, `LoadBoard`, `RateProvider`, `CarrierVetting`, `TrackingProvider`, `EldProvider`, `AccountingProvider`, `FactoringProvider`, `EdiProvider`, `Messenger`, `MileageProvider`, `DocumentRenderer` | Контракт плюс декларация `capabilities` |
| `adapters/` | Реализация каждого порта для каждого провайдера, включая `mock` | Все адаптеры одного порта проходят общий **контрактный тест-сьют** |
| `registry` | Сборка адаптеров по конфигу тенанта | Агенты ничего не знают о конкретных провайдерах |
| `tools/` | Нейтральные tools поверх портов (`save_load`, `post_load`, `vet_carrier`…): typed async-функция + pydantic-схема аргументов | Имена и аргументы стабильны и не зависят ни от провайдера, ни от рантайма |
| `policies/` | Движок политик: `auto`, `approve`, `deny`, пороги | Применяется в коде tool-слоя, а не в промпте |
| `prompts/` | Системные промпты агентов (`*.md`) | Общие для обоих рантаймов |
| `flows/` | Нейтральные шаги процесса и описания агентов (`AgentSpec`: промпт, tools, лимиты) плюс LangGraph `StateGraph` | Решения с неопределённостью принимают агенты, порядок шагов задаёт граф. Граф один на оба рантайма |
| `runtime_langchain/` | `create_agent`, `init_chat_model`, middleware политик | Ничего провайдер-специфичного |
| `runtime_anthropic/` | Цикл агента на Anthropic SDK; незавершённый ход хранится в состоянии графа, одобрение — отдельный узел с `interrupt()` | Своего хранилища запусков и своей оркестрации нет |
| `api/`, `bots/`, `web/` | FastAPI (webhooks и REST), aiogram-бот, Next.js | — |

**Ключевая идея выбора провайдера, «как с хранилищами».** Агент вызывает, например, `post_load(load_id, boards=None)`. Registry по конфигу тенанта разворачивает вызов в один или несколько адаптеров (`dat`, `truckstop`, `mock`…). Каждый адаптер объявляет `capabilities` (`post_load`, `search_trucks`, `search_loads`, `book_now`, `rate_lookup`…). **Список tools агента собирается динамически:** агент видит только то, что умеют подключённые провайдеры. Смена провайдера делается в настройках и не трогает ни промпт, ни граф.

### 2.3 Два уровня хранения

1. **Бизнес-данные** (грузы, стопы, перевозчики, траки, водители, документы, инвойсы) хранятся в **выбранной основной БД** через `LoadRepository` и родственные порты. Именно здесь работает выбор Sheets, Excel, Airtable, Postgres, TMS и т.д.
2. **Технические данные** всегда лежат в Postgres:
   - чекпоинтер LangGraph (`PostgresSaver`) и `PostgresStore`: без них не работают паузы на одобрение и устойчивость к рестартам;
   - тенанты, подключения, зашифрованные секреты, политики, маппинги колонок;
   - очередь задач, outbox внешних действий, ключи идемпотентности, журнал аудита;
   - очередь одобрений.

Без этого разделения таблица в роли основной БД не даёт ни надёжных пауз на одобрение, ни защиты от дублей.

### 2.4 Карантин недоверенного ввода

Письма, вложения, ответы перевозчиков и брокеров — **недоверенный ввод** (риск prompt injection и фрода).
- Агенты, которые читают сырой ввод (Intake, Extraction), **не имеют tools с внешними побочными эффектами**. На выходе у них только структурированный результат по схеме.
- Внешние действия выполняются только через tools, обёрнутые политиками. Allowlist tools задаётся отдельно для каждого агента.
- Получатели, суммы и реквизиты в исходящих действиях берутся из БД и проверенных полей, а не из текста письма.
- Бронирование непроверенного перевозчика запрещено политикой (`deny`), а не просьбой в промпте.

---

## 3. Доменная модель

Основные сущности (Pydantic v2):
- `Load`: `id`, `tenant_id`, `direction` (`brokered` | `carrier`), `customer` (шиппер или брокер), `refs` (shipment_id, PO, pymt ref, trip#, gate check-in#), `equipment` (V, R, F, + длина), `commodity`, `weight`, `stops[]`, `rates` (linehaul, fuel, accessorials, buy и sell, margin), `response_required_by`, `status`, `assigned_dispatcher`, `source` (message_id и вложения), `field_confidence`.
- `Stop`: `type` (pickup | delivery), `seq`, `facility` (account#, name), `address` (нормализованный, гео), `appointment` (окно, **tz-aware**: в тендерах встречаются EASTERN и CENTRAL TIME), `contact`, `notes`.
- `Party` / `Carrier`: MC, DOT, authority, страховка, safety, статус проверки, контакты, предпочтения по лейнам.
- `Truck`, `Driver`: оборудование, домашняя база, доступность, HOS (из ELD), предпочтения.
- `Offer` / `Quote`: ставка, кто предложил, канал, срок действия.
- `Document`: тип (load sheet, rate con, BOL, POD, invoice), файл, связь с грузом.
- `Invoice`, `Payment`, `TrackingEvent`, `ApprovalRequest`, `AuditEntry`.

**Статусная машина груза** (общая для обоих направлений, переходы валидирует домен):

```
NEW → PARSED → PRICED → (TENDER_ACCEPTED | TENDER_DECLINED)
    → POSTED → OFFERS → CARRIER_VETTED → BOOKED → DISPATCHED
    → AT_PICKUP → IN_TRANSIT → AT_DELIVERY → DELIVERED → POD_RECEIVED
    → INVOICED → PAID
(+ CANCELLED / ON_HOLD из любого состояния)
```

Для `direction=carrier` шаги `TENDER_*`, `POSTED`, `OFFERS` и `CARRIER_VETTED` заменяются на `NEGOTIATING → BOOKED`. Источник `BOOKED` — rate con от брокера.

---

## 4. Агенты

### 4.1 Состав

| # | Агент | Зона ответственности | Ключевые tools | Выход (`response_format`) | Внешние действия |
|---|---|---|---|---|---|
| 1 | **Intake** | Классифицирует входящие сообщения (тендер, rate con, предложение брокера, ответ перевозчика, статус, POD или BOL, инвойс или оплата, отмена или изменение, спам) и связывает их с существующим грузом | `get_message`, `list_attachments`, `find_load_by_ref`, `find_thread` | `TriageResult` | нет (карантин) |
| 2 | **Extraction** | Извлекает из тела письма и PDF данные `Load`, `RateCon`, `POD`. Сначала шаблонные парсеры, при неудаче LLM. Уверенность по каждому полю | `run_template_parsers`, `read_pdf`, `normalize_address`, `lookup_zip`, `resolve_timezone` | `ExtractedLoad` с `field_confidence` | нет (карантин) |
| 3 | **Records** | Upsert в основную БД, дедупликация, сверка с ручными правками в таблице, ответы на запросы по данным. Мастер маппинга колонок при подключении таблицы | `save_load`, `find_loads`, `update_load`, `get_schema`, `propose_mapping` | `UpsertResult` / ответ | запись в основную БД (`auto`) |
| 4 | **Pricing** | Рыночная ставка, мили, история по лейну. Buy и sell rate, маржа. Рекомендация «принять или отклонить тендер» и оценка предложений брокера ($/mile, deadhead) | `get_market_rate`, `get_miles`, `lane_history`, `fuel_index` | `PriceRecommendation` | нет |
| 5 | **Shipper Desk** | Ответ на тендер (email или EDI 990) до дедлайна `response_required_by`, коммуникация с шиппером | `draft_reply`, `send_email`, `send_edi_990` | `TenderDecision` | отправка (`approve`) |
| 6 | **Load Board** | Brokered: публикация, обновление и снятие груза. Carrier: поиск грузов под трак и ранжирование | `post_load`, `update_posting`, `remove_posting`, `search_loads`, `search_trucks` | `PostingResult` / `LoadShortlist` | публикация (`approve` → потом `auto`) |
| 7 | **Carrier Vetting** | Authority, страховка, safety, фрод-сигналы (double brokering, свежий MC, смена контактов), онбординг-пакет | `fmcsa_lookup`, `vet_carrier`, `request_onboarding_packet`, `carrier_history` | `VettingReport` (pass, warn, fail + причины) | запрос пакета (`approve`) |
| 8 | **Negotiation / Booking** | Переписка с перевозчиками и брокерами (email, Telegram, SMS), торг в рамках политики, бронирование, отправка rate con | `send_message`, `make_offer`, `accept_offer`, `book_load`, `generate_rate_con` | `NegotiationStep` | все отправки и бронь (`approve`) |
| 9 | **Truck Dispatch** | Carrier-сторона: доступность траков и водителей (HOS из ELD), подбор следующего груза и reload, инструкции водителю | `list_available_trucks`, `get_hos`, `search_loads`, `dispatch_driver` | `DispatchPlan` | сообщение водителю (`approve`) |
| 10 | **Documents** | Load sheet, rate confirmation, BOL, invoice PDF по шаблонам, хранение и прикрепление к грузу | `render_document`, `store_file`, `attach_to_load` | `DocumentRef` | нет (отправку делают другие агенты) |
| 11 | **Tracking** | Мониторинг рейсов (Macropoint, Trucker Tools, ELD), check calls, прогноз ETA и риск опоздания, статусы шипперу и брокеру (EDI 214) | `start_tracking`, `get_position`, `get_eta`, `send_status_update`, `send_edi_214` | `TrackingAssessment` | уведомления (`auto` для штатных, `approve` для эскалаций) |
| 12 | **Billing** | После POD: инвойс (QuickBooks или Xero), EDI 210, отправка в факторинг, оплата перевозчику, контроль платежей | `create_invoice`, `send_edi_210`, `submit_to_factoring`, `record_payment` | `BillingResult` | инвойс и факторинг (`approve`) |
| 13 | **Dispatcher Assistant** | Супервизор для диспетчеров в Telegram и вебе: отвечает на вопросы, запускает процессы, объясняет решения. Остальные агенты подключены к нему как tools (паттерн subagents) | `ask_<agent>`, `start_flow`, `list_pending_approvals` | текст | через политики |

Если у агента нет зоны неопределённости, его логика работает как **детерминированный узел графа**, без LLM. Пример — upsert в Records внутри пайплайна. Тот же агент через LLM используется ассистентом и мастером маппинга. Так дешевле и предсказуемее.

### 4.2 Два рантайма агентов

Граф LangGraph одинаковый для всех тенантов. Узел агента берёт `AgentSpec` (промпт, tools, лимиты) и запускает его на рантайме из конфига:

```yaml
agent_runtime: langchain                       # по умолчанию для всех агентов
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
| Цикл агента | `create_agent` | свой цикл на `AsyncAnthropic` (стриминг, tool use) |
| Модели | любые через `init_chat_model` | Claude |
| Политики | `PolicyGuardMiddleware` + `HumanInTheLoopMiddleware` → `interrupt()` внутри подграфа агента | проверка в цикле; ждущие вызовы сохраняются в состоянии графа, узел `<agent>_approval` вызывает `interrupt()` |
| Извлечение (без tools) | один вызов `with_structured_output`: `auto \| provider \| tool` | один вызов с `output_format` (нативный JSON schema) |
| Офлайн-тесты | скриптовая чат-модель | настоящий клиент против скриптового Messages API |

Пауза, рестарт и resume в обоих случаях — чекпойнтер LangGraph. Ответ диспетчера (`approve | edit | reject`) один и тот же; граф переводит его в формат нужного рантайма. Правка аргументов проходит ту же проверку `deny_if`.

#### Рантайм `langchain`

Агенты с tools (shipper_desk, loadboard и следующие) строятся через `create_agent`. Извлечение без tools — один вызов `with_structured_output`: `create_agent` без tools шлёт `tools: []`, а Alibaba Cloud такой запрос отклоняет (проверено вживую).

```python
agent = create_agent(
    model=build_chat_model(cfg.langchain.model_for("shipper_desk")),  # init_chat_model(...)
    tools=registry.tools_for("shipper_desk", tenant),  # динамически по capabilities
    system_prompt=load_prompt("shipper_desk"),
    middleware=[
        *policy_middleware(tenant.policies),         # DENY-guard, идемпотентность, HITL → interrupt()
        ToolRetryMiddleware(...), ModelRetryMiddleware(...),
        ModelFallbackMiddleware(...), ModelRefusalMiddleware(),
        ModelCallLimitMiddleware(...), ToolCallLimitMiddleware(...),  # лимиты стоимости
    ],
    context_schema=AgentContext,                     # tenant_id, load_id, user, ...
    name="shipper_desk",
)
```

#### Рантайм `anthropic` (Claude Opus 5.5)

- **Thinking только adaptive**, `effort` задаётся явно для каждого агента (`output_config.effort`). Ориентир: Intake `low`, Extraction `medium`, Negotiation и Pricing `high`.
- **`temperature`, `top_p`, `top_k` не передаём**, принудительный `tool_choice` не используем: на Opus 5.5 это 400.
- **Structured output** через `output_format` (нативный JSON schema).
- **История только дописывается**, thinking-блоки возвращаются без изменений; `thinking.block_binding.prefix_mismatch_behavior: drop_block` страхует от ошибок.
- **Стриминг** с `eager_input_streaming` на tools; входы tools валидируются на клиенте до выполнения; перед действиями проверяется `stop_reason` (`refusal`, `max_tokens`).
- **Отказы модели:** по умолчанию серверный fallback (`server-side-fallback-2026-07-01`, `fallbacks: "default"`); при ответе с fallback посреди вывода блоки до маркера отбрасываются. Отключается `refusal_fallback: false`.
- **Prompt caching:** автоматический `cache_control`; системные промпты и список tools стабильны, переменные данные идут в сообщения.

---

## 5. Графы оркестрации

| Граф | Thread | Шаги |
|---|---|---|
| `inbound` | одно сообщение | idempotency check → Intake → маршрутизация по типу → Extraction → (низкая уверенность → approval «проверь поля») → Records upsert → запуск или резюм `load_lifecycle` |
| `load_lifecycle` (brokered) | `tenant:load_id` | Pricing → Shipper Desk (решение по тендеру, approve) → Documents (load sheet) → Load Board (post) → ожидание предложений (`interrupt`, резюм по событию) → Vetting → Negotiation и Booking (approve) → rate con → Tracking → POD → Billing |
| `load_lifecycle` (carrier) | `tenant:load_id` | создаётся из rate con брокера или из `truck_dispatch` → Documents → dispatch водителю → Tracking → POD → Billing |
| `truck_dispatch` | `tenant:truck_id` | трак свободен (ELD, ручная отметка) → Load Board search → Pricing (ранжирование) → Negotiation с брокером → BOOKED → передача в `load_lifecycle` |
| `assistant` | `tenant:user_id` | Dispatcher Assistant с `SummarizationMiddleware` |
| периодические задачи | — | fallback-поллинг почты, монитор дедлайнов тендеров, обновление и снятие постингов, check calls, синк ручных правок из таблиц, контроль оплат |

Ожидание внешних событий (ответ перевозчика, одобрение, трекинг) работает через `interrupt()` и `Command(resume=...)`. Webhook кладёт событие в очередь, воркер резюмит нужный thread. Состояние переживает рестарты благодаря `PostgresSaver`.

---

## 6. Интеграции: каталог адаптеров

Статусы: **Real** — подключаем сразу (бесплатный или открытый API). **Mock→Real** — мок по публичной документации, реальный провайдер после получения доступа и ключей.

### 6.1 Хранилища (порт `LoadRepository` и родственные)

| Провайдер | Способ | Статус | Волна |
|---|---|---|---|
| PostgreSQL, MySQL, SQLite | SQLAlchemy 2 + Alembic | Real | 1 |
| Google Sheets | `gspread` + `google-auth`, маппинг колонок, пресеты из старого кода | Real | 1 |
| Excel (Microsoft 365) | Microsoft Graph Workbook API (`msgraph-sdk`) | Real (нужен тенант M365) | 2 |
| Excel / CSV (файл) | `openpyxl`, файловая блокировка | Real | 2 |
| Airtable | `pyairtable` | Real | 2 |
| Notion | `notion-client` (data sources API) | Real | 3 |
| Smartsheet | `smartsheet-python-sdk` | Real | 3 |
| monday.com | GraphQL API | Real | 3 |
| TMS: Rose Rocket, Alvys, AscendTMS, McLeod, Tai, Turvo… | REST API конкретной TMS | Mock→Real (доступ у клиента) | 4 |

Для табличных бэкендов (Sheets, Excel, Airtable, Notion, Smartsheet, monday):
- **Маппинг полей** хранится в конфиге тенанта (поле домена → колонка, форматтер вроде `to_12h`). Мастер маппинга (Records-агент) предлагает его по заголовкам существующей таблицы.
- **Ключевая колонка** `load_id` для upsert. **Оптимистичная блокировка** через колонки `version` и `updated_at`.
- **Батчинг и backoff** под лимиты API (у Sheets квоты на чтение и запись в минуту).
- **Синк ручных правок:** периодический diff таблицы с последним снимком. Изменения становятся доменными событиями, конфликты попадают в approval.
- Связанные сущности (стопы, перевозчики) лежат на отдельных листах или таблицах, в адаптере это настраивается.

### 6.2 Почта (`MailProvider`)
Gmail API (push через Pub/Sub `watch` и fallback на history polling, метки «processed»), Microsoft Graph (подписки), IMAP IDLE. Отправка идёт через тот же провайдер, чтобы ответы оставались в треде.

### 6.3 Freight-платформы

| Порт | Провайдеры | Статус |
|---|---|---|
| `LoadBoard` (post, search loads и trucks, book) | DAT, Truckstop, 123Loadboard, Direct Freight | Mock→Real (договор и подписка) |
| `RateProvider` | DAT RateView, Truckstop Rate Insights, Greenscreens, история из БД | Mock→Real; история — Real |
| `MileageProvider` | OSRM (бесплатно), Google Routes API, PC*MILER | OSRM — Real, остальные Mock→Real |
| `CarrierVetting` | **FMCSA QCMobile API** (бесплатный webKey), Highway, MyCarrierPackets, RMIS, Carrier Assure | FMCSA — Real, остальные Mock→Real |
| `TrackingProvider` | Macropoint, Trucker Tools, project44, FourKites | Mock→Real |
| `EldProvider` (позиция и HOS своих траков) | Motive, Samsara, Geotab | Mock→Real (ключ клиента) |
| `AccountingProvider` | QuickBooks Online (sandbox доступен бесплатно), Xero | Real (sandbox) |
| `FactoringProvider` | RTS, Triumph, OTR Solutions и др. | Mock→Real (уточнить наличие API) |
| `EdiProvider` (204 in, 990, 214, 210 out) | Orderful, Stedi | Mock→Real |
| `Messenger` | Telegram Bot API, Twilio SMS и WhatsApp, email | Telegram и email — Real |
| `DocumentRenderer` | заполнение PDF-форм (`pypdf`), HTML→PDF (WeasyPrint) | Real |

Правила для каждого адаптера: `capabilities`, ретраи с backoff, нормализация ошибок в доменные исключения, запись внешних вызовов в аудит, **идемпотентность** (ключ `tenant:load:action:attempt`), контрактный тест и record/replay-фикстуры. Браузерную автоматизацию площадок не делаем: условия использования её обычно запрещают, а риск бана аккаунта клиента высок.

---

## 7. Политики и Human-in-the-loop

- Политики хранятся в YAML или в БД отдельно для каждого тенанта. Правила структурные: сравнение аргумента tool (`eq ne lt lte gt gte in not_in exists missing`), никакого `eval`. Порядок: `deny_if` → `auto_if` (все условия, только при `mode: approve`) → `mode`.
  ```yaml
  policies:
    default_external: approve     # всё, что уходит наружу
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
        auto_if: [{arg: rate_to_target, op: lte, value: 1.05}]   # аргумент считает сам tool
      create_invoice:  {mode: approve}
      tracking_notify: {mode: auto}
  ```
- Цепочка middleware (реализована в фазе 0): встроенный `HumanInTheLoopMiddleware` (`interrupt_mode="per_call"`, предикат `when` из политик) → `PolicyGuardMiddleware` (`deny` и повторная проверка аргументов после правки) → `IdempotencyMiddleware` (ключ `thread_id:tool_call_id`). `deny` возвращает агенту отказ с причиной. `approve` ставит граф на паузу через `interrupt`: что, почему, аргументы; решения «одобрить», «изменить», «отклонить».
- Одобрения приходят из Telegram (inline-кнопки) или из веб-очереди. После решения граф резюмится, правка диспетчера подставляется в аргументы tool.
- Внешнее действие проходит через **outbox**: запись намерения → выполнение → отметка. Ретраи и резюмы не создают дублей писем и постингов.
- По журналу одобрений видно, где агент всегда прав. Это основание переводить конкретные действия в `auto`.

---

## 8. Интерфейсы

**Telegram-бот (aiogram 3):**
- Карточка нового груза назначенному диспетчеру. Назначение round-robin (как в старом `distributor_telegram.py`) или по лейну или клиенту.
- Запросы на одобрение с кнопками, алерты (дедлайн тендера, риск опоздания, фрод-флаг).
- Чат с Dispatcher Assistant: «покажи reefer на завтра из NY», «запости 30100001 по $1,250».
- Приём фото POD и BOL от водителей, они уходят в Extraction.

**Веб-дашборд (FastAPI + Next.js):**
- Канбан грузов по статусам, карточка груза (история событий, документы, переписка, решения агентов с обоснованием).
- Очередь одобрений.
- **Подключения:** выбор основной БД и подключение провайдеров по классам, OAuth-флоу (Google, Microsoft, QuickBooks), проверка соединения.
- Редактор маппинга колонок, редактор политик, журнал аудита, расходы на LLM.
- Чат с ассистентом.

---

## 9. Структура репозитория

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
    registry.py      # конфиг тенанта → инстансы адаптеров, capabilities → tools
    extraction/      # schema.py (ExtractedLoad), mapping.py (→ Load),
                     # templates/ — детерминированные шаблонные парсеры (ab_tender.py, ...)
    tools/           # нейтральные tools поверх портов (pydantic-схемы аргументов)
    policies/        # движок правил, схемы YAML
    prompts/         # intake.md extraction.md shipper_desk.md loadboard.md vetting.md ... (общие)
    flows/           # нейтральные шаги и AgentSpec + графы: tender, inbound, load_lifecycle,
                     # truck_dispatch, assistant
    runtime_langchain/  # create_agent, init_chat_model, middleware политик
    runtime_anthropic/  # цикл агента на Anthropic SDK, извлечение через output_format
    infra/           # settings, db (системные таблицы), secrets (шифрование), queue, scheduler,
                     # outbox, audit, idempotency, tracing
    api/             # FastAPI: webhooks/, rest/, auth
    bots/telegram/
  web/               # Next.js
  tests/
    unit/  contract/ (общие сьюты на каждый порт)  integration/  e2e/
    fixtures/emails/ (анонимизированные)
    evals/ (golden set для Intake и Extraction)
  dispatcher_project/   # старый прототип — только для справки, секреты удалить
```

Стек: Python 3.12, `uv`, Pydantic 2, SQLAlchemy 2 + Alembic, FastAPI, aiogram 3, `httpx` + `tenacity`, `procrastinate` (очередь и периодические задачи поверх Postgres, без Redis), `pypdf`, WeasyPrint, LangSmith или Langfuse для трейсинга, `ruff`, `mypy`, `pytest`.

---

## 10. Фазы

Сроки ориентировочные, для одного разработчика на полный день. Фазы 6 и 7 можно вести параллельно с 2–5.

### Фаза 0 — Фундамент и спайки (≈1 неделя)
- Чистка секретов из старой папки (§1), `git init`, `.gitignore`, скелет репозитория, линтеры, CI.
- `docker-compose`: Postgres, api, worker. Настройки через `pydantic-settings`.
- Доменные модели и статусная машина с unit-тестами.
- Все `ports/`, `registry`, **mock-адаптеры для каждого порта**, генератор tools по capabilities.
- **Спайк:** граф тендера с агентами на обоих рантаймах (`create_agent` на любой модели; Claude через Anthropic SDK) + политики → `interrupt` → рестарт процесса → `Command(resume)` с `PostgresSaver`.
- Анонимизированные фикстуры, формат golden set.

**Готово, когда:** `make test` зелёный; спайк-граф ставится на паузу, переживает рестарт и продолжает работу после одобрения.

**Статус (2026-12-08): выполнено**, с отличиями от плана:
- docker-compose пока содержит только Postgres. Воркер появился в фазе 1 (`dispatch-spike worker`), образ и api — вместе с дашбордом.
- Кроме mock-адаптеров сделано хранилище `sqlite`. Контрактный тест `LoadRepository` общий для `memory` и `sqlite`.
- Спайк реализован как `flows/tender_graph.py` с CLI `dispatch-spike --runtime langchain|anthropic`. Агенты extraction, shipper_desk и loadboard. Один граф, два рантайма агентов, можно смешивать по агентам. Одинаковые e2e-тесты на обоих рантаймах и в смешанном режиме; рестарт проверен на SQLite и Postgres.
- Офлайн-режим: скриптовая чат-модель для `langchain` и скриптовый Messages API для `anthropic` (настоящий клиент через httpx MockTransport), сценарии общие (`dispatch/testing/`). Тесты и демо идут без ключа. Wire-тесты проверяют запросы к Anthropic API без сети.
- Линтеры: ruff и mypy (вместо pyright). CI: GitHub Actions.
- Ещё не сделано: чистка секретов в `dispatcher_project/`. Папка исключена из git, ключи должен отозвать владелец.

### Фаза 1 — MVP входящего пайплайна, паритет со старым проектом (≈2 недели)
- Почта: Gmail (OAuth, push и polling, метки), IMAP. Идемпотентность по `Message-ID`.
- Агенты Intake и Extraction. Шаблонный парсер AB InBev портируется из `parser.py`, LLM — fallback, плюс PDF-вложения.
- Хранилища волны 1: Postgres, SQLite, Google Sheets (маппинг и пресеты) с контрактными тестами.
- Records upsert и дедупликация. Documents: load sheet PDF.
- Telegram-бот: карточка груза, назначение диспетчеру, одобрения. Политики v1 (всё внешнее — `approve`).
- Граф `inbound`.

**Готово, когда:** письмо-тендер не позже чем через минуту превращается в груз в выбранной БД (переключение Postgres ↔ Sheets только конфигом), PDF создан, карточка пришла в Telegram. Повторная обработка письма не создаёт дубль. Точность извлечения на golden set не ниже согласованного порога (предлагаю 95% по полям).

**Статус (2026-12-09): готово.** Проверено вживую на Gmail, SQLite и Telegram: письмо-тендер за
полминуты становится грузом, PDF и карточкой; кнопки доводят прогон до ответа шиперу. Отличия от плана:
- Почта: Gmail через REST (httpx) и OAuth пользователя, polling каждые 30 с, метка `Dispatch/Processed`; IMAP + SMTP. Push через Pub/Sub отложен: нужен публичный HTTPS-адрес и топик в GCP, а polling укладывается в минуту.
- Какие письма читаются (секция `inbox` и флаги CLI): по умолчанию весь входящий ящик, по желанию одна метка или папка. Режим `new` читает только письма после первого запуска. Режим `recent` берёт последние дни и раз в час сверяет окно: подхватывает пропущенные письма, упавшие прогоны и недошедшие карточки.
- Граф `inbound` — это расширенный граф тендера (один поток на письмо): intake → extract → assign → documents → notify → price → shipper_desk → loadboard. Отдельного графа с передачей потока нет; API `start/resume/status` прежний, добавлен `process` (повторная обработка безопасна).
- Дедупликация в два слоя. Одно и то же письмо (`Message-ID`) не обрабатывается дважды. Тот же груз в новом письме (номер шипмента и компания) второго груза не создаёт: пока на тендер не ответили, груз обновляется, получает новый load sheet и карточку «Load updated»; после ответа остаётся как договорено, а люди узнают только о настоящих расхождениях (значение было и стало другим; заметки и добавления не в счёт).
- Telegram: свой минимальный клиент Bot API на httpx вместо aiogram (нужны 6 методов, long polling и свои ретраи). Карточки одобрения спрашивают словами, что сделает «Одобрить» («Accept tender X?», «Post load X to load boards?»); правка аргументов из Telegram — позже (сейчас через CLI `resume --decision edit`).
- Load sheet рисуется с нуля (fpdf2): старый `LOAD_TEMPLATE.pdf` без полей формы и содержит реальные данные.
- Вложения: текст PDF через pypdf; скриншоты и сканы читает модель с картинками (qwen3.6-plus, Claude) или локальный OCR (RapidOCR, Tesseract) для текстовых моделей.
- Документы хранятся локально (`DISPATCH_DOCUMENTS_DIR`), Drive/S3 — тем же интерфейсом позже.
- Golden set: 5 кейсов извлечения, включая синтетические скриншот и скан, и метки intake. Порог 95% по полям выполнен (`dispatch-spike eval`, live-тесты).

Postgres проверен на настоящем сервере (16): контрактные тесты хранилища и технической БД, рестарт с чекпоинтов, и весь пайплайн с переключением только конфигом (груз, оба одобрения, `posted`; чекпоинты и техническая БД там же).

Google Sheets проверен на настоящей таблице (сервисный аккаунт из старого проекта, тестовая таблица владельца в `DISPATCH_TEST_SHEET_ID`): live-тест (запись, чтение, конфликт версий, поиск по шипменту, ведущие нули) и весь пайплайн с переключением только конфигом на временной вкладке (строка в раскладке `tender_full`, 28 колонок, статус `posted`). Обе временные вкладки удалены, грузы воркера остаются в SQLite.

IMAP проверен на Gmail (пароль приложения в `.env`; в старом проекте были только заглушки) только на чтение: вход, поиск за 7 дней, метка как папка, скачивание непрочитанного письма без пометки «прочитано». Gmail разрешает свои ключевые слова IMAP, так что пометка обработанных работает без отдельной папки. Пометку и отправку через SMTP вживую не запускали: они меняют ящик и отправляют письмо.

Осталось: кейсы golden set из реальной почты, когда появятся обезличенные письма.

### Фаза 2 — Brokered-флоу: покрытие тендера (≈3 недели)
- Pricing: OSRM-мили, история лейнов, моки рыночных ставок.
- Shipper Desk: решение по тендеру, черновик ответа, монитор дедлайнов.
- Load Board: постинг, обновление и снятие через порт (мок; первый реальный провайдер появится, когда будет доступ).
- Carrier Vetting: **FMCSA реально**, Highway, MCP и RMIS — моки.
- Negotiation и Booking: ответы перевозчиков (email и Telegram), офферы в рамках политики, бронь, rate con PDF.
- `load_lifecycle` (brokered) до `DISPATCHED`, outbox, аудит.

**Готово, когда:** E2E на моках проходит путь «тендер → оценка → принят (одобрение) → опубликован → предложения → проверка → бронь (одобрение) → rate con отправлен». Каждое внешнее действие есть в аудите, повторный резюм не дублирует действий.

**Статус (2026-12-12): готово на моках и пройдено вживую**, критерий выполнен: `tests/e2e/test_brokered_flow.py` проходит путь до `DISPATCHED` на обоих рантаймах, на SQLite и Postgres, с двумя рестартами воркера посередине. Каждое внешнее действие один раз есть в аудите, повторные нажатия и повторно доставленные письма ничего не повторяют. Отличия от плана:
- `load_lifecycle` — отдельный поток на груз (`tenant:load:<id>`, `flows/lifecycle_graph.py`): цена → shipper_desk → loadboard → ждёт предложений → проверка → negotiation → ждёт подписи → dispatched. Ожидания — `interrupt` без карточки, события (предложение, подписанный rate con, `/dispatched`) идут через очередь `events` в технической БД. Inbound-граф только создаёт груз и запускает его поток.
- Outbox: намерение записывается до действия. Оборванное посередине действие помечается «in doubt», о нём один раз пишут в Telegram, само оно не повторяется. Письма получают стабильный Message-ID, ответы на них находят груз через таблицу `mail_links` (там же Message-ID, который поставил Gmail).
- Pricing: мили из OSRM (публичный сервер FOSSGIS по умолчанию, `base_url` для своего), координаты офлайн из файлов Census (ZIP и город), без сервера — прямая × 1.18 с пометкой. История лейна по своим грузам, рынок — мок. Цена считается кодом, без модели: target buy, max buy, маржа, accept | decline | review. Порог маржи в `pricing:` — заглушки, настоящие значения за владельцем.
- Монитор дедлайнов: одно напоминание перед сроком ответа на тендер, после срока — сообщение. Автоматического отказа нет.
- Load Board: постинг, смена ставки и снятие через порт, только мок (реальный провайдер — когда будет доступ). Посты снимаются при брони и на следующий день после погрузки.
- Предложения: письма перевозчиков (шаблон MC/DOT и сумма, иначе модель `offer_intake`) и `/offer` от диспетчеров в Telegram. Сумма, MC/DOT и адрес хранятся в предложении, агент торга берёт их только оттуда; из письма он видит лишь условия перевозчика в нескольких словах, и промпт велит считать их данными.
- Vetting: адаптер FMCSA QCMobile по документированным полям. Живая проверка ждёт ключ (`FMCSA_WEBKEY`), до тех пор — мок; поля, которых нет в документации, отметит live-тест. Highway, MCP и RMIS не сделаны. Кэш перевозчиков в memory и SQL, Sheets проверяет заново.
- Negotiation: следующий шаг выбирает код (`negotiation.py`): одна встречная цена перевозчику (target buy, выше max buy — max buy), потом бронь или ожидание. И встречная цена, и бронь — с одобрением. Политики примера запрещают встречную цену выше max buy и бронь без вердикта `pass`. Факты для политик (`vetting_verdict`, `rate_to_max_buy`) считает код.
- Режимы торга (`negotiation.mode`). `rules` (по умолчанию) — шаг выполняется без модели через те же политики и карточки. `agent` — его выполняет агент торга, а правила служат эталоном: каждый ход оценивается (аудит `negotiation.judged`: right, missed, wrong_action, wrong_args, extra), расхождение приходит диспетчеру, `/negotiate` повторяет попытку. `dispatch-spike eval negotiation` меряет модель на 16 фиксированных случаях (действия заблокированы политикой); `--recorded` сводит вердикты живых прогонов.
- Почему так: в первом живом прогоне qwen-plus в роли агента торга сравнил $900 с max buy $805 как «в пределах», написал, что предложил $732, и не вызвал ни одного инструмента. Наружу ничего не ушло, но и диспетчер ничего не узнал. После этого шаг считает код, а модель проверяется по нему.
- Бронь: снимок перевозчика в грузе, `buy_rate`, rate con PDF (без ставки шипера) письмом перевозчику, снятие с досок; у каждого действия свой ключ outbox. `DISPATCHED` — по ответу с вложением в ветке rate con или по `/dispatched`.

Живой прогон (2026-12-12): своя почта Gmail (режим метки `dispatch-test`) и Telegram, мок доски и рынка, второй адрес владельца в роли перевозчика, модели qwen-plus, торг по правилам. Тендер принят и выставлен ($732 target, $805 max), предложение $900 → встречная цена $805 письмом → ответ «OK» → бронь по $805, rate con PDF письмом, объявление снято → подписанный ответ с PDF → `DISPATCHED`. Каждое внешнее действие выполнено один раз (outbox и аудит), четыре карточки одобрены, ошибок в логе нет. Что нашёл прогон и что исправлено:
- Агент торга сделал вид, что выполнил шаг (см. выше): теперь шаг выбирает код, режим по умолчанию — правила.
- Gmail при отправке через API заменяет наш Message-ID своим (`…@mail.gmail.com`), и ответ ссылается на него. Теперь адаптер после отправки читает фактический Message-ID, и с грузом связываются оба. До исправления ответ без номера груза в теме терялся.
- В режиме одной метки (`--label`) ответы перевозчиков приходили без метки, а в Gmail её не поставить на отдельный ответ (только на всю переписку, вместе с нашим письмом). Теперь воркер ищет свои последние 40 отправленных писем по Message-ID (`rfc822msgid:… OR …`) и читает новые входящие из их переписок. Наши письма при этом не читаются. Это два лишних запроса списка за опрос, когда есть отправленные письма. IMAP по-прежнему читает только папку.

Осталось:
- FMCSA вживую, когда будет ключ.
- Отклонённую диспетчером бронь или встречную цену правила предложат снова при следующем предложении по грузу (или по `/negotiate`).
- Агент торга пока ничем не лучше правил: он нужен, когда появятся решения, которых в правилах нет (условия перевозчика из писем). Включать `agent` — после `eval negotiation` на выбранной модели.

### Фаза 3 — Carrier-флоу (dispatch service) (≈2 недели)
- Флот: траки, водители, доступность. ELD-порт (Motive и Samsara — моки, реальные провайдеры по ключу клиента).
- Truck Dispatch: поиск грузов, ранжирование (RPM, deadhead, HOS, reload), оценка предложений брокеров.
- Rate con от брокера через Extraction превращается в груз с `direction=carrier`. Dispatch-инструкции водителю.

**Готово, когда:** по свободному траку агент выдаёт ранжированный шорт-лист с обоснованием. Бронь проходит через одобрение, груз создаётся из rate con брокера.

### Фаза 4 — Трекинг и документы рейса (≈2 недели)
- Tracking: порты Macropoint, Trucker Tools и ELD (моки, реальные провайдеры по доступу), расписание check calls, риск ETA, уведомления, EDI 214 (мок).
- POD и BOL от водителя через Telegram → Extraction → `POD_RECEIVED`.

**Готово, когда:** симулированные события трекинга доводят груз до `DELIVERED`, риск опоздания поднимает алерт.

### Фаза 5 — Биллинг и EDI (≈2 недели)
- Billing: QuickBooks (sandbox, реально), Xero, факторинг (моки), оплата перевозчику, контроль платежей.
- EDI-порт: Orderful и Stedi (моки): 204 in, 990, 214, 210.

**Готово, когда:** груз с POD превращается в черновик инвойса в QuickBooks sandbox (после одобрения), статус оплаты отслеживается.

### Фаза 6 — Расширение хранилищ (параллельно, ≈2–3 недели в сумме)
- Волна 2: Excel (Graph и файл), Airtable. Волна 3: Notion, Smartsheet, monday.com. Волна 4: TMS-адаптеры по мере доступа.
- Мастер маппинга, синк ручных правок и разрешение конфликтов.

**Готово, когда:** каждый адаптер проходит общий контрактный сьют `LoadRepository`, весь E2E фазы 2 зелёный на любом бэкенде.

### Фаза 7 — Веб-дашборд и ассистент (параллельно, ≈3 недели)
- FastAPI REST и аутентификация, Next.js: канбан, карточка груза, одобрения, подключения, политики, маппинг, аудит, расходы.
- Dispatcher Assistant в Telegram и вебе.

### Фаза 8 — Production hardening (≈1–2 недели)
- Трейсинг, метрики, алерты. Лимиты стоимости LLM, бэкапы, ротация секретов, rate limiting webhooks.
- Evals в CI, нагрузочный прогон на исторической почте. Деплой на Cloud Run или VPS, runbook.
- Проверка задела под multi-tenant: изоляция по `tenant_id` во всех запросах и thread_id.

---

## 11. Тестирование и оценка качества

- **Unit:** домен, статусная машина, политики, шаблонные парсеры, форматтеры маппинга.
- **Контрактные сьюты:** один набор тестов на порт, параметризованный по всем адаптерам (мок, Postgres, Sheets-эмулятор и т.д.).
- **Интеграционные:** record/replay HTTP (`respx` или `vcrpy`) для внешних API, отдельный тестовый лист Sheets и QuickBooks sandbox.
- **E2E графов:** на моках, со сценариями одобрения, отказа, правки и рестарта посреди процесса.
- **Evals:** golden set из 30–50 анонимизированных писем разных шипперов и брокеров (нужны от клиента). Метрики: точность классификации Intake, точность Extraction по полям, доля ухода на HITL. Прогон в CI при изменении промптов и модели.

---

## 12. Наблюдаемость, стоимость, безопасность

- Трейсинг каждого прогона графа и агента (LangSmith или Langfuse) с `tenant_id`, `load_id`, стоимостью.
- Лимиты `ModelCallLimitMiddleware` и `ToolCallLimitMiddleware` на агента и прогон, отчёт расходов в дашборде.
- Секреты подключений шифруются (Fernet или KMS), OAuth-скоупы минимальные (например, `spreadsheets` вместо полного `drive`).
- PII в логах маскируется (`PIIMiddleware` или собственный редактор).
- Карантин недоверенного ввода (§2.4), allowlist tools на агента, обязательная проверка перевозчика перед бронью.

---

## 13. Риски

| Риск | Митигирование |
|---|---|
| Нет доступа к платным API (DAT, Truckstop, Highway, Macropoint…) | Мок-адаптеры и контрактные тесты; реальный провайдер подключается без изменений в агентах; рано запросить доступ у клиента |
| Таблица как основная БД: конкуренция правок, лимиты, нет транзакций | Оптимистичная блокировка, батчинг, backoff, синк правок с конфликтами в approval; технический слой в Postgres |
| Ошибки извлечения из писем новых форматов | Шаблонные парсеры, уверенность по полям, HITL при низкой уверенности, golden set |
| Prompt injection и фрод (double brokering, фейковые MC) | Карантин, политики в коде, обязательный vetting, фрод-флаги в Vetting |
| Стоимость LLM при потоке писем | Детерминированные узлы там, где LLM не нужен; `effort` по агентам; лимиты; замер на evals перед решением о дешёвых моделях |
| Разнородные или закрытые API TMS | Отдельная волна 4, только по реальному доступу клиента |
| Часовые пояса в тендерах | tz-aware даты, нормализация по ZIP или городу, тесты на EASTERN и CENTRAL |

---

## 14. Открытые вопросы (фазу 0 не блокируют)

1. Почта компании: Google Workspace или Microsoft 365? (Gmail реализуем первым, как в старом коде.)
2. Правило назначения диспетчера: round-robin, по лейну или по клиенту?
3. 30–50 анонимизированных примеров писем: тендеры разных шипперов, предложения брокеров, rate cons, POD.
4. На какие load boards и сервисы у компании есть подписки, кто будет запрашивать API-доступ?
5. Стартовые пороги политик: целевая маржа, максимальное отклонение ставки, рабочие часы.
6. Актуален ли `LOAD_TEMPLATE.pdf`? Нужны ли брендированные rate con и invoice?
7. Какие TMS реально используются (у компании или потенциальных клиентов)?
