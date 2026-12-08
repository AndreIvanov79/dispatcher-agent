# dispatch-agent

Агентское приложение для небольшой freight-диспетчерской на LangGraph. Работает в обе стороны:
брокерское покрытие тендеров и dispatch service для своих траков. Каждый агент отвечает за свой
участок флоу. Хранилище и внешние платформы подключаются как адаптеры, их можно менять, а внешние
действия проходят через настраиваемые политики с одобрением диспетчера.

**Один оркестратор, два рантайма агентов.** Флоу всегда — граф LangGraph: состояние, чекпойнты,
пауза на одобрение и resume из другого процесса. Каждый агент внутри графа работает на одном из
рантаймов:

| Рантайм | Как работает агент | Модели |
|---|---|---|
| `langchain` (по умолчанию) | `create_agent` + middleware политик | любая: облачная (Qwen из Alibaba Cloud, DeepSeek, GLM, MiMo, Mistral, Meta, Venice, OpenRouter, OpenAI, Gemini…) или локальная (Ollama, vLLM, LM Studio) |
| `anthropic` | свой цикл агента на Anthropic SDK, без слоя моделей LangChain | Claude (по умолчанию Opus 5.5): adaptive thinking, effort, server-side fallback, prompt caching, стриминг tool input |

Tools, политики, адаптеры, промпты и граф общие. Рантайм выбирается на всю компанию или для
отдельного агента.

Полный план лежит в [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Сейчас готова **фаза 0**:
фундамент и проверочный граф тендера на обоих рантаймах.

## Быстрый старт

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/).

```bash
make install        # uv sync
make check          # ruff + mypy + pytest (офлайн: без сети и без ключа)
```

### Спайк: тендер → груз → цена → принять (одобрение) → запостить (одобрение)

Офлайн-режим работает без вызовов API: для `langchain` — скриптовые чат-модели, для `anthropic` —
настоящий клиент `AsyncAnthropic` против скриптового Messages API. Сценарии у обоих одинаковые.

```bash
uv run dispatch-spike run tests/fixtures/emails/tender_starred_anon.txt --offline
uv run dispatch-spike --runtime anthropic run tests/fixtures/emails/tender_starred_anon.txt --offline
```

`--runtime langchain|anthropic` перекрывает рантайм из конфига для всех агентов; его нужно
указывать и в `resume`.

Граф останавливается на `accept_tender` и печатает id треда. Решение можно дать из **другого
процесса**: состояние паузы хранится в чекпойнтере, а не в памяти.

```bash
uv run dispatch-spike resume --thread <id> --decision approve --offline
```

Дальше граф останавливается на `post_load`. Ставку можно поправить перед публикацией:

```bash
uv run dispatch-spike resume --thread <id> --decision edit --args '{"rate": 700}' --offline
```

```bash
uv run dispatch-spike show --thread <id>     # состояние треда и статус груза
```

Другие варианты: `--decision reject --message "причина"`; `-v` выводит события аудита. Повторная
отправка того же письма не создаёт второй груз. Демо-данные удаляются командой `make clean-data`.

### Своя модель (рантайм `langchain`)

Модель указывается в `config/tenant.yaml` (скопируйте из `config/tenant.example.yaml`), ключ — в
`.env` (скопируйте из `.env.example`). Для популярных провайдеров есть пресеты: адрес API и имя
переменной с ключом уже известны, нужны только модель и ключ.

| Провайдер | `model` | Ключ в `.env` | Установка |
|---|---|---|---|
| Alibaba Cloud (Qwen) | `alibaba:qwen-plus` | `DASHSCOPE_API_KEY` | `uv sync --extra openai` |
| Z.ai (GLM) | `zai:glm-5.1` | `ZAI_API_KEY` | `uv sync --extra openai` |
| Xiaomi MiMo | `mimo:mimo-v2.5-pro` | `MIMO_API_KEY` | `uv sync --extra openai` |
| Venice | `venice:<модель>` | `VENICE_API_KEY` | `uv sync --extra openai` |
| DeepSeek | `deepseek:deepseek-chat` | `DEEPSEEK_API_KEY` | `uv sync --extra deepseek` |
| Mistral | `mistralai:mistral-large-latest` | `MISTRAL_API_KEY` | `uv sync --extra mistral` |
| OpenRouter | `openrouter:<vendor>/<модель>` | `OPENROUTER_API_KEY` | `uv sync --extra openrouter` |
| Meta (Meta Model API) | `meta:<модель>` | `MODEL_API_KEY` | `uv sync --extra meta` |

Названия моделей у провайдеров меняются, берите их из списка моделей провайдера. Пресет OpenRouter
отправляет `provider.require_parameters: true`: запрос уходит только моделям, которые поддерживают
tools и structured output. Без этого роутер `openrouter/free` отдавал запрос 1.7B-модели, которая
игнорирует tools. Бесплатные модели медленные (десятки секунд на вызов) и нестабильные: годятся
для пробы, не для работы.

```yaml
# config/tenant.yaml
agent_runtime: langchain
langchain:
  agents:
    default: {model: "alibaba:qwen-plus"}
    extraction: {model: "deepseek:deepseek-chat"}   # у агента может быть свой провайдер
```

```bash
# .env
DASHSCOPE_API_KEY=sk-...
DEEPSEEK_API_KEY=sk-...
```

`base_url` в конфиге перекрывает адрес пресета: другой регион Alibaba Cloud (у каждого региона свой
ключ), китайский адрес GLM, Coding Plan или Token Plan. `api_key_env` перекрывает имя переменной,
например для двух аккаунтов одного провайдера. Варианты адресов перечислены в
`config/tenant.example.yaml`.

Всё, что не пресет, передаётся в `init_chat_model` как есть: `ollama:qwen3:8b` с `base_url`
(локально, без ключа), `openai:<модель>` с `base_url` и `api_key_env` (vLLM, LM Studio),
`openai:gpt-5`, `google_genai:...`, `groq:...`.

**Structured output** нужен шагу извлечения. Это один вызов модели без tools
(`with_structured_output`), а не агент. Провайдеры отличаются тем, что принимают:
`structured_output: provider` — JSON schema, `tool` — принудительный вызов tool, `auto` — выбор
пресета (для Alibaba это JSON schema) или режим интеграции по умолчанию. Если провайдер отклоняет
запрос, переключите режим. Поля, специфичные для провайдера, идут в `options`, например
`options: {extra_body: {enable_thinking: false}}` для thinking-моделей Qwen.

Проверить провайдера на настоящем ключе (вызовы платные):

```bash
DISPATCH_TEST_MODEL=alibaba:qwen-plus uv run pytest -q -m live -k langchain
```

### Claude (рантайм `anthropic`)

Скопируйте `.env.example` в `.env` и укажите `ANTHROPIC_API_KEY`, затем запустите команды без
`--offline` с `--runtime anthropic` (или `agent_runtime: anthropic` в конфиге). Effort задаётся
для каждого агента в секции `anthropic.agents`. Вызовы платные.

### Смешанный режим

```yaml
agent_runtime: langchain                 # локальная модель читает письма
agent_runtime_overrides:
  shipper_desk: anthropic                # решения по тендерам и постинг — Claude
  loadboard: anthropic
```

С `--prefer-llm` шаблонные парсеры пропускаются, и извлечение делает модель. Live-тесты:
`make test-live` (Claude при заданном `ANTHROPIC_API_KEY`, любая другая модель при заданном
`DISPATCH_TEST_MODEL`, например `alibaba:qwen-plus`).

> Команда `ant` на этой машине принадлежит Apache Ant, а не Anthropic CLI. Ключ задаётся через
> `.env` или переменную окружения.

### Postgres для технического состояния

По умолчанию чекпойнты пишутся в `data/checkpoints.sqlite`. Для Postgres:

```bash
make db-up          # docker compose: postgres:16 на 127.0.0.1:5433
make test-postgres  # тест «пауза → рестарт → resume» на AsyncPostgresSaver
```

Чтобы спайк работал на Postgres, в `.env` укажите
`DISPATCH_CHECKPOINTER_URL=postgresql://dispatch:dispatch@localhost:5433/dispatch`. Для docker
пользователь должен состоять в группе `docker`.

## Как устроено

```
src/dispatch/
  domain/        модели (Load, Stop, Rates, Carrier...), статусная машина, часовые пояса
  ports/         Protocol-интерфейсы: storage, mail, loadboard, rates, mileage, vetting,
                 tracking, eld, accounting, factoring, edi, messaging, documents
  adapters/      mock/ для каждого порта; storage/sqlite. Регистрация: @register(port, provider)
  registry.py    конфиг тенанта → инстансы адаптеров; capabilities → какие tools доступны
  tools/         нейтральные tools поверх портов (typed async + pydantic-схема аргументов)
  policies/      движок правил auto | approve | deny со структурными условиями
  prompts/       системные промпты агентов (*.md), общие для обоих рантаймов
  extraction/    схема ExtractedLoad, маппинг в Load, шаблонные парсеры (templates/)
  flows/
    tender.py        детерминированные шаги тендера и описания агентов (нейтрально)
    tender_graph.py  граф LangGraph: узлы шагов, узлы агентов на выбранном рантайме, пауза
  runtime_langchain/ create_agent, init_chat_model, middleware политик (HITL, DENY, идемпотентность)
  runtime_anthropic/ цикл агента на Anthropic SDK: стриминг, adaptive thinking, effort, fallback,
                     валидация tool input, append-only история; узел одобрения с interrupt()
  infra/         чекпойнтер (memory/SQLite/Postgres), аудит, идемпотентность
  testing/       сценарии, скриптовая чат-модель, скриптовый Messages API (httpx MockTransport)
config/tenant.example.yaml   хранилище, провайдеры, политики, рантаймы и модели агентов
```

Основные решения:

- **LangGraph — единственный оркестратор.** Пауза на одобрение — `interrupt()` в графе, состояние
  паузы — в чекпойнтере (SQLite/Postgres). В рантайме `anthropic` незавершённый ход агента (история
  сообщений, ждущие одобрения вызовы) лежит в состоянии графа; узел одобрения только вызывает
  `interrupt()`, поэтому повтор узла после resume безопасен. Своего хранилища запусков нет.
- **Рантайм `langchain`.** Ничего провайдер-специфичного: модель из конфига через
  `init_chat_model`, structured output `auto | provider | tool`.
- **Рантайм `anthropic`.** Claude Opus 5.5 (`claude-opus-5-5`), adaptive thinking, effort
  задаётся явно для каждого агента. Структурированный вывод через `output_format`. Принудительный
  `tool_choice` и параметры сэмплинга не используются. История только дописывается, thinking-блоки
  возвращаются без изменений. Серверный fallback при отказе классификатора по умолчанию
  **включён**, отключается `anthropic.agents.<name>.refusal_fallback: false`.
- **Карантин.** Агент извлечения читает недоверенный текст письма и не имеет tools. Действия
  выполняют только агенты, которые получают уже провалидированный груз.
- **Политики.** Для каждого tool в YAML задаётся `auto | approve | deny` плюс структурные правила
  по аргументам (`deny_if`, `auto_if`), без `eval`. Правка диспетчера перед повторным выполнением
  проходит ту же проверку `deny_if`.
- **Два уровня хранения.** Бизнес-данные лежат в выбранной БД тенанта. Техническое состояние
  (чекпойнты, позже одобрения, аудит, outbox) всегда хранится в Postgres или SQLite.

## Тесты

| Набор | Что проверяет |
|---|---|
| `tests/unit` | статусы, модели, извлечение по шаблону, политики, реестр и tools |
| `tests/contract` | общий контракт `LoadRepository` для memory и sqlite (новые адаптеры подключаются сюда) |
| `tests/integration` | тендер целиком на каждом рантайме и в смешанном режиме, включая рестарт с SQLite и Postgres; middleware политик; цикл агента `anthropic` и его wire-формат (без сети) |
| `tests/live` | реальное извлечение на Claude и на локальной модели (`-m live`) |
| `tests/evals` | формат golden set для Intake/Extraction |

## Безопасность

Папка `dispatcher_project/` (старый прототип) целиком в `.gitignore`. В ней лежат OAuth client
secret, ключ сервисного аккаунта и refresh-токены Gmail. **Эти ключи нужно отозвать и
перевыпустить** в Google Cloud Console. Фикстуры писем анонимизированы.
