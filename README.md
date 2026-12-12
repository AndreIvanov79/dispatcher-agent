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

Полный план лежит в [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Готовы **фаза 0** (фундамент,
граф тендера на обоих рантаймах) и **фаза 1** (входящий пайплайн: почта → груз в выбранной БД →
PDF → карточка в Telegram → одобрения кнопками). Фаза 1 проверена вживую на Gmail (API и IMAP),
SQLite, Postgres, Google Sheets и Telegram (подробности в статусе плана).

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

Модель указывается в `config/tenant.yaml` (скопируйте из `config/tenant.example.yaml`; файл
локальный, в git не попадает), ключ — в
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
`options: {extra_body: {enable_thinking: false}}` для thinking-моделей Qwen. Модель qwen3.6-plus
принимает JSON schema за простой JSON-режим и схему не соблюдает: ей нужен `structured_output: tool`
(при ошибке про `json_object` система подскажет то же).

### Скриншоты и сканы

Тендер часто приходит картинкой: скриншот в теле письма, фото или скан PDF без текстового слоя.
Такие картинки читаются одним из двух способов, и выбор задаётся отдельно для каждого агента:

| Модель агента | Что происходит | Настройка |
|---|---|---|
| читает картинки (qwen3.6-plus, Qwen-VL, GPT, Gemini, Claude) | картинки уходят модели вместе с текстом письма | `reads_images: true` (рантайм `anthropic` читает всегда) |
| только текст (qwen-plus, DeepSeek, локальные) | локальный OCR превращает картинку в текст, таблица идёт строками `a \| b \| c` | `ocr.engine: rapidocr` (по умолчанию) или `tesseract` |

```yaml
langchain:
  agents:
    default: {model: alibaba:qwen-plus}                # сортировка писем: текст, при нужде OCR
    extraction:
      model: alibaba:qwen3.6-plus                      # читает картинки, $0.5/$3 за 1M токенов
      reads_images: true
      structured_output: tool
      options: {temperature: 0, extra_body: {enable_thinking: false}}
ocr:
  engine: rapidocr        # uv sync --extra ocr; tesseract: apt install tesseract-ocr + --extra tesseract
```

- Подписи-логотипы (картинки в теле меньше 300×300) пропускаются. Читаются до 8 картинок и до 4
  страниц каждого скана. Картинки пережимаются в JPEG не больше 3000 px по длинной стороне.
- Intake смотрит на картинки, только когда текста в письме почти нет (письмо из одного скриншота).
  Этого хватает, чтобы понять тип письма, и не стоит лишних токенов.
- OCR работает на этой машине: страницы не стоят денег и не уходят наружу на этом шаге. Это
  примерно 2–10 секунд на картинку на CPU, модели RapidOCR (PP-OCR) уже входят в пакет. Таблицы
  OCR передаёт хуже, чем модель, которая видит картинку. Если нет ни того, ни другого, картинка
  помечается в тексте для модели как непрочитанная.
- Проверено на синтетическом скриншоте и скане тендера из golden set (`tender_screenshot_anon`,
  `tender_scan_anon`). Точность по полям: qwen3.6-plus по картинке 97–100%, qwen-plus по тексту
  RapidOCR 100%.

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

## Сервис: почта → груз → Telegram

```
письмо → intake (тип письма) → extraction (текст, PDF, скриншоты и сканы) → груз в БД
       → диспетчер по кругу → load sheet PDF → карточка в Telegram
       (тот же шипмент в новом письме → тот же груз: обновление или список отличий)

свой прогон у каждого брокерского груза (ждёт событий днями, переживает рестарты):
  цена (мили, рынок, своя история) → «принять?» → «запостить?» → ждёт предложений
  → письмо перевозчика или /offer → проверка перевозчика → торг: «встречная цена?» или
    «забронировать?» → rate con PDF перевозчику, груз снят с досок
  → подписанный rate con в ответ или /dispatched → dispatched
```

Что настроить: настройки в `config/tenant.yaml`, а все токены, пароли, люди и их id только в
`.env` (примеры с комментариями: `config/tenant.example.yaml`, `.env.example`). Конфиг без `.env`
можно отдать кому угодно: в нём нет ничего личного, а id диспетчеров в YAML система отвергает.


1. **Хранилище грузов** (`storage`): `sqlite`, `postgres` или `gsheets`. Меняется только
   конфигом. Google Sheets: `uv sync --extra sheets`, ключ сервисного аккаунта в
   `GOOGLE_APPLICATION_CREDENTIALS`, таблицу расшарить на email аккаунта, `DISPATCH_SHEET_ID`.
   Колонки: пресеты `tender_full` / `dispatcher_board` из старого проекта или свои. Свои колонки
   людей и строки, введённые руками, система не трогает.
2. **Почта** (`providers.mail`):

   **Какие письма читаются** (секция `inbox` в `config/tenant.yaml`; флаги `worker` и
   `mail check` её перекрывают):

   | Настройка | Флаг | Что делает |
   |---|---|---|
   | без `label` (по умолчанию) | `--all-mail` | весь входящий ящик: отправители ничего не метят, ящик рабочий |
   | `label: Load Tenders` | `--label NAME` | только письма с этой меткой Gmail / в этой папке IMAP (проба на личном ящике, свой фильтр почты). Ответы на наши письма (встречная цена, rate con) читаются и без метки: в Gmail её не поставить на отдельный ответ. IMAP читает только папку |
   | `scan: new` (по умолчанию) | `--scan new` | только письма, пришедшие после первого запуска воркера; старые остаются людям, карточек на уже отвеченные тендеры не будет |
   | `scan: recent`, `recent_days: 7` | `--scan recent --days 7` | ещё и письма за последние дни, а раз в `check_minutes` (60) проверка этого окна |

   Проверка в режиме `recent` сравнивает список писем за окно с записями воркера. Скачиваются
   только письма, которым нужна работа. Подхватывается:
   - письмо, которое так и не было обработано (например, помечено в ящике, но записи о нём нет);
   - разбор, остановленный ошибкой: продолжается с упавшего шага;
   - карточка одобрения, которая не дошла до Telegram: отправляется заново.

   Если что-то найдено, в Telegram приходит одна сводка. Письма, отложенные после 3 неудачных
   попыток, уже сообщены людям и повторно не трогаются. `uv run dispatch-spike mail check`
   показывает, что прочтёт воркер, ничего не меняя.

   Каждое письмо рабочего ящика проходит сортировку. Сначала правила; если они не решили,
   один вызов дешёвой модели (qwen-plus, доли цента за письмо), и текст письма уходит её
   провайдеру.

   - Gmail: `uv sync --extra gmail`, OAuth-клиент «Desktop app» в Google Cloud Console, затем
     `uv run dispatch-spike mail auth --client-secret путь/к/client_secret.json`: после входа в
     браузере он пишет в `.env` `GMAIL_CLIENT_ID`, `GMAIL_CLIENT_SECRET` и `GMAIL_REFRESH_TOKEN`
     (JSON клиента храните вне проекта; токен доступа живёт только в памяти). Обработанные
     письма получают метку `Dispatch/Processed`. Она видна в списке меток, но не на каждом
     письме; прочитанность не меняется.
     Срок жизни согласия: для Google Workspace выбирайте тип «Internal», тогда токен бессрочный;
     у «External» в статусе «Testing» Google отзывает refresh-токен через 7 дней, и `mail auth`
     придётся повторять (или опубликовать приложение: вход останется с предупреждением
     «приложение не проверено»). Когда токен отозван, воркер не падает: один раз пишет в
     Telegram, кнопки продолжают работать, почта проверяется раз в 5 минут до повторного
     `mail auth` (перезапуск не нужен).
   - IMAP (любая почта): хост в конфиге, `IMAP_USERNAME` и пароль приложения `IMAP_PASSWORD` в
     `.env`. Обработанные получают флаг `$DispatchProcessed` (или переносятся в папку).
   - Проверка без побочных эффектов (ничего не помечает и не создаёт):
     `uv run dispatch-spike mail check`.
3. **Telegram** (`providers.messaging: telegram`): бот от @BotFather, токен в `.env`
   (`TELEGRAM_BOT_TOKEN`). Проверка: `uv run dispatch-spike telegram me`. Каждый диспетчер пишет
   боту `/start`; `uv run dispatch-spike telegram ids` печатает готовые строки для `.env`
   (`DISPATCHERS`, и `TELEGRAM_GROUP_CHAT_ID`, если в группе написали `/id`), ничего не
   подтверждая. Опционально группа: туда тоже идут карточки новых грузов, а без группы
   системные сообщения получает первый диспетчер.
4. **Диспетчеры** (`.env`: `DISPATCHERS=Anna:111111111,Boris:222222222`): новые грузы
   распределяются по кругу. Нажимать кнопки может любой диспетчер из списка, решение фиксируется
   один раз. Предложение перевозчика по телефону диспетчер вводит в боте:
   `/offer 30100001 MC123456 2100 [email]` (или `DOT1234567`); письма перевозчиков с ценой на
   опубликованный груз читаются сами (по номеру груза в письме или ответом на наше письмо).
   Каждого перевозчика проверяют (vetting), затем код выбирает следующий шаг: бронь, одна
   встречная цена письмом или ожидание (правила в `src/dispatch/negotiation.py`). Встречная
   цена и бронь идут с одобрением; непрошедшего проверку бронировать запрещает политика.
   Rate con в PDF уходит перевозчику письмом. Подписанный ответ с вложением или
   `/dispatched 30100001` переводит груз в dispatched. `/negotiate 30100001` заново
   смотрит предложения (например, после карточки, отклонённой по ошибке).

   Торг (`negotiation.mode`): по умолчанию `rules` — шаг выполняется без модели. В режиме
   `agent` его выполняет агент торга на своей модели, а правила служат эталоном: каждый ход
   агента оценивается (аудит `negotiation.judged`), и если он не совпал с правилами (не
   сделал шаг, другой инструмент, другая сумма), диспетчер получает сообщение. Перед
   переключением модель стоит измерить:

   ```bash
   uv run dispatch-spike eval negotiation             # 16 случаев, модель против правил (платно)
   uv run dispatch-spike eval negotiation --offline   # то же со скриптовыми моделями
   uv run dispatch-spike eval negotiation --recorded  # вердикты на живых грузах, без вызовов
   ```

   В оценке встречные цены и брони заблокированы политикой: наружу ничего не уходит.
5. **Мили и проверка перевозчиков** (`providers.mileage`, `providers.vetting`; по умолчанию моки):
   - `mileage: [{provider: osrm}]`: дорожные мили с сервера OSRM. По умолчанию публичный
     сервер FOSSGIS: бесплатный, без гарантий и не для коммерческой нагрузки, для работы
     поднимите свой (`base_url`). Места ищутся офлайн по ZIP или «City, ST», серверу уходят
     только две координаты. Сервер недоступен: прямая × 1.18 с пометкой «оценка».
   - `vetting: [{provider: fmcsa}]`: FMCSA QCMobile, ключ `FMCSA_WEBKEY` в `.env`. Отказ: нет
     права работать, authority не активна, out of service, рейтинг unsatisfactory, нет
     страховки; предупреждение: authority моложе 90 дней, рейтинг conditional, email не как в
     FMCSA. Свежая проверка (сутки) берётся из кэша перевозчиков в SQLite или Postgres.

Запуск:

```bash
uv run dispatch-spike worker            # почта каждые 30 с + long polling Telegram
uv run dispatch-spike worker --once     # один проход по почте (cron, отладка)
uv run dispatch-spike worker --offline  # без вызовов моделей (скриптовые модели)
```

Надёжность: письмо захватывается в технической БД по `Message-ID` (между воркерами и
рестартами), у каждого письма свой поток графа, у каждого груза свой. Внешние действия
(ответ шиперу, постинг, письма перевозчику, снятие с досок) идут через outbox: сделанное не
повторяется, а оборванное посередине не повторяется молча, о нём один раз пишут в Telegram.
Каждое внешнее действие и решение по одобрению записано в аудит технической БД. Упавший прогон продолжается с упавшего шага; после
трёх неудач письмо откладывается, в Telegram приходит сообщение. Если процесс воркера убит посреди
письма, захват истекает через 10 минут и письмо подхватывается снова. Повторная доставка письма не
создаёт ни второго груза, ни второй карточки.

Тот же груз в новом письме (переслали, напомнили, прислали исправленный тендер) узнаётся по номеру
шипмента и компании, второго груза нет:
- пока на тендер не ответили, груз берёт новые значения (пустые поля письма старых не стирают). В
  Telegram приходит список изменений и карточка «Load updated» с новым load sheet. Наша цена
  (`buy_rate`) и ждущие кнопки остаются;
- после ответа (принят, отклонён, дальше) груз остаётся как договорено, а люди узнают только о
  настоящих расхождениях: у груза было одно значение, в новом письме другое (время, адрес, вес,
  ставка). Менять договорённое решают они с шипером. То, что письмо лишь добавляет (компанию,
  которой не было в первом письме), и заметки расхождением не считаются: два прочтения одного
  письма никогда не формулируют свободный текст одинаково;
- ничего нового: одна строка «came again, nothing new».

Точность на golden set (платно: один вызов модели на кейс):

```bash
uv run dispatch-spike eval extraction   # точность по полям, цель 95%
uv run dispatch-spike eval intake       # точность классификации
uv run dispatch-spike eval negotiation  # ходы агента торга против правил, цель 95%
```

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
  domain/        модели (Load, Stop, Rates, Offer, Carrier...), статусная машина, часовые
                 пояса, повторы груза в новых письмах (repeats.py), оценка цены (pricing.py)
  ports/         Protocol-интерфейсы: storage, mail, loadboard, rates, mileage, vetting,
                 tracking, eld, accounting, factoring, edi, messaging, documents
  adapters/      mock/ для каждого порта; storage/ (sqlite, postgres, gsheets), mail/ (gmail,
                 imap + общий MIME-парсер), messaging/telegram, documents/pdf (load sheet,
                 rate con), mileage/osrm, vetting/fmcsa. Регистрация: @register(port, provider)
  geo/           офлайн-координаты по ZIP и городу (данные Census), расстояние по прямой
  pricing.py     цена груза: мили, рынок, своя история лейна → target buy и max buy
  postings.py    постинг на доски: изменить ставку, снять
  offers.py      предложения перевозчиков: из писем (шаблон, потом модель) и из /offer
  negotiation.py следующий шаг торга по правилам (бронь, встречная цена, ждать) и оценка
                 ходов агента по ним (judge)
  vetting.py     проверка перевозчиков всеми провайдерами, кэш, худший вердикт
  registry.py    конфиг тенанта → инстансы адаптеров; capabilities → какие tools доступны
  tools/         нейтральные tools поверх портов (typed async + pydantic-схема аргументов)
  policies/      движок правил auto | approve | deny со структурными условиями
  prompts/       системные промпты агентов (*.md), общие для обоих рантаймов
  intake/        категории писем (Triage), правила до модели
  extraction/    схема ExtractedLoad, маппинг в Load, шаблонные парсеры (templates/),
                 текст вложений (PDF), картинки и сканы (images.py), локальный OCR (ocr.py),
                 оценка точности по полям (scoring.py)
  flows/
    tender.py        детерминированные шаги тендера и описания агентов (нейтрально)
    inbound.py       шаги вокруг извлечения: назначение, документы, карточки (нейтрально)
    structured.py    однократный структурированный вызов (intake, extraction) на любом рантайме
    tender_graph.py  граф inbound: intake → extract → assign → documents → notify → прогон груза
    lifecycle_graph.py  прогон груза: цена → shipper_desk → loadboard → ждёт предложений →
                     проверка → negotiation → ждёт подписи → dispatched
    agent_steps.py   шаг агента с одобрениями, общий для обоих рантаймов
  notify.py      карточки грузов и одобрений (Telegram)
  worker.py      сервис: опрос почты, прогон графа, кнопки → resume, события грузов,
                 дедлайны тендеров, команды /offer, /negotiate и /dispatched
  evals.py       `dispatch-spike eval`: golden set и случаи торга на моделях тенанта
  runtime_langchain/ create_agent, init_chat_model, middleware политик (HITL, DENY, идемпотентность)
  runtime_anthropic/ цикл агента на Anthropic SDK: стриминг, adaptive thinking, effort, fallback,
                     валидация tool input, append-only история; узел одобрения с interrupt()
  infra/         чекпойнтер, техническая БД (письма, outbox, аудит, события грузов, связи
                 писем с грузами, счётчики, карточки одобрений), SQLAlchemy, OAuth Google,
                 хранилище документов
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
  (чекпойнты, одобрения, аудит, outbox, события) всегда хранится в Postgres или SQLite.
- **Деньги и проверки считает код, не модель.** Цена (target buy, max buy, маржа), вердикт
  проверки перевозчика, следующий шаг торга, суммы и адреса берутся из сохранённых данных.
  Политики видят эти факты (`price_decision`, `rate_to_max_buy`, `vetting_verdict`), и модель
  не может их подменить. Где модель всё же действует (агент торга в режиме `agent`), её ход
  сверяется с правилами.

## Тесты

| Набор | Что проверяет |
|---|---|
| `tests/unit` | статусы, модели, извлечение по шаблону, политики, реестр и tools |
| `tests/contract` | общий контракт `LoadRepository` для memory, sqlite, postgres и gsheets (новые адаптеры подключаются сюда) |
| `tests/integration` | граф inbound и тендер на каждом рантайме и в смешанном режиме, рестарт с SQLite и Postgres; воркер целиком (почта → карточки → кнопки) на фейковом Telegram; Gmail и IMAP на фейковых серверах; Sheets на таблице в памяти; PDF; скриншоты и сканы (картинки модели или OCR, wire-формат OpenAI-совместимых и Anthropic); middleware политик; wire-формат Anthropic (всё без сети) |
| `tests/e2e` | весь брокерский путь на моках, оба рантайма, торг агентом и по правилам, SQLite и Postgres, два рестарта воркера: тендер → постинг → два перевозчика (один не прошёл проверку) → встречная цена → бронь → подписанный rate con → dispatched; ничего внешнего не повторилось, всё в аудите |
| `tests/live` | реальные модели: извлечение и точность на golden set, intake; реальная Google-таблица, OSRM, FMCSA (`-m live`) |
| `tests/evals` | golden set извлечения и метки intake |

## Безопасность

Папка `dispatcher_project/` (старый прототип) целиком в `.gitignore`. В ней лежат OAuth client
secret, ключ сервисного аккаунта и refresh-токены Gmail. **Эти ключи нужно отозвать и
перевыпустить** в Google Cloud Console. Фикстуры писем анонимизированы.
