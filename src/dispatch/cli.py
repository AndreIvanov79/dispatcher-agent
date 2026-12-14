"""Command line for the tender flow.

    dispatch-spike run tests/fixtures/emails/tender_starred_anon.txt --offline
    dispatch-spike resume --thread <id> --decision approve --offline
    dispatch-spike show --thread <id>
    dispatch-spike event --load <id> --kind decide_again   # queue an event for a load's run
    dispatch-spike mail auth --client-secret ~/keys/client_secret.json   # Gmail consent
    dispatch-spike mail check                                            # list new mail
    dispatch-spike worker [--once]           # the service: mail → loads → Telegram cards
        --label NAME | --all-mail            #   only one label, or the whole inbox
        --scan new | recent [--days 7]       #   new mail only, or the last days + check
    dispatch-spike telegram me               # check the bot token
    dispatch-spike telegram ids              # who wrote to the bot: lines for .env
    dispatch-spike fleet show                # the trucks we dispatch, as the worker sees them
    dispatch-spike fleet import              # copy the config's fleet into the main database
    dispatch-spike eval extraction|intake    # accuracy on the golden set (paid calls)
    dispatch-spike eval negotiation          # the negotiation agent vs the rules (paid runs)
    dispatch-spike eval negotiation --recorded   # how it did on live loads (no calls)

`--runtime langchain|anthropic` overrides the tenant's agent runtime. `run` stops at the
first approval; `resume` continues it, typically from another process, which shows
that a paused run lives in durable state, not in memory. Runs record their actions in
the technical database (`DISPATCH_SYSTEM_DB_URL`): audit log and outbox.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from dispatch.config import InboxSettings, ProviderConfig, TenantConfig
from dispatch.flows.base import Decision, RunOutcome
from dispatch.flows.tender_graph import open_flow
from dispatch.ports.base import AuthenticationError, Port
from dispatch.ports.mail import MailMessage
from dispatch.registry import create_adapter
from dispatch.settings import Settings


def _print_outcome(outcome: RunOutcome) -> None:
    thread = outcome.thread_id
    runtimes = ", ".join(f"{a}={r}" for a, r in outcome.runtimes.items())
    if outcome.status == "paused":
        print(f"\n[{runtimes}]\npaused on thread {thread}: approval needed")
        for item in outcome.approvals:
            print(f"  approval {item.id}")
            print(f"    action: {item.action}")
            print(f"    args:   {json.dumps(item.args, ensure_ascii=False)}")
            print(f"    {item.description}")
        print(f"\nContinue with: dispatch-spike resume --thread {thread} --decision approve")
        return
    if outcome.status == "waiting":
        print(f"\n[{runtimes}]\nthread {thread} waits for: {', '.join(outcome.waiting_for)}")
        return
    label = "failed" if outcome.status == "failed" else "finished"
    print(f"\n[{runtimes}]\n{label} thread {thread}:")
    if outcome.error:
        print(f"  error: {outcome.error}")
    print(json.dumps(outcome.values, indent=2, ensure_ascii=False, default=str))


def _decision(args: argparse.Namespace, current: dict[str, Any]) -> Decision:
    if args.decision == "edit":
        return Decision(type="edit", args={**current, **json.loads(args.args or "{}")})
    return Decision(type=args.decision, message=args.message)


def _flow(args: argparse.Namespace, settings: Settings, config: TenantConfig, **kw: Any) -> Any:
    from dispatch.flows.inbound import InboundServices
    from dispatch.infra.document_store import LocalDocumentStore
    from dispatch.infra.system_db import SystemDB

    db = SystemDB(settings.system_db_url)  # resumes from another process need its outbox
    return open_flow(
        config,
        state_url=settings.checkpointer_url,
        runtime=args.runtime,
        offline=getattr(args, "offline", False),
        services=InboundServices(document_store=LocalDocumentStore(settings.documents_dir)),
        audit=db.audit_log(config.tenant_id),
        idempotency=db.idempotency_store(config.tenant_id),
        **kw,
    )


async def _run(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    body = await asyncio.to_thread(Path(args.email).read_text, encoding="utf-8")
    message_id = args.message_id or f"<{hashlib.sha1(body.encode()).hexdigest()[:16]}@local>"
    thread_id = args.thread or f"{config.tenant_id}:{message_id.strip('<>')}"
    email = MailMessage(
        message_id=message_id,
        sender=args.sender,
        subject=args.subject or Path(args.email).stem,
        body_text=body,
        received_at=datetime.now(UTC),
    )
    async with _flow(args, settings, config, prefer_llm=args.prefer_llm) as flow:
        _print_outcome(await flow.start(thread_id, email))


async def _resume(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    async with _flow(args, settings, config) as flow:
        current = await flow.status(args.thread)
        pending = current.approvals if current else []
        if not pending:
            sys.exit(f"thread {args.thread} has no pending approval")
        if args.approval_id:
            pending = [a for a in pending if a.id == args.approval_id]
        elif len(pending) > 1:
            sys.exit("several approvals are pending; pass --approval-id")
        decisions = {a.id: _decision(args, a.args) for a in pending}
        _print_outcome(await flow.resume(args.thread, decisions))


async def _show(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    args.offline = True  # reading state needs no model or key
    async with _flow(args, settings, config) as flow:
        outcome = await flow.status(args.thread)
        if outcome is None:
            sys.exit(f"no run for thread {args.thread}")
        print(outcome.model_dump_json(indent=2))
        if load_id := outcome.values.get("load_id"):
            load = await flow.providers.storage.get(load_id)
            print(f"load {load.id}: status={load.status.value} lane={load.lane()}")


async def _event(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.infra.system_db import SystemDB

    payload = json.loads(args.payload or "{}")
    db = SystemDB(settings.system_db_url)
    added = await asyncio.to_thread(
        db.add_event, config.tenant_id, args.load, args.kind, payload, dedupe_key=args.dedupe
    )
    if not added:
        sys.exit(f"an event with dedupe key {args.dedupe} was queued before")
    print(f"queued {args.kind} for load {args.load}; the worker hands it to the load's run")


def _mail_config(config: TenantConfig, provider: str | None) -> ProviderConfig:
    configured = config.providers.get(Port.MAIL, [])
    for pc in configured:
        if provider is None or pc.provider == provider:
            return pc
    if provider:
        return ProviderConfig(provider=provider)
    sys.exit("no mail provider in the tenant config (providers.mail)")


async def _mail_auth(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.infra.env_file import env_path
    from dispatch.infra.google_oauth import ENV_NAMES, GMAIL_SCOPES, authorize

    pc = _mail_config(config, "gmail")
    names = tuple(
        pc.options.get(option, default)
        for option, default in zip(
            ("client_id_env", "client_secret_env", "refresh_token_env"), ENV_NAMES, strict=True
        )
    )
    env_file = Path(args.env_file) if args.env_file else env_path()
    email = await asyncio.to_thread(
        authorize, args.client_secret, GMAIL_SCOPES, env_file=env_file, names=names
    )
    print(f"authorized {email}; {', '.join(names)} saved to {env_file}")
    print("the client JSON is no longer needed here: keep it outside the project")


def _inbox_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("which mail (overrides the tenant's `inbox` section)")
    which = group.add_mutually_exclusive_group()
    which.add_argument("--label", help="only mail with this Gmail label / in this IMAP folder")
    which.add_argument(
        "--all-mail", action="store_true", help="the whole inbox, even if a label is configured"
    )
    group.add_argument(
        "--scan",
        choices=["new", "recent"],
        help="new: only mail after the first start; recent: the last --days, checked "
        "for missed or unfinished emails",
    )
    group.add_argument("--days", type=int, help="days for --scan recent (default 7)")


def _with_inbox_flags(args: argparse.Namespace, config: TenantConfig) -> TenantConfig:
    update: dict[str, Any] = {}
    if getattr(args, "label", None):
        update["label"] = args.label
    if getattr(args, "all_mail", False):
        update["label"] = None
    if getattr(args, "scan", None):
        update["scan"] = args.scan
    if getattr(args, "days", None):
        update["recent_days"] = args.days
    if not update:
        return config
    inbox = InboxSettings.model_validate({**config.inbox.model_dump(), **update})
    return config.model_copy(update={"inbox": inbox})


def _describe_inbox(inbox: InboxSettings, since: datetime) -> str:
    where = f"label {inbox.label!r}" if inbox.label else "the whole inbox"
    if inbox.scan == "recent":
        return f"{where}, the last {inbox.recent_days} days (checked for missed or unfinished)"
    return f"{where}, mail after {since:%Y-%m-%d %H:%M} UTC (the worker's first start)"


async def _mail_check(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.infra.system_db import SystemDB
    from dispatch.worker import START_COUNTER, mail_since

    pc = _mail_config(config, args.provider)
    box = create_adapter(Port.MAIL, pc, tenant_id=config.tenant_id)
    inbox, db = config.inbox, SystemDB(settings.system_db_url)
    since = await mail_since(inbox, db, config.tenant_id, record=False)  # changes nothing
    print(f"reading {_describe_inbox(inbox, since)}")
    if inbox.scan == "new" and not db.get_counter(config.tenant_id, START_COUNTER):
        print("  (the worker has not started yet: it will read mail from its first start)")
    messages = await box.list_unprocessed(limit=args.limit, since=since, label=inbox.label)
    print(f"{len(messages)} unprocessed message(s) in {pc.provider} (nothing was changed):")
    for m in messages:
        files = ", ".join(a.filename for a in m.attachments)
        print(f"  {m.received_at:%Y-%m-%d %H:%M} {m.sender}: {m.subject}")
        print(f"      {m.message_id}" + (f"  [{files}]" if files else ""))


async def _worker(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.worker import mail_since, open_worker

    async with open_worker(config, settings, offline=args.offline) as worker:
        if args.once:
            count = await worker.poll_mail_once()
            print(f"processed {count} email(s)")
            if worker.inbox.scan == "recent":
                found = dict(await worker.check_recent()) or "all handled"
                print(f"checked the last {worker.inbox.recent_days} days: {found}")
            return
        bot = "Telegram on" if worker.bot else "no Telegram (providers.messaging)"
        print(f"worker for {config.tenant_id}: mail every {worker.poll_seconds:g} s, {bot}")
        since = await mail_since(worker.inbox, worker.db, config.tenant_id, record=False)
        print(f"reading {_describe_inbox(worker.inbox, since)}")
        await worker.run()


def _telegram_bot(config: TenantConfig) -> Any:
    from dispatch.adapters.messaging.telegram import TelegramBot

    options = next(
        (
            pc.options
            for pc in config.providers.get(Port.MESSAGING, [])
            if pc.provider == "telegram"
        ),
        {},
    )
    return TelegramBot(tenant_id=config.tenant_id, **options)


async def _telegram_me(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    me = await _telegram_bot(config).get_me()
    print(f"bot @{me.get('username')} (id {me.get('id')}) is reachable")
    print("Next: write /start to the bot (and /id in the dispatch group), then")
    print("      dispatch-spike telegram ids")


async def _telegram_ids(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.adapters.messaging.telegram import who_wrote

    # no offset: nothing is confirmed, the worker still gets these updates
    people, groups = who_wrote(await _telegram_bot(config).get_updates(None, wait=0))
    if not people and not groups:
        print("nobody wrote to the bot in the last 24 h (or a running worker already read it):")
        print("write /start to the bot, then run this again")
        return
    print("for .env (pick who is a dispatcher):")
    if people:
        for user_id, name in people.items():
            print(f"  # {name}: {user_id}")
        entries = (f"{n.split(' (@')[0] if n != '?' else 'Name'}:{i}" for i, n in people.items())
        print(f"  DISPATCHERS={','.join(entries)}")
    for chat_id, title in groups.items():
        print(f"  TELEGRAM_GROUP_CHAT_ID={chat_id}   # {title}")


def _storage(config: TenantConfig) -> Any:
    return create_adapter(Port.STORAGE, config.storage, tenant_id=config.tenant_id)


async def _fleet_show(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.fleet import fleet_lines, fleet_source

    fleet = await fleet_source(config, _storage(config)).fleet()
    source = {"config": "the tenant config and .env", "storage": "the main database"}
    print(f"fleet from {source[config.fleet.source]} (DISPATCH_FLEET_SOURCE="
          f"{config.fleet.source}):")  # fmt: skip
    for line in fleet_lines(fleet) or ["  no trucks"]:
        print(line)


async def _fleet_import(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.fleet import fleet_store, import_fleet

    store = fleet_store(_storage(config))
    if store is None:
        sys.exit(f"the {config.storage.provider} storage keeps no fleet")
    if not config.fleet.trucks:
        sys.exit("the tenant config has no fleet.trucks to import")
    saved = await import_fleet(config, store)
    print(f"saved to the {config.storage.provider} storage: {saved['carrier']} client carriers, "
          f"{saved['truck']} trucks, {saved['driver']} drivers")  # fmt: skip
    if config.fleet.source != "storage":
        print("the worker reads it with DISPATCH_FLEET_SOURCE=storage in .env")


async def _eval(args: argparse.Namespace, settings: Settings, config: TenantConfig) -> None:
    from dispatch.evals import (
        RECORDED,
        eval_extraction,
        eval_intake,
        eval_negotiation,
        eval_truck_dispatch,
        print_recorded,
        print_report,
    )

    if args.recorded:
        from dispatch.infra.system_db import SystemDB

        if args.what not in RECORDED:
            sys.exit("--recorded is for `eval negotiation` and `eval truck_dispatch`")
        entries = SystemDB(settings.system_db_url).audit_log(config.tenant_id)
        event = RECORDED[args.what][0]
        print_recorded(entries.events(event), days=args.days, what=args.what)
        return
    if args.what == "negotiation":
        report = await eval_negotiation(config, runtime=args.runtime, offline=args.offline)
    elif args.what == "truck_dispatch":
        report = await eval_truck_dispatch(config, runtime=args.runtime, offline=args.offline)
    else:
        run = eval_extraction if args.what == "extraction" else eval_intake
        report = await run(config, runtime=args.runtime, offline=args.offline)
    mode = "offline" if args.offline else (args.runtime or config.runtime_for(args.what))
    if not print_report(f"{args.what} eval ({mode})", report):
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dispatch-spike", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="log audit events")
    parser.add_argument(
        "--runtime",
        choices=["langchain", "anthropic"],
        help="agent runtime for every agent (overrides the tenant config)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="process one email file")
    run.add_argument("email", help="path to a text file with the email body")
    run.add_argument("--thread", help="thread id (default: derived from the message id)")
    run.add_argument("--message-id", help="Message-ID (default: hash of the body)")
    run.add_argument("--sender", default="tenders@example-brewing.example")
    run.add_argument("--subject")
    run.add_argument("--offline", action="store_true", help="scripted models, no API calls")
    run.add_argument("--prefer-llm", action="store_true", help="skip template parsers")

    resume = sub.add_parser("resume", help="answer a pending approval")
    resume.add_argument("--thread", required=True)
    resume.add_argument("--decision", choices=["approve", "reject", "edit"], default="approve")
    resume.add_argument("--message", help="reason for a rejection")
    resume.add_argument("--args", help="JSON with edited arguments, e.g. '{\"rate\": 700}'")
    resume.add_argument("--approval-id")
    resume.add_argument("--offline", action="store_true")

    show = sub.add_parser("show", help="print the saved state of a thread")
    show.add_argument("--thread", required=True)

    event = sub.add_parser("event", help="queue an event for a load's run (the worker delivers)")
    event.add_argument("--load", required=True, help="load id, e.g. ld_0123abcd")
    event.add_argument("--kind", required=True, help="e.g. decide_again, post_again, offer")
    event.add_argument("--payload", help="JSON object handed to the run")
    event.add_argument("--dedupe", help="queue at most one event with this key")

    mail = sub.add_parser("mail", help="mailbox setup and checks")
    mail_sub = mail.add_subparsers(dest="mail_command", required=True)
    auth = mail_sub.add_parser("auth", help="Gmail: browser consent, saves the token file")
    auth.add_argument(
        "--client-secret",
        required=True,
        help="OAuth client JSON (Google Cloud Console → Credentials → Desktop app)",
    )
    auth.add_argument("--env-file", help="where to write the credentials (default: .env)")
    check = mail_sub.add_parser("check", help="list unprocessed mail without marking it")
    check.add_argument("--provider", help="gmail | imap (default: the tenant's first)")
    check.add_argument("--limit", type=int, default=20)
    _inbox_flags(check)

    worker = sub.add_parser("worker", help="run the service: mail, loads, Telegram")
    worker.add_argument("--once", action="store_true", help="one mail pass, then exit")
    worker.add_argument("--offline", action="store_true", help="scripted models, no API calls")
    _inbox_flags(worker)

    telegram = sub.add_parser("telegram", help="Telegram bot checks")
    telegram_sub = telegram.add_subparsers(dest="telegram_command", required=True)
    telegram_sub.add_parser("me", help="check the bot token (getMe)")
    telegram_sub.add_parser("ids", help="who wrote to the bot: lines for .env")

    fleet = sub.add_parser("fleet", help="the trucks we dispatch (direction carrier)")
    fleet_sub = fleet.add_subparsers(dest="fleet_command", required=True)
    fleet_sub.add_parser("show", help="the fleet as the worker sees it (DISPATCH_FLEET_SOURCE)")
    fleet_sub.add_parser(
        "import",
        help="copy the config's fleet (tenant YAML, CARRIERS and DRIVERS in .env) into the "
        "main database, for DISPATCH_FLEET_SOURCE=storage",
    )

    evals = sub.add_parser(
        "eval", help="model accuracy: golden set; negotiation and truck dispatch vs the rules"
    )
    evals.add_argument("what", choices=["extraction", "intake", "negotiation", "truck_dispatch"])
    evals.add_argument("--offline", action="store_true", help="scripted models, no API calls")
    evals.add_argument(
        "--recorded",
        action="store_true",
        help="negotiation, truck_dispatch: verdicts from live runs in agent mode, no calls",
    )
    evals.add_argument("--days", type=int, default=30, help="with --recorded: how far back")

    args = parser.parse_args(argv)
    # Provider SDKs read API keys from the process environment, so .env is loaded into
    # it; variables already set in the shell take precedence.
    load_dotenv(override=False)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    settings = Settings()
    config = _with_inbox_flags(args, TenantConfig.from_yaml(settings.resolved_tenant_config()))
    command = args.command
    if command in ("mail", "telegram", "fleet"):
        command = f"{command} {getattr(args, f'{command}_command')}"
    handler = {
        "run": _run,
        "resume": _resume,
        "show": _show,
        "event": _event,
        "mail auth": _mail_auth,
        "mail check": _mail_check,
        "worker": _worker,
        "telegram me": _telegram_me,
        "telegram ids": _telegram_ids,
        "fleet show": _fleet_show,
        "fleet import": _fleet_import,
        "eval": _eval,
    }[command]
    try:
        asyncio.run(handler(args, settings, config))
    except AuthenticationError as exc:  # credentials a person must fix: say what, not where
        if args.verbose:
            raise
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
