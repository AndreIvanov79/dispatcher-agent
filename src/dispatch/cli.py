"""Command line for the tender flow.

    dispatch-spike run tests/fixtures/emails/tender_starred_anon.txt --offline
    dispatch-spike resume --thread <id> --decision approve --offline
    dispatch-spike show --thread <id>

`--runtime langchain|anthropic` overrides the tenant's agent runtime. `run` stops at the
first approval; `resume` continues it, typically from another process, which shows
that a paused run lives in durable state, not in memory.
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

from dispatch.config import TenantConfig
from dispatch.flows.base import Decision, RunOutcome
from dispatch.flows.tender_graph import open_flow
from dispatch.ports.mail import MailMessage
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
    return open_flow(
        config,
        state_url=settings.checkpointer_url,
        runtime=args.runtime,
        offline=getattr(args, "offline", False),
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

    args = parser.parse_args(argv)
    # Provider SDKs read API keys from the process environment, so .env is loaded into
    # it; variables already set in the shell take precedence.
    load_dotenv(override=False)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    settings = Settings()
    config = TenantConfig.from_yaml(settings.resolved_tenant_config())
    handler = {"run": _run, "resume": _resume, "show": _show}[args.command]
    asyncio.run(handler(args, settings, config))


if __name__ == "__main__":
    main()
