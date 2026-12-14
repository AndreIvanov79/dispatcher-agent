"""The worker: new mail in, cards out, button presses back into the paused runs.

    dispatch-spike worker            # mail every 30 s + Telegram long polling
    dispatch-spike worker --once     # one mail pass, then exit (cron, debugging)

Each email is claimed in the technical database (by Message-ID, across workers and
restarts) and runs on its own graph thread; an email that brings a tender hands over
to its load's own run. A run that crashed continues from the failed step on the next
pass; after `max_attempts` the email is set aside and people are told. A button press
decides an approval once, resumes the run, and the next approval, if any, arrives as
a new card.

Once a minute the worker also looks at deadlines and postings:
- undecided brokered tenders: one reminder goes to the load's dispatcher
  `deadlines.remind_before_minutes` before the response is due (with a "Decide again"
  button when nobody decided it), and one notice when it is past due. Nothing is
  declined by itself;
- postings: a load that is booked or cancelled, or whose pickup date has passed, comes
  off the load boards, and its dispatcher is told.

A load's run that waits for something (an offer, a "decide again") gets it from the
`events` queue: the events loop hands each event over when the run waits for its
kind, and keeps it until then. External actions cut off in the middle ("in doubt",
see the outbox) are announced once; nothing repeats them by itself.

Which mail is read comes from the tenant's `inbox` section: the whole inbox by
default (or one label), and either only mail that arrives after the first start
(`scan: new`) or the last `recent_days` with a periodic check that every email there
was handled to the end (`scan: recent`).

When the mailbox refuses access (an expired or revoked Gmail consent, a changed IMAP
password) the worker keeps running: Telegram buttons still work, people are told
once, and mail is retried every `auth_retry_seconds` until someone re-authorizes.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from dispatch import availability, offers
from dispatch.adapters.messaging.telegram import TelegramBot, escape
from dispatch.config import InboxSettings, TenantConfig
from dispatch.domain import Availability, Direction, Load, LoadStatus, Offer, Truck
from dispatch.domain.models import utcnow
from dispatch.flows import inbound
from dispatch.flows.base import Decision, RunOutcome
from dispatch.flows.inbound import InboundServices, mail_thread_id
from dispatch.flows.lifecycle_graph import load_thread_id
from dispatch.flows.tender_graph import TenderFlow, open_flow
from dispatch.geo.places import find_city, nearest_place, split_city_state
from dispatch.infra.document_store import LocalDocumentStore
from dispatch.infra.system_db import InboundRecord, LoadEvent, MessageStatus, SystemDB
from dispatch.intake import MailCategory
from dispatch.notify import (
    DECIDED,
    Notifier,
    RecordingNotifier,
    RunState,
    TelegramNotifier,
    deadline_card,
    decided_card,
)
from dispatch.ports.base import AuthenticationError, Capability, NotFoundError, Port, PortError
from dispatch.ports.fleet import Fleet
from dispatch.ports.mail import MailMessage, MailProvider
from dispatch.ports.storage import LoadQuery
from dispatch.postings import take_down, why_take_down
from dispatch.registry import build_providers
from dispatch.settings import Settings
from dispatch.truck_dispatch import Shortlist

log = logging.getLogger(__name__)
BOOKED_COMMAND = re.compile(
    r"^/booked(?:@\S+)?\s+#?(?P<unit>[\w-]+)\s+#(?P<n>\d+)\s+\$?(?P<rate>\d[\d,]*(?:\.\d{1,2})?)\s*$"
)
BOOKED_USAGE = "Usage: /booked <unit> #<n on its list> <rate>, e.g. /booked 101 #2 1850"

OFFSET_COUNTER = "telegram_update_offset"
START_COUNTER = "mail_start_epoch"  # when the worker first read mail (scan: new)
UNDECIDED = [LoadStatus.PARSED, LoadStatus.PRICED]  # a brokered tender nobody answered yet
OVERDUE_NOTICE_WINDOW = timedelta(days=1)  # no notice for deadlines long gone (old loads)
DEADLINE_LOOKBACK = timedelta(days=30)  # tenders older than this are not deadline matters
# loads that may have postings (they get them when posted)
NOT_POSTED = {LoadStatus.NEW, LoadStatus.PARSED, LoadStatus.PRICED, LoadStatus.TENDER_ACCEPTED,
              LoadStatus.TENDER_DECLINED}  # fmt: skip
POSTED_OR_LATER = [status for status in LoadStatus if status not in NOT_POSTED]
POSTINGS_LOOKBACK = timedelta(days=60)
QUIET_AFTER = timedelta(days=1)  # postings stale for longer come down without a message


async def mail_since(
    inbox: InboxSettings, db: SystemDB, tenant: str, *, record: bool = True
) -> datetime:
    """Read mail received from this moment on. `scan: new` fixes it at the first start
    (recorded unless `record` is False, e.g. for `mail check`); `scan: recent` moves."""
    if inbox.scan == "recent":
        return datetime.now(UTC) - timedelta(days=inbox.recent_days)
    start = await asyncio.to_thread(db.get_counter, tenant, START_COUNTER)
    if not start:
        start = int(time.time())
        if record:
            await asyncio.to_thread(db.set_counter, tenant, START_COUNTER, start)
    return datetime.fromtimestamp(start, UTC)


class Worker:
    def __init__(
        self,
        *,
        config: TenantConfig,
        flow: TenderFlow,
        mailbox: MailProvider,
        db: SystemDB,
        notifier: Notifier,
        bot: TelegramBot | None = None,
        poll_seconds: float = 30.0,
        batch: int = 20,
        max_attempts: int = 3,
        long_poll: int = 25,
        auth_retry_seconds: float = 300.0,
        inbox: InboxSettings | None = None,
        event_seconds: float = 5.0,
    ) -> None:
        self.config = config
        self.tenant = config.tenant_id
        self.flow = flow
        self.mailbox = mailbox
        self.db = db
        self.notifier = notifier
        self.bot = bot
        self.poll_seconds = poll_seconds
        self.batch = batch
        self.max_attempts = max_attempts
        self.long_poll = long_poll
        self.auth_retry_seconds = auth_retry_seconds
        self.mail_refused = False
        self.inbox = inbox or config.inbox
        self.event_seconds = event_seconds
        self._next_check = 0.0  # monotonic time of the next check (scan: recent)

    # --- loops -----------------------------------------------------------------------

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._mail_loop())
            tasks.create_task(self._events_loop())
            tasks.create_task(self._monitor_loop())
            if self.bot is not None:
                tasks.create_task(self._telegram_loop())

    async def _mail_loop(self) -> None:
        while True:
            delay = await self.mail_pass()
            await asyncio.sleep(delay)

    async def mail_pass(self) -> float:
        """One pass of the mail loop; returns the seconds to wait before the next."""
        try:
            await self.poll_mail_once()
            if self.inbox.scan == "recent" and time.monotonic() >= self._next_check:
                self._next_check = time.monotonic() + self.inbox.check_minutes * 60
                await self.check_recent()
        except AuthenticationError as exc:
            # restarting will not help: a person must re-authorize. Keep the buttons alive.
            log.error("mail access refused, retrying in %s s: %s", self.auth_retry_seconds, exc)
            if not self.mail_refused:
                self.mail_refused = True
                await self._tell(
                    f"⚠️ Mail access refused: {exc}. New emails wait until this is fixed; "
                    f"the worker checks again every {self.auth_retry_seconds / 60:g} min."
                )
            return self.auth_retry_seconds
        except Exception:
            log.exception("mail pass failed; retrying in %s s", self.poll_seconds)
            return self.poll_seconds
        if self.mail_refused:
            self.mail_refused = False
            await self._tell("✅ Mail access is back; new emails are processed again.")
        return self.poll_seconds

    async def _tell(self, text: str) -> None:
        try:
            await self.notifier.notice(text)
        except Exception:  # Telegram may be the thing that is down
            log.exception("could not send the notice: %s", text)

    async def _events_loop(self) -> None:
        while True:
            try:
                await self.events_pass()
            except Exception:
                log.exception("events pass failed; retrying in %s s", self.event_seconds)
            await asyncio.sleep(self.event_seconds)

    async def _monitor_loop(self) -> None:
        while True:
            for name, check in (
                ("deadline", self.deadline_pass),
                ("postings", self.postings_pass),
                ("availability", self.availability_pass),
            ):
                try:
                    await check()
                except Exception:
                    log.exception("%s check failed", name)
            await asyncio.sleep(self.config.deadlines.check_seconds)

    async def _telegram_loop(self) -> None:
        while True:
            try:
                await self.poll_telegram_once()
            except AuthenticationError:
                raise
            except Exception:
                log.exception("Telegram poll failed; retrying in 5 s")
                await asyncio.sleep(5)

    # --- mail ------------------------------------------------------------------------

    async def poll_mail_once(self) -> int:
        """Process every new email; returns how many were processed."""
        since = await mail_since(self.inbox, self.db, self.tenant)
        label = self.inbox.label
        # with a label, answers to our mail are read too: nobody labels them
        ours = await asyncio.to_thread(self.db.recent_sent_mail, self.tenant) if label else []
        messages = await self.mailbox.list_unprocessed(
            limit=self.batch, since=since, label=label, answers_to=ours
        )
        for msg in messages:
            await self.handle_email(msg)
        return len(messages)

    async def handle_email(self, msg: MailMessage) -> RunOutcome | None:
        record = await self.db.aclaim_message(
            self.tenant, msg.message_id, provider_ref=msg.provider_ref
        )
        if record is None:  # handled before; only the mailbox mark was lost
            await self.mailbox.mark_processed(msg)
            return None
        thread = mail_thread_id(self.tenant, msg.message_id)
        try:
            outcome = await self.flow.process(thread, msg)
            if outcome.status == "failed":
                raise RuntimeError(outcome.error or "the run failed")
        except Exception as exc:
            log.exception("email %s failed (attempt %s)", msg.message_id, record.attempts)
            await self.db.afinish_message(
                self.tenant, msg.message_id, "failed", thread_id=thread, error=str(exc)[:1000]
            )
            if record.attempts >= self.max_attempts:
                await self.mailbox.mark_processed(msg)  # set aside: a person looks at it
                await self.notifier.notice(
                    f"⚠️ Could not process the email “{msg.subject}” from {msg.sender} "
                    f"after {record.attempts} attempts: {exc}"
                )
            return None
        category = outcome.values.get("category")
        status: MessageStatus = "ignored" if category == MailCategory.OTHER else "done"
        await self.db.afinish_message(
            self.tenant,
            msg.message_id,
            status,
            category=category,
            load_id=outcome.values.get("load_id"),
            thread_id=thread,
        )
        await self.mailbox.mark_processed(msg)
        await self.after_run(outcome)
        return outcome

    async def check_recent(self) -> Counter[str]:
        """Every email of the last `recent_days` handled to the end? Picks up emails
        that were never recorded (e.g. marked in the mailbox but lost here), runs that
        stopped on an error, and approval cards that never reached anyone. Lists ids
        only; a message is downloaded when it needs work."""
        since = datetime.now(UTC) - timedelta(days=self.inbox.recent_days)
        label = self.inbox.label
        refs = await self.mailbox.list_refs(since=since, label=label)
        known = await asyncio.to_thread(self.db.messages_by_ref, self.tenant, refs)
        found: Counter[str] = Counter()
        for ref in refs:
            try:
                record = known.get(ref)
                msg = None
                if record is None:  # unknown by mailbox id: maybe known by Message-ID
                    msg = await self.mailbox.fetch(ref, label=label)
                    if msg is None:
                        continue
                    record = await asyncio.to_thread(
                        self.db.get_message, self.tenant, msg.message_id
                    )
                    if record is None:
                        if await self.handle_email(msg) is not None:
                            found["missed"] += 1
                        continue
                await self._finish(record, ref, msg, found)
            except AuthenticationError:
                raise
            except Exception:
                log.exception("check of %s failed", ref)
        if found:
            parts = [
                f"{found['missed']} missed email(s) processed" if found["missed"] else "",
                f"{found['continued']} stopped run(s) continued" if found["continued"] else "",
                f"{found['cards']} approval card(s) sent again" if found["cards"] else "",
            ]
            done = ", ".join(p for p in parts if p)
            await self._tell(f"🔎 Mail of the last {self.inbox.recent_days} days checked: {done}.")
        log.info("checked %s emails of the last %s days: %s", len(refs),
                 self.inbox.recent_days, dict(found) or "all handled")  # fmt: skip
        return found

    async def _finish(
        self, record: InboundRecord, ref: str, msg: MailMessage | None, found: Counter[str]
    ) -> None:
        """A recorded email: continue its run if it stopped on an error, and make sure
        its pending approvals reached someone."""
        if record.status != "done" or not record.thread_id:
            return  # ignored; failed and set aside; or in progress (the next pass has it)
        outcome = await self.flow.status(record.thread_id)
        if outcome is None:
            return
        if outcome.status == "failed":
            msg = msg or await self.mailbox.fetch(ref, label=self.inbox.label)
            if msg is None:
                return
            outcome = await self.flow.process(record.thread_id, msg)  # from the failed step
            found["continued"] += 1
            await self.after_run(outcome)
            return
        if outcome.status == "paused":
            load = await self._load(outcome.values.get("load_id"))
            for approval in outcome.approvals:
                if await self.notifier.approval(outcome.thread_id, approval, load):
                    found["cards"] += 1

    async def after_run(self, outcome: RunOutcome, *, resumed: bool = False) -> None:
        load = await self._load(outcome.values.get("load_id"))
        to = outcome.values.get("dispatcher")  # a truck's run: whoever marked it free
        if outcome.status == "paused":
            for approval in outcome.approvals:
                await self.notifier.approval(outcome.thread_id, approval, load, to=to)
        elif outcome.status == "failed":
            await self.notifier.notice(f"⚠️ The run stopped: {outcome.error}", load, to=to)
        elif resumed and load is not None and not to:  # truck runs say their own news
            await self.notifier.notice(summary(load, outcome.values), load)

    # --- events ----------------------------------------------------------------------

    async def events_pass(self) -> int:
        """Hand queued events to the loads' runs; returns how many were delivered."""
        delivered = 0
        for event in await asyncio.to_thread(self.db.pending_events, self.tenant):
            try:
                if await self.handle_event(event):
                    delivered += 1
            except Exception as exc:
                log.exception("event %s (%s) failed", event.id, event.kind)
                await asyncio.to_thread(
                    self.db.finish_event, event.id, "dropped", f"failed: {exc}"[:1000]
                )
                load = await self._load(event.load_id)
                await self._tell_about(f"⚠️ Could not hand “{event.kind}” to the load: {exc}", load)
        await self.announce_in_doubt()
        return delivered

    async def handle_event(self, event: LoadEvent) -> bool:
        outcome = await self.flow.deliver(event.load_id, event.kind, event.payload)
        if outcome is None:
            current = await self.flow.status(self.flow.thread_for(event.load_id))
            if current is None or current.status == "finished":
                note = "the load's run is not waiting any more"
                await asyncio.to_thread(self.db.finish_event, event.id, "dropped", note)
            return False  # otherwise kept: the run gets it once it waits for this kind
        await asyncio.to_thread(self.db.finish_event, event.id, "done")
        if outcome.status == "waiting" and event.kind in outcome.waiting_for:
            return True  # taken in, waiting for more of the same: nothing new to say
        await self.after_run(outcome, resumed=True)
        return True

    async def announce_in_doubt(self) -> int:
        """Tell people once about external actions cut off in the middle."""
        entries = await asyncio.to_thread(self.db.unannounced_in_doubt, self.tenant)
        for entry in entries:
            load = await self._load(entry.load_id)
            await self._tell_about(
                f"⚠️ “{entry.action}” started at {entry.created_at:%m/%d %H:%M} UTC and the "
                "system stopped before it finished. It may or may not have happened, and it "
                "was not repeated: please check it by hand.",
                load,
            )
        await asyncio.to_thread(self.db.mark_announced, [e.key for e in entries])
        return len(entries)

    async def _tell_about(self, text: str, load: Load | None) -> None:
        try:
            await self.notifier.notice(text, load)
        except Exception:
            log.exception("could not send the notice: %s", text)

    async def _load(self, load_id: str | None) -> Load | None:
        if not load_id:
            return None
        try:
            return await self.flow.providers.storage.get(load_id)
        except NotFoundError:
            return None

    # --- tender deadlines -------------------------------------------------------------

    async def deadline_pass(self, now: datetime | None = None) -> int:
        """Remind about undecided tenders before they are due and tell when one is past
        due; returns how many were sent. Each goes once per load and deadline, so a revised
        tender with a new deadline is reminded of anew. A reminder lost to a crash right
        after it was sent may come twice; one is never skipped."""
        now = now or datetime.now(UTC)
        lead = timedelta(minutes=self.config.deadlines.remind_before_minutes)
        storage = self.flow.providers.storage
        sent = 0
        recent = LoadQuery(statuses=UNDECIDED, created_after=now - DEADLINE_LOOKBACK, limit=500)
        for load in await storage.find(recent):
            due = load.response_required_by
            if load.direction is not Direction.BROKERED or due is None or now < due - lead:
                continue
            overdue = now >= due
            if overdue and now - due > OVERDUE_NOTICE_WINDOW:
                continue
            if not overdue and load.created_at > due - lead:
                continue  # it came in with less time than that: its new-load card says when
            counter = f"tender_{'overdue' if overdue else 'reminder'}:{load.id}"
            stamp = int(due.timestamp() // 60)  # minutes: fits the counter column
            if await asyncio.to_thread(self.db.get_counter, self.tenant, counter) == stamp:
                continue
            run = await self._run_state(load.id)
            try:
                text = deadline_card(load, now, overdue=overdue, run=run)
                await self.notifier.deadline(load, text, decide_again=run == "again")
            except Exception:
                log.exception("deadline notice for load %s failed", load.id)
                continue
            await asyncio.to_thread(self.db.set_counter, self.tenant, counter, stamp)
            sent += 1
        return sent

    # --- postings ---------------------------------------------------------------------

    async def postings_pass(self, now: datetime | None = None) -> int:
        """Take postings down once a load no longer needs carriers: booked, cancelled,
        or the pickup date has passed. Returns how many loads came off the boards. The
        dispatcher is told, except for postings long stale (an old load cleaned up)."""
        now = now or datetime.now(UTC)
        providers = self.flow.providers
        query = LoadQuery(
            statuses=POSTED_OR_LATER, created_after=now - POSTINGS_LOOKBACK, limit=1000
        )
        count = 0
        for load in await providers.storage.find(query):
            why = why_take_down(load, now)
            if why is None:
                continue
            reason, status = why
            done = await take_down(providers, load, status=status)
            for problem in done.problems:
                log.warning("load %s: a posting did not come down: %s", load.id, problem)
            if not done.changed:
                continue
            count += 1
            removed = [f"{p.board} {p.posting_id}" for p in done.changed]
            self.flow.audit.record("postings.removed", load_id=load.id, reason=reason,
                                   postings=removed)  # fmt: skip
            if status == "expired" and _stale_since(load, now) > QUIET_AFTER:
                continue
            boards = ", ".join(sorted({p.board for p in done.changed}))
            name = load.refs.shipment_id or load.id
            await self._tell_about(f"📤 Load {name} is off the load boards ({boards}): {reason}.",
                                   done.load)  # fmt: skip
        return count

    async def _run_state(self, load_id: str) -> RunState:
        outcome = await self.flow.status(load_thread_id(self.tenant, load_id))
        if outcome is None:
            return "none"
        if outcome.status == "paused":
            return "card"
        if outcome.status == "waiting" and "decide_again" in outcome.waiting_for:
            return "again"
        return "stopped" if outcome.status == "failed" else "none"

    # --- Telegram --------------------------------------------------------------------

    async def poll_telegram_once(self) -> int:
        assert self.bot is not None
        offset = await asyncio.to_thread(self.db.get_counter, self.tenant, OFFSET_COUNTER)
        updates = await self.bot.get_updates(offset, wait=self.long_poll)
        for update in updates:
            # confirm first: a poison update must not block the queue forever
            await asyncio.to_thread(
                self.db.set_counter, self.tenant, OFFSET_COUNTER, update["update_id"] + 1
            )
            try:
                await self.handle_update(update)
            except Exception:
                log.exception("Telegram update %s failed", update.get("update_id"))
        return len(updates)

    async def handle_update(self, update: dict[str, Any]) -> None:
        assert self.bot is not None
        if callback := update.get("callback_query"):
            await self.handle_button(callback)
            return
        message = update.get("message") or {}
        text = (message.get("text") or "").strip()
        command = text.split(" ")[0].split("@")[0]
        if command == "/offer":
            await self.handle_offer_command(message, text, update.get("update_id"))
            return
        if command == "/dispatched":
            await self.handle_dispatched_command(message, text)
            return
        if command == "/negotiate":
            await self.handle_negotiate_command(message, text, update.get("update_id"))
            return
        if command == "/free":
            await self.handle_free_command(message, text)
            return
        if command == "/busy":
            await self.handle_busy_command(message, text)
            return
        if command == "/fleet":
            await self.handle_fleet_command(message)
            return
        if command == "/booked":
            await self.handle_booked_command(message, text)
            return
        if command in ("/start", "/id"):
            await self.handle_start_command(message)

    async def handle_start_command(self, message: dict[str, Any]) -> None:
        """Who is writing: a dispatcher, a driver of ours, or someone to add."""
        assert self.bot is not None
        user_id = message.get("from", {}).get("id", 0)
        known = self.config.dispatcher_by_telegram(user_id)
        fleet = await self._fleet()
        driver = fleet.driver_by_telegram(user_id) if fleet and not known else None
        reply = f"Your Telegram id: <code>{user_id}</code>"
        if known:
            reply += f"\nYou are {escape(known.name)}: load cards and approvals come here."
        elif driver and fleet:
            units = ", ".join(t.unit_number for t in fleet.trucks if t.driver_id == driver.id)
            reply += (
                f"\nYou are {escape(driver.name)}, truck {escape(units)}: "
                "load instructions come here."
            )
        elif self.config.fleet.source == "storage" and self.config.storage.provider == "gsheets":
            reply += (
                "\nAsk your admin to add it to .env (DISPATCHERS, Name:id) for a dispatcher, "
                "or to the Fleet tab of the spreadsheet (Driver, Driver Telegram id) for a driver."
            )
        else:
            reply += (
                "\nAsk your admin to add it to .env: DISPATCHERS (Name:id) for a dispatcher, "
                "DRIVERS (Name:id:unit) for a driver."
            )
            if self.config.fleet.source == "storage":
                reply += " With the fleet in the database: then `dispatch-spike fleet import`."
        await self.bot.send_message(message["chat"]["id"], reply)

    async def _fleet(self) -> Fleet | None:
        source = self.flow.providers.fleet
        return await source.fleet() if source else None

    async def _dispatcher(self, message: dict[str, Any], forbidden: str) -> str | None:
        """The dispatcher who wrote, or None (told they may not)."""
        assert self.bot is not None
        person = self.config.dispatcher_by_telegram(message.get("from", {}).get("id", 0))
        if person is None:
            await self.bot.send_message(message["chat"]["id"], escape(forbidden))
            return None
        return person.name

    async def handle_free_command(self, message: dict[str, Any], text: str) -> None:
        """`/free 101 Savannah, GA [12/15 [08:00]]`: the truck is free there from then."""
        assert self.bot is not None
        chat = message["chat"]["id"]
        person = await self._dispatcher(message, "Only dispatchers can mark trucks free.")
        if person is None:
            return
        try:
            request = availability.parse_free(text, utcnow())
        except ValueError as exc:
            await self.bot.send_message(chat, escape(str(exc)))
            return
        fleet = await self._fleet()
        truck = fleet.truck(request.unit) if fleet else None
        if truck is None:
            reply = f"No truck {request.unit} in the fleet: /fleet lists them."
            if fleet and fleet.problems:
                reply += " Some rows of the fleet could not be read: /fleet names them."
            await self.bot.send_message(chat, escape(reply))
            return
        by_eld = request.place is None
        if request.place is None:
            place = await self._eld_place(truck)
            if place is None:
                await self.bot.send_message(chat, escape(
                    f"Truck {truck.unit_number} has no ELD position: say where it is, e.g. "
                    f"/free {truck.unit_number} Savannah, GA."))  # fmt: skip
                return
            request = request.at(place, utcnow())
        assert request.place is not None and request.available_from is not None
        item = Availability(
            tenant_id=self.tenant,
            truck_id=truck.id,
            unit_number=truck.unit_number,
            place=request.place,
            available_from=request.available_from,
            set_by=person,
        )
        replaced = await asyncio.to_thread(self.db.open_availability, item)
        reply = (
            f"🟢 Truck {truck.unit_number} is free in {item.place}"
            f"{' (by its ELD)' if by_eld else ''}, {availability.when_local(item, utcnow())}."
        )
        if replaced is not None:
            reply += f" (Instead of {replaced.place}.)"
            await self._end_truck_run(replaced.id)
        await self.bot.send_message(chat, escape(reply + " Looking for loads…"))
        outcome = await self.flow.start_truck(item.id, dispatcher=person,
                                              unit_number=truck.unit_number)  # fmt: skip
        await self.after_run(outcome)

    async def handle_booked_command(self, message: dict[str, Any], text: str) -> None:
        """`/booked 101 #2 1850`: pick #2 of truck 101's list was booked by phone for
        $1,850. The load is made from the board's posting; the broker's rate
        confirmation, when it comes, completes it."""
        assert self.bot is not None
        chat = message["chat"]["id"]
        person = await self._dispatcher(message, "Only dispatchers can book trucks.")
        if person is None:
            return
        found = BOOKED_COMMAND.match(text)
        if found is None:
            await self.bot.send_message(chat, escape(BOOKED_USAGE))
            return
        unit, n, rate = found["unit"], int(found["n"]), Decimal(found["rate"].replace(",", ""))
        fleet = await self._fleet()
        truck = fleet.truck(unit) if fleet else None
        if truck is None:
            await self.bot.send_message(
                chat, escape(f"No truck {unit} in the fleet: /fleet lists them.")
            )
            return
        open_now = await asyncio.to_thread(self.db.open_availabilities, self.tenant)
        item = next((a for a in open_now if a.truck_id == truck.id), None)
        extra: dict[str, Any] = {}
        if item is not None:
            extra = await asyncio.to_thread(self.db.availability_extra, self.tenant, item.id)
        listed = extra.get("shortlist")
        pick = Shortlist.model_validate(listed).pick(n) if listed else None
        if item is None or pick is None:
            why = "is not marked free" if item is None else f"has no #{n} on its list"
            await self.bot.send_message(chat, escape(f"Truck {truck.unit_number} {why}."))
            return
        load = await self.flow.book_by_phone(item, pick, rate, by=person)
        m = pick.match
        broker = f" ({m.broker_name})" if m.broker_name else ""
        await self.bot.send_message(chat, escape(
            f"📞 Truck {truck.unit_number} booked by phone: #{n} {m.lane()}, pickup "
            f"{m.pickup_date:%m/%d}, ${rate:,.0f}{broker}. The broker's rate confirmation "
            "completes the load: have it sent to the dispatch mailbox."))  # fmt: skip
        await self.after_run(await self.flow.start_load(load.id))

    async def handle_which_truck_button(self, callback: dict[str, Any], rest: str) -> None:
        """“Which truck?” on a rate confirmation nothing matched: a truck, or not ours."""
        assert self.bot is not None
        answer = self.bot.answer_callback
        load_id, _, truck_id = rest.partition(":")
        person = self.config.dispatcher_by_telegram(callback["from"]["id"])
        if person is None:
            await answer(callback["id"], "You are not on the dispatcher list")
            return
        load = await self._load(load_id)
        if load is None or not truck_id:
            await answer(callback["id"], "Unknown load")
            return
        if load.status is not LoadStatus.PARSED or load.truck is not None:
            await answer(callback["id"], "Settled already")
            return
        fleet = await self._fleet()
        truck = fleet.truck(truck_id) if fleet and truck_id != "none" else None
        if truck_id != "none" and truck is None:
            await answer(callback["id"], "That truck left the fleet")
            return
        chosen = {"truck_id": truck.id if truck else None, "by": person.name}
        queued = await asyncio.to_thread(self.db.add_event, self.tenant, load_id, "truck",
                                         chosen, dedupe_key=f"lt:{load_id}")  # fmt: skip
        if not queued:
            await answer(callback["id"], "Already pressed")
            return
        said = f"🚛 Truck {truck.unit_number}" if truck else "✖ Not ours"
        message = callback.get("message") or {}
        if message:
            shown = escape(message.get("text") or "")
            marked = f"{shown}\n\n{escape(said)} ({escape(person.name)})"
            await self.bot.edit_text(message["chat"]["id"], message["message_id"], marked)
        await answer(callback["id"], said)

    async def handle_sent_button(self, callback: dict[str, Any], load_id: str) -> None:
        """“Sent” on the driver's instructions: the dispatcher forwarded them, the load's
        run marks it dispatched (like /dispatched, and pressed once)."""
        assert self.bot is not None
        answer = self.bot.answer_callback
        person = self.config.dispatcher_by_telegram(callback["from"]["id"])
        if person is None:
            await answer(callback["id"], "You are not on the dispatcher list")
            return
        load = await self._load(load_id)
        if load is None:
            await answer(callback["id"], "Unknown load")
            return
        if load.status is not LoadStatus.BOOKED:
            await answer(callback["id"], f"The load is {load.status.value} already")
            return
        queued = await asyncio.to_thread(self.db.add_event, self.tenant, load.id, "dispatched",
                                         {"by": person.name, "how": "instructions sent"},
                                         dedupe_key=f"dispatched:{load.id}")  # fmt: skip
        if not queued:
            await answer(callback["id"], "Already pressed")
            return
        message = callback.get("message") or {}
        if message:
            shown = escape(message.get("text") or "")
            marked = f"{shown}\n\n✅ Sent by {escape(person.name)}"
            await self.bot.edit_text(message["chat"]["id"], message["message_id"], marked)
        await answer(callback["id"], "✅ Dispatched")

    async def _eld_place(self, truck: Truck) -> str | None:
        """ "City, ST" where the truck's ELD shows it, or None."""
        if not truck.eld_vehicle_id:
            return None
        providers = self.flow.providers
        for eld in providers.with_capability(Port.ELD, Capability.ELD_LOCATION):
            try:
                at = await eld.get_location(truck.eld_vehicle_id)
            except PortError as exc:
                log.warning("ELD position of truck %s: %s", truck.unit_number, exc)
                continue
            named = split_city_state(at.description or "")
            if named and find_city(*named):
                return f"{named[0]}, {named[1]}"
            return nearest_place((at.lat, at.lon))
        return None

    async def _end_truck_run(self, availability_id: str) -> None:
        """The availability was closed here: its run ends quietly with its next event."""
        await asyncio.to_thread(
            self.db.add_event,
            self.tenant,
            availability_id,
            "cancel",
            {"quiet": True},
            dedupe_key=f"end:{availability_id}",
        )

    async def handle_busy_command(self, message: dict[str, Any], text: str) -> None:
        """`/busy 101`: the truck is not free any more (booked elsewhere, home, broken)."""
        assert self.bot is not None
        chat = message["chat"]["id"]
        person = await self._dispatcher(message, "Only dispatchers can mark trucks busy.")
        if person is None:
            return
        words = text.split()
        if len(words) != 2:
            await self.bot.send_message(chat, escape("Usage: /busy <unit>"))
            return
        fleet = await self._fleet()
        truck = fleet.truck(words[1]) if fleet else None
        if truck is None:
            await self.bot.send_message(
                chat, escape(f"No truck {words[1]} in the fleet: /fleet lists them.")
            )
            return
        open_now = await asyncio.to_thread(self.db.open_availabilities, self.tenant)
        mark = next((a for a in open_now if a.truck_id == truck.id), None)
        closed = mark and await asyncio.to_thread(
            self.db.close_availability, self.tenant, mark.id, "cancelled"
        )
        if closed:
            await self._end_truck_run(closed.id)
        reply = (
            f"⚪ Truck {truck.unit_number} is no longer free."
            if closed
            else f"Truck {truck.unit_number} was not marked free."
        )
        await self.bot.send_message(chat, escape(reply))

    async def handle_fleet_command(self, message: dict[str, Any]) -> None:
        """`/fleet`: the trucks, their drivers and which are free where."""
        assert self.bot is not None
        if await self._dispatcher(message, "Only dispatchers can see the fleet.") is None:
            return
        fleet = await self._fleet()
        if fleet is None or not (fleet.trucks or fleet.problems):
            await self.bot.send_message(
                message["chat"]["id"], escape("No trucks in the fleet yet.")
            )
            return
        free = {
            a.truck_id: a for a in await asyncio.to_thread(self.db.open_availabilities, self.tenant)
        }
        now = utcnow()
        lines = []
        for carrier in fleet.carriers:
            lines.append(f"<b>{escape(carrier.name)}</b> (MC {escape(carrier.mc_number or '-')})")
            for truck in fleet.trucks_of(carrier):
                driver = fleet.driver_of(truck)
                who = escape(driver.name) if driver else "no driver"
                if driver and not driver.telegram_chat_id:
                    who += " (no Telegram)"
                mark = free.get(truck.id)
                where = (
                    f"🟢 free in {escape(mark.place)}, {availability.when_local(mark, now)}"
                    if mark
                    else "⚪ busy"
                )
                lines.append(f"  {escape(truck.label())}: {who}; {where}")
        lines += [f"⚠️ {escape(problem)}" for problem in fleet.problems]
        await self.bot.send_message(message["chat"]["id"], "\n".join(lines))

    async def handle_offer_command(
        self, message: dict[str, Any], text: str, update_id: int | None = None
    ) -> None:
        """`/offer <load ref> MC123456 2100 [email]`: a dispatcher enters a carrier's
        offer (one made by phone, say). Kept like an emailed one; the same Telegram
        message entered twice is one offer."""
        assert self.bot is not None
        chat = message["chat"]["id"]
        person = self.config.dispatcher_by_telegram(message.get("from", {}).get("id", 0))
        if person is None:
            await self.bot.send_message(chat, "Only dispatchers can enter offers.")
            return
        try:
            ref, mc, dot, amount, email = offers.parse_offer_command(text)
        except ValueError as exc:
            await self.bot.send_message(chat, escape(str(exc)))
            return
        storage = self.flow.providers.storage
        found = await offers.load_by_ref(storage, ref)
        if len(found) != 1:
            many = f"{len(found)} open loads match" if found else "No open load matches"
            await self.bot.send_message(chat, escape(f"{many} {ref}: give the shipment id."))
            return
        offer = Offer(
            id=offers.offer_id(f"telegram:{chat}:{message.get('message_id') or update_id}"),
            load_id=found[0].id,
            party_name=f"MC {mc}" if mc else f"DOT {dot}",
            mc_number=mc,
            dot_number=dot,
            amount=amount,
            channel="phone",
            contact_email=email,
            entered_by=person.name,
        )
        try:
            load, _ = await offers.record(storage, offer)
        except ValueError as exc:
            await self.bot.send_message(chat, escape(f"Not kept: {exc}."))
            return
        flow = self.flow
        await inbound.offer_kept(flow.ctx, flow.services, flow.idempotency, load, offer,
                                 notify=load.assigned_dispatcher != person.name)  # fmt: skip
        await self.bot.send_message(chat, escape(f"✅ Kept.\n{offers.offer_notice(load, offer)}"))

    async def _load_for_command(
        self,
        message: dict[str, Any],
        text: str,
        statuses: Sequence[LoadStatus],
        which: tuple[str, str],
        forbidden: str,
    ) -> tuple[str, Load] | None:
        """`/<command> <load ref>` from a dispatcher: who, and the one load among
        `statuses` (`which`: what one and many of them are called). None: answered."""
        assert self.bot is not None
        chat = message["chat"]["id"]
        person = self.config.dispatcher_by_telegram(message.get("from", {}).get("id", 0))
        if person is None:
            await self.bot.send_message(chat, forbidden)
            return None
        words = text.split()
        if len(words) != 2:
            usage = f"Usage: {words[0].split('@')[0]} <load ref>"
            await self.bot.send_message(chat, escape(usage))
            return None
        found = await offers.load_by_ref(self.flow.providers.storage, words[1], statuses)
        if len(found) != 1:
            one, many = which
            many = f"{len(found)} {many} match" if found else f"No {one} matches"
            await self.bot.send_message(chat, escape(f"{many} {words[1]}."))
            return None
        return person.name, found[0]

    async def handle_dispatched_command(self, message: dict[str, Any], text: str) -> None:
        """`/dispatched <load ref>`: the carrier confirmed by phone or the signed rate
        confirmation came another way; the booked load's run marks it dispatched."""
        assert self.bot is not None
        forbidden = "Only dispatchers can mark loads dispatched."
        found = await self._load_for_command(
            message, text, [LoadStatus.BOOKED], ("booked load", "booked loads"), forbidden
        )
        if found is None:
            return
        person, load = found
        await asyncio.to_thread(
            self.db.add_event,
            self.tenant,
            load.id,
            "dispatched",
            {"by": person},
            dedupe_key=f"dispatched:{load.id}",
        )
        name = load.refs.shipment_id or load.id
        await self.bot.send_message(
            message["chat"]["id"], escape(f"🚚 Load {name} goes to dispatched.")
        )

    async def handle_negotiate_command(
        self, message: dict[str, Any], text: str, update_id: int | None = None
    ) -> None:
        """`/negotiate <load ref>`: the load's offers are looked at again now, e.g.
        after a step the negotiation agent left undone."""
        assert self.bot is not None
        found = await self._load_for_command(message, text, offers.OPEN_FOR_OFFERS,
                                             ("load open for offers", "loads open for offers"),
                                             "Only dispatchers can do that.")  # fmt: skip
        if found is None:
            return
        person, load = found
        pressed = update_id or message.get("message_id")
        await asyncio.to_thread(
            self.db.add_event,
            self.tenant,
            load.id,
            "offer",
            {"by": person, "again": True},
            dedupe_key=f"negotiate:{load.id}:{pressed}",
        )
        name = load.refs.shipment_id or load.id
        reply = f"🔁 Load {name}: the offers are looked at again."
        await self.bot.send_message(message["chat"]["id"], escape(reply))

    async def handle_button(self, callback: dict[str, Any]) -> None:
        assert self.bot is not None
        answer = self.bot.answer_callback
        kind, _, rest = (callback.get("data") or "").partition(":")
        if kind == "again":
            await self.handle_decide_again(callback, rest)
            return
        if kind == "tk":
            await self.handle_truck_button(callback, rest)
            return
        if kind == "lt":
            await self.handle_which_truck_button(callback, rest)
            return
        if kind == "dd":
            await self.handle_sent_button(callback, rest)
            return
        token, _, pressed = rest.partition(":")
        if kind != "ap" or pressed not in ("approve", "reject"):
            await answer(callback["id"], "Unknown button")
            return
        decision: Literal["approve", "reject"] = "approve" if pressed == "approve" else "reject"
        person = self.config.dispatcher_by_telegram(callback["from"]["id"])
        if person is None:
            await answer(callback["id"], "You are not on the dispatcher list")
            return
        card = await asyncio.to_thread(self.db.get_card, token)
        if card is None or card.tenant_id != self.tenant:
            await answer(callback["id"], "Unknown or expired approval")
            return
        if not await asyncio.to_thread(self.db.decide_card, token, decision, person.name):
            await answer(callback["id"], "Already decided")
            return
        message = callback.get("message") or {}
        shown = escape(message.get("text") or "")
        reason = f"rejected by {person.name} in Telegram" if decision == "reject" else None
        try:
            outcome = await self.flow.resume(
                card.thread_id, {card.approval_id: Decision(type=decision, message=reason)}
            )
        except ValueError as exc:  # no longer pending: answered elsewhere
            await asyncio.to_thread(self.db.reopen_card, token)
            await asyncio.to_thread(self.db.decide_card, token, "expired", person.name)
            if message:
                await self.bot.edit_text(message["chat"]["id"], message["message_id"],
                                         f"{shown}\n\n⌛ No longer pending")  # fmt: skip
            await answer(callback["id"], str(exc)[:200])
            return
        except Exception:
            await asyncio.to_thread(self.db.reopen_card, token)  # let them press again
            await answer(callback["id"], "Failed; try again")
            raise
        if message:
            await self.bot.edit_text(
                message["chat"]["id"], message["message_id"],
                decided_card(shown, decision, person.name),
            )  # fmt: skip
        await answer(callback["id"], DECIDED[decision])
        await self.after_run(outcome, resumed=True)

    async def handle_truck_button(self, callback: dict[str, Any], rest: str) -> None:
        """A shortlist card's buttons: Bid #n, Refresh, Done. Each press is queued once as
        an event for the truck's run (which refuses presses on an older list)."""
        assert self.bot is not None
        answer = self.bot.answer_callback
        parts = rest.split(":")
        if len(parts) < 3 or not parts[1].isdigit():
            await answer(callback["id"], "Unknown button")
            return
        av_id, round_, action = parts[0], int(parts[1]), parts[2]
        person = self.config.dispatcher_by_telegram(callback["from"]["id"])
        if person is None:
            await answer(callback["id"], "You are not on the dispatcher list")
            return
        item = await asyncio.to_thread(self.db.availability, self.tenant, av_id)
        if item is None:
            await answer(callback["id"], "Unknown truck")
            return
        if item.status != "open":
            await answer(callback["id"], f"Truck {item.unit_number} is no longer free")
            return
        message = callback.get("message") or {}
        pressed = message.get("message_id") or callback["id"]
        payload: dict[str, Any] = {"round": round_, "by": person.name, "pressed": pressed}
        if action == "bid" and len(parts) == 4 and parts[3].isdigit():
            kind, payload["n"], said = "pick", int(parts[3]), "✉️ Preparing the bid"
        elif action == "refresh":
            kind, said = "refresh", "🔄 Looking again"
        elif action == "done":
            kind, said = "cancel", "✖ Done"
        else:
            await answer(callback["id"], "Unknown button")
            return
        queued = await asyncio.to_thread(
            self.db.add_event, self.tenant, av_id, kind, payload,
            dedupe_key=f"tk:{av_id}:{round_}:{':'.join(parts[2:])}",
        )  # fmt: skip
        if not queued:
            await answer(callback["id"], "Already pressed")
            return
        if action == "done" and message:
            shown = escape(message.get("text") or "")
            await self.bot.edit_text(message["chat"]["id"], message["message_id"],
                                     f"{shown}\n\n✖ Done by {escape(person.name)}")  # fmt: skip
        await answer(callback["id"], said)

    async def availability_pass(self, now: datetime | None = None) -> int:
        """Close trucks marked free too long ago (`truck_dispatch.free_for_hours`) and
        tell whoever marked them; returns how many."""
        now = now or utcnow()
        hours = self.config.truck_dispatch.free_for_hours
        closed = 0
        for item in await asyncio.to_thread(self.db.open_availabilities, self.tenant):
            if max(item.available_from, item.created_at) + timedelta(hours=hours) > now:
                continue
            done = await asyncio.to_thread(
                self.db.close_availability, self.tenant, item.id, "expired"
            )
            if done is None:
                continue
            closed += 1
            await self._end_truck_run(item.id)
            text = (f"⌛ Truck {item.unit_number} was marked free in {item.place} {hours} h "
                    "ago: the mark expired. /free it again if it is still free.")  # fmt: skip
            try:
                await self.notifier.notice(text, to=item.set_by)
            except Exception:
                log.exception("could not send the notice: %s", text)
        return closed

    async def handle_decide_again(self, callback: dict[str, Any], load_id: str) -> None:
        """“Decide again” under a deadline reminder: queue the event; the events loop
        hands it to the load's run, and the shipper desk prices and decides afresh."""
        assert self.bot is not None
        answer = self.bot.answer_callback
        person = self.config.dispatcher_by_telegram(callback["from"]["id"])
        if person is None:
            await answer(callback["id"], "You are not on the dispatcher list")
            return
        if await self._load(load_id) is None:
            await answer(callback["id"], "Unknown load")
            return
        message = callback.get("message") or {}
        pressed_on = message.get("message_id") or callback["id"]
        queued = await asyncio.to_thread(
            self.db.add_event,
            self.tenant,
            load_id,
            "decide_again",
            {"by": person.name},
            dedupe_key=f"decide_again:{load_id}:{pressed_on}",
        )
        if not queued:
            await answer(callback["id"], "Already asked")
            return
        if message:
            shown = escape(message.get("text") or "")
            await self.bot.edit_text(message["chat"]["id"], message["message_id"],
                                     f"{shown}\n\n🔁 Asked to decide again by "
                                     f"{escape(person.name)}")  # fmt: skip
        await answer(callback["id"], "🔁 The desk looks at it again")


def _stale_since(load: Load, now: datetime) -> timedelta:
    """How long ago the pickup day ended (zero if it has not)."""
    origin = load.origin
    if origin is None or origin.appointment is None:
        return timedelta(0)
    start = origin.appointment.start
    day_end = datetime.combine(start.date() + timedelta(days=1), datetime.min.time(), start.tzinfo)
    return max(now - day_end, timedelta(0))


def summary(load: Load, values: dict[str, Any]) -> str:
    name = load.refs.shipment_id or load.id
    parts = [f"Shipment {name}: {load.status.value}"]
    if decision := values.get("tender_decision"):
        parts.append(f"tender {decision}")
    if posting := values.get("posting_summary"):
        parts.append(str(posting))
    if load.truck is not None:
        parts.append(f"truck {load.truck.unit_number}")
    if load.carrier is not None:
        parts.append(f"carrier {load.carrier.label()} at ${load.carrier.rate:,.2f}")
    if (negotiation := values.get("negotiation_summary")) and load.carrier is None:
        parts.append(str(negotiation))
    return " · ".join(parts)


@asynccontextmanager
async def open_worker(
    config: TenantConfig, settings: Settings, *, offline: bool = False
) -> AsyncIterator[Worker]:
    db = SystemDB(settings.system_db_url)
    providers = build_providers(config)
    mailbox = providers.first(Port.MAIL, Capability.MAIL_READ)
    bot = next((m for m in providers.all(Port.MESSAGING) if isinstance(m, TelegramBot)), None)
    notifier: Notifier = TelegramNotifier(bot, config, db) if bot else RecordingNotifier()
    services = InboundServices(
        notifier=notifier,
        document_store=LocalDocumentStore(settings.documents_dir),
        rotation=lambda tenant, size: db.next_in_rotation(tenant, "dispatchers", size),
        mail_links=db,
        events=db,
        availabilities=db,
    )
    async with open_flow(
        config,
        state_url=settings.checkpointer_url,
        offline=offline,
        providers=providers,
        audit=db.audit_log(config.tenant_id),
        idempotency=db.idempotency_store(config.tenant_id),
        services=services,
    ) as flow:
        yield Worker(
            config=config,
            flow=flow,
            mailbox=mailbox,
            db=db,
            notifier=notifier,
            bot=bot,
            poll_seconds=settings.mail_poll_seconds,
        )
