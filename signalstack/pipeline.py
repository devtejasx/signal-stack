"""High-level pipelines used by the dashboard, the scheduler and the CLI."""
from __future__ import annotations

import re
import smtplib
from email.message import EmailMessage

from . import analysis, audit, brief, config, db, discovery, llm, monitor, research
from .ml import company_kb
from .jobs import JobContext
from .textutil import domain_of, normalise_website


class BadInput(ValueError):
    """Shown to the visitor as it is."""


def clean_input(name: str, website: str) -> tuple[str, str]:
    """Accepts what people really type: a name, a website, or both, in any form. -> (name, website)"""
    name, website = " ".join((name or "").split())[:80], (website or "").strip()[:200]
    if not website and re.fullmatch(r"(https?://)?[\w-]+(\.[\w-]+)+(/.*)?", name):  # a website typed into the name box
        name, website = "", name
    if website and "." not in website:  # "zerodha" in the website box
        if name or " " in website:
            raise BadInput("That does not look like a website. Please use a form like company.com, or leave it empty.")
        name, website = website, ""
    if not name and not website:
        raise BadInput("Please type a company name or its website.")
    if not website:
        known = company_kb.find(name)
        domain = known["domain"] if known else discovery._resolve_domain(name)
        if not domain:
            raise BadInput(f"We could not find the website of “{name}”. Please add it, for example company.com.")
        website = domain
    website = normalise_website(website)
    domain = domain_of(website)
    if not re.fullmatch(r"[^\s/@:]+\.[^\s/@:.]{2,}(:\d+)?", domain) or re.fullmatch(r"[\d.]+(:\d+)?", domain):
        raise BadInput("That does not look like a website. Please use a form like company.com.")
    if not name:
        known = company_kb.find("", domain)
        name = known["name"] if known else domain.split(".")[0].replace("-", " ").title()
    return name, website


def create_company(name: str, website: str, owner: str | None = None) -> int:
    name, website = clean_input(name, website)
    same = "owner=?" if owner else "owner IS NULL"
    existing = db.one(f"SELECT id FROM companies WHERE domain=? AND {same}", (domain_of(website), *([owner] if owner else [])))
    if existing:
        return existing["id"]
    cid = db.insert("companies", {"name": name, "website": website, "domain": domain_of(website), "status": "new", "owner": owner,
                                  "created_at": db.now(), "updated_at": db.now()})
    db.insert("settings", {"company_id": cid, "updated_at": db.now()})
    return cid


# ------------------------------------------------------------------ one-click scan
def _collect(company_id: int, ctx: JobContext):
    monitor.run_crawl(company_id, "first_scan", ctx)
    analysis.analyse(company_id, ctx)


SCAN_STEPS = [
    ("research", "Reading the website", lambda cid, ctx: research.research_company(cid, ctx, quick=True)),
    ("competitors", "Finding competitors and news sources", lambda cid, ctx: discovery.build_signal_stack(cid, ctx, quick=True)),
    ("collect", "Collecting and ranking the news", _collect),
    ("report", "Writing your report", lambda cid, ctx: brief.generate_brief(cid, trigger="first_scan", ctx=ctx)),
]


def scan_step_job(company_id: int, n: int):
    def fn(ctx: JobContext):
        llm.patience.set(8.0)
        SCAN_STEPS[n][2](company_id, ctx)
        return f"step {n + 1} of {len(SCAN_STEPS)}"
    return fn


def scan_position(company_id: int) -> int:
    """How many scan steps are finished, read from the data itself, so an interrupted scan continues at the right place."""
    if db.one("SELECT 1 FROM briefs WHERE company_id=?", (company_id,)):
        return 4
    if db.one("SELECT 1 FROM crawl_runs WHERE company_id=? AND finished_at IS NOT NULL", (company_id,)):
        return 3
    if db.one("SELECT 1 FROM companies WHERE id=? AND status='stack_ready'", (company_id,)):
        return 2
    return 1 if db.one("SELECT 1 FROM profiles WHERE company_id=?", (company_id,)) else 0


def scan_job(company_id: int):
    """All steps in a row (used where the server may keep working in the background)."""
    def fn(ctx: JobContext):
        for n in range(scan_position(company_id), len(SCAN_STEPS)):
            scan_step_job(company_id, n)(ctx)
        return "scan complete"
    return fn


def research_job(company_id: int):
    return lambda ctx: research.research_company(company_id, ctx) and "profile ready"


def discovery_job(company_id: int):
    return lambda ctx: discovery.build_signal_stack(company_id, ctx)


def monitor_job(company_id: int, trigger: str = "monitor"):
    def fn(ctx: JobContext):
        run_id = monitor.run_crawl(company_id, trigger, ctx)
        analysis.analyse(company_id, ctx)
        return f"crawl_run={run_id}"
    return fn


def weekly_brief_job(company_id: int, trigger: str = "weekly_brief"):
    """A. Weekly Intelligence Brief: check sources -> collect -> detect changes -> analyse -> report -> deliver."""
    def fn(ctx: JobContext):
        run_id = monitor.run_crawl(company_id, trigger, ctx)
        analysis.analyse(company_id, ctx)
        bid = brief.generate_brief(company_id, trigger=trigger, run_id=run_id, ctx=ctx)
        deliver(company_id, bid, ctx)
        return f"brief={bid}"
    return fn


def audit_job(company_id: int, trigger: str = "monthly_audit"):
    """B. Monthly Signal Stack Audit."""
    return lambda ctx: f"audit={audit.run_audit(company_id, trigger, ctx)}"


def deliver(company_id: int, brief_id: int, ctx: JobContext | None = None) -> str:
    """Make the brief available for delivery: SMTP if configured, otherwise an .eml in the outbox."""
    b = db.one("SELECT * FROM briefs WHERE id=?", (brief_id,))
    s = db.one("SELECT * FROM settings WHERE company_id=?", (company_id,)) or {}
    msg = EmailMessage()
    msg["Subject"] = b["title"]
    msg["From"] = config.SMTP_FROM or "signal-stack@localhost"
    msg["To"] = s.get("email_to") or "founder@example.invalid"
    msg.set_content(b["markdown"])
    msg.add_alternative(brief.email_html(b), subtype="html")
    if config.SMTP_HOST and s.get("email_to"):
        with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=30) as smtp:
            smtp.starttls()
            if config.SMTP_USER:
                smtp.login(config.SMTP_USER, config.SMTP_PASSWORD)
            smtp.send_message(msg)
        how = f"emailed to {s['email_to']}"
    else:
        path = config.OUTBOX_DIR / f"brief_{brief_id}_{b['created_at'][:10]}.eml"
        path.write_bytes(bytes(msg))
        how = f"saved to outbox {path.name} (SMTP not configured)"
    db.update("briefs", brief_id, {"delivered_at": db.now(), "delivery": how})
    if ctx:
        ctx.step(f"Delivery: {how}")
    return how
