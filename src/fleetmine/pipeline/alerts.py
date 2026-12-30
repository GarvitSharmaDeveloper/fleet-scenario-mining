"""Alerts for failed data quality checks. Every failure is appended to
``data/alerts.jsonl`` and logged; if FLEETMINE_ALERT_WEBHOOK is set, the same
JSON is also posted there (a Slack-compatible ``text`` field is included)."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import urllib.request

from fleetmine.config import Paths
from fleetmine.pipeline.quality import CheckOutcome

log = logging.getLogger("fleetmine.alerts")


def send_alert(p: Paths, outcome: CheckOutcome) -> dict:
    alert = {
        "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "text": f"[{outcome.severity.upper()}] {outcome.asset}.{outcome.name} failed for {outcome.partition}: {outcome.detail}",
        **outcome.to_dict(),
    }
    p.alerts.parent.mkdir(parents=True, exist_ok=True)
    with p.alerts.open("a") as f:
        f.write(json.dumps(alert) + "\n")
    log.warning(alert["text"])
    url = os.environ.get("FLEETMINE_ALERT_WEBHOOK")
    if url:
        try:
            req = urllib.request.Request(url, data=json.dumps(alert).encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).close()
        except OSError as exc:  # an alerting outage must not fail the pipeline
            log.error("could not deliver alert to webhook: %s", exc)
    return alert
