"""
Lost Ark Market Price Collector
================================
Fetches current market prices for target items via the Lost Ark Open API
and appends them to data/raw/prices.csv (detailed trade logs → trades.csv).

Designed to be invoked once per run and exit cleanly — schedule with an
OS-level scheduler, NOT a persistent loop like `schedule`.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCHEDULING GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## Linux — crontab (every hour at minute 5)

    # Open the crontab editor:
    crontab -e

    # Add this line (adjust paths to your venv and project directory):
    5 * * * * /home/<user>/lostark-venv/bin/python /home/<user>/project/collect.py

    # Verify the job was registered:
    crontab -l

    # Tail the log to confirm it ran:
    tail -f /home/<user>/project/logs/collection.log


## Windows — Task Scheduler (every hour)

    ### Option A: GUI
    1. Open "Task Scheduler" → "Create Basic Task…"
    2. Trigger  : Daily → check "Repeat task every: 1 hour"
    3. Action   : "Start a program"
         Program : C:\\path\\to\\venv\\Scripts\\python.exe
         Arguments: C:\\path\\to\\project\\collect.py
         Start in : C:\\path\\to\\project
    4. Settings : tick "Run task as soon as possible after a scheduled
                  start is missed" (handles reboots / sleep gaps)

    ### Option B: PowerShell (run as Administrator)
    $py      = "C:\\path\\to\\venv\\Scripts\\python.exe"
    $script  = "C:\\path\\to\\project\\collect.py"
    $workdir = "C:\\path\\to\\project"
    $action  = New-ScheduledTaskAction -Execute $py -Argument $script -WorkingDirectory $workdir
    $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) `
               -RepetitionInterval (New-TimeSpan -Hours 1)
    Register-ScheduledTask -TaskName "LostArk_Collector" `
        -Action $action -Trigger $trigger -RunLevel Highest -Force

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────────────────────
# PATH CONSTANTS
# All paths are anchored to this script's location — safe to call from any CWD.
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent.resolve()
DATA_DIR   = BASE_DIR / "data" / "raw"
LOG_DIR    = BASE_DIR / "logs"
PRICES_CSV = DATA_DIR / "prices.csv"
TRADES_CSV = DATA_DIR / "trades.csv"
LOG_FILE   = LOG_DIR  / "collection.log"
ENV_FILE   = BASE_DIR / ".env"

# ─────────────────────────────────────────────────────────────────────────────
# API CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

API_ENDPOINT = "https://developer-lostark.game.onstove.com/markets/items"

TARGET_ITEMS: list[str] = [
    "명인의 쫄깃한 꼬치구이",
    "운명의 파괴석 결정",
    "유물 원한 각인서",
]

# Each item must be paired with its Lost Ark market CategoryCode.
# The API rejects CategoryCode=0 with HTTP 400 "Check parameter for category code".
# CategoryCode reference (confirmed via live API probe):
#   70000 - 기타 재료 (Other Materials: crafted food / [일품] cooking items)
#   50000 - 재련 재료 (Enhancement Materials: destruction/guardian stones)
#   40000 - 각인서 (Engraving Books)
ITEM_CATEGORIES: dict[str, int] = {
    "명인의 쫄깃한 꼬치구이": 70000,
    "운명의 파괴석 결정":            50000,
    "유물 원한 각인서":              40000,
}

# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA
# ─────────────────────────────────────────────────────────────────────────────

PRICES_COLUMNS: list[str] = [
    "timestamp",
    "item_name",
    "current_price",
    "recent_avg_price",
    "y_day_avg_price",
    "recent_trades",
]

TRADES_COLUMNS: list[str] = [
    "timestamp",
    "item_name",
    "trade_date",
    "avg_price",
    "trade_count",
]

# ─────────────────────────────────────────────────────────────────────────────
# RESILIENCE SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

MAX_RETRIES  = 3
BACKOFF_BASE = 2  # wait = BACKOFF_BASE ** attempt  →  2s, 4s, 8s

# Lost Ark KR weekly maintenance: Wednesday 06:00–11:00 KST (UTC+9).
# The script skips the entire hourly run if invoked inside this window.
_KST              = timezone(timedelta(hours=9))
_MAINTENANCE_DAY  = 2        # Wednesday (0 = Monday)
_MAINTENANCE_START = 6       # 06:00 KST
_MAINTENANCE_END   = 11      # 11:00 KST (exclusive)


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING  ─  file + console, one shared logger for the whole module
# ─────────────────────────────────────────────────────────────────────────────

def _setup_logging() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("lostark_collector")
    if logger.handlers:          # prevent duplicate handlers on re-import
        return logger
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


log = _setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# MAINTENANCE WINDOW CHECK
# ─────────────────────────────────────────────────────────────────────────────

def is_maintenance_window() -> bool:
    """Return True if the current KST time falls inside the weekly maintenance slot."""
    now = datetime.now(_KST)
    return (
        now.weekday() == _MAINTENANCE_DAY
        and _MAINTENANCE_START <= now.hour < _MAINTENANCE_END
    )


# ─────────────────────────────────────────────────────────────────────────────
# API CLIENT
# ─────────────────────────────────────────────────────────────────────────────

def _build_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Accept":        "application/json",
        "Content-Type":  "application/json",
    }


def _build_payload(item_name: str, category_code: int) -> dict[str, Any]:
    """Construct the POST body for a single item search."""
    return {
        "Sort":          "GRADE",
        "CategoryCode":  category_code,
        "ItemTier":      0,
        "ItemGrade":     None,
        "ItemName":      item_name,
        "PageNo":        0,
        "SortCondition": "ASC",
    }


def fetch_item(item_name: str, api_key: str) -> dict[str, Any] | None:
    """
    POST /markets/items and return the first matching item dict.

    Retries up to MAX_RETRIES times with exponential backoff on transient
    errors (network failures, 5xx). Returns None if all attempts fail or
    the item is not found.
    """
    category_code = ITEM_CATEGORIES.get(item_name)
    if category_code is None:
        log.error("No CategoryCode configured for '%s'. Add it to ITEM_CATEGORIES.", item_name)
        return None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log.debug("Attempt %d/%d - requesting '%s'", attempt, MAX_RETRIES, item_name)

            resp = requests.post(
                API_ENDPOINT,
                headers=_build_headers(api_key),
                json=_build_payload(item_name, category_code),
                timeout=(5, 30),   # (connect_timeout_s, read_timeout_s)
            )
            resp.raise_for_status()

            data  = resp.json()
            items = data.get("Items") or []

            if not items:
                log.warning("No items returned for '%s' - item may not exist.", item_name)
                return None

            log.info("SUCCESS - fetched '%s'.", item_name)
            return items[0]

        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            log.warning(
                "HTTP %s on attempt %d/%d for '%s': %s",
                status, attempt, MAX_RETRIES, item_name, exc,
            )
            # 4xx errors (bad key, not found) will not recover — stop early.
            if exc.response is not None and exc.response.status_code < 500:
                break

        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            log.warning(
                "Network error on attempt %d/%d for '%s': %s",
                attempt, MAX_RETRIES, item_name, exc,
            )

        except Exception as exc:
            # Unexpected errors (JSON decode, etc.) are not worth retrying.
            log.error(
                "Unexpected error on attempt %d/%d for '%s': %s",
                attempt, MAX_RETRIES, item_name, exc,
            )
            break

        if attempt < MAX_RETRIES:
            wait = BACKOFF_BASE ** attempt   # 2s → 4s → 8s
            log.info("Retrying '%s' in %ds …", item_name, wait)
            time.sleep(wait)

    log.error("All %d attempt(s) failed for '%s'. Skipping item.", MAX_RETRIES, item_name)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# RESPONSE PARSING
# ─────────────────────────────────────────────────────────────────────────────

def parse_item(
    raw: dict[str, Any],
    item_name: str,
    timestamp: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Map a raw API item dict into our storage schema.

    Lost Ark API field → our column:
        CurrentMinPrice → current_price   (live lowest listing price)
        RecentPrice     → recent_avg_price (recent transaction avg)
        YDayAvgPrice    → y_day_avg_price
        TradeCount from Stats[latest] → recent_trades (summary count)

    Returns
    -------
    price_row   : dict matching PRICES_COLUMNS
    trade_rows  : list[dict] matching TRADES_COLUMNS (empty when no detail data)
    """
    stats_list      = raw.get("Stats")      or []
    trade_info_list = raw.get("TradeInfoList") or []

    # ── Summary trade count ────────────────────────────────────────────────
    # Prefer the most-recent Stats entry's TradeCount as the summary figure.
    recent_trade_count: int | None = None
    if stats_list:
        latest_stat = max(stats_list, key=lambda s: s.get("Date", ""), default=None)
        if latest_stat:
            recent_trade_count = latest_stat.get("TradeCount")
    if recent_trade_count is None:
        recent_trade_count = raw.get("TradeRemainCount")

    price_row: dict[str, Any] = {
        "timestamp":        timestamp,
        "item_name":        item_name,
        "current_price":    raw.get("CurrentMinPrice"),
        "recent_avg_price": raw.get("RecentPrice"),
        "y_day_avg_price":  raw.get("YDayAvgPrice"),
        "recent_trades":    recent_trade_count,
    }

    # ── Detailed trade rows ────────────────────────────────────────────────
    # TradeInfoList carries granular per-transaction logs when present.
    # Fall back to Stats entries (daily aggregates) if TradeInfoList is absent.
    trade_rows: list[dict[str, Any]] = []

    source = trade_info_list if trade_info_list else stats_list
    for entry in source:
        trade_rows.append({
            "timestamp":   timestamp,
            "item_name":   item_name,
            "trade_date":  entry.get("Date") or entry.get("TradeDate"),
            "avg_price":   entry.get("AvgPrice") or entry.get("Price"),
            "trade_count": entry.get("TradeCount") or entry.get("Count"),
        })

    return price_row, trade_rows


# ─────────────────────────────────────────────────────────────────────────────
# CSV STORAGE
# ─────────────────────────────────────────────────────────────────────────────

def load_existing_keys(csv_path: Path) -> set[tuple[str, str]]:
    """
    Read (timestamp, item_name) pairs already on disk.
    Used to deduplicate before appending new rows.
    """
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()

    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {
            (row["timestamp"], row["item_name"])
            for row in reader
            if "timestamp" in row and "item_name" in row
        }


def append_prices(
    rows: list[dict[str, Any]],
    existing_keys: set[tuple[str, str]],
) -> int:
    """
    Append new price rows to prices.csv, skipping any duplicates.
    Creates the file with a header if it does not yet exist.
    Returns the number of rows actually written.
    """
    if not rows:
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    needs_header = not PRICES_CSV.exists() or PRICES_CSV.stat().st_size == 0

    written = 0
    with PRICES_CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PRICES_COLUMNS)
        if needs_header:
            writer.writeheader()

        for row in rows:
            key = (row["timestamp"], row["item_name"])
            if key in existing_keys:
                log.debug("Duplicate skipped: '%s' @ %s", row["item_name"], row["timestamp"])
                continue
            writer.writerow(row)
            existing_keys.add(key)
            written += 1

    return written


def append_trades(rows: list[dict[str, Any]]) -> int:
    """
    Append detailed trade log rows to trades.csv.
    Creates the file with a header if it does not yet exist.
    Returns the number of rows written.
    """
    if not rows:
        return 0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    needs_header = not TRADES_CSV.exists() or TRADES_CSV.stat().st_size == 0

    with TRADES_CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TRADES_COLUMNS)
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)

    return len(rows)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("-" * 60)
    log.info("Lost Ark market collector started.")

    # ── 1. Maintenance window guard ──────────────────────────────────────────
    if is_maintenance_window():
        now_kst = datetime.now(_KST)
        log.warning(
            "Maintenance window active (KST %s, Wed %02d:00–%02d:00). "
            "Skipping this run.",
            now_kst.strftime("%H:%M"),
            _MAINTENANCE_START,
            _MAINTENANCE_END,
        )
        return

    # ── 2. Load API key from .env ────────────────────────────────────────────
    load_dotenv(ENV_FILE)
    api_key = os.getenv("LOSTARK_API_KEY", "").strip()
    if not api_key:
        log.critical(
            "LOSTARK_API_KEY is missing. "
            "Create a .env file in the project root with:\n"
            "    LOSTARK_API_KEY=your_token_here"
        )
        sys.exit(1)

    # ── 3. Shared run state ──────────────────────────────────────────────────
    # ISO-8601 UTC timestamp, truncated to the minute for stable deduplication.
    timestamp     = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:00Z")
    existing_keys = load_existing_keys(PRICES_CSV)
    price_rows:  list[dict[str, Any]] = []
    trade_rows:  list[dict[str, Any]] = []

    # ── 4. Fetch each target item ────────────────────────────────────────────
    for item_name in TARGET_ITEMS:
        raw = fetch_item(item_name, api_key)
        if raw is None:
            continue

        p_row, t_rows = parse_item(raw, item_name, timestamp)
        price_rows.append(p_row)
        trade_rows.extend(t_rows)

    # ── 5. Persist results ───────────────────────────────────────────────────
    n_prices = append_prices(price_rows, existing_keys)
    n_trades = append_trades(trade_rows)

    log.info(
        "Done. prices_written=%d  trades_written=%d  items_attempted=%d.",
        n_prices,
        n_trades,
        len(TARGET_ITEMS),
    )
    log.info("-" * 60)


if __name__ == "__main__":
    main()
