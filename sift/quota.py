#!/usr/bin/env python3
"""
Sift - per-provider daily quota tracking with task-reserved buffers.

Free daily budgets are PER PROVIDER, not one shared number. This module is
the single source of truth for how much room each provider still has today,
and it picks the first provider with room for NEW work.

The defaults reflect the free tiers we measured (see README); every number is
overridable via environment variables, and you can add your own providers by
extending PROVIDERS.

  openrouter   1000 requests/day + 20/min
  groq          100 requests/day + 10/min + 200k tokens/day
  cloudflare  10,000 Neurons/day                       (resets 00:00 UTC)
  gemini       per Google project, daily reset          (midnight Pacific)

Reset zones really differ: Cloudflare resets at 00:00 UTC, Gemini at
midnight Pacific. Each provider counts its own "day".

--- THE TWO RULES ------------------------------------------------------------

1. ALMOST-FULL WARNING: at >= 80% use on a dimension, a line is written to
   the audit log. That is a signal only; it interrupts nothing.

2. A RUNNING TASK IS NEVER INTERRUPTED. The 80% threshold (and even hitting
   the cap) must not pull the rug from under a project that is already
   running on a provider -- that would produce half-finished results. Hence
   the TASK-RESERVED BUFFER: at the start of a task, reserve() sets aside an
   estimated number of requests/tokens at its provider. The task FINISHES
   there, even if usage meanwhile shoots past 80% or the cap. Only NEW work
   looks at (used + open reservations) and re-routes to the next provider
   once the safe room is gone. Reservations expire on their own (TTL) so an
   abandoned task never blocks anyone.

State is kept in a small JSON file (default ~/.sift/quota.json, override
with SIFT_STATE_DIR or the state_dir argument); the audit trail is written
next to it as quota-audit.jsonl. Best-effort, single-process.
"""

from __future__ import annotations

__all__ = [
    "PROVIDERS", "FREE_ORDER", "status", "room_for_new", "choose",
    "reserve", "spend", "release", "start_task", "summary",
    "reset_for_tests",
]

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except Exception:                                    # noqa: BLE001
    ZoneInfo = None                                  # type: ignore

_RESET_ZONES = {"utc": "Etc/UTC", "pacific": "America/Los_Angeles"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except Exception:                                # noqa: BLE001
        return default


# ---------------------------------------------------------------------------
# THE PROVIDERS and their caps. None = no cap on that dimension.
#   req_day    : requests per day
#   req_min    : requests per minute
#   tok_day    : tokens per day
#   neurons_day: Cloudflare "Neurons" per day
#   reset      : 'utc' | 'pacific' | any IANA zone name (when that provider's
#                day rolls over)
#   margin     : safety buffer; new work stops this far below the hard cap
#   neurons_per: rough estimate of Neurons per request (cloudflare only)
# ---------------------------------------------------------------------------
PROVIDERS: dict[str, dict] = {
    "openrouter": {
        "req_day": _env_int("SIFT_OPENROUTER_DAY_LIMIT", 1000),
        "req_min": _env_int("SIFT_OPENROUTER_MIN_LIMIT", 20),
        "tok_day": None, "neurons_day": None, "reset": "utc",
        "margin": _env_int("SIFT_OPENROUTER_MARGIN", 25),
    },
    "groq": {
        "req_day": _env_int("SIFT_GROQ_DAY_LIMIT", 100),
        "req_min": _env_int("SIFT_GROQ_MIN_LIMIT", 10),
        "tok_day": _env_int("SIFT_GROQ_TOKEN_LIMIT", 200_000),
        "neurons_day": None, "reset": "utc",
        "margin": _env_int("SIFT_GROQ_MARGIN", 5),
    },
    "cloudflare": {
        "req_day": None, "req_min": None, "tok_day": None,
        "neurons_day": _env_int("SIFT_CLOUDFLARE_NEURONS", 10_000),
        "reset": "utc",
        "margin": _env_int("SIFT_CLOUDFLARE_MARGIN", 500),
        "neurons_per": _env_int("SIFT_CLOUDFLARE_NEURONS_PER_REQUEST", 300),
    },
    "gemini": {
        "req_day": _env_int("SIFT_GEMINI_DAY_LIMIT", 200),
        "req_min": _env_int("SIFT_GEMINI_MIN_LIMIT", 10),
        "tok_day": None, "neurons_day": None, "reset": "pacific",
        "margin": _env_int("SIFT_GEMINI_MARGIN", 10),
    },
}

# Preference order for new work: cheapest workhorse first. Add your own
# providers to PROVIDERS and extend this list to include them.
FREE_ORDER = ["openrouter", "groq", "gemini", "cloudflare"]

WARN_THRESHOLD = 0.80          # 80% -> audit warning
RESERVE_TTL = _env_int("SIFT_RESERVE_TTL", 3600)   # seconds; expired leases


# ---------------------------------------------------------------------------
# FILES -- the state and the audit log
# ---------------------------------------------------------------------------
def _state_dir(state_dir: str | os.PathLike | None = None) -> Path:
    if state_dir is not None:
        return Path(state_dir)
    env = os.environ.get("SIFT_STATE_DIR")
    return Path(env) if env else Path.home() / ".sift"


class Quota:
    """Quota bookkeeping bound to one state directory.

    Create one and share it, or use the module-level convenience functions
    (they use the default state directory)."""

    def __init__(self, state_dir: str | os.PathLike | None = None):
        self.dir = _state_dir(state_dir)
        self.state_file = self.dir / "quota.json"
        self.audit_file = self.dir / "quota-audit.jsonl"

    # -- state load/save ----------------------------------------------------
    def _audit(self, kind: str, provider: str, extra: dict | None = None):
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind,
               "provider": provider}
        if extra:
            row.update(extra)
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with self.audit_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:                            # noqa: BLE001
            pass

    def _day_key(self, reset: str) -> str:
        zone = _RESET_ZONES.get(reset, reset)
        if ZoneInfo is not None and zone != "Etc/UTC":
            try:
                return datetime.now(ZoneInfo(zone)).date().isoformat()
            except Exception:                        # noqa: BLE001
                pass
        return datetime.now(timezone.utc).date().isoformat()

    def _empty(self, name: str) -> dict:
        return {"day": self._day_key(PROVIDERS[name]["reset"]),
                "req": 0, "tok": 0, "neurons": 0, "minute_stamps": [],
                "warned": []}

    def _load(self) -> dict:
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception:                            # noqa: BLE001
            raw = {}
        state = raw if isinstance(raw, dict) else {}
        state.setdefault("_reservations", {})
        now = time.time()
        for name in PROVIDERS:
            row = state.get(name)
            today = self._day_key(PROVIDERS[name]["reset"])
            if not isinstance(row, dict) or row.get("day") != today:
                state[name] = self._empty(name)     # new day -> reset
            else:
                row["minute_stamps"] = [t for t in row.get("minute_stamps", [])
                                        if now - t < 60]
        # drop expired reservations (abandoned tasks block nobody)
        res = state["_reservations"]
        for rid in [r for r, v in res.items()
                    if now - v.get("time", 0) > RESERVE_TTL]:
            res.pop(rid, None)
        return state

    def _save(self, state: dict) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(state, ensure_ascii=False),
                                       encoding="utf-8")
        except Exception:                            # noqa: BLE001
            pass

    def _reserved(self, state: dict, name: str) -> dict:
        """Sum of the still-open reservations at this provider."""
        total = {"req": 0, "tok": 0, "neurons": 0}
        for r in state["_reservations"].values():
            if r.get("provider") == name:
                total["req"] += max(0, int(r.get("req", 0)))
                total["tok"] += max(0, int(r.get("tok", 0)))
                total["neurons"] += max(0, int(r.get("neurons", 0)))
        return total

    # -- status ---------------------------------------------------------------
    def _dimensions(self, name: str) -> list[tuple[str, str]]:
        """(state key, cap key) for the dimensions this provider has."""
        spec = PROVIDERS[name]
        out = []
        if spec.get("req_day"):
            out.append(("req", "req_day"))
        if spec.get("tok_day"):
            out.append(("tok", "tok_day"))
        if spec.get("neurons_day"):
            out.append(("neurons", "neurons_day"))
        return out

    def status(self, name: str, state: dict | None = None) -> dict:
        """Readable standing of one provider: per dimension used/reserved/
        cap/room/percentage, plus the minute window."""
        state = state or self._load()
        row = state.get(name) or self._empty(name)
        spec = PROVIDERS[name]
        res = self._reserved(state, name)
        dims = {}
        for sk, ck in self._dimensions(name):
            cap = spec[ck]
            used = int(row.get(sk, 0))
            reserved = res[sk]
            safe = max(0, cap - spec.get("margin", 0))
            dims[sk] = {
                "used": used, "reserved": reserved, "cap": cap,
                "safe_cap": safe,
                "room_for_new": max(0, safe - used - reserved),
                "pct": round((used / cap) * 100, 1) if cap else 0.0,
            }
        minute = len([t for t in row.get("minute_stamps", [])
                      if time.time() - t < 60])
        return {
            "provider": name, "day": row.get("day"), "reset": spec["reset"],
            "dimensions": dims,
            "req_min_used": minute, "req_min_cap": spec.get("req_min"),
        }

    # -- can NEW work go here? (reservation-aware) ----------------------------
    def room_for_new(self, name: str, buffer_req: int = 1,
                     buffer_tok: int = 0, buffer_neurons: int = 0,
                     state: dict | None = None) -> tuple[bool, str]:
        """Does a NEW task with this estimated buffer still fit in the safe
        room (cap - margin - used - reserved)?"""
        if name not in PROVIDERS:
            return False, f"unknown provider {name}"
        state = state or self._load()
        spec = PROVIDERS[name]
        st = self.status(name, state)

        # Cloudflare counts Neurons: convert a request buffer if none given.
        if name == "cloudflare" and not buffer_neurons:
            buffer_neurons = buffer_req * spec.get("neurons_per", 300)
        # Groq also has a token cap next to its request cap: estimate tokens
        # per request so new work re-routes when the 200k tokens (not the 100
        # requests) run out.
        if name == "groq" and not buffer_tok:
            buffer_tok = buffer_req * _env_int("SIFT_GROQ_TOKENS_PER_REQUEST",
                                               2000)

        wanted = {"req": buffer_req, "tok": buffer_tok,
                  "neurons": buffer_neurons}
        for sk, dim in st["dimensions"].items():
            if wanted[sk] > dim["room_for_new"]:
                return False, (f"{name}: {sk} too tight "
                               f"(room {dim['room_for_new']}, "
                               f"need {wanted[sk]})")

        # per-minute limit for new work
        if spec.get("req_min") and st["req_min_used"] + buffer_req > spec["req_min"]:
            return False, (f"{name}: minute limit full "
                           f"({st['req_min_used']}/{spec['req_min']})")
        return True, f"{name}: room"

    def choose(self, order: list[str] | None = None, buffer_req: int = 1,
               buffer_tok: int = 0, buffer_neurons: int = 0,
               state: dict | None = None) -> str | None:
        """The first provider from `order` that can still take a NEW task
        with this buffer. None if none can (the caller then decides where a
        paid request goes)."""
        state = state or self._load()
        for name in (order or FREE_ORDER):
            ok, _ = self.room_for_new(name, buffer_req, buffer_tok,
                                      buffer_neurons, state)
            if ok:
                return name
        return None

    # -- RESERVE -- the task-reserved buffer (rule 2) --------------------------
    def reserve(self, name: str, req: int = 3, tok: int = 0,
                neurons: int = 0, task: str = "") -> str:
        """Set aside a buffer at `name` at the START of a task. While this
        lease runs, the task FINISHES its work there (spend() draws from it),
        even if usage meanwhile shoots past 80% or the cap. New work sees the
        reservation and re-routes. Returns a lease id."""
        state = self._load()
        if name == "cloudflare" and not neurons:
            neurons = req * PROVIDERS["cloudflare"].get("neurons_per", 300)
        lease = uuid.uuid4().hex[:12]
        state["_reservations"][lease] = {
            "provider": name, "req": max(1, req), "tok": tok,
            "neurons": neurons, "time": time.time(), "task": task[:80],
        }
        self._save(state)
        self._audit("reserve", name,
                    {"lease": lease, "req": req, "tok": tok,
                     "task": task[:80]})
        return lease

    def _warn_almost_full(self, name: str, state: dict) -> None:
        """Write an 80% line to the audit log, at most once per dimension per
        day. Interrupts nothing -- it is a signal only."""
        row = state.get(name) or self._empty(name)
        st = self.status(name, state)
        warned = set(row.get("warned", []))
        for sk, dim in st["dimensions"].items():
            if dim["cap"] and dim["used"] / dim["cap"] >= WARN_THRESHOLD \
                    and sk not in warned:
                warned.add(sk)
                self._audit("almost-full-80pct", name,
                            {"dimension": sk, "used": dim["used"],
                             "cap": dim["cap"], "pct": dim["pct"]})
        row["warned"] = sorted(warned)
        state[name] = row

    def spend(self, lease: str | None, name: str,
              prompt_tok: int = 0, completion_tok: int = 0,
              neurons: int = 0) -> None:
        """Book a COMPLETED request: add it to `name`'s day counter and draw
        it from the lease buffer (when there is one). NEVER interrupts a
        running task -- even with the lease empty the request simply counts
        against the margin. Writes the 80% warning when due."""
        state = self._load()
        row = state.get(name) or self._empty(name)
        tok = max(0, int(prompt_tok)) + max(0, int(completion_tok))
        if name == "cloudflare" and not neurons:
            neurons = PROVIDERS["cloudflare"].get("neurons_per", 300)
        row["req"] = int(row.get("req", 0)) + 1
        row["tok"] = int(row.get("tok", 0)) + tok
        row["neurons"] = int(row.get("neurons", 0)) + max(0, int(neurons))
        row.setdefault("minute_stamps", []).append(time.time())
        row["minute_stamps"] = [t for t in row["minute_stamps"]
                                if time.time() - t < 60]
        state[name] = row
        # update the lease: draw this request from the reservation
        r = state["_reservations"].get(lease) if lease else None
        if r is not None:
            r["req"] = max(0, int(r.get("req", 0)) - 1)
            r["tok"] = max(0, int(r.get("tok", 0)) - tok)
            r["neurons"] = max(0, int(r.get("neurons", 0))
                               - max(0, int(neurons)))
        self._warn_almost_full(name, state)
        self._save(state)

    def release(self, lease: str | None) -> None:
        """At the END of a task, return the unused part of the reservation so
        new work sees that room again."""
        if not lease:
            return
        state = self._load()
        if state["_reservations"].pop(lease, None) is not None:
            self._save(state)

    def start_task(self, order: list[str] | None = None,
                   buffer_req: int = 3, buffer_tok: int = 0,
                   buffer_neurons: int = 0, task: str = ""
                   ) -> tuple[str | None, str | None]:
        """For a NEW task: pick the first provider with room and immediately
        reserve the buffer there. Returns (provider, lease-id); (None, None)
        when no free provider has room -- the caller then decides where the
        request goes (typically a paid model, no reservation needed)."""
        name = self.choose(order, buffer_req, buffer_tok, buffer_neurons)
        if name is None:
            return None, None
        lease = self.reserve(name, buffer_req, buffer_tok, buffer_neurons,
                             task)
        return name, lease

    def summary(self) -> str:
        """One line per provider: how full is each dimension today."""
        state = self._load()
        lines = []
        for name in (FREE_ORDER + [p for p in PROVIDERS
                                   if p not in FREE_ORDER]):
            st = self.status(name, state)
            if not st["dimensions"]:
                lines.append(f"{name:12} no caps configured")
                continue
            parts = [f"{sk}={d['used']}/{d['cap']} ({d['pct']}%)"
                     for sk, d in st["dimensions"].items()]
            if st["req_min_cap"]:
                parts.append(f"min={st['req_min_used']}/{st['req_min_cap']}")
            lines.append(f"{name:12} {' '.join(parts)}")
        return "\n".join(lines)

    def reset_for_tests(self, name: str | None = None) -> None:
        """Tests only: reset counter(s) and reservations back to zero."""
        state = self._load()
        if name is None:
            for n in PROVIDERS:
                state[n] = self._empty(n)
            state["_reservations"] = {}
        else:
            state[name] = self._empty(name)
            state["_reservations"] = {
                l: r for l, r in state["_reservations"].items()
                if r.get("provider") != name}
        self._save(state)


# ---------------------------------------------------------------------------
# Module-level convenience wrappers around one shared Quota instance.
# ---------------------------------------------------------------------------
_default = Quota()


def status(name): return _default.status(name)


def room_for_new(name, buffer_req=1, buffer_tok=0, buffer_neurons=0):
    return _default.room_for_new(name, buffer_req, buffer_tok, buffer_neurons)


def choose(order=None, buffer_req=1, buffer_tok=0, buffer_neurons=0):
    return _default.choose(order, buffer_req, buffer_tok, buffer_neurons)


def reserve(name, req=3, tok=0, neurons=0, task=""):
    return _default.reserve(name, req, tok, neurons, task)


def spend(lease, name, prompt_tok=0, completion_tok=0, neurons=0):
    return _default.spend(lease, name, prompt_tok, completion_tok, neurons)


def release(lease):
    return _default.release(lease)


def start_task(order=None, buffer_req=3, buffer_tok=0, buffer_neurons=0,
               task=""):
    return _default.start_task(order, buffer_req, buffer_tok, buffer_neurons,
                               task)


def summary():
    return _default.summary()


def reset_for_tests(name=None):
    return _default.reset_for_tests(name)
