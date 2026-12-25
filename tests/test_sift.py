#!/usr/bin/env python3
"""
Sift tests: the privacy round-trip and the quota rules, with simulated
counters (no network calls; day counters are set by hand).

Run either way:
    python tests/test_sift.py
    pytest tests/test_sift.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sift import privacy, quota                            # noqa: E402

_failures: list[str] = []


def ok(name: str, condition: bool, detail: str = "") -> None:
    mark = "OK  " if condition else "FAIL"
    print(f"  [{mark}] {name}" + (f" -- {detail}" if detail else ""))
    if not condition:
        _failures.append(name)


def _set(q: quota.Quota, name: str, req: int = 0, tok: int = 0,
         neurons: int = 0) -> None:
    """Simulated counter: hard-set a provider's usage for today."""
    state = q._load()
    row = state.get(name) or q._empty(name)
    row["req"], row["tok"], row["neurons"] = req, tok, neurons
    state[name] = row
    q._save(state)


# ---------------------------------------------------------------------------
# PRIVACY
# ---------------------------------------------------------------------------
def test_round_trip() -> None:
    text = ("Write a mail function for Jan de Vries in Tilburg "
            "(jan.devries@example.com, +31 6 1234 5678), IBAN "
            "NL91ABNA0417164300, on behalf of De Vries Prints.")
    verdict = privacy.classify(text, use_presidio=False)
    masked, table = privacy.pseudonymize(text, use_presidio=False)

    ok("classified sensitive (regex layer)",
       verdict.level == privacy.LEVEL_SENSITIVE, "; ".join(verdict.reasons))
    ok("no real values in masked text",
       "jan.devries@example.com" not in masked
       and "+31 6 1234 5678" not in masked
       and "NL91ABNA0417164300" not in masked, masked)
    ok("placeholders used", "EMAIL_1" in masked and "IBAN_1" in masked, masked)
    ok("round-trip restores the original",
       privacy.restore(masked, table) == text)


def test_consistent_placeholders() -> None:
    masked, table = privacy.pseudonymize(
        "Mail a@example.com and b@example.com, again a@example.com",
        use_presidio=False)
    ok("same value -> same placeholder", masked.count("EMAIL_1") == 2, masked)
    ok("two distinct placeholders", "EMAIL_2" in masked, masked)
    ok("longest-first restore (EMAIL_12 vs EMAIL_1)",
       privacy.restore("EMAIL_1 EMAIL_12",
                       {"EMAIL_1": "x@one.nl", "EMAIL_12": "y@two.nl"})
       == "x@one.nl y@two.nl")


def test_secret_never_passes() -> None:
    for text in ["The password is: hunter2secret!",
                 "sk-ant-api03-0123456789abcdef0123456789abcdef",
                 "-----BEGIN RSA PRIVATE KEY-----",
                 "4111111111111111"]:                 # passes Luhn
        ok(f"secret blocked: {text[:34]}",
           privacy.classify(text).level == privacy.LEVEL_SECRET)
    ok("plain text passes as open",
       privacy.classify("A function that adds two numbers.").level
       == privacy.LEVEL_OPEN)
    ok("confidential path blocks",
       privacy.classify("read the config",
                        paths=["/home/user/secrets/keys.txt"]).level
       == privacy.LEVEL_SECRET)


def test_call_secret_raises_and_masks() -> None:
    import sift
    sent = []

    def send(prompt, provider):
        sent.append(prompt)
        return f"done with {prompt}"

    try:
        sift.call("The password is: hunter2secret!", send)
        ok("SecretContent raised for secret tasks", False)
    except sift.SecretContent:
        ok("SecretContent raised for secret tasks", True)
    ok("nothing was sent for secret tasks", sent == [])

    task = ("Write a mail function for Jan de Vries "
            "(jan.devries@example.com).")
    with tempfile.TemporaryDirectory() as d:
        result = sift.call(task, send, use_presidio=False, state_dir=d)
    ok("call() sent the masked text",
       sent and "EMAIL_1" in sent[-1] and "example.com" not in sent[-1],
       sent[-1] if sent else "nothing sent")
    ok("answer restored with real value",
       "jan.devries@example.com" in result.answer, result.answer)


# ---------------------------------------------------------------------------
# QUOTA
# ---------------------------------------------------------------------------
def test_fallback_switches_before_cap() -> None:
    with tempfile.TemporaryDirectory() as d:
        q = quota.Quota(d)
        ok("fresh day -> openrouter first",
           q.choose() == "openrouter")
        _set(q, "openrouter", req=974)     # safe cap 975: room for 1
        ok("at 974 still openrouter", q.choose() == "openrouter")
        _set(q, "openrouter", req=975)     # safe cap reached
        ok("at 975 re-routes to groq (before the hard 1000)",
           q.choose() == "groq")

        _set(q, "groq", req=95)            # 100 - margin 5
        ok("groq day limit full -> gemini", q.choose() == "gemini")

        _set(q, "groq", req=0, tok=199_000)   # token cap as its own dimension
        ok("groq token cap full -> gemini (requests still free)",
           q.choose() == "gemini")

        _set(q, "groq", req=95)            # 100 - margin 5, still full
        _set(q, "gemini", req=190)         # 200 - margin 10
        ok("gemini full -> cloudflare", q.choose() == "cloudflare")
        _set(q, "cloudflare", neurons=9_500)   # 10000 - margin 500
        ok("all free providers full -> None (caller decides, e.g. paid)",
           q.choose() is None)


def test_minute_limit_re_routes() -> None:
    with tempfile.TemporaryDirectory() as d:
        q = quota.Quota(d)
        state = q._load()
        state["openrouter"]["minute_stamps"] = [time.time()] * 20
        q._save(state)
        ok("openrouter minute window full -> groq", q.choose() == "groq")


def test_reservation_re_routes_and_releases() -> None:
    with tempfile.TemporaryDirectory() as d:
        q = quota.Quota(d)
        _set(q, "openrouter", req=900)
        big = q.reserve("openrouter", req=100, task="big project")
        ok("big reservation -> new work re-routes to groq",
           q.choose() == "groq", "used 900 + reserved 100 > safe 975")
        q.release(big)
        ok("after release openrouter again", q.choose() == "openrouter")


def test_running_task_never_interrupted() -> None:
    with tempfile.TemporaryDirectory() as d:
        q = quota.Quota(d)
        name, lease = q.start_task(buffer_req=5, task="running project")
        ok("task starts on openrouter", name == "openrouter")
        # meanwhile the day usage shoots past 80% and even past the cap
        # (other agents on the same key, say)
        _set(q, "openrouter", req=1000)
        ok("new work re-routes (openrouter at 100%)",
           q.choose() != "openrouter")
        broke = False
        for _ in range(5):
            try:
                q.spend(lease, "openrouter", 40, 15)   # books, never breaks
            except Exception as e:                     # noqa: BLE001
                broke = True
                print("    task interrupted:", e)
        ok("running task finishes its 5 requests without interruption",
           not broke, "spend() never raises; the task continues in the "
                      "margin instead of stopping half-finished")
        q.release(lease)


def test_warning_in_audit_log() -> None:
    with tempfile.TemporaryDirectory() as d:
        q = quota.Quota(d)
        _set(q, "groq", req=79)
        q.spend(None, "groq", 10, 5)       # 80/100 = 80% -> warning
        last = ""
        try:
            for row in q.audit_file.read_text(encoding="utf-8").splitlines():
                if "almost-full-80pct" in row and '"groq"' in row:
                    last = row
        except Exception:                  # noqa: BLE001
            pass
        ok("audit line 'almost-full-80pct' written for groq", bool(last),
           last[:120])


TESTS = [test_round_trip, test_consistent_placeholders,
         test_secret_never_passes, test_call_secret_raises_and_masks,
         test_fallback_switches_before_cap, test_minute_limit_re_routes,
         test_reservation_re_routes_and_releases,
         test_running_task_never_interrupted, test_warning_in_audit_log]


def main() -> int:
    for test in TESTS:
        print(f"\n=== {test.__name__} ===")
        test()
    print("\n" + ("ALL PASS" if not _failures else f"FAILURES: {_failures}"))
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
