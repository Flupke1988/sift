"""
Sift self-check: prove the round-trip and the quota rules, offline.

    python -m sift
"""

from __future__ import annotations

import tempfile

from . import privacy, quota


def _privacy_check() -> bool:
    text = ("Write a mail function for Jan de Vries in Tilburg "
            "(jan.devries@example.com, +31 6 1234 5678), IBAN "
            "NL91ABNA0417164300, on behalf of De Vries Prints.")
    verdict = privacy.classify(text)
    masked, table = privacy.pseudonymize(text)
    restored = privacy.restore(masked, table)

    print("TEXT    :", text)
    print("VERDICT :", verdict.level, "|", "; ".join(verdict.reasons))
    print("MASKED  :", masked)
    print("RESTORED:", restored)
    print("ROUND-TRIP OK:", restored == text)

    secret = privacy.classify("The password is: hunter2secret!")
    plain = privacy.classify("A function that adds two numbers.")
    print("secret blocked :", secret.level == privacy.LEVEL_SECRET)
    print("open passes    :", plain.level == privacy.LEVEL_OPEN)
    return (restored == text
            and secret.level == privacy.LEVEL_SECRET
            and plain.level == privacy.LEVEL_OPEN)


def _quota_check() -> bool:
    with tempfile.TemporaryDirectory() as d:
        q = quota.Quota(d)
        # new work -> first free provider with room, with a reservation
        provider, lease = q.start_task(buffer_req=3, task="self-check")
        # a running task is never interrupted: spend works past the cap
        state = q._load()                       # test hook: fill the day
        state[provider]["req"] = \
            quota.PROVIDERS[provider]["req_day"] + 10
        q._save(state)
        q.spend(lease, provider)                # must NOT raise
        # new work must now re-route (provider is full)
        nxt = q.choose(buffer_req=1)
        never = q.room_for_new(provider, buffer_req=1)
        # releasing the lease frees the reserved room again
        q.release(lease)
        print("QUOTA    : first choice =", provider,
              "| after fill ->", nxt,
              "| old provider blocked:", never[0] is False)
        return provider is not None and nxt != provider \
            and never[0] is False


def main() -> int:
    ok1 = _privacy_check()
    print()
    ok2 = _quota_check()
    print("\nSELF-CHECK:", "PASS" if ok1 and ok2 else "FAIL")
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
