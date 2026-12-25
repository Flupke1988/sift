"""
Sift - sieve personal data out before it reaches any cloud model.

One gate in front of every cloud LLM call:

  1. classify the task (open / sensitive / secret);
  2. secret never leaves the machine (SecretContent is raised);
  3. sensitive is pseudonymized first (PERSOON_1, EMAIL_1, ...), the mapping
     table stays local, and the answer is restored afterwards;
  4. per-provider daily quotas reserve a buffer for the whole task, so a
     running task is never interrupted halfway and new work re-routes.

Quick start:

    import sift

    def send(prompt, provider):        # your own cloud call, any provider
        ...                            # must return the model's answer text

    result = sift.call("Write a mail function for ...", send)
    print(result.answer)               # real values already restored

No dependencies, no network, no state outside ~/.sift. See README.md.
"""

from __future__ import annotations

__all__ = ["call", "Result", "SecretContent", "privacy", "quota",
           "VERSION"]

from . import privacy, quota

VERSION = "1.0.0"


class SecretContent(Exception):
    """Raised by sift.call() when the task itself is secret (a password, an
    API key, a credit card, a path inside a confidential directory).

    Nothing was sent. Handle this work locally -- that is the whole point of
    the secret tier."""

    def __init__(self, reasons: list):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class Result:
    """What came back from one sift.call()."""

    def __init__(self, answer: str, provider: str | None, level: str,
                 masked: bool, reasons: list):
        self.answer = answer        # model output, real values restored
        self.provider = provider    # provider chosen/reserved for the task
        self.level = level          # open | sensitive | secret (never secret
                                    # here: secret raises SecretContent)
        self.masked = masked        # True when placeholders were used
        self.reasons = reasons      # why the gate decided what it decided

    def __repr__(self):                       # pragma: no cover - debug aid
        return (f"Result(provider={self.provider!r}, level={self.level!r}, "
                f"masked={self.masked})")


def call(task: str, send, *, paths: list | None = None,
         lang: str | None = None, use_presidio: bool = True,
         order: list[str] | None = None, reserve_requests: int = 3,
         reserve_tokens: int = 0, reserve_neurons: int = 0,
         task_name: str = "", state_dir=None) -> Result:
    """Run one task through the gate, then through your own sender.

    send(prompt, provider) -> answer text. It receives ONLY the masked text
    and the provider that a buffer was reserved at -- send the task there so
    it can finish on the same provider even if the daily cap fills up
    meanwhile. provider may be None (no free provider had room); you then
    decide where the request goes, typically a paid model. Multi-request
    senders should book each request with quota.spend(lease, provider, ...);
    the lease is released automatically when send() returns or raises.

    Raises SecretContent for secret tasks; nothing is sent in that case.

    state_dir: quota state directory (default ~/.sift, env SIFT_STATE_DIR).
    """
    verdict = privacy.classify(task, paths, lang, use_presidio)
    if verdict.level == privacy.LEVEL_SECRET:
        raise SecretContent(verdict.reasons)

    if verdict.level == privacy.LEVEL_SENSITIVE:
        outbound, table = privacy.pseudonymize(task, lang, use_presidio)
    else:
        outbound, table = task, {}

    book = quota.Quota(state_dir) if state_dir is not None else quota._default
    provider, lease = book.start_task(order, reserve_requests,
                                      reserve_tokens, reserve_neurons,
                                      task_name or task[:80])
    try:
        answer = send(outbound, provider)
    finally:
        book.release(lease)     # return the unused buffer, whatever happened

    return Result(answer=privacy.restore(answer or "", table),
                  provider=provider, level=verdict.level,
                  masked=bool(table), reasons=verdict.reasons)
