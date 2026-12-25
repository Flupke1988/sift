# Sift

Sieve personal data out before it reaches any cloud model.

Sift is one gate in front of every cloud LLM call. It classifies the task,
pseudonymizes whatever is merely sensitive (names, e-mail, phone, IBAN, ...)
before the request leaves your machine, keeps the mapping table local, and
restores the real values into the answer afterwards. Anything actually
secret — a password, an API key, a credit card, a private key — never leaves
the machine at all. A per-provider daily quota tracker with task-reserved
buffers sits next to it, so a task that started on a free tier finishes there
instead of breaking halfway.

No dependencies, no network calls, no state outside `~/.sift`. The Presidio
layer (names, places, organizations) is optional and simply skips when not
installed — the deterministic regex layer always runs.

## The three levels

| Level | Detected by | What happens |
|---|---|---|
| `open` | nothing found | sent as-is |
| `sensitive` | names/places/companies (Presidio, optional), e-mail, phone, IBAN, post code, URL (regex) | pseudonymized first, restored after |
| `secret` | passwords, API keys, private keys, credit cards, paths inside a confidential directory | **never sent** — `SecretContent` is raised, handle it locally |

## An honest before/after

Input (fictional person):

```
Write a mail function for Jan de Vries in Tilburg
(jan.devries@example.com, +31 6 1234 5678), IBAN NL91ABNA0417164300,
on behalf of De Vries Prints.
```

What the cloud model receives — regex layer only, zero dependencies
(real output):

```
Write a mail function for Jan de Vries in Tilburg (EMAIL_1, TELEFOON_1),
IBAN IBAN_1, on behalf of De Vries Prints.
```

The same input with Presidio and the Dutch model (`SIFT_LANG=nl`,
`nl_core_news_md`) — also real output:

```
Write a mail function for PERSOON_1 in PLAATS_2 (EMAIL_1, TELEFOON_1),
IBAN IBAN_1, PLAATS_1 of De Vries Prints.
```

Two things to note from that second line, because honesty beats marketing:

- The regex layer does not know names; without a language model, "Jan de
  Vries" and "Tilburg" stay in the text. Install Presidio + a spaCy model
  for your language to also catch those.
- The model tagged "on behalf" as a place (`PLAATS_1`). NER is a judgment
  call and mislabels happen. Every mislabel still round-trips perfectly —
  the restore step puts the original text back exactly — but review masked
  output before you store it.

The round-trip is exact: `restore(pseudonymize(text)) == text` holds for the
placeholder mechanism, the same real value always maps to the same
placeholder (`EMAIL_1` twice = the same address twice), and restore replaces
longest-first so `EMAIL_12` is never half-replaced by `EMAIL_1`. This is
covered by the test suite.

The placeholder stems are deliberately Dutch (`PERSOON`, `BEDRIJF`,
`TELEFOON`, `PLAATS`): they read as opaque tokens, do not collide with
ordinary English words, and are unlikely to be echoed by a model on its own.

## Use

Bring your own sender — any function that takes a prompt and returns the
model's answer. Sift is provider-agnostic on purpose: it wraps *whatever*
cloud call you already have.

```python
import sift

def send(prompt, provider):
    # your own cloud call: OpenRouter, Groq, Gemini, Cloudflare, Z.ai, ...
    # `provider` is the quota-tracked pick; prefer it so the whole task
    # finishes on one provider. It may be None (all free tiers full) --
    # then route to wherever you pay.
    return my_model_call(prompt)

result = sift.call("Write a mail function for Jan de Vries (...)", send)
print(result.answer)     # real values already restored
print(result.masked)     # True when placeholders were used
print(result.provider)   # provider reserved for this task

# secret tasks raise sift.SecretContent -- nothing is sent; handle locally
```

Multi-request senders should book each completed request with
`sift.quota.spend(lease, provider, prompt_tok, completion_tok)`; the lease
is released automatically when `send` returns or raises.

Or use the pieces directly:

```python
from sift import privacy

verdict = privacy.classify(text, paths=[...])       # open | sensitive | secret
masked, table = privacy.pseudonymize(text)          # table stays local!
answer = my_model_call(masked)
final = privacy.restore(answer, table)              # real values back in
```

Provider keys belong to your sender, never to Sift — see
[.env.example](.env.example) for the fields you might fill in.

## Per-provider daily quotas, with a task-reserved buffer

Free daily budgets are per provider, and each provider counts its own day
(Cloudflare resets at 00:00 UTC, Gemini at midnight Pacific). Defaults
reflect free tiers as measured; every number is an env override (see
`.env.example`) and `PROVIDERS` is a plain dict you can extend.

| Provider | Day cap | Minute cap | Reset clock |
|---|---|---|---|
| openrouter | 1000 requests | 20/min | UTC |
| groq | 100 requests + 200k tokens | 10/min | UTC |
| gemini | 200 requests (default, per project) | 10/min | Pacific |
| cloudflare | 10,000 Neurons | — | UTC |

Two rules, both deliberate:

1. **Almost-full warning.** At >= 80% on a dimension, a line lands in
   `quota-audit.jsonl`. A signal only — it interrupts nothing.
2. **A running task is never interrupted.** At task start, `reserve()` sets
   aside an estimated request/token buffer at its provider. The task
   finishes there — `spend()` never raises, even when usage shoots past 80%
   or the cap — while *new* work looks at used + open reservations and
   re-routes before the hard cap (margin per provider). Reservations expire
   on their own (TTL, default 1h) so an abandoned task blocks nobody.

```python
from sift import quota

print(quota.summary())                    # how full is every provider today
provider, lease = quota.start_task(buffer_req=3, task="my job")
# ... run the task on `provider`, spend(lease, provider, ...) per request
quota.release(lease)                      # return the unused buffer
```

## What Sift is not

- Not a compliance guarantee. It is a hygiene gate: deterministic regexes
  for fixed shapes plus optional NER for names. It will miss things (a name
  it cannot see, a shape nobody wrote a rule for) and it will overreach
  (a "password:" in documentation prose). Tune `SECRET_PATTERNS` /
  `_MASK_RULES` for your domain.
- Not anonymous. Pseudonymization keeps a local table that can undo itself;
  treat the table as sensitive and drop it when the task is done.
- Not a network library. Sift never sends anything anywhere itself — your
  `send()` does that, which is exactly why it works with every provider.

## Install

Vendor the `sift/` package (stdlib only), or clone and run:

    python -m sift          # offline self-check: round-trip + quota rules
    python tests/test_sift.py

Optional Presidio layer (names, places, organizations):

    pip install presidio-analyzer spacy
    python -m spacy download en_core_web_md      # or nl_core_news_md, ...
    # then: SIFT_LANG=en (default) or nl, ...

Sift never downloads a model silently: if the model is missing, the Presidio
layer stays off and the regex layer keeps working.

## License

MIT — see [LICENSE](LICENSE).
