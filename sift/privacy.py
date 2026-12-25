#!/usr/bin/env python3
"""
Sift - the privacy gate: classify, pseudonymize, restore.

Two layers, in this order, BEFORE anything is sent to a cloud model:

  1. GATE (classify)    How sensitive is this text?
        "open"       no personal data found            -> send as-is
        "sensitive"  names/addresses/e-mail/phone/...  -> mask first
        "secret"     password, API key, credit card,
                     private key, paths inside a
                     confidential directory             -> NEVER send to
                     a cloud model; handle locally.

  2. MASK (pseudonymize)  For "sensitive": replace every personal datum with
        a placeholder (PERSOON_1, BEDRIJF_A, EMAIL_1, ...). The mapping
        (placeholder -> real value) stays on THIS machine only. Only the
        masked text goes to the cloud. When the answer comes back,
        restore() puts the real values back in -- locally.

Three detection layers, merged (most certain first):
  a. REGEX    deterministic for fixed shapes: e-mail, phone, IBAN, credit
              card, post code, URL, API keys. This is the hard floor and
              always runs.
  b. PRESIDIO (Microsoft, open source, local) with a spaCy model for names,
              places and organizations. Runs when installed; otherwise this
              layer is skipped (the regex layer stays).
  c. your own rules -- extend SECRET_PATTERNS / MASK_PATTERNS if you need
              shapes we do not ship.

The placeholder stems are deliberately Dutch (PERSOON, BEDRIJF, EMAIL,
TELEFOON, PLAATS, POSTCODE, URL, IBAN): they read as opaque tokens, do not
collide with ordinary English words, and match the wording the masked model
is instructed to keep verbatim. Rename them via the `stems` argument.

Standalone self-check:
    python -m sift
"""

from __future__ import annotations

__all__ = ["classify", "pseudonymize", "restore", "gate", "Verdict",
           "LEVEL_OPEN", "LEVEL_SENSITIVE", "LEVEL_SECRET"]

import os
import re

LEVEL_OPEN = "open"
LEVEL_SENSITIVE = "sensitive"
LEVEL_SECRET = "secret"

# Directories whose content is confidential by definition: if a task mentions
# a path inside one of these, the work stays local. Override with the env var
# SIFT_CONFIDENTIAL_DIRS (comma-separated) or the `confidential_dirs` argument.
_DEFAULT_CONFIDENTIAL = ("secrets", "private", "confidential", "customers",
                         "administration")


def _confidential_dirs() -> tuple:
    ruw = os.environ.get("SIFT_CONFIDENTIAL_DIRS", "")
    if ruw.strip():
        return tuple(d.strip().lower() for d in ruw.split(",") if d.strip())
    return _DEFAULT_CONFIDENTIAL


# ---------------------------------------------------------------------------
# REGEX LAYER -- fixed shapes, deterministic, always runs
# ---------------------------------------------------------------------------
# Each rule: (category, pattern). Secret patterns are checked first; any hit
# means the text never leaves the machine.

SECRET_PATTERNS = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("api_key", re.compile(r"\b(?:sk-ant-|sk-or-v1-|sk-|ghp_|gho_|xoxb-|AIza|r8_|pat[A-Za-z0-9]{10})[A-Za-z0-9\-_]{10,}")),
    ("password", re.compile(r"(?i)\b(?:password|passwd|passphrase|secret|api[_-]?key|token|wachtwoord)\b\s*[:=]\s*\S{4,}")),
    # A credential-shaped literal: >=10 chars with a letter, a digit AND a
    # punctuation mark (!@#$%^&* ...). Almost never appears in an ordinary
    # coding task, but does when someone pastes a real password or key --
    # even without "password:" in front of it. Safety net next to the rule
    # above.
    ("secret_literal", re.compile(r"(?<!\S)(?=\S{10,64}(?!\S))(?=\S*[A-Za-z])(?=\S*\d)\S*[!#$%^&*]\S*")),
    ("credit_card", re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)")),
]

# Pseudonymizable shapes (level "sensitive"): regex -> stem. Order matters:
# earlier rules win on overlap (an IBAN beats a loose phone match).
_MASK_RULES = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")),
    ("TELEFOON", re.compile(r"(?<!\w)(?:\+\d{1,3}[\s\-().]{0,2}\d(?:[\s\-().]{0,2}\d){7,11}|0(?:[\s\-().]{0,2}\d){8,9})(?!\w)")),
    ("POSTCODE", re.compile(r"\b\d{4}\s?[A-Za-z]{2}\b")),
    ("URL", re.compile(r"\bhttps?://[^\s)]+")),
]


def _is_valid_checksum_card(text: str) -> bool:
    """Luhn check for a credit card number, so an ordinary 13-16 digit number
    (an order id, a timestamp) is not needlessly treated as 'secret'."""
    digits = [int(c) for c in re.sub(r"\D", "", text)]
    if not (13 <= len(digits) <= 16):
        return False
    total, double = 0, False
    for c in reversed(digits):
        if double:
            c *= 2
            if c > 9:
                c -= 9
        total += c
        double = not double
    return total % 10 == 0


# ---------------------------------------------------------------------------
# PRESIDIO LAYER -- names, places, organizations (local, open source)
# ---------------------------------------------------------------------------
_ANALYZERS: dict = {}          # lang -> analyzer | None (None = unavailable)

# Presidio entity -> placeholder stem. PERSON/LOCATION/ORG are pseudonymizable;
# structural shapes (EMAIL/IBAN/...) are left to the regex layer, which is
# faster and more reliable for those.
_PRESIDIO_MAP = {
    "PERSON": "PERSOON",
    "LOCATION": "PLAATS",
    "GPE": "PLAATS",
    "ORGANIZATION": "BEDRIJF",
    "ORG": "BEDRIJF",
}
_PRESIDIO_THRESHOLD = 0.6

_SPACY_MODELS = {"en": "en_core_web_md", "nl": "nl_core_news_md"}
_STRUCTURAL = ("EMAIL_ADDRESS", "IBAN_CODE", "PHONE_NUMBER", "URL",
               "CREDIT_CARD")


def _analyzer(lang: str):
    """The Presidio analyzer for `lang`, loaded once. None = not installed
    or no model -> layer skips (regex layer stays). Sift never downloads a
    model silently: when the spaCy model is missing, this layer is simply
    off until you install it yourself."""
    if lang not in _ANALYZERS:
        try:
            from pathlib import Path

            import spacy
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            model = os.environ.get("SIFT_SPACY_MODEL",
                                   _SPACY_MODELS.get(lang, f"{lang}_core_web_md"))
            if not (spacy.util.is_package(model) or Path(model).exists()):
                _ANALYZERS[lang] = None
                return _ANALYZERS[lang]
            cfg = {"nlp_engine_name": "spacy",
                   "models": [{"lang_code": lang, "model_name": model}]}
            engine = NlpEngineProvider(nlp_configuration=cfg).create_engine()
            _ANALYZERS[lang] = AnalyzerEngine(nlp_engine=engine,
                                              supported_languages=[lang])
        except Exception:            # noqa: BLE001 - not installed / no model
            _ANALYZERS[lang] = None
    return _ANALYZERS[lang]


def default_language() -> str:
    """Language used for the Presidio layer (default 'en', env SIFT_LANG)."""
    return os.environ.get("SIFT_LANG", "en")


# ---------------------------------------------------------------------------
# THE VERDICT
# ---------------------------------------------------------------------------
class Verdict:
    """Outcome of classify(): level open|sensitive|secret and the reasons."""

    def __init__(self, level: str, reasons: list):
        self.level = level
        self.reasons = reasons

    @property
    def may_send(self) -> bool:
        return self.level != LEVEL_SECRET

    @property
    def must_mask(self) -> bool:
        return self.level == LEVEL_SENSITIVE

    def __repr__(self):                       # pragma: no cover - debug aid
        return f"Verdict({self.level!r}, {self.reasons!r})"


def _findings(text: str, lang: str | None, use_presidio: bool, stems: dict):
    """All personal-data findings as tuples (start, end, stem, score), from
    the regex layer and (if available) Presidio. Overlaps are resolved later;
    the regex layer wins because it is added first."""
    found = []
    for stem, pattern in _MASK_RULES:
        stem = stems.get(stem, stem)
        for m in pattern.finditer(text):
            found.append((m.start(), m.end(), stem, 1.0))

    if use_presidio:
        lang = lang or default_language()
        analyzer = _analyzer(lang)
        if analyzer is not None:
            try:
                for r in analyzer.analyze(text=text, language=lang):
                    if r.score < _PRESIDIO_THRESHOLD:
                        continue
                    if r.entity_type in _STRUCTURAL:
                        continue          # the regex layer does these better
                    stem = stems.get(_PRESIDIO_MAP.get(r.entity_type, ""),
                                     _PRESIDIO_MAP.get(r.entity_type))
                    if stem is None:
                        continue
                    found.append((r.start, r.end, stem, float(r.score)))
            except Exception:            # noqa: BLE001
                pass
    return found


def _resolve_overlap(found):
    """Keep one finding per text span. Earlier in the list (regex, score 1.0)
    and higher score win; on a tie the longer finding."""
    found = sorted(found, key=lambda f: (-f[3], -(f[1] - f[0]), f[0]))
    chosen = []
    for f in found:
        if any(not (f[1] <= c[0] or f[0] >= c[1]) for c in chosen):
            continue                     # overlaps something already chosen
        chosen.append(f)
    return sorted(chosen, key=lambda f: f[0])


def classify(text: str, paths: list | None = None,
             lang: str | None = None, use_presidio: bool = True,
             confidential_dirs: tuple | None = None) -> Verdict:
    """How sensitive is this text (and any file paths it mentions)?

    Returns a Verdict with level open|sensitive|secret plus the reasons."""
    text = text or ""
    reasons = []

    # 1. secret shapes -> never send to a cloud model
    for category, pattern in SECRET_PATTERNS:
        for m in pattern.finditer(text):
            if category == "credit_card" and not _is_valid_checksum_card(m.group()):
                continue
            reasons.append(f"secret: {category}")
            return Verdict(LEVEL_SECRET, reasons)

    # 2. a path inside a confidential directory -> never send
    mappen = confidential_dirs if confidential_dirs is not None \
        else _confidential_dirs()
    for path in (paths or []):
        low = str(path).replace("\\", "/").lower()
        for folder in mappen:
            if f"/{folder}/" in low or low.startswith(folder + "/") \
                    or f"/{folder}" in low:
                reasons.append(
                    f"secret: path inside confidential directory '{folder}'")
                return Verdict(LEVEL_SECRET, reasons)

    # 3. personal data -> sensitive (pseudonymizable)
    found = _resolve_overlap(_findings(text, lang, use_presidio, {}))
    if found:
        kinds = sorted({f[2] for f in found})
        reasons.append("sensitive: " + ", ".join(kinds))
        return Verdict(LEVEL_SENSITIVE, reasons)

    reasons.append("open: no personal data found")
    return Verdict(LEVEL_OPEN, reasons)


# ---------------------------------------------------------------------------
# PSEUDONYMIZE AND RESTORE
# ---------------------------------------------------------------------------
# Companies get a letter series (BEDRIJF_A, BEDRIJF_B ...); the rest a number
# series (PERSOON_1, PERSOON_2 ...).
_LETTER_STEMS = {"BEDRIJF"}


def _placeholder(stem: str, number: int) -> str:
    if stem in _LETTER_STEMS:
        name = ""
        n = number
        while True:
            name = chr(ord("A") + (n % 26)) + name
            n = n // 26 - 1
            if n < 0:
                break
        return f"{stem}_{name}"
    return f"{stem}_{number}"


def pseudonymize(text: str, lang: str | None = None,
                 use_presidio: bool = True,
                 stems: dict | None = None) -> tuple[str, dict]:
    """Replace every personal datum with a placeholder.

    Returns (masked_text, table). The table maps placeholder -> real value
    and must stay on THIS machine only. The same real value always gets the
    same placeholder (consistent, so code and explanation stay coherent)."""
    text = text or ""
    found = _resolve_overlap(
        _findings(text, lang, use_presidio, stems or {}))
    if not found:
        return text, {}

    table: dict[str, str] = {}          # placeholder -> real value
    to_placeholder: dict[tuple, str] = {}
    counters: dict[str, int] = {}

    # replace back to front so the positions stay valid
    pieces = text
    for start, end, stem, _score in sorted(found, key=lambda f: -f[0]):
        real = text[start:end]
        key = (stem, real)
        placeholder = to_placeholder.get(key)
        if placeholder is None:
            counters[stem] = counters.get(stem, 0) + 1
            placeholder = _placeholder(stem, counters[stem])
            to_placeholder[key] = placeholder
            table[placeholder] = real
        pieces = pieces[:start] + placeholder + pieces[end:]
    return pieces, table


def restore(text: str, table: dict) -> str:
    """Put the real values back where their placeholders are.

    Longest placeholder first, so PERSOON_12 is not half-replaced by
    PERSOON_1."""
    if not table:
        return text
    for placeholder in sorted(table, key=len, reverse=True):
        text = text.replace(placeholder, table[placeholder])
    return text


def gate(text: str, paths: list | None = None, lang: str | None = None,
         use_presidio: bool = True) -> tuple[bool, str, dict, Verdict]:
    """All-in-one for a pipeline: classify and mask when needed.

    Returns (may_send, text_for_cloud, table, verdict):
      - secret    -> (False, original text, {}, verdict): do NOT send;
                     raise/handle locally.
      - sensitive -> (True, masked text, table, verdict): you may send;
                     keep the table local, run restore() on the answer.
      - open      -> (True, original text, {}, verdict)."""
    verdict = classify(text, paths, lang, use_presidio)
    if verdict.level == LEVEL_SECRET:
        return False, text, {}, verdict
    if verdict.level == LEVEL_SENSITIVE:
        masked, table = pseudonymize(text, lang, use_presidio)
        return True, masked, table, verdict
    return True, text, {}, verdict
