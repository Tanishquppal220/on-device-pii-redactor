"""Spatial Label-Neighbor detector for passwords, PINs, CVVs, OTPs, and API keys."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pii_redactor.detectors.base import merge_word_geometry, slice_word_geometry
from pii_redactor.models import Detection, DetectionType, TextLine, WordBox
from pii_redactor.ocr.line_builder import (
    VirtualRect,
    group_words_by_orientation,
    to_virtual_rect,
)

_GLUED_SECRET_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_.-]{0,63})\s*[:=]\s*(.+)$")
_URL_CREDS_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9+.-]{1,20})://([^:@/\s]*):([^@/\s]+)@([A-Za-z0-9._-]+)"
)
_HELP_SENTENCE_RE = re.compile(
    r"\b(?:must\s+be|should\s+be|at\s+least|characters|requirements|strength|minimum)\b",
    re.IGNORECASE,
)
_ROW_FIELD_COLON_RE = re.compile(
    r"\b[A-Za-z]{2,}\s*:|\b[A-Za-z][A-Za-z0-9_]{1,}\s*=\s*[^=\s]"
)
_TEMPLATE_PLACEHOLDER_RE = re.compile(
    r"^(?:<[^<>]+>|\$\{[^}]+\}|\{\{[^}]+\}\}|\[[^\[\]]+\])$"
)

_SINGLE_LABEL_MAP: dict[str, DetectionType] = {
    "password": DetectionType.PASSWORD,
    "passwd": DetectionType.PASSWORD,
    "pwd": DetectionType.PASSWORD,
    "passcode": DetectionType.PASSWORD,
    "passphrase": DetectionType.PASSWORD,
    "secret": DetectionType.PASSWORD,
    "cvv": DetectionType.CVV,
    "cvc": DetectionType.CVV,
    "cvv2": DetectionType.CVV,
    "pin": DetectionType.PIN,
    "mpin": DetectionType.PIN,
    "tpin": DetectionType.PIN,
    "otp": DetectionType.PIN,
    "apikey": DetectionType.API_KEY,
    "token": DetectionType.API_KEY,
}

_MULTI_LABEL_MAP: dict[tuple[str, str], DetectionType] = {
    ("api", "key"): DetectionType.API_KEY,
    ("api", "secret"): DetectionType.API_KEY,
    ("secret", "key"): DetectionType.API_KEY,
    ("access", "key"): DetectionType.API_KEY,
    ("access", "token"): DetectionType.API_KEY,
    ("auth", "token"): DetectionType.API_KEY,
    ("bearer", "token"): DetectionType.API_KEY,
    ("private", "key"): DetectionType.API_KEY,
    ("client", "secret"): DetectionType.API_KEY,
    ("webhook", "secret"): DetectionType.API_KEY,
    ("master", "password"): DetectionType.PASSWORD,
    ("login", "password"): DetectionType.PASSWORD,
    ("app", "password"): DetectionType.PASSWORD,
    ("new", "password"): DetectionType.PASSWORD,
    ("current", "password"): DetectionType.PASSWORD,
    ("upi", "pin"): DetectionType.PIN,
    ("atm", "pin"): DetectionType.PIN,
    ("verification", "code"): DetectionType.PIN,
    ("security", "code"): DetectionType.CVV,
}

_IGNORED_BEFORE_TRIGGERS: frozenset[str] = frozenset(
    {
        "forgot",
        "reset",
        "change",
        "recover",
        "show",
        "hide",
        "remember",
        "save",
        "generate",
        "create",
        "update",
    }
)

_NON_SECRET_WORDS: frozenset[str] = frozenset(
    {
        "enter",
        "type",
        "your",
        "optional",
        "required",
        "none",
        "n/a",
        "null",
        "forgot",
        "reset",
        "show",
        "hide",
        "submit",
        "login",
        "signin",
        "sign",
        "cancel",
        "save",
        "copy",
        "edit",
        "view",
        "click",
        "here",
        "next",
        "back",
        "continue",
        "confirm",
        "must",
        "should",
        "characters",
        "strength",
        "weak",
        "strong",
        "invalid",
        "incorrect",
        "expired",
        "copied",
    }
)

_COMMON_FORM_LABELS: frozenset[str] = frozenset(
    {
        "username",
        "user",
        "email",
        "mail",
        "phone",
        "mobile",
        "name",
        "address",
        "expiry",
        "expires",
        "valid",
        "card",
        "aadhaar",
        "pan",
        "account",
        "invoice",
        "status",
        "total",
        "amount",
        "date",
        "balance",
        "order",
    }
)


_ENV_SUFFIX_MAP: tuple[tuple[str, DetectionType], ...] = (
    ("_PASSWORD", DetectionType.PASSWORD),
    ("_PASS", DetectionType.PASSWORD),
    ("_PWD", DetectionType.PASSWORD),
    ("_PIN", DetectionType.PIN),
    ("_CVV", DetectionType.CVV),
    ("_SECRET", DetectionType.API_KEY),
    ("_KEY", DetectionType.API_KEY),
    ("_TOKEN", DetectionType.API_KEY),
    ("_DSN", DetectionType.API_KEY),
    ("_CREDENTIALS", DetectionType.API_KEY),
    ("_CREDENTIAL", DetectionType.API_KEY),
)

_ENV_CONTAINS_MAP: tuple[tuple[str, DetectionType], ...] = (
    ("CLIENT_SECRET", DetectionType.API_KEY),
    ("ACCESS_KEY", DetectionType.API_KEY),
    ("PRIVATE_KEY", DetectionType.API_KEY),
    ("AUTH_TOKEN", DetectionType.API_KEY),
)

_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "changeme",
        "change_me",
        "change-me",
        "your_key",
        "your-key",
        "your_api_key",
        "your_secret",
        "your_token",
        "your_password",
        "replace_me",
        "replace-me",
        "placeholder",
        "todo",
        "tbd",
        "example",
        "dummy",
        "none",
        "n/a",
        "null",
        "nil",
        "undefined",
        "true",
        "false",
        "localhost",
        "127.0.0.1",
        "0.0.0.0",
        "empty",
    }
)


@dataclass(frozen=True, slots=True)
class _IndexedWord:
    uid: int
    line_idx: int
    line_text: str
    word: WordBox
    vrect: VirtualRect


def _classify_key(raw_key: str) -> DetectionType | None:
    """Classify a single label or .env variable key into a sensitive DetectionType."""
    norm = raw_key.lower().replace("_", "").replace("-", "")
    if norm in _SINGLE_LABEL_MAP:
        return _SINGLE_LABEL_MAP[norm]

    upper = raw_key.upper().replace("-", "_")
    for suffix, dtype in _ENV_SUFFIX_MAP:
        if upper.endswith(suffix) and len(upper) > len(suffix):
            return dtype
    for needle, dtype in _ENV_CONTAINS_MAP:
        if needle in upper:
            return dtype
    return None


def _is_placeholder_value(text: str) -> bool:
    """Return True if a value looks empty, templated, boolean, localhost, or a placeholder."""
    unquoted = text.strip().strip("\"',;")
    if not unquoted:
        return True
    if _TEMPLATE_PLACEHOLDER_RE.match(unquoted):
        return True
    return unquoted.lower() in _PLACEHOLDER_VALUES


def _is_ignored_inline_value(text: str) -> bool:
    """Return True if an inline glued value is empty, placeholder, or non-secret UI copy."""
    if _is_placeholder_value(text):
        return True
    cleaned = _clean_token(text)
    return not cleaned or cleaned in _NON_SECRET_WORDS


def _clean_token(text: str) -> str:
    """Normalize punctuation around a potential label or placeholder token."""
    return text.strip().rstrip(":=?.,;").lstrip("\"'(").rstrip("\"')").lower()


def _is_non_secret_candidate(text: str) -> bool:
    """Return True if candidate looks like a UI button, placeholder, or another form label."""
    stripped = text.strip()
    if not stripped or _is_placeholder_value(stripped):
        return True
    cleaned = _clean_token(stripped)
    if not cleaned:
        return True
    if (
        cleaned in _NON_SECRET_WORDS
        or cleaned in _SINGLE_LABEL_MAP
        or cleaned in _COMMON_FORM_LABELS
    ):
        return True
    # Any pure alphabetic word ending with ':' (e.g., "Username:", "Expiry:") is a form label.
    return stripped.endswith(":") and cleaned.isalpha()


def _union_vrects(rects: Sequence[VirtualRect]) -> VirtualRect:
    x1 = min(r.x for r in rects)
    y1 = min(r.y for r in rects)
    x2 = max(r.x2 for r in rects)
    y2 = max(r.y2 for r in rects)
    return VirtualRect(x=x1, y=y1, width=x2 - x1, height=y2 - y1)


def _same_virtual_row(a: VirtualRect, b: VirtualRect) -> bool:
    top = max(a.y, b.y)
    bottom = min(a.y2, b.y2)
    min_h = min(a.height, b.height)
    overlap_ratio = (bottom - top) / min_h if bottom > top and min_h > 0 else 0.0
    if overlap_ratio >= 0.4:
        return True
    return abs(a.cy - b.cy) <= 0.6 * max(a.height, b.height)


def _collect_contiguous_right(
    first: _IndexedWord,
    all_words: Sequence[_IndexedWord],
    blocked_uids: set[int],
    max_tokens: int = 3,
) -> list[_IndexedWord]:
    """Extend a matched value to up to `max_tokens` tightly spaced non-label tokens."""
    group = [first]
    max_gap = max(16.0, 1.2 * first.vrect.height)
    row_candidates = [
        item
        for item in all_words
        if item.uid != first.uid
        and item.uid not in blocked_uids
        and item.vrect.x >= first.vrect.x2
        and _same_virtual_row(first.vrect, item.vrect)
    ]
    row_candidates.sort(key=lambda item: item.vrect.x)

    for cand in row_candidates:
        if len(group) >= max_tokens:
            break
        gap = cand.vrect.x - group[-1].vrect.x2
        if gap > max_gap:
            break
        if _is_non_secret_candidate(cand.word.text):
            break
        group.append(cand)
    return group


def _find_right_neighbor(
    label_rect: VirtualRect,
    label_uids: set[int],
    all_words: Sequence[_IndexedWord],
    consumed_uids: set[int],
    all_label_uids: set[int],
) -> list[_IndexedWord]:
    max_dist = max(260.0, 14.0 * label_rect.height)
    candidates = [
        item
        for item in all_words
        if item.uid not in label_uids
        and item.uid not in consumed_uids
        and 0.0 <= item.vrect.x - label_rect.x2 <= max_dist
        and _same_virtual_row(label_rect, item.vrect)
    ]
    candidates.sort(key=lambda item: item.vrect.x)
    if not candidates:
        return []

    first = candidates[0]
    if first.word.text.strip() in ("=", ":") and len(candidates) > 1:
        first = candidates[1]
    if first.uid in all_label_uids or _is_non_secret_candidate(first.word.text):
        return []
    return _collect_contiguous_right(first, all_words, consumed_uids | all_label_uids | label_uids)


def _find_below_neighbor(
    label_rect: VirtualRect,
    label_uids: set[int],
    all_words: Sequence[_IndexedWord],
    consumed_uids: set[int],
    all_label_uids: set[int],
) -> list[_IndexedWord]:
    min_dy = -0.1 * label_rect.height
    max_dy = max(45.0, 3.2 * label_rect.height)
    left_tol = max(45.0, 2.5 * label_rect.height)
    center_tol = max(65.0, 3.0 * label_rect.height)

    candidates: list[tuple[float, float, _IndexedWord]] = []
    for item in all_words:
        if item.uid in label_uids or item.uid in consumed_uids:
            continue
        dy = item.vrect.y - label_rect.y2
        if not (min_dy <= dy <= max_dy):
            continue
        h_overlap = min(item.vrect.x2, label_rect.x2) - max(item.vrect.x, label_rect.x)
        left_diff = abs(item.vrect.x - label_rect.x)
        center_diff = abs(item.vrect.cx - label_rect.cx)
        if h_overlap > 0 or left_diff <= left_tol or center_diff <= center_tol:
            candidates.append((max(0.0, dy), left_diff, item))

    if not candidates:
        return []
    candidates.sort(key=lambda entry: (entry[0], entry[1]))
    first = candidates[0][2]
    if (
        first.uid in all_label_uids
        or _is_non_secret_candidate(first.word.text)
        or _ROW_FIELD_COLON_RE.search(first.line_text) is not None
    ):
        return []
    return _collect_contiguous_right(first, all_words, consumed_uids | all_label_uids | label_uids)


def _match_triggers_in_bucket(
    bucket_items: Sequence[_IndexedWord],
) -> list[tuple[list[_IndexedWord], DetectionType]]:
    """Identify valid single- and two-word trigger labels inside an orientation bucket."""
    by_row = sorted(bucket_items, key=lambda item: (item.vrect.y, item.vrect.x))
    triggers: list[tuple[list[_IndexedWord], DetectionType]] = []
    used_label_uids: set[int] = set()

    # Group strictly by line_idx for multi-word label pairing & preceding-word guard.
    lines_map: dict[int, list[_IndexedWord]] = {}
    for item in by_row:
        lines_map.setdefault(item.line_idx, []).append(item)

    for line_items in lines_map.values():
        line_items.sort(key=lambda item: item.vrect.x)
        line_text = line_items[0].line_text
        if _HELP_SENTENCE_RE.search(line_text):
            continue

        idx = 0
        while idx < len(line_items):
            curr = line_items[idx]
            if curr.uid in used_label_uids or curr.word.text.strip().endswith("?"):
                idx += 1
                continue

            prev_clean = _clean_token(line_items[idx - 1].word.text) if idx > 0 else ""
            has_colon_or_eq = ":" in curr.word.text or "=" in curr.word.text
            if prev_clean in _IGNORED_BEFORE_TRIGGERS and not has_colon_or_eq:
                idx += 1
                continue

            # Check two-word label first (e.g., "API Key:", "Secret Key:").
            if idx + 1 < len(line_items):
                nxt = line_items[idx + 1]
                pair_key = (_clean_token(curr.word.text), _clean_token(nxt.word.text))
                gap = nxt.vrect.x - curr.vrect.x2
                if (
                    pair_key in _MULTI_LABEL_MAP
                    and gap <= max(20.0, 1.5 * curr.vrect.height)
                    and not nxt.word.text.strip().endswith("?")
                ):
                    triggers.append(([curr, nxt], _MULTI_LABEL_MAP[pair_key]))
                    used_label_uids.update((curr.uid, nxt.uid))
                    idx += 2
                    continue

            single_key = _clean_token(curr.word.text)
            single_cat = _classify_key(single_key)
            if single_cat is not None:
                triggers.append(([curr], single_cat))
                used_label_uids.add(curr.uid)
            idx += 1

    return triggers


def detect_label_neighbors(lines: Sequence[TextLine]) -> list[Detection]:
    """Detect passwords, PINs, CVVs, and API keys via glued or spatial label neighbors."""
    if not lines:
        return []

    detections: list[Detection] = []
    consumed_uids: set[int] = set()
    word_records: list[tuple[int, int, str, WordBox]] = []

    uid_counter = 0
    for line_idx, line in enumerate(lines):
        for word in line.words:
            url_match = _URL_CREDS_RE.search(word.text)
            if url_match is not None:
                pass_start, pass_end = url_match.span(3)
                pass_val = word.text[pass_start:pass_end]
                if not _is_ignored_inline_value(pass_val):
                    box, polygon = slice_word_geometry(word, pass_start, pass_end)
                    detections.append(
                        Detection(
                            category=DetectionType.PASSWORD,
                            method="label_neighbor_inline",
                            box=box,
                            confidence=0.95,
                            polygon=polygon,
                        )
                    )
                consumed_uids.add(uid_counter)
            else:
                glued = _GLUED_SECRET_RE.match(word.text)
                if glued is not None:
                    raw_key = glued.group(1)
                    cat = _classify_key(raw_key)
                    if cat is not None:
                        val_start, val_end = glued.span(2)
                        while val_start < val_end and word.text[val_start] in " \t\"'":
                            val_start += 1
                        while val_end > val_start and word.text[val_end - 1] in " \t\"',;":
                            val_end -= 1
                        if val_start < val_end:
                            val_text = word.text[val_start:val_end]
                            if not _is_ignored_inline_value(val_text):
                                box, polygon = slice_word_geometry(word, val_start, val_end)
                                detections.append(
                                    Detection(
                                        category=cat,
                                        method="label_neighbor_inline",
                                        box=box,
                                        confidence=0.95,
                                        polygon=polygon,
                                    )
                                )
                                consumed_uids.add(uid_counter)
            word_records.append((uid_counter, line_idx, line.text, word))
            uid_counter += 1

    # Map id(word) -> metadata so orientation buckets preserve line_idx & uid.
    meta_by_obj: dict[int, tuple[int, int, str]] = {
        id(word): (uid, line_idx, line_text) for uid, line_idx, line_text, word in word_records
    }
    all_words = [word for _, _, _, word in word_records]

    for theta, bucket_words in group_words_by_orientation(all_words):
        indexed_bucket: list[_IndexedWord] = []
        for word in bucket_words:
            uid, line_idx, line_text = meta_by_obj[id(word)]
            indexed_bucket.append(
                _IndexedWord(
                    uid=uid,
                    line_idx=line_idx,
                    line_text=line_text,
                    word=word,
                    vrect=to_virtual_rect(word, theta),
                )
            )

        triggers = _match_triggers_in_bucket(indexed_bucket)
        all_label_uids = {item.uid for lbl_group, _ in triggers for item in lbl_group}

        for lbl_group, category in triggers:
            if any(item.uid in consumed_uids for item in lbl_group):
                continue
            lbl_rect = _union_vrects([item.vrect for item in lbl_group])
            lbl_uids = {item.uid for item in lbl_group}

            matched = _find_right_neighbor(
                lbl_rect, lbl_uids, indexed_bucket, consumed_uids, all_label_uids
            )
            if not matched:
                matched = _find_below_neighbor(
                    lbl_rect, lbl_uids, indexed_bucket, consumed_uids, all_label_uids
                )
            if not matched:
                continue

            for item in matched:
                consumed_uids.add(item.uid)
            box, polygon = merge_word_geometry([item.word for item in matched])
            detections.append(
                Detection(
                    category=category,
                    method="label_neighbor",
                    box=box,
                    confidence=0.92,
                    polygon=polygon,
                )
            )

    return detections
