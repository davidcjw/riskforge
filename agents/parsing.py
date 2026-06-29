"""Pure helpers for turning a model's text response into validated JSON.

Claude is prompted to answer in JSON matching a Pydantic schema; this module
extracts the JSON object from the response (tolerating ```code fences``` and
surrounding prose). Validation itself is done by the caller via
``Model.model_validate_json`` so that a parse/validation failure surfaces as an
exception the activity converts into a Temporal retry.
"""

from __future__ import annotations

import json


def extract_json(text: str) -> str:
    """Return the first balanced JSON object found in ``text``.

    Handles fenced blocks (```json ... ```) and leading/trailing prose. Raises
    ``ValueError`` if no JSON object is present — the signal the activity uses to
    raise ``ApplicationError`` and trigger a retry.
    """
    if not text or not text.strip():
        raise ValueError("empty model response")

    cleaned = text.strip()

    # Strip a fenced code block if present.
    if "```" in cleaned:
        start = cleaned.find("```")
        # Skip the opening fence and an optional language tag line.
        after = cleaned[start + 3 :]
        newline = after.find("\n")
        if newline != -1:
            after = after[newline + 1 :]
        end = after.find("```")
        if end != -1:
            cleaned = after[:end].strip()

    # Find the first balanced {...} span.
    first = cleaned.find("{")
    if first == -1:
        raise ValueError("no JSON object in model response")

    depth = 0
    in_str = False
    escape = False
    for i in range(first, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[first : i + 1]
                json.loads(candidate)  # validate it parses; raises on garbage
                return candidate

    raise ValueError("unbalanced JSON object in model response")
