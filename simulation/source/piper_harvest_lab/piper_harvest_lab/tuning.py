"""Isaac-free mechanics shared by script-owned tuning tables."""
from __future__ import annotations

import difflib

_BOOL_WORDS = {"1": True, "true": True, "yes": True, "on": True,
               "0": False, "false": False, "no": False, "off": False}


class TuningEngine:
    """Parse, apply and display one ordered tuning table."""

    def __init__(self, table, validate_domain, *, source, width, none_kinds,
                 string_validator=None, unescape_percent=False):
        self.table = table
        self.validate_domain = validate_domain
        self.source = source
        self.width = width
        self.none_kinds = none_kinds
        self.string_validator = string_validator
        self.unescape_percent = unescape_percent

    def parse_value(self, name: str, text: str) -> object:
        """Parse one value string against an entry's declared kind."""
        spec = self.table[name]
        raw = text.strip()
        if (raw.lower() in ("none", "null") and spec.default is None
                and (self.none_kinds is None or spec.kind in self.none_kinds)):
            return None
        if spec.kind == "bool":
            try:
                return _BOOL_WORDS[raw.lower()]
            except KeyError:
                raise ValueError(f"{name}: {raw!r} is not a boolean "
                                 f"(use one of {sorted(_BOOL_WORDS)})") from None
        if spec.kind in ("int", "float"):
            cast, expected = (int, "an integer") if spec.kind == "int" else (float, "a float")
            try:
                value = cast(raw)
            except ValueError:
                raise ValueError(f"{name}: {raw!r} is not {expected}") from None
            return self.validate_domain(name, value)
        if spec.kind == "int3":
            parts = [part for part in raw.replace(";", ",").split(",") if part.strip()]
            if len(parts) != 3:
                raise ValueError(f"{name}: expected 3 comma-separated ints, got {raw!r}")
            try:
                values = [int(part) for part in parts]
            except ValueError:
                raise ValueError(f"{name}: expected 3 comma-separated ints, got {raw!r}") from None
            if any(value < 0 or value > 255 for value in values):
                raise ValueError(f"{name}: RGB components must be in [0, 255], got {values}")
            return values
        if self.string_validator is not None:
            self.string_validator(name, raw)
        if spec.choices is not None and getattr(spec, "multi", False) and "," in raw:
            tokens = [token.strip() for token in raw.split(",") if token.strip()]
            bad = [token for token in tokens if token not in spec.choices]
            if bad:
                raise ValueError(f"{name}: {bad!r} not in {spec.choices}")
            return ",".join(tokens)
        if spec.choices is not None and raw not in spec.choices:
            raise ValueError(f"{name}: {raw!r} not in {spec.choices}")
        return raw

    def parse_pairs(self, pairs: list[str]) -> dict[str, object]:
        """Parse repeated NAME=VALUE tokens, rejecting typos and duplicates."""
        out = {}
        for token in pairs or ():
            if "=" not in token:
                raise ValueError(f"{token!r}: expected NAME=VALUE (or 'list' to print the table)")
            name, _, value = token.partition("=")
            name = name.strip().lstrip("-")
            if name not in self.table:
                near = difflib.get_close_matches(name, self.table, n=3)
                hint = f" (close: {', '.join(near)})" if near else ""
                raise ValueError(f"unknown tuning name {name!r}{hint}; --tune list prints all")
            if name in out:
                raise ValueError(f"duplicate tuning name {name!r}; pass each key at most once")
            out[name] = self.parse_value(name, value)
        return out

    def apply(self, args, pairs, *, overlay=None):
        overrides, applied = self.parse_pairs(pairs), {}
        for name, spec in self.table.items():
            if name in overrides:
                value, selected = overrides[name], True
            elif overlay is not None and name in overlay:
                value, selected = overlay[name], True
            else:
                value, selected = spec.default, False
            setattr(args, name, value)
            if selected:
                applied[name] = value
        return applied

    def format_table(self, args=None) -> str:
        """Format every name, current/default value and first help sentence."""
        lines = [f"{len(self.table)} tuning values (--tune NAME=VALUE overrides; "
                 f"definitions in {self.source}):"]
        for name, spec in self.table.items():
            current = getattr(args, name, spec.default) if args is not None else spec.default
            mark = "" if args is None or current == spec.default else "   << overridden"
            first = spec.help or ""
            first = first.replace("%%", "%") if self.unescape_percent else first
            first = first.split(". ")[0]
            first = first[:97] + "..." if len(first) > 100 else first
            lines.append(f"  {name:{self.width}s} {current!r:>14}{mark}")
            if first:
                lines.append(f"      {first}")
        return "\n".join(lines)
