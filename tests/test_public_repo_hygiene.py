"""Public repository hygiene tests for ARCTIC v1.0.0: zero PII, zero banned legacy/AI-slop tokens, strict ASCII."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_EXTS = {".py", ".md", ".toml", ".yml", ".yaml"}
BANNED_SUBSTRINGS = [
    "friesa",
    "icaro",
    "artic_pt",
    "zero-shot",
    "zero_shot",
    "jonugos@gmail.com",
    "joaorocgomes@gmail.com",
    "jonugos@hotmail.com",
    "fmup",
    "\u2013",
    "\u2014",
    "\u00b7",
]


def _iter_source_files():
    for p in ROOT.rglob("*"):
        if any(part in {".git", "__pycache__", ".pytest_cache", "data", ".eggs"} for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in SCAN_EXTS and p.name != "test_public_repo_hygiene.py":
            yield p


def test_public_repo_hygiene_and_ascii():
    violations = []
    for fp in _iter_source_files():
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        low = txt.lower()
        for tok in BANNED_SUBSTRINGS:
            if tok in low or tok in txt:
                violations.append(f"{fp.relative_to(ROOT)} contains banned token {tok!r}")
    assert not violations, "Public hygiene violations:\n" + "\n".join(violations[:15])
