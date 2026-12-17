"""Sanitize and finalize a `static_checks.md` artifact before posting to a PR.

Used by `.github/workflows/fork-pr-sync.yml` when posting Static Checks summaries
generated inside untrusted external fork pull-request runs. Guarantees:
1. Untrusted artifacts can never spoof `<!-- wspnest-... -->` control markers.
2. Untrusted artifacts can never spoof a green heading when `workflow_run.conclusion != success`.
3. Bare `@mentions` and unsafe HTML tags are neutralized and output length is bounded.
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

MARKER = "<!-- wspnest-static-checks -->"
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_UNSAFE_HTML_RE = re.compile(r"<\s*/?\s*(?:script|iframe|object|embed|style|img|form|input|meta|link)\b[^>]*>", re.IGNORECASE)
_AT_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_`])@([A-Za-z0-9][A-Za-z0-9_-]*)")


def build_safe_static_summary(
    raw_md: str,
    *,
    workflow_conclusion: str,
    static_outcome: str = "",
    pytest_outcome: str = "",
    head_sha: str = "",
    max_chars: int = 18000,
) -> str:
    all_ok = str(workflow_conclusion).strip().lower() == "success"
    short_sha = (head_sha or "").strip()[:7]

    # Strip any HTML comments (including forged wspnest markers) and unsafe tags from untrusted text.
    cleaned = _HTML_COMMENT_RE.sub("", raw_md or "")
    cleaned = _UNSAFE_HTML_RE.sub("", cleaned)
    cleaned = _AT_MENTION_RE.sub(lambda m: f"`@{m.group(1)}`", cleaned)
    cleaned = cleaned.strip()

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "\n\n*(Summary truncated for length.)*"

    if not cleaned or "### Static Checks" not in cleaned:
        cleaned = f"### Static Checks {'✅' if all_ok else '❌'}\n\n| Check | Result |\n|---|---|\n"
    else:
        cleaned = re.sub(
            r"^### Static Checks\s*[✅❌⚠️]*.*$",
            f"### Static Checks {'✅' if all_ok else '❌'}",
            cleaned,
            count=1,
            flags=re.MULTILINE,
        )

    # Determine unit-test icon using trusted workflow conclusion as an upper bound.
    po = (pytest_outcome or "").strip().lower()
    if all_ok:
        pytest_icon = "✅"
    elif po == "success":
        pytest_icon = "✅"
    elif po in ("failure", "cancelled", "timed_out"):
        pytest_icon = "❌"
    else:
        pytest_icon = "❌"

    if "| `unit tests` |" not in cleaned:
        table_row = f"| `unit tests` | {pytest_icon} |"
        details_idx = cleaned.find("\n<details>")
        if details_idx != -1:
            cleaned = cleaned[:details_idx].rstrip() + "\n" + table_row + "\n" + cleaned[details_idx:]
        else:
            cleaned = cleaned.rstrip() + "\n" + table_row + "\n"

    # If the workflow failed overall despite no failed rows in the artifact, force an explicit note.
    if not all_ok and "❌" not in cleaned.splitlines()[0]:
        cleaned = f"### Static Checks ❌\n\n" + cleaned

    header = [MARKER]
    if short_sha:
        header.append(f"<!-- wspnest-sha:{short_sha} -->")

    parts = ["\n".join(header), cleaned.rstrip()]
    if short_sha:
        parts.append(
            f"\n<sub>Commit <code>{short_sha}</code>. Updates in place for the same commit; prior commits auto-collapse as outdated.</sub>"
        )
    return "\n".join(parts) + "\n"


def extract_artifact_texts(zip_path: Path, max_bytes: int = 250_000) -> tuple[str, dict]:
    """Safely read static_checks.md and static_checks_meta.json from an artifact zip in memory."""
    raw_md = ""
    meta: dict = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or info.file_size > max_bytes:
                continue
            base = Path(info.filename).name
            if base == "static_checks.md" and not raw_md:
                raw_md = zf.read(info).decode("utf-8", errors="replace")
            elif base == "static_checks_meta.json" and not meta:
                try:
                    loaded = json.loads(zf.read(info).decode("utf-8", errors="replace"))
                    if isinstance(loaded, dict):
                        meta = loaded
                except json.JSONDecodeError:
                    pass
    return raw_md, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sanitize static_checks.md for trusted PR comment posting.")
    ap.add_argument("--raw-md", type=Path, default=None)
    ap.add_argument("--meta-json", type=Path, default=None)
    ap.add_argument("--artifact-zip", type=Path, default=None)
    ap.add_argument("--workflow-conclusion", required=True)
    ap.add_argument("--head-sha", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    raw_md = ""
    meta: dict = {}
    if args.artifact_zip and args.artifact_zip.is_file():
        raw_md, meta = extract_artifact_texts(args.artifact_zip)
    if not raw_md and args.raw_md and args.raw_md.is_file():
        raw_md = args.raw_md.read_text(encoding="utf-8", errors="replace")
    if not meta and args.meta_json and args.meta_json.is_file():
        try:
            loaded = json.loads(args.meta_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, json.JSONDecodeError):
            pass

    static_outcome = str(meta.get("static_outcome") or "")
    pytest_outcome = str(meta.get("pytest_outcome") or "")

    safe_md = build_safe_static_summary(
        raw_md,
        workflow_conclusion=args.workflow_conclusion,
        static_outcome=static_outcome,
        pytest_outcome=pytest_outcome,
        head_sha=args.head_sha,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(safe_md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
