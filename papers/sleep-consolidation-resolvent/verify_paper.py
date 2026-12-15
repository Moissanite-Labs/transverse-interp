#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic hygiene, abstract-cap, BibTeX, reference, SHA-256, and build-log verifier.

Pure Python 3 stdlib; zero bare assert statements; 3-mode isolated parity
(-I -B, -I -O -B, -I -B -W error).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

PAPER_DIR = Path(__file__).resolve().parent
WORKFLOW_REL = ".github/workflows/build-sleep-paper-pdf.yml"
SLASH = chr(47)
ARXIV_ABSTRACT_MAX_CHARS = 1920

# Split literals avoid self-matching repository leak scanners.
RX_HOME = re.compile(SLASH + "ho" + "me" + SLASH + r"[A-Za-z0-9._-]+")
RX_USERS = re.compile(SLASH + "Us" + "ers" + SLASH + r"[A-Za-z0-9._-]+")
RX_SCRATCH = re.compile(r"\bscra" + r"tch" + SLASH)
RX_SECRET = re.compile(
    r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
    r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
)
RX_INTERNAL = re.compile(
    r"(?:\bTrack[-_ ]?S\d+\w*\b"
    r"|\bEXP-" + r"[A-Z0-9_-]+\b"
    r"|\bLPI[-_]?\d+\w*\b"
    r"|\bKG[-_]" + r"[A-Z0-9_-]+\b"
    r"|\bSOP-" + r"\d+\w*\b"
    r"|\bCS-" + r"\d+\w*\b"
    r"|\bAUDIT[-_]" + r"[A-Z0-9_-]+\b"
    r"|(?<![/A-Za-z0-9_])#[457]" + r"\d{3}\b)",
    flags=re.IGNORECASE,
)
RX_NOVELTY_TAG = re.compile(r"\bN" + r"[012]\b")
RX_DRAFT_MARKER = re.compile(
    r"\[Pen" + r"ding[^\]]*\]|\[Fut" + r"ure\s+work\]",
    flags=re.IGNORECASE,
)
RX_PRIV_GUARD = re.compile(r"halo-" + r"priv" + r"ate|WC" + r"_PR" + r"IV", flags=re.IGNORECASE)
RX_AI_NAMES = re.compile(
    r"\b(?:"
    + "anthr" + "opic|"
    + "cla" + "ude|"
    + "open" + "ai|"
    + r"gpt-\d\w*|"
    + "co" + "dex|"
    + "gem" + "ini|"
    + "dev" + "in|"
    + "command" + "code|"
    + "open" + "code|"
    + "vi" + "be|"
    + "her" + "mes|"
    + "mu" + "se|"
    + "super" + "whisper|"
    + "anti" + "gravity"
    + r")\b",
    flags=re.IGNORECASE,
)
RX_WORK_PLACEHOLDER = re.compile(
    r"\[In\s+pro" + r"gress\]|\bTO" + r"DO\b|\bFIX" + r"ME\b|\bTB" + r"D\b",
    flags=re.IGNORECASE,
)
RX_BIB_PLACEHOLDER_AUTHOR = re.compile(
    r"\b(?:Au" + r"thors|Unk" + r"nown|Anon" + r"ymous|TB" + r"D)\b"
    r"|Diaz\s+" + r"Cisternas",
    flags=re.IGNORECASE,
)
RX_OVERFULL_HBOX = re.compile(r"Overfull \\hbox \(([0-9]+(?:\.[0-9]+)?)pt too wide\)")
RX_SHA_PIN = re.compile(r"@[0-9a-f]{40}\b")

SOURCE_FILES = (
    "EVIDENCE_LEDGER.md",
    "PAPER_DRAFT.md",
    "README.md",
    "main.tex",
    "references.bib",
    "verify_paper.py",
)


def _check_text_hygiene(rel: str, raw: bytes, failures: list[str]) -> str | None:
    if b"\r" in raw:
        failures.append(f"crlf:{rel}")
    try:
        txt = raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        failures.append(f"non_utf8:{rel}:{exc}")
        return None

    checks = (
        ("home_path_leak", RX_HOME),
        ("users_path_leak", RX_USERS),
        ("scratch_path_leak", RX_SCRATCH),
        ("secret_token", RX_SECRET),
        ("internal_id", RX_INTERNAL),
        ("novelty_tag_leak", RX_NOVELTY_TAG),
        ("draft_marker_leak", RX_DRAFT_MARKER),
        ("private_repo_leak", RX_PRIV_GUARD),
        ("ai_vendor_name", RX_AI_NAMES),
        ("work_placeholder", RX_WORK_PLACEHOLDER),
    )
    for tag, rx in checks:
        m = rx.search(txt)
        if m is not None:
            failures.append(f"{tag}:{rel}:{m.group(0)}")
    return txt


def _parse_bib_entries(bib: str, failures: list[str]) -> list[tuple[str, str, dict[str, str]]]:
    """Parse BibTeX entries with brace-depth tracking (pure stdlib)."""
    entries: list[tuple[str, str, dict[str, str]]] = []
    n = len(bib)
    idx = 0
    while idx < n:
        at = bib.find("@", idx)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", bib[at:])
        if m is None:
            idx = at + 1
            continue
        etype = m.group(1).lower()
        key = m.group(2)
        pos = at + m.end()
        depth = 1
        start = pos
        while pos < n and depth > 0:
            ch = bib[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth != 0:
            failures.append(f"bib_unclosed_entry:{key}")
            break
        body = bib[start : pos - 1]
        fields: dict[str, str] = {}
        fpos = 0
        blen = len(body)
        while fpos < blen:
            fm = re.match(r"[\s,]*([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*", body[fpos:])
            if fm is None:
                break
            fname = fm.group(1).lower()
            fpos += fm.end()
            if fpos >= blen:
                break
            if body[fpos] == "{":
                fdepth = 1
                vstart = fpos + 1
                fpos += 1
                while fpos < blen and fdepth > 0:
                    if body[fpos] == "{":
                        fdepth += 1
                    elif body[fpos] == "}":
                        fdepth -= 1
                    fpos += 1
                val = body[vstart : fpos - 1].strip()
            elif body[fpos] == '"':
                vstart = fpos + 1
                fpos += 1
                while fpos < blen:
                    if body[fpos] == '"' and body[fpos - 1] != "\\":
                        break
                    fpos += 1
                val = body[vstart:fpos].strip()
                fpos += 1
            else:
                vstart = fpos
                while fpos < blen and body[fpos] not in ",\n\r}":
                    fpos += 1
                val = body[vstart:fpos].strip()
            fields[fname] = val
        entries.append((etype, key, fields))
        idx = pos
    return entries


def _check_abstract_caps(tex: str, md_txt: str | None, failures: list[str]) -> dict[str, int]:
    out: dict[str, int] = {"abstract_tex_chars": 0, "abstract_md_chars": 0}
    m_tex = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    if m_tex is None:
        failures.append("missing_tex_abstract:main.tex")
    else:
        abs_tex = m_tex.group(1).strip()
        out["abstract_tex_chars"] = len(abs_tex)
        if len(abs_tex) > ARXIV_ABSTRACT_MAX_CHARS:
            failures.append(
                f"tex_abstract_too_long:{len(abs_tex)}>{ARXIV_ABSTRACT_MAX_CHARS}"
            )
    if md_txt is not None:
        m_md = re.search(r"^##\s+Abstract\s*\n(.*?)(?:\n---|\n##\s+)", md_txt, flags=re.M | re.S)
        if m_md is None:
            failures.append("missing_md_abstract:PAPER_DRAFT.md")
        else:
            abs_md = m_md.group(1).strip()
            out["abstract_md_chars"] = len(abs_md)
            if len(abs_md) > ARXIV_ABSTRACT_MAX_CHARS:
                failures.append(
                    f"md_abstract_too_long:{len(abs_md)}>{ARXIV_ABSTRACT_MAX_CHARS}"
                )
    return out


def _check_latex_and_bib(
    tex: str, bib: str, md_txt: str | None, failures: list[str]
) -> dict[str, int]:
    if "`" in tex:
        failures.append("tex_raw_backtick:main.tex")

    for i, ln in enumerate(tex.splitlines(), 1):
        for m in re.finditer(r"\\texttt\{([^}]*)\}", ln):
            if re.search(r"(?<!\\)#", m.group(1)):
                failures.append(f"tex_unescaped_hash:main.tex:L{i}:{m.group(0)}")

    # Environment balance & nesting check
    env_stack: list[tuple[str, int]] = []
    for i, ln in enumerate(tex.splitlines(), 1):
        stripped = re.sub(r"(?<!\\)%.*$", "", ln)
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", stripped):
            kind, name = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((name, i))
            else:
                if not env_stack:
                    failures.append(f"tex_extra_end:main.tex:L{i}:{name}")
                elif env_stack[-1][0] != name:
                    top_name, top_line = env_stack.pop()
                    failures.append(
                        f"tex_env_mismatch:main.tex:L{i}:expected_{top_name}_from_L{top_line}_got_{name}"
                    )
                else:
                    env_stack.pop()
    for name, line_no in env_stack:
        failures.append(f"tex_unclosed_env:main.tex:L{line_no}:{name}")

    # Citations vs BibTeX keys & entry completeness
    entries = _parse_bib_entries(bib, failures)
    bib_keys_list = [key for _, key, _ in entries]
    if len(bib_keys_list) != len(set(bib_keys_list)):
        failures.append("bib_duplicate_keys:references.bib")
    bib_keys = set(bib_keys_list)

    complete_entries = 0
    for etype, key, fields in entries:
        ok = True
        title = fields.get("title", "").strip()
        author = fields.get("author", fields.get("editor", "")).strip()
        year = fields.get("year", "").strip()
        if not title:
            failures.append(f"bib_missing_title:{key}")
            ok = False
        if not author:
            failures.append(f"bib_missing_author:{key}")
            ok = False
        elif RX_BIB_PLACEHOLDER_AUTHOR.search(author) is not None:
            failures.append(f"bib_placeholder_author:{key}:{author}")
            ok = False
        if not year:
            failures.append(f"bib_missing_year:{key}")
            ok = False
        if etype == "article" and not fields.get("journal", "").strip():
            failures.append(f"bib_missing_journal:{key}")
            ok = False
        if etype == "inproceedings" and not fields.get("booktitle", "").strip():
            failures.append(f"bib_missing_booktitle:{key}")
            ok = False
        if ok:
            complete_entries += 1

    cite_keys: set[str] = set()
    cite_tokens = 0
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cite_tokens += 1
                cite_keys.add(ks)

    missing_cites = sorted(cite_keys - bib_keys)
    unused_bib = sorted(bib_keys - cite_keys)
    for k in missing_cites:
        failures.append(f"missing_cite_key:{k}")
    for k in unused_bib:
        failures.append(f"unused_bib_key:{k}")

    # Labels vs Refs
    label_list = re.findall(r"\\label\{([^}]+)\}", tex)
    if len(label_list) != len(set(label_list)):
        failures.append("tex_duplicate_labels:main.tex")
    labels = set(label_list)
    refs = re.findall(r"\\(?:eq|page|auto|name|c|C)?ref\{([^}]+)\}", tex)
    for r in sorted(set(refs) - labels):
        failures.append(f"missing_ref_label:{r}")

    abs_stats = _check_abstract_caps(tex, md_txt, failures)

    return {
        "abstract_md_chars": abs_stats["abstract_md_chars"],
        "abstract_tex_chars": abs_stats["abstract_tex_chars"],
        "bib_complete_entries": complete_entries,
        "bib_keys": len(bib_keys),
        "cite_tokens": cite_tokens,
        "unique_cites": len(cite_keys),
        "labels": len(labels),
        "refs": len(refs),
    }


def _check_workflow(failures: list[str]) -> bool:
    wf = PAPER_DIR.parent.parent / WORKFLOW_REL
    if not wf.is_file():
        return False
    txt = _check_text_hygiene(WORKFLOW_REL, wf.read_bytes(), failures)
    if txt is None:
        return True
    for i, ln in enumerate(txt.splitlines(), 1):
        m = re.match(r"^\s*-?\s*uses:\s*([^\s#]+)", ln)
        if m is not None:
            ref = m.group(1)
            if RX_SHA_PIN.search(ref) is None:
                failures.append(f"workflow_unpinned_action:{WORKFLOW_REL}:L{i}:{ref}")
    return True


def _check_sha256sums(failures: list[str]) -> int:
    manifest = PAPER_DIR / "SHA256SUMS"
    if not manifest.is_file():
        failures.append("missing_manifest:SHA256SUMS")
        return 0
    lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen: dict[str, str] = {}
    for ln in lines:
        parts = ln.split()
        if len(parts) != 2:
            failures.append(f"malformed_sha256_line:{ln}")
            continue
        digest, fname = parts[0], parts[1]
        if fname in seen:
            failures.append(f"duplicate_sha256_entry:{fname}")
        seen[fname] = digest
        target = PAPER_DIR / fname
        if not target.is_file():
            failures.append(f"sha256_missing_file:{fname}")
        else:
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != digest:
                failures.append(f"sha256_mismatch:{fname}")
    for req in SOURCE_FILES:
        if req not in seen:
            failures.append(f"sha256_uncovered_file:{req}")
    return len(seen)


def _check_compile_logs(
    log_path: str | None,
    blg_path: str | None,
    max_overfull_pt: float,
    failures: list[str],
) -> dict[str, float | int]:
    log_stats: dict[str, float | int] = {
        "max_overfull_pt": 0.0,
        "overfull_count": 0,
        "overfull_ge_limit_count": 0,
    }
    if log_path is not None:
        lp = Path(log_path)
        if not lp.is_file():
            failures.append(f"missing_log:{log_path}")
        else:
            log_txt = lp.read_text(encoding="utf-8", errors="replace")
            bad_patterns = (
                ("latex_undefined_control_seq", r"Undefined control sequence"),
                ("latex_undefined_ref", r"LaTeX Warning: Reference .* undefined"),
                ("latex_undefined_cite", r"LaTeX Warning: Citation .* undefined"),
                ("latex_there_were_undef_refs", r"There were undefined references"),
                ("latex_there_were_undef_cites", r"There were undefined citations"),
                ("latex_rerun_needed", r"Rerun to get cross-references right"),
                ("latex_hyperref_pdfstring", r"Token not allowed in a PDF string"),
                ("latex_fatal_error", r"Fatal error occurred|Emergency stop"),
            )
            for tag, pat in bad_patterns:
                m = re.search(pat, log_txt)
                if m is not None:
                    failures.append(f"{tag}:{m.group(0)}")

            max_pt = 0.0
            over_count = 0
            ge_count = 0
            for ln in log_txt.splitlines():
                mo = RX_OVERFULL_HBOX.search(ln)
                if mo is not None:
                    pt = float(mo.group(1))
                    over_count += 1
                    if pt > max_pt:
                        max_pt = pt
                    if pt >= max_overfull_pt:
                        ge_count += 1
                        failures.append(f"latex_overfull_hbox:{pt:.2f}pt:{ln.strip()[:100]}")
            log_stats["max_overfull_pt"] = round(max_pt, 5)
            log_stats["overfull_count"] = over_count
            log_stats["overfull_ge_limit_count"] = ge_count

    if blg_path is not None:
        bp = Path(blg_path)
        if not bp.is_file():
            failures.append(f"missing_blg:{blg_path}")
        else:
            blg_txt = bp.read_text(encoding="utf-8", errors="replace")
            for ln in blg_txt.splitlines():
                if ln.startswith("Warning--") or "error message" in ln.lower():
                    failures.append(f"bibtex_issue:{ln.strip()}")
    return log_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify sleep-consolidation manuscript package.")
    parser.add_argument("--check-sha", action="store_true", help="Verify SHA256SUMS manifest.")
    parser.add_argument("--check-log", default=None, help="Verify pdflatex/tectonic .log file.")
    parser.add_argument("--check-blg", default=None, help="Verify bibtex .blg file.")
    parser.add_argument(
        "--max-overfull-pt",
        type=float,
        default=15.0,
        help="Fail when any Overfull \\hbox warning is >= this threshold in pt (default: 15.0).",
    )
    args = parser.parse_args(argv)

    failures: list[str] = []
    texts: dict[str, str] = {}
    for rel in SOURCE_FILES:
        fp = PAPER_DIR / rel
        if not fp.is_file():
            failures.append(f"missing_file:{rel}")
            continue
        txt = _check_text_hygiene(rel, fp.read_bytes(), failures)
        if txt is not None:
            texts[rel] = txt

    workflow_checked = _check_workflow(failures)

    stats: dict[str, int] = {}
    if "main.tex" in texts and "references.bib" in texts:
        stats = _check_latex_and_bib(
            texts["main.tex"],
            texts["references.bib"],
            texts.get("PAPER_DRAFT.md"),
            failures,
        )

    sha_count = 0
    if args.check_sha:
        sha_count = _check_sha256sums(failures)

    log_stats = _check_compile_logs(args.check_log, args.check_blg, args.max_overfull_pt, failures)

    report = {
        "files_checked": len(SOURCE_FILES),
        "workflow_checked": workflow_checked,
        "sha256_checked": sha_count,
        "latex_stats": stats,
        "log_stats": log_stats,
        "failures": failures,
        "status": "PASS" if len(failures) == 0 else "FAIL",
    }
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
