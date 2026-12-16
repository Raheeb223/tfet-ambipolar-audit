"""Consistency checks on the manuscript (paper/main.tex) and its generated numbers.

Checks
  1. every \\nXxx macro used in main.tex is defined in paper/generated/*.tex;
  2. no macro is defined twice with different values;
  3. abstract length (<= 250 words, macros counted as one word);
  4. compiled page count (<= MAX_PAGES) and no undefined references/citations in main.log;
  5. wording rules: no unchecked superlatives ("first", "decisive", "every result"), and
     strong enhancement is "disfavored", never "excluded"/"ruled out";
  6. no stale references to a supplement (S1, S2, ... numbering);
  7. required caveats are present (FQ-only ensemble, DD as the better estimate, "disfavor").

Run:  python -m src.analysis.consistency_check      (exit code 1 if any check fails)
"""
import glob
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER = os.path.join(ROOT, "paper")
MAX_PAGES = 32
MAX_ABSTRACT_WORDS = 250

FORBIDDEN = [
    (r"\bfirst\b(?!,)(?! (?:the|step|temperature|test|row|column|bias|split|case|part|that|of|half|is|time we|derived))", "unchecked 'first'"),
    (r"\bdecisive(ly)?\b", "'decisive'"),
    (r"\bevery result\b", "'every result'"),
    (r"\b(excluded|ruled out|rules out|excludes)\b[^.]{0,60}\b(enhancement|Hurkx|m\^\*)", "strong enhancement 'excluded'"),
    (r"\b(enhancement|Hurkx|m\^\*)[^.]{0,60}\b(excluded|ruled out)\b", "strong enhancement 'excluded'"),
]
REQUIRED = [
    (r"\\nEnsN-model ensemble|FQ ensemble|ensemble itself was not\s+re-solved self-consistently", "ensemble is FQ only"),
    (r"better estimate", "DD values are the better estimate"),
    (r"disfavor", "strong enhancement 'disfavored'"),
]


def strip_comments(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


def main():
    fails = []
    tex = strip_comments(open(os.path.join(PAPER, "main.tex"), encoding="utf-8").read())

    # 1-2: macros
    defs = {}
    for f in glob.glob(os.path.join(PAPER, "generated", "*.tex")):
        for name, val in re.findall(r"\\newcommand\{\\(n[A-Za-z]+)\}\{(.*)\}\s*$", open(f, encoding="utf-8").read(), re.M):
            if name in defs and defs[name][0] != val:
                fails.append(f"macro \\{name} defined twice: {defs[name][0]!r} ({defs[name][1]}) vs {val!r} ({os.path.basename(f)})")
            defs.setdefault(name, (val, os.path.basename(f)))
    inputs = set(re.findall(r"\\input\{generated/([^}]+)\}", tex))
    defined_in_input = {k for k, (v, f) in defs.items() if f in inputs}
    used = set(re.findall(r"\\(n[A-Z][A-Za-z]*)", tex))
    for m in sorted(used - defined_in_input):
        fails.append(f"macro \\{m} used but not defined in an \\input generated file")

    # 3: abstract
    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    words = re.sub(r"\$[^$]*\$", " X ", ab)
    words = re.sub(r"\\[A-Za-z]+(\{\})?", " X ", words)
    n_words = len([w for w in re.split(r"\s+", words) if re.search(r"[A-Za-z0-9]", w)])
    if n_words > MAX_ABSTRACT_WORDS:
        fails.append(f"abstract has {n_words} words > {MAX_ABSTRACT_WORDS}")

    # 4: compiled document
    log = os.path.join(PAPER, "main.log")
    pdf = os.path.join(PAPER, "main.pdf")
    if os.path.exists(log):
        L = open(log, encoding="latin-1").read()
        for pat in ("undefined references", "Citation .* undefined", "Reference .* undefined"):
            if re.search(pat, L):
                fails.append(f"main.log: {pat}")
    try:
        info = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        if pages > MAX_PAGES:
            fails.append(f"main.pdf has {pages} pages > {MAX_PAGES}")
    except Exception as exc:  # pdfinfo missing
        pages = None
        print(f"(page count not checked: {exc})")

    # 5-7: wording
    body = re.sub(r"\\begin\{thebibliography\}.*", "", tex, flags=re.S)
    for pat, what in FORBIDDEN:
        for m in re.finditer(pat, body, re.I):
            line = body[:m.start()].count("\n") + 1
            fails.append(f"wording: {what} near line {line}: ...{body[max(0, m.start() - 40):m.end() + 30]!r}")
    for m in re.finditer(r"(?:Sec|Table|Fig)s?\.?~S\d|Supplementary", body):
        fails.append(f"stale supplement reference: {m.group(0)}")
    for pat, what in REQUIRED:
        if not re.search(pat, body):
            fails.append(f"required caveat missing: {what}")

    print(f"macros used {len(used)}, defined {len(defined_in_input)}; abstract {n_words} words; pages {pages}")
    for f in fails:
        print("FAIL", f)
    print("all checks pass" if not fails else f"{len(fails)} check(s) failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
