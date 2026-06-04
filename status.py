#!/usr/bin/env python3
"""
status.py - ground-truth status for the QP Shrinkage project.

    python status.py            # report current state (read-only)
    python status.py --repair   # repair truncated benchmark JSONs (backs up originals first)

Prints what is TRUE FROM THE FILES, so you never have to trust a handoff
note or chat summary for volatile facts: rep counts, which tutorial is live,
whether a render is stale, and whether any data file is corrupted.

Stdlib only (except pub_readiness.py for publication tracking).
Paths are resolved relative to this file, so it works from
anywhere as long as it sits in the project root.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "paper" / "data"

CANONICAL_QMD = "QP_Shrinkage_Tutorialv3.qmd"

BENCH = {
    "gaussian": "benchmark_v2_full.json",
    "t5": "benchmark_v2_t5.json",
    "t3": "benchmark_v2_t3.json",
    "contam": "benchmark_v2_contam.json",
}
EIG = {
    "gaussian": "eigenspectrum_gaussian.json",
    "t5": "eigenspectrum_t5.json",
    "t3": "eigenspectrum_t3.json",
    "contam": "eigenspectrum_contam.json",
}
POPS = ["BS", "AR1", "Linear", "Factor", "Smooth"]
KEY_EST = ["NLW (2020)", "PAVA-LOO", "GapPAVA-LOO"]

# Lean per-distribution benchmark files (parallel workflow)
LEAN_QMD = {
    "gaussian": "benchmark_gaussian.qmd",
    "t5": "benchmark_t5.qmd",
    "t3": "benchmark_t3.qmd",
    "contam": "benchmark_contam.qmd",
}
LEAN_SETUP = "benchmark_setup.R"
LEAN_BAT = "run_benchmarks.bat"

# Targeted higher-dimension runs (Paper 1 item 2)
HI_DIM_BENCH = {}
for pdim in [100, 200]:
    for dist, base in BENCH.items():
        stem = base.replace(".json", "")
        HI_DIM_BENCH[(dist, pdim)] = "%s_p%d.json" % (stem, pdim)

WARN = []


def mtime(p):
    if not p.exists():
        return "-"
    return datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def _safe_points(s):
    pts = []
    stack = []
    in_str = esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            pts.append((i + 1, list(stack)))
    return pts


def load_json(path):
    if not path.exists():
        return None, "MISSING"
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        return json.loads(raw), "valid"
    except Exception:
        for idx, stk in reversed(_safe_points(raw)):
            cand = raw[:idx].rstrip().rstrip(",") + "".join(reversed(stk))
            try:
                d = json.loads(cand)
                return d, "TRUNCATED (salvaged %d/%d bytes)" % (idx, len(raw))
            except Exception:
                continue
        return None, "UNPARSEABLE"


def rep_span(cell):
    nr = cell.get("n_reps", {})
    vals = [v for v in nr.values() if isinstance(v, (int, float))]
    if not vals:
        return None
    return min(vals), max(vals), (min(vals) == max(vals))


def report_benchmarks():
    print("BENCHMARK DATA  (paper/data/ - canonical)")
    for dist, fname in BENCH.items():
        p = DATA / fname
        d, note = load_json(p)
        if d is None:
            print("  [!] %-26s %s" % (fname, note))
            WARN.append("%s: %s" % (fname, note))
            continue
        pops = [k for k in d.keys()]
        spans = [rep_span(d[pop]) for pop in pops if isinstance(d.get(pop), dict)]
        spans = [s for s in spans if s]
        lo = min(s[0] for s in spans) if spans else 0
        hi = max(s[1] for s in spans) if spans else 0
        uniform = all(s[2] for s in spans) and lo == hi
        nest = len(d[pops[0]].get("prial_fr", {}).get("0.1", {})) if pops else 0
        reps = str(lo) if uniform else "%d-%d  (UNEVEN)" % (lo, hi)
        tag = "" if note == "valid" else "  <-- %s" % note
        print("  %-26s %d pops  reps/cell=%-18s %d est%s" % (fname, len(pops), reps, nest, tag))
        if note != "valid":
            WARN.append("%s: %s - run: python status.py --repair" % (fname, note))
        if not uniform and note == "valid":
            WARN.append("%s: rep counts uneven across cells (%d-%d)" % (fname, lo, hi))
    print()


def report_eigenspectrum():
    print("EIGENSPECTRUM DATA  (PEE figure inputs)")
    for dist, fname in EIG.items():
        p = DATA / fname
        d, note = load_json(p)
        if d is None:
            print("  [!] %-30s %s" % (fname, note))
            continue
        cfg = d.get("config", {})
        cvals = cfg.get("c_values", "?")
        nreps = cfg.get("n_reps", "?")
        sp = d.get("spectra", {})
        npops = len(next(iter(sp.values()), {})) if sp else 0
        print("  %-30s c=%s  %d pops  %s reps" % (fname, cvals, npops, nreps))
    print()


def report_lean_files():
    print("PARALLEL BENCHMARK FILES  (paper/)")
    paper = ROOT / "paper"
    setup = paper / LEAN_SETUP
    bat = paper / LEAN_BAT
    print("  %-30s %s" % (LEAN_SETUP, mtime(setup) if setup.exists() else "MISSING"))
    print("  %-30s %s" % (LEAN_BAT, mtime(bat) if bat.exists() else "MISSING"))
    for dist, fname in LEAN_QMD.items():
        qf = paper / fname
        if qf.exists():
            print("  %-30s %s" % (fname, mtime(qf)))
        else:
            print("  [!] %-28s MISSING" % fname)
            WARN.append("lean benchmark file %s missing" % fname)
    print("  (run via: cd paper && run_benchmarks.bat)")
    print()


def report_headline():
    print("HEADLINE  (grand-mean Frobenius PRIAL %%, over pops x c)")
    for dist, fname in BENCH.items():
        d, note = load_json(DATA / fname)
        if d is None:
            continue
        line = []
        for est in KEY_EST:
            vals = []
            for pop in POPS:
                pf = d.get(pop, {}).get("prial_fr", {})
                for c, row in pf.items():
                    v = row.get(est)
                    if isinstance(v, (int, float)):
                        vals.append(v)
            m = sum(vals) / len(vals) if vals else float("nan")
            line.append("%s=%5.1f" % (est, m))
        print("  %-9s %s" % (dist, "  ".join(line)))
    print("  (NLW collapses under t5/contam; PAVA family holds - see tutorial S10.6-10.8)")
    print()


def report_tutorial():
    print("TUTORIAL / RENDER")
    can = ROOT / CANONICAL_QMD
    pdf = ROOT / (CANONICAL_QMD[:-4] + ".pdf")
    qm, pm = mtime(can), mtime(pdf)
    stale = ""
    if can.exists() and pdf.exists() and can.stat().st_mtime > pdf.stat().st_mtime:
        stale = "  <-- PDF STALE (qmd newer than pdf; re-render)"
        WARN.append("canonical tutorial PDF is older than the .qmd - re-render")
    print("  canonical: %s   qmd %s   pdf %s%s" % (CANONICAL_QMD, qm, pm, stale))
    others = sorted(
        {q.name for q in ROOT.glob("*Tutorial*.qmd") if q.name != CANONICAL_QMD}
    )
    if others:
        print("  superseded qmds (consider archiving): %s" % ", ".join(others))
    print("  reminder: delete paper/.quarto/_freeze/ if a re-render serves stale chunk output")
    print()


def report_backups_and_strays():
    print("BACKUPS / STRAYS")
    baks = (sorted(DATA.glob("*.bak"))
            + sorted(DATA.glob("*.truncated-*"))
            + sorted(DATA.glob("*.nan_backup")))
    print("  recovery copies in paper/data/: %d" % len(baks))
    strays = sorted(p.name for p in ROOT.glob("benchmark_*.json"))
    if strays:
        print("  [!] stray benchmark JSONs at project root (NOT canonical): %s"
              % ", ".join(strays))
        WARN.append("stray benchmark_*.json at root - canonical data is in paper/data/")
    print()


def report_paper1_actions():
    print("PAPER 1 PRE-SUBMISSION ACTIONS")
    # 1. Robust baseline
    has_tyler = False
    for dist, fname in BENCH.items():
        d, note = load_json(DATA / fname)
        if d is None:
            continue
        for pop in POPS:
            pf = d.get(pop, {}).get("prial_fr", {})
            for c_str, row in pf.items():
                if "Tyler-LW" in row or "Tyler--LW" in row:
                    has_tyler = True
                    break
    if has_tyler:
        print("  [ok] Tyler-LW baseline: found in benchmark data")
    else:
        print("  [!!] Tyler-LW baseline: NOT in benchmark data (required)")
        WARN.append("Paper 1: robust baseline (Tyler-LW) not yet in benchmark")

    # 2. Higher dimensions (targeted: BS+AR1, gaussian+t5, p=100/200)
    print("  Higher-dim benchmarks (targeted: BS+AR1, gaussian+t5):")
    for (dist, pdim), fname in sorted(HI_DIM_BENCH.items()):
        if dist not in ("gaussian", "t5"):
            continue  # only check targeted distributions
        fp = DATA / fname
        if fp.exists():
            d2, note2 = load_json(fp)
            if d2 is not None:
                pops_found = [k for k in d2.keys() if k in ("BS", "AR1")]
                print("    [ok] p=%-3d %-9s %s  pops=%s (%s)" % (pdim, dist, fname, pops_found, note2))
            else:
                print("    [!]  p=%-3d %-9s %s (%s)" % (pdim, dist, fname, note2))
        else:
            print("    [!!] p=%-3d %-9s NOT RUN" % (pdim, dist))
            WARN.append("Paper 1: p=%d %s benchmark not yet run" % (pdim, dist))

    # 3. Constraint ablation — DROPPED (unnecessary per reviewer feedback)
    print()



def report_warnings():
    if "onedrive" in str(ROOT).lower():
        WARN.append(
            "project lives under OneDrive - pause sync or write live data to a "
            "non-synced dir during multi-hour runs (sync can truncate files)")
    print("WARNINGS / ACTIONS" if WARN else "WARNINGS / ACTIONS: none")
    for w in WARN:
        print("  - %s" % w)


def do_repair():
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    any_done = False
    for fname in BENCH.values():
        p = DATA / fname
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        try:
            json.loads(raw)
            continue
        except Exception:
            pass
        d, note = load_json(p)
        if d is None:
            print("  [!] %s: %s - could not salvage" % (fname, note))
            continue
        bak = p.with_suffix(p.suffix + ".truncated-%s" % stamp)
        bak.write_text(raw, encoding="utf-8")
        p.write_text(json.dumps(d), encoding="utf-8")
        print("  repaired %s  (%s)  original -> %s" % (fname, note, bak.name))
        any_done = True
    if not any_done:
        print("  nothing to repair - all benchmark JSONs already parse.")


def main():
    if "--repair" in sys.argv:
        print("QP Shrinkage - repair  (%s)\n"
              % datetime.now().strftime("%Y-%m-%d %H:%M"))
        do_repair()
        return
    print("QP Shrinkage - status  (%s)"
          % datetime.now().strftime("%Y-%m-%d %H:%M"))
    print("root: %s\n" % ROOT)
    report_benchmarks()
    report_lean_files()
    report_eigenspectrum()
    report_headline()
    try:
        import pub_readiness
        pub_readiness.report(load_json, DATA, ROOT, BENCH, POPS, mtime, WARN)
    except ImportError:
        print("PUBLICATION READINESS: pub_readiness.py not found, skipping\n")
    report_paper1_actions()
    report_tutorial()
    report_backups_and_strays()
    report_warnings()


if __name__ == "__main__":
    main()
