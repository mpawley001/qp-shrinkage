"""Publication readiness report — imported by status.py."""

PAPER1_CORE = ["PAVA-LOO", "GapPAVA-LOO", "GapHybrid", "Tyler-LW"]
PAPER1_SUPP = ["Mono(PCA+LOO)", "Hybrid(NLW+LOO)", "Rerank"]
PAPER2_EST = ["MP-Weighted-PAVA", "MP-Bulk-Pooling", "StabPAVA-LOO", "StabGapPAVA-LOO"]


def _estimators_in_json(data, pops):
    ests = set()
    for pop in pops:
        pf = data.get(pop, {}).get("prial_fr", {})
        for c, row in pf.items():
            ests.update(row.keys())
    return ests


def _min_reps(data, est_list, pops):
    out = {}
    for est in est_list:
        reps = []
        for pop in pops:
            popd = data.get(pop, {})
            ns = popd.get("n_success_fr", {})
            nr = popd.get("n_reps", {})
            for c_str in nr.keys():
                ns_cell = ns.get(c_str, {})
                if isinstance(ns_cell, dict) and est in ns_cell:
                    v = ns_cell[est]
                    if isinstance(v, (int, float)):
                        reps.append(int(v))
                elif isinstance(nr.get(c_str), (int, float)):
                    pf = popd.get("prial_fr", {}).get(c_str, {})
                    if est in pf:
                        reps.append(int(nr[c_str]))
        if reps:
            out[est] = min(reps)
    return out


def _fmt_reps(est_list, mr):
    return ", ".join("%s=%s" % (e, mr.get(e, "?")) for e in est_list)


def report(load_json, DATA, ROOT, BENCH, POPS, mtime, WARN):
    print("PUBLICATION READINESS")
    print()

    # --- Paper 1 ---
    print("  Paper 1 (JMLR) -- method, four distributions, robustness")
    p1_eig = {"gaussian": "eigenspectrum_gaussian.json",
              "t5": "eigenspectrum_t5.json",
              "contam": "eigenspectrum_contam.json"}
    for dist, bench_f in BENCH.items():
        bd, bnote = load_json(DATA / bench_f)
        eig_f = p1_eig.get(dist, "")
        if eig_f:
            _, enote = load_json(DATA / eig_f)
        else:
            enote = "N/A"
        if bd is None:
            print("    %-8s  bench=%-14s eigenspec=%s" % (dist, bnote, enote))
            continue
        ests_found = _estimators_in_json(bd, POPS)
        missing = [e for e in PAPER1_CORE if e not in ests_found]
        mr = _min_reps(bd, PAPER1_CORE, POPS)
        rep_str = _fmt_reps(PAPER1_CORE, mr)
        tag = "  MISSING: " + ", ".join(missing) if missing else ""
        print("    %-8s  bench=%-14s eigenspec=%-8s min_reps: %s%s"
              % (dist, bnote, enote, rep_str, tag))

    p1_qmd = ROOT / "paper" / "paper.qmd"
    print("    draft: %s" % mtime(p1_qmd))
    print()

    # --- Paper 2 ---
    print("  Paper 2 -- spectral reliability, heteroskedastic isotonic, portfolio app")
    for dist, bench_f in BENCH.items():
        bd, bnote = load_json(DATA / bench_f)
        if bd is None:
            print("    %-8s  bench=%s" % (dist, bnote))
            continue
        ests_found = _estimators_in_json(bd, POPS)
        present = [e for e in PAPER2_EST if e in ests_found]
        missing = [e for e in PAPER2_EST if e not in ests_found]
        if present:
            mr = _min_reps(bd, present, POPS)
            rep_str = _fmt_reps(present, mr)
            tag = "  MISSING: " + ", ".join(missing) if missing else ""
            print("    %-8s  found: %s%s" % (dist, rep_str, tag))
        else:
            print("    %-8s  no Paper 2 estimators in benchmark yet" % dist)

    p2_hits = list(ROOT.glob("paper2*")) + list(ROOT.glob("paper_spectral*"))
    if p2_hits:
        print("    draft: %s (%s)" % (p2_hits[0].name, mtime(p2_hits[0])))
    else:
        print("    draft: NOT STARTED")
    print()

    # --- Conference ---
    print("  Conference -- compact robustness result (subset of Paper 1 empirics)")
    conf_hits = list(ROOT.glob("conference*"))
    if conf_hits:
        print("    draft: %s (%s)" % (conf_hits[0].name, mtime(conf_hits[0])))
    else:
        print("    draft: NOT STARTED")
    print()
