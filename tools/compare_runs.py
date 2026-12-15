#!/usr/bin/env python3
"""Compares two run files: result, partial sums by part of the program, counters.

    python3 tools/compare_runs.py A.json B.json [--sums-only]

Both files may be from version 1.1 (format "pi-parity-run-1") or from version 1.0 (format "pphyb-run-2", Italian
keys): they are read into the same structure first.

What must be equal:
  - x, the result (T mod 4, T_odd mod 2^bits, parity of pi(x)), zero block errors on both sides;
  - the partial sums. The parts that do not involve M (CPU walk, GPU kernels, CPU parts, D_odd(U)) are computed
    exactly mod 2^64 by any run and are compared on all 32 bits written to the file; the parts that involve M
    (tail, M'(z), T_odd) are compared mod 2^bits, bits = the smaller M_bits of the two runs (8 or 32). If the two
    runs have different d*, the parts that depend on the cut are compared by their sum;
  - if both runs have the same d* and the same parameters: the counters (GPU blocks and terms per kernel, walked d,
    walk steps, CPU-part d, sweep requests, tau values).
With different d* the walk/GPU split differs, so only the sum of the parts that depend on it is compared.
Exit status 0 if identical, 1 otherwise.
"""
import json
import sys

PARTS = ["cpu_walk", "gpu_k32", "gpu_k64", "gpu_pdiv32", "gpu_pdiv64", "cpu_parts", "tail", "D_odd_U", "M_odd_z",
         "T_odd"]
CUT_DEPENDENT = ["cpu_walk", "gpu_k64", "gpu_pdiv64", "cpu_parts"]  # their sum does not depend on d*
INVOLVE_M = ["tail", "M_odd_z", "T_odd"]  # meaningful mod 2^M_bits only
V10_PARTS = {"cammino_A": "cpu_walk", "gpu_k32": "gpu_k32", "gpu_k64": "gpu_k64", "gpu_pdiv32": "gpu_pdiv32",
             "gpu_pdiv64": "gpu_pdiv64", "parti_piccole_cpu": "cpu_parts", "coda": "tail", "D_odd_U": "D_odd_U",
             "Mprimo_z": "M_odd_z", "T_odd_u64": "T_odd"}
KERNELS = ["k32", "k64", "pdiv32", "pdiv64"]


def normalize(r):
    """Reads a run file of either version into one dictionary with English keys."""
    if r.get("format") == "pi-parity-run-1":
        p, res = r["parameters"], r["result"]
        return {
            "x": r["x"], "complete": r["complete"], "system": r.get("system", {}),
            "params": {"z": p["z"], "U": p["U"], "L2": p["L2"], "N0s": p["N0s"], "block_length": p["block_length"],
                       "M_bits": p["M_bits"], "dstar": p["dstar"], "ymax_walk": p["ymax_walk"]},
            "result": {"T_mod4": res["T_mod4"], "T_odd_mod": res["T_odd_mod"], "pi_parity": res["pi_parity"],
                       "block_errors": res["block_errors"]},
            "sums": dict(r["partial_sums_mod_2^32"]),
            "counters": {**{f"{k}_blocks": r["gpu"][k]["blocks"] for k in KERNELS},
                         **{f"{k}_terms": r["gpu"][k]["terms"] for k in KERNELS},
                         "walked_d": r["cpu_walk"]["d"], "walk_steps": r["cpu_walk"]["steps"],
                         "cpu_part_d": r["cpu_parts"]["d"], "requests": r["sweep"]["requests"],
                         "tau_values": r["sweep"]["tau_values"]},
            "seconds": r["times"]["total"],
        }
    if r.get("formato") == "pphyb-run-2":
        p, res = r["parametri"], r["risultato"]
        return {
            "x": r["x"], "complete": r["completo"], "system": r.get("sistema", {}),
            "params": {"z": p["z"], "U": p["U"], "L2": p["L2"], "N0s": p["N0s"], "block_length": p["L_blocco"],
                       "M_bits": p["M_bit"], "dstar": p["dstar"], "ymax_walk": p.get("ymax_walk", "")},
            "result": {"T_mod4": res["T_mod4"], "T_odd_mod": res["T_odd_mod"], "pi_parity": res["parita_pi"],
                       "block_errors": res["errori_blocco"]},
            "sums": {V10_PARTS[k]: v for k, v in r["somme_mod_2^32"].items()},
            "counters": {**{f"{k}_blocks": r["gpu"][k]["blocchi"] for k in KERNELS},
                         **{f"{k}_terms": r["gpu"][k]["termini"] for k in KERNELS},
                         "walked_d": r["cammino_cpu"]["d"], "walk_steps": r["cammino_cpu"]["passi"],
                         "cpu_part_d": r["parti_piccole_cpu"]["d"], "requests": r["spazzata"]["richieste"],
                         "tau_values": r["spazzata"]["valori_tau"]},
            "seconds": r["tempi"]["totale"],
        }
    raise SystemExit("unknown run-file format")


def compare(a, b, sums_only=False, out=print):
    ok = True
    bits = min(a["params"]["M_bits"], b["params"]["M_bits"])
    mask = (1 << bits) - 1
    same_cut = a["params"]["dstar"] == b["params"]["dstar"]
    out(f"x = {a['x']}" + ("" if a["x"] == b["x"] else f"  DIFFERENT from {b['x']}"))
    ok &= a["x"] == b["x"] and a["complete"] and b["complete"]
    differing = [k for k in a["params"] if a["params"][k] != b["params"][k]]
    out("parameters " + ("equal" if not differing else "differ: " + ", ".join(
        f"{k} {a['params'][k]}/{b['params'][k]}" for k in differing)))
    out(f"partial sums: M-dependent parts mod 2^{bits}, the others mod 2^32" + ("" if same_cut else
        f" (d* differs: {a['params']['dstar']}/{b['params']['dstar']}: the parts that depend on it are compared by their sum)"))
    out(f"{'part':12s} {'A':>12s} {'B':>12s}")
    full = (1 << 32) - 1
    for part in PARTS:
        if not same_cut and part in CUT_DEPENDENT:
            continue
        m = mask if part in INVOLVE_M else full
        x, y = a["sums"][part] & m, b["sums"][part] & m
        out(f"{part:12s} {x:>12} {y:>12} {'' if x == y else 'DIFFERENT'}")
        ok &= x == y
    if not same_cut:
        x = sum(a["sums"][p] for p in CUT_DEPENDENT) & full
        y = sum(b["sums"][p] for p in CUT_DEPENDENT) & full
        out(f"{'cut parts':12s} {x:>12} {y:>12} {'' if x == y else 'DIFFERENT'}")
        ok &= x == y
    ra, rb = a["result"], b["result"]
    result_same = (ra["T_mod4"] == rb["T_mod4"] and ra["pi_parity"] == rb["pi_parity"]
                   and (ra["T_odd_mod"] & mask) == (rb["T_odd_mod"] & mask))
    out(f"result {'equal' if result_same else 'DIFFERENT'}: T mod 4 {ra['T_mod4']}/{rb['T_mod4']}, T_odd mod 2^{bits} "
        f"{ra['T_odd_mod'] & mask}/{rb['T_odd_mod'] & mask}, parity {ra['pi_parity']}/{rb['pi_parity']}, "
        f"block errors {ra['block_errors']}/{rb['block_errors']}")
    ok &= result_same and ra["block_errors"] == 0 and rb["block_errors"] == 0
    if same_cut and not differing and not sums_only:
        bad = [k for k in a["counters"] if a["counters"][k] != b["counters"][k]]
        out("counters " + ("equal" if not bad else "differ: " + ", ".join(
            f"{k} {a['counters'][k]}/{b['counters'][k]}" for k in bad)))
        ok &= not bad
    out("IDENTICAL" if ok else "DIFFERENT")
    return ok


def main():
    args = [v for v in sys.argv[1:] if not v.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    a, b = (normalize(json.load(open(f, encoding="utf-8"))) for f in args)
    sys.exit(0 if compare(a, b, "--sums-only" in sys.argv) else 1)


if __name__ == "__main__":
    main()
