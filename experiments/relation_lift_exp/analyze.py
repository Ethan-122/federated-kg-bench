import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description="打印关系增益实验的表格与同配性诊断")
    ap.add_argument("--result", default=os.path.join(HERE, "logs", "result.json"),
                    help="run_experiment.py 输出的 result.json")
    ap.add_argument("--data", required=True, help="DGraphFin dgraph.npz 路径")
    args = ap.parse_args()

    r = json.load(open(args.result, encoding="utf-8"))

    print("== meta ==")
    for k, v in r["meta"].items():
        print(f"{k}: {v}")

    print("\n== arms (pooled) ==")
    print(f"{'arm':24s} {'AUROC':>8s} {'AP':>8s} {'pos':>6s} {'n':>8s} {'iter':>5s}")
    for name, ev in r["arms"].items():
        print(f"{name:24s} {ev['auroc']:8.4f} {ev['ap']:8.4f} {ev['pos']:6d} {ev['n']:8d} {ev.get('n_iter','-'):>5}")

    print("\n== per-period Lift@k ==")
    print(f"{'arm':24s} {'period':>6s} {'n':>7s} {'pos':>5s} {'base':>7s} | " + " | ".join([f"Lift@{k:>2s} P@{k:>2s}" for k in ("1%", "5%", "10%")]))
    for name, ev in r["arms"].items():
        for p in ev["periods"]:
            cells = []
            for k in ("1%", "5%", "10%"):
                d = p["lifts"][k]
                cells.append(f"{d['lift']:6.2f} {d['precision']:.4f}")
            print(f"{name:24s} {p['period']:>6d} {p['n']:7d} {p['pos']:5d} {p['base_rate']:7.4f} | " + " | ".join(cells))

    print("\n== deltas vs A ==")
    a = r["arms"]["A_features_only"]
    for name in ("B_plus_relations", "C_shuffled_relations", "D_leak_labels", "D_hist_labels"):
        e = r["arms"][name]
        print(f"{name}: dAUROC={e['auroc']-a['auroc']:+.4f} dAP={e['ap']-a['ap']:+.4f}")
    b = r["arms"]["B_plus_relations"]; c = r["arms"]["C_shuffled_relations"]
    print(f"B-C: dAUROC={b['auroc']-c['auroc']:+.4f} dAP={b['ap']-c['ap']:+.4f}")
    print(f"identical D_hist vs D_leak: {r['arms']['D_hist_labels']['auroc'] == r['arms']['D_leak_labels']['auroc']}")

    # ---- graph diagnostics ----
    d = np.load(args.data, allow_pickle=True)
    y = d["y"]; ei = d["edge_index"]; et = d["edge_type"]; ts = d["edge_timestamp"]
    lab = (y == 0) | (y == 1)
    src, dst = ei[:, 0], ei[:, 1]
    both = lab[src] & lab[dst]
    same = (y[src] == y[dst]) & both
    print(f"\nlabeled-labeled edges: {int(both.sum())} / {ei.shape[0]}")
    print(f"homophily (same label) = {same.sum()/max(both.sum(),1):.4f}")
    print("pos rate among labeled =", round(float((y == 1).sum() / lab.sum()), 4))
    print("\nper-type: edges / labeled-labeled / homophily")
    for k in range(1, 12):
        m = et == k
        b2 = both & m
        if b2.sum() == 0:
            print(f"  type{k:2d}: {int(m.sum()):8d}  0")
            continue
        print(f"  type{k:2d}: {int(m.sum()):8d}  {int(b2.sum()):8d}  {float((same & m).sum()/b2.sum()):.4f}")

    deg = np.bincount(np.concatenate([src, dst]), minlength=y.size)
    print("\ndegree: mean=%.2f median=%d p99=%d max=%d zeros=%d" % (
        deg.mean(), np.median(deg), np.percentile(deg, 99), deg.max(), int((deg == 0).sum())))


if __name__ == "__main__":
    main()
