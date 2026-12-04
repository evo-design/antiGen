"""Print the RES line of bd_reg_run.py logs compactly (antiGen NOTES s226). args: log files."""
import sys, json
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith("RES"):
            r = json.loads(l[4:]); b = r["beta"]
            print(f"== {f}")
            print(f"  mu {r['mu']['mean']:.3f} [{r['mu']['ci'][0]:.3f}, {r['mu']['ci'][1]:.3f}]  nu {r['nu']['mean']:.3f} [{r['nu']['ci'][0]:.3f}, {r['nu']['ci'][1]:.3f}]  "
                  f"psi {r['psi']['mean']:.3f} cover {r['psi']['cover95']:.2f}  u cover {r['u']['cover95']:.2f} rmse {r['u']['rmse_post_mean']:.3f} (sd {r['u']['sd_true']:.3f})")
            print(f"  beta cover(used) {b['cover95_used']:.3f}  true nonzero excl 0: {b['excl0_true_nonzero']}/{b['n_true_nonzero_used']}  null excl 0: {b['excl0_true_zero']}")
            print("  N cover:", {k[8:]: round(v[0], 3) for k, v in r.items() if k.startswith("cover95 ")}, f" logjoint post {r['logjoint_post_mean']:.0f} truth {r['logjoint_truth']:.0f}  {r['sec']}s")
            for t in b["true_nonzero"]:
                print(f"    j {t['j']:4d} true {t['true']:+.3f}  post {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]  carriers {t['n_carriers']}")
