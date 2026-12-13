"""Side-by-side: average reference (original pass) vs approximate CSD (per-channel-scaled input) vs TRUE-unit CSD (volts), plus same-signal-path average-reference control. Run from ~/fm-finetune/ubm."""
import json, os, numpy as np
F = {"AR_original": "results/topo_all64_sinusoid_all74.json", "CSD_approx_scaled": "results/topo_all64_csd_sinusoid_all74.json", "CSD_true_uV": "results/topo_all64_uv_csd_sinusoid_all74.json", "AR_control_same_path": "results/topo_all64_uv_ar_sinusoid_all74.json"}
J = {k: json.load(open(v)) for k, v in F.items() if os.path.exists(v)}
ch = J["AR_original"]["channels"]; ix = {n: i for i, n in enumerate(ch)}
CROWN = ["Cz", "C1", "C2", "C3", "C4", "CPz", "CP1", "CP2", "FCz"]
RIM = ["Fp1", "Fp2", "AF7", "AF8", "F7", "F8", "FT7", "FT8", "T7", "T8", "TP7", "TP8", "P7", "P8", "P9", "P10", "PO7", "PO8", "O1", "O2", "Oz", "Iz"]; RIM21 = [r for r in RIM if r != "Fp1"]
M = ["delta", "theta", "alpha", "beta", "gamma", "theta_beta", "alpha_delta"]; out = {}
for k in J: assert J[k]["participants"] == J["AR_original"]["participants"], k
for m in M:
    out[m] = {}
    for k, j in J.items():
        d = j["metrics"][m]; A = np.array(d["A_group"]); z = np.array(d["mean_z"]); ph = np.array(d["theta_group_deg"]); q = np.array(d["q_group"]); qz = np.array(d["q_within_z"])
        g = lambda names, v: float(np.mean(v[[ix[n] for n in names]]))
        ang = np.radians(ph[[ix[n] for n in CROWN]]); vec = (A * np.exp(1j * np.radians(ph)))[[ix[n] for n in CROWN]]
        r = dict(n_fdr_group=int((q < 0.05).sum()), n_fdr_within=int((qz < 0.05).sum()), n_uncorr_group=int(d["n_uncorr_sig_group"]), n_uncorr_within=int(d["n_uncorr_sig_within"]),
                 top5_A=[(ch[i], round(float(A[i]), 4), round(float(ph[i]), 0), round(float(q[i]), 4)) for i in np.argsort(-A)[:5]], top5_z=[(ch[i], round(float(z[i]), 3), round(float(qz[i]), 4)) for i in np.argsort(-z)[:5]],
                 crown_phase_circ_mean=round(float(np.degrees(np.angle(np.exp(1j * ang).mean()))), 1), crown_phase_ampweighted=round(float(np.degrees(np.angle(vec.mean()))), 1),
                 crown_A=g(CROWN, A), rim22_A=g(RIM, A), rim21_A=g(RIM21, A), crown_z=g(CROWN, z), rim22_z=g(RIM, z), rim21_z=g(RIM21, z))
        r.update(ratio_A_22=r["crown_A"] / r["rim22_A"], ratio_A_21=r["crown_A"] / r["rim21_A"], ratio_z_22=r["crown_z"] / r["rim22_z"], ratio_z_21=r["crown_z"] / r["rim21_z"])
        out[m][k] = r
json.dump(out, open("results/csd_three_way_comparison_all74.json", "w"), indent=1)
ks = list(J)
for m in M:
    print("\n==", m)
    for k in ks:
        r = out[m][k]; print(f"{k:21s} FDR group {r['n_fdr_group']:2d} within {r['n_fdr_within']:2d} | crown phase {r['crown_phase_circ_mean']:+6.1f} (amp-wtd {r['crown_phase_ampweighted']:+6.1f}) | A crown {r['crown_A']:.4f} rim22 {r['rim22_A']:.4f} rim21 {r['rim21_A']:.4f} ratio {r['ratio_A_22']:.2f}/{r['ratio_A_21']:.2f} | z crown {r['crown_z']:.3f} rim22 {r['rim22_z']:.3f} rim21 {r['rim21_z']:.3f} ratio {r['ratio_z_22']:.2f}/{r['ratio_z_21']:.2f}")
        print("      topA:", "; ".join(f"{a} {b} ({c:+.0f}°)" for a, b, c, _ in r["top5_A"]), "| topz:", "; ".join(f"{a} {b}" for a, b, _ in r["top5_z"]))
