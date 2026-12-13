import json
J=json.load(open("results/fz_rois_128hz_01s_all74.json"))
M=["delta","theta","alpha","beta","gamma","theta_beta","alpha_delta"]
D10="paper_128Hz_0.1s_10bins_log"; DL="paper_128Hz_0.1s_10bins_linear"; D60="paper_128Hz_0.1s_60bins_log"
f=lambda p: f"{p:.4f}".rstrip("0").rstrip(".") if p>=0.001 else f"{p:.4f}"
out=[]
for roi in ["fz","fz_cluster","acc_midline","global64"]:
  for st in ["all_blocks","meditation_blocks","thinking_blocks"]:
    out.append(f"\n## {roi} | {st} | n={J['results'][roi][D10][st]['theta']['n_participants']}")
    out.append("metric | F10 (p) | F60 (p) | Flin (p) | harm.amp (null) p | Rayleigh R, mean angle, p | SIN A_group, phase, p_group | Hotelling p(perm/param) | within meanA (null) p | n p_i<.05 (frac) | mean z")
    for m in M:
      a=J['results'][roi][D10][st][m]; b=J['results'][roi][D60][st][m]; c=J['results'][roi][DL][st][m]; s=a['sinusoid']
      out.append(f"{m} | {a['RM_ANOVA_F']:.2f} ({f(a['p_circular_shift'])}) | {b['RM_ANOVA_F']:.2f} ({f(b['p_circular_shift'])}) | {c['RM_ANOVA_F']:.2f} ({f(c['p_circular_shift'])}) | {a['first_harmonic_amp_mean']:.4f} ({a['first_harmonic_amp_null_mean']:.4f}) {f(a['first_harmonic_amp_p'])} | {a['group_R']:.3f}, {a['group_circular_mean_deg']:+.0f}°, {f(a['rayleigh_p'])} | {s['A_group']:.4f}, {s['theta_group_deg']:+.0f}°, {f(s['p_sin_group_amp'])} | {f(s['p_sin_hotelling'])}/{f(s['p_hotelling_parametric'] if 'p_hotelling_parametric' in s else s.get('p_hotelling_parametric_F',float('nan')))} | {s['mean_A_within']:.4f} ({s['mean_A_within_null_mean']:.4f}) {f(s['p_sin_within_amp'])} | {s['n_participants_p_lt_05']}/{a['n_participants']} ({s['frac_participants_p_lt_05']:.2f}) | {s['mean_z_A_vs_own_null']:.2f}")
for roi in ["fz","fz_cluster","acc_midline","global64"]:
  for g in ["meditators","controls"]:
    for st in ["all_blocks","meditation_blocks","thinking_blocks"]:
      G=J['group_results'][roi][g][st]
      out.append(f"\n## GROUP {roi} | {g} | {st} | n={G['theta']['n_participants']}")
      out.append("metric | F10 (p) | SIN A_group, phase, p_group | Hotelling p | within meanA p | n p_i<.05")
      for m in M:
        a=G[m]; s=a['sinusoid']
        out.append(f"{m} | {a['RM_ANOVA_F']:.2f} ({f(a['p_circular_shift'])}) | {s['A_group']:.4f}, {s['theta_group_deg']:+.0f}°, {f(s['p_sin_group_amp'])} | {f(s['p_sin_hotelling'])} | {f(s['p_sin_within_amp'])} | {s['n_participants_p_lt_05']}/{a['n_participants']}")
open("results/summary_tables_all74.md","w").write("\n".join(out))
print(len(out))
