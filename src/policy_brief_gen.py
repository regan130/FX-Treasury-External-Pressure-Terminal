"""Automated Executive FX Treasury & External Balance Policy Brief generator.

Synthesizes outputs from ``src/fx_treasury_engine.py`` into a structured Markdown
memo suitable for rendering in Streamlit and exporting as ``.md`` or ``.txt``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict


def _format_spillover_row(table_df, var_name: str, label: str) -> str:
    """Format a single HAC regression row as a Markdown bullet or table row."""
    sub = table_df.loc[table_df["variable"] == var_name]
    if sub.empty:
        return f"| {label} | N/A | N/A | N/A |"
    r = sub.iloc[0]
    sig = "***" if r["p_value"] < 0.01 else ("**" if r["p_value"] < 0.05 else ("*" if r["p_value"] < 0.10 else ""))
    return f"| {label} | {r['coef']:+.4f}{sig} | {r['t_stat']:+.2f} | {r['p_value']:.4f} |"


def generate_executive_policy_brief(
    emp_results: Dict[str, Any],
    hedging_results: Dict[str, Any],
    spillover_results: Dict[str, Any],
    shock_results: Dict[str, Any],
    generated_at: str | None = None,
) -> str:
    """Generate a structured Markdown Executive FX Treasury & External Balance Brief."""
    ts = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M WIB")
    resil = emp_results["latest_resilience"]
    sim = hedging_results["simulation"]
    fwd_df = hedging_results["forward_curve"]
    g_idr = spillover_results["garch_usdidr"]
    g_dxy = spillover_results["garch_dxy"]
    fx_hac = spillover_results["daily_fx_spillover"]
    sh_in = shock_results["inputs"]
    sh_base = shock_results["baseline"]
    sh_proj = shock_results["projections"]

    # Dynamic tactical guidance based on EMP & Stress-Test state
    emp_now = resil["latest_emp"]
    proj_emp = sh_proj["projected_emp_index"]
    res_drain = sh_proj["reserve_drain_usd_bn"]
    rate_hike_bps = sh_proj["implied_rate_hike_bps"]
    vol_regime = g_idr["volatility_regime"]

    if proj_emp > 2.0 or res_drain > 3.0:
        bi_stance = (
            "**Defensif Agresif (Triple Intervention + Rate Anchor):** Tekanan eksternal berpotensi "
            "mendorong EMP ke zona stres tinggi. Prioritaskan intervensi terukur pada pasar **DNDF** "
            "dan **SBN** untuk meredam volatilitas tanpa menguras cadangan devisa spot secara berlebihan, "
            f"disertai sinyal penyesuaian suku bunga kebijakan sebesar **+{rate_hike_bps:.0f} bps** "
            "guna menjaga daya tarik *interest rate differential*."
        )
    elif emp_now > 1.0 or proj_emp > 1.0:
        bi_stance = (
            "**Waspada Terukur (FX Smoothing & Liquidity Absorption):** Aktivasi *triple intervention* "
            "(spot, DNDF, pasar sekunder SBN) dengan intensitas moderat untuk menjaga stabilitas kurs di "
            "kisaran fundamentalnya, sembari memantau kecukupan *spread* IndONIA–SOFR/EFFR."
        )
    else:
        bi_stance = (
            "**Akomodatif Stabil (Market-Driven FX & Reserve Accumulation):** Tekanan eksternal berada "
            "dalam batas normal. Biarkan kurs bergerak fleksibel sebagai *shock absorber* dan manfaatkan "
            "aliran masuk portofolio untuk memperkuat cadangan devisa."
        )

    if "High Stress" in vol_regime or "Elevated" in vol_regime or sim["implied_carry_pct_pa"] < 3.5:
        treasury_stance = (
            "**Increase Hedge Ratio (70%–85% Coverage via FX Forward / DNDF):** Dengan rezim volatilitas "
            f"GARCH(1,1) berada pada status *{vol_regime}* ({g_idr['latest_annual_vol_pct']:.2f}% p.a.) "
            f"dan *implied hedging cost* sebesar **{sim['implied_carry_pct_pa']:.2f}% p.a.**, eksposur "
            "importir/utang valas jangka pendek sebaiknya dikunci menggunakan *FX Forward* atau *DNDF*."
        )
    else:
        treasury_stance = (
            "**Selective Layered Hedging (40%–60% Coverage):** Volatilitas kondisional relatif terkendali "
            f"({g_idr['latest_annual_vol_pct']:.2f}% p.a.). Terapkan *layered hedging* pada tenor 1M–3M "
            "dan gunakan *FX Swap* untuk optimalisasi pendanaan likuiditas USD jangka pendek."
        )

    # Forward curve markdown table
    fwd_rows = []
    for _, r in fwd_df.iterrows():
        fwd_rows.append(
            f"| {r['tenor']} ({int(r['days'])}d) | {r['spot']:,.2f} | {r['forward_rate']:,.2f} | "
            f"{r['swap_points']:+,.2f} | {r['implied_carry_pct_pa']:.2f}% |"
        )
    fwd_table_md = "\n".join(fwd_rows)

    hac_table = fx_hac["table"]
    spill_rows_md = "\n".join(
        [
            _format_spillover_row(hac_table, "ret_dxy_pct", "Perubahan DXY (%)"),
            _format_spillover_row(hac_table, "d_ust_10y", "Perubahan Yield UST 10Y (% pts)"),
            _format_spillover_row(hac_table, "ust_slope_10y2y", "Slope UST 10Y–2Y (% pts)"),
            _format_spillover_row(hac_table, "ret_brent_pct", "Return Minyak Brent (%)"),
            _format_spillover_row(hac_table, "ret_coal_pct", "Return Batubara Newcastle (%)"),
            _format_spillover_row(hac_table, "d_vix", "Perubahan VIX (pts)"),
        ]
    )

    memo = f"""# EXECUTIVE FX TREASURY & EXTERNAL BALANCE BRIEF
**Tanggal Pembuatan:** {ts}  
**Data Spot & Suku Bunga per:** {hedging_results['as_of_date']} | **Data EMP & Cadangan Devisa per:** {resil['emp_date']}

---

## 1. Ringkasan Eksekutif & Kondisi Ketahanan Eksternal
- **Kurs Spot USD/IDR:** `Rp {hedging_results['spot']:,.2f}` | **Cadangan Devisa ({resil['reserves_date']}):** `USD {resil['fx_reserves_usd_bn']:.3f} Miliar` (MoM: `{resil['reserves_mom_usd_bn']:+.3f}B` / `{resil['reserves_mom_pct']:+.2f}%`; YoY: `{resil['reserves_yoy_usd_bn']:+.3f}B` / `{resil['reserves_yoy_pct']:+.2f}%`).
- **Exchange Market Pressure (EMP) Index Terkini:** `{emp_now:+.2f}` | **Rata-rata 6 Bulan:** `{resil['emp_6m_avg']:+.2f}` | **Regime:** `{resil['latest_regime']}`.
- **Dekomposisi Tekanan Historis (Rata-rata Periode Stres EMP > 1.0):** Depresiasi Kurs `{emp_results['stress_component_share_pct']['fx_depreciation']:.1f}%`, Perubahan Cadangan Devisa `{emp_results['stress_component_share_pct']['reserve_change']:.1f}%`, Penyesuaian Spread Suku Bunga `{emp_results['stress_component_share_pct']['rate_differential']:.1f}%`.

---

## 2. Kurva FX Forward (CIP) & Simulasi Hedging Korporasi
Menggunakan **IndONIA ({hedging_results['i_idr_pct']:.2f}%)** dan **{hedging_results['usd_rate_source']} ({hedging_results['i_usd_pct']:.2f}%)** dengan *cross-currency basis spread* `{hedging_results['basis_spread_bps']:+.1f} bps`:

| Tenor | Spot (IDR) | Theoretical Forward (IDR) | Swap Points (IDR) | Implied Carry (% p.a.) |
| :--- | ---: | ---: | ---: | ---: |
{fwd_table_md}

- **Simulasi Eksposur Aktif:** `{sim['position']}` nominal `USD {sim['notional_usd']:,.0f}` pada tenor `{sim['tenor']}` ({sim['days']} hari).
- **Kurs Forward Terkunci:** `Rp {sim['hedged_forward_rate']:,.2f}` (Total *Swap Cost*: `Rp {sim['hedge_swap_cost_idr']:,.0f}` | *Implied Cost*: `{sim['implied_carry_pct_pa']:.2f}% p.a.`).
- **Breakeven Spot Rate:** `{sim['breakeven_condition']}` (Volatilitas acuan `{sim['vol_source']}`: `{sim['vol_annual']*100:.2f}% p.a.`, rentang P5–P95 unhedged: `Rp {sim['unhedged_distribution']['P5']['projected_spot']:,.2f}` – `Rp {sim['unhedged_distribution']['P95']['projected_spot']:,.2f}`).

---

## 3. Volatilitas GARCH(1,1) & Sensitivitas Spillover Global
- **Volatilitas Kondisional GARCH(1,1):**
  - **USD/IDR:** `{g_idr['latest_annual_vol_pct']:.2f}% p.a.` (Persistensi $\\alpha+\\beta$ = `{g_idr['persistence']:.4f}` | Status: `{g_idr['volatility_regime']}`).
  - **DXY:** `{g_dxy['latest_annual_vol_pct']:.2f}% p.a.` (Persistensi $\\alpha+\\beta$ = `{g_dxy['persistence']:.4f}` | Status: `{g_dxy['volatility_regime']}`).
- **Estimasi Regresi Spillover Harian terhadap `ret_usdidr (%)` (Newey-West HAC, N = {fx_hac['n_obs']}, $R^2$ = {fx_hac['r_squared']:.4f}):**

| Faktor Guncangan Global | Koefisien (Beta) | t-Stat (HAC) | p-Value |
| :--- | ---: | ---: | ---: |
{spill_rows_md}

*Catatan signifikansi: `***` p < 0.01, `**` p < 0.05, `*` p < 0.10.*

---

## 4. Hasil Simulasi Stress-Test Skenario Aktif
- **Asumsi Guncangan:** DXY `{sh_in['shock_dxy_pct']:+.1f}%`, UST 10Y `{sh_in['shock_ust10y_bps']:+.0f} bps`, Brent `{sh_in['shock_brent_pct']:+.1f}%`, VIX `{sh_in['shock_vix_pts']:+.1f} pts`, Intensitas Intervensi BI `{sh_in['bi_intervention_intensity_pct']:.0f}%`.
- **Proyeksi Dampak:**
  - **Kurs USD/IDR:** Dari `Rp {sh_base['spot_usdidr']:,.2f}` menuju **`Rp {sh_proj['projected_spot_usdidr']:,.2f}`** (`{sh_proj['projected_fx_pct']:+.2f}%`; dibandingkan `Rp {sh_proj['unmitigated_spot_usdidr']:,.2f}` jika tanpa intervensi).
  - **Kebutuhan Cadangan Devisa:** Berkurang sekitar **`USD {sh_proj['reserve_drain_usd_bn']:.2f} Miliar`** (`-{sh_proj['reserve_drain_pct']:.2f}%`) menjadi `USD {sh_proj['projected_reserves_usd_bn']:.2f} Miliar`.
  - **Lonjakan EMP Index:** Meningkat sebesar `{sh_proj['emp_spike']:+.2f}` menjadi **`{sh_proj['projected_emp_index']:+.2f}`**.
  - **Implikasi Suku Bunga (IndONIA / BI-Rate):** Penyesuaian yang disarankan sebesar **`+{sh_proj['implied_rate_hike_bps']:.0f} bps`** (menuju IndONIA `{sh_proj['projected_indonia_pct']:.2f}%`).

---

## 5. Rekomendasi Taktis

### A. Perspektif Bank Sentral (BI Monetary & FX Policy Desk)
{bi_stance}

### B. Perspektif Commercial Bank FX Treasury Desk
{treasury_stance}
- **Manajemen Posisi Open FX & Swap Pricing:** Sesuaikan *bid-ask spread* pada kuotasi *FX Swap* 1M–3M dengan memperhitungkan *cross-currency basis* dan potensi pengetatan likuiditas USD onshore saat VIX/DXY melonjak, serta jaga batas *Net Open Position (NOP)* tetap konservatif di tengah klaster volatilitas tinggi.
"""
    return memo


if __name__ == "__main__":
    from src.fx_treasury_engine import (
        analyze_emp_dynamics,
        compute_fx_hedging_analytics,
        estimate_spillover_models,
        load_processed_data,
        run_external_shock_simulation,
    )

    daily_df, monthly_df = load_processed_data()
    emp_res = analyze_emp_dynamics(monthly_df)
    spill_res = estimate_spillover_models(daily_df, monthly_df)
    hedge_res = compute_fx_hedging_analytics(
        daily_df,
        notional_usd=10_000_000.0,
        position="Long USD (Importer)",
        tenor="3M",
        garch_vol_annual=spill_res["garch_usdidr"]["latest_annual_vol_decimal"],
    )
    shock_res = run_external_shock_simulation(daily_df, monthly_df, spill_res)

    brief = generate_executive_policy_brief(emp_res, hedge_res, spill_res, shock_res)
    print(brief)
