"""Quantitative analytics engine for Global Spillover, FX Treasury, and External Balance Pressure.

Provides four core analytical modules:
1. External Balance & EMP Decomposition Analytics (``analyze_emp_dynamics``)
2. FX Treasury Desk: CIP Forward Curve & Hedging Simulator (``compute_fx_hedging_analytics``)
3. Global Spillover & Volatility Transmission Engine: GARCH(1,1) + Newey-West HAC (``estimate_spillover_models``)
4. External Shock & BI Policy Stress-Tester (``run_external_shock_simulation``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TENOR_DAYS: Dict[str, int] = {
    "1M": 30,
    "3M": 90,
    "6M": 180,
    "12M": 360,
}


def load_processed_data(
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily and monthly processed parquet datasets with DatetimeIndex."""
    daily = pd.read_parquet(processed_dir / "daily_fx_treasury.parquet")
    monthly = pd.read_parquet(processed_dir / "monthly_emp_macro.parquet")
    daily.index = pd.to_datetime(daily.index)
    monthly.index = pd.to_datetime(monthly.index)
    return daily.sort_index(), monthly.sort_index()


def _classify_bi_response(row: pd.Series) -> str:
    """Classify Bank Indonesia's dominant policy response during a stress episode."""
    fx_c = float(row["emp_fx_comp"])
    res_c = float(row["emp_res_comp"])
    rate_c = float(row["emp_rate_comp"])

    if res_c > 0 and res_c >= max(fx_c, rate_c):
        return "FX Smoothing via Reserve Burn"
    if rate_c > 0 and rate_c >= fx_c:
        return "Rate Defense"
    return "Spot Absorption"


def analyze_emp_dynamics(monthly_df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze EMP decomposition, Top-5 historical stress episodes, and external resilience."""
    valid = monthly_df.dropna(subset=["emp_index"]).copy()

    # Relative absolute contribution of each component to total pressure magnitude
    comp_cols = ["emp_fx_comp", "emp_res_comp", "emp_rate_comp"]
    abs_sum = valid[comp_cols].abs().sum(axis=1).replace(0.0, np.nan)
    shares = valid[comp_cols].abs().div(abs_sum, axis=0) * 100.0

    stress_subset = valid[valid["emp_index"] > 1.0]
    stress_shares = (
        stress_subset[comp_cols].abs().div(abs_sum.loc[stress_subset.index], axis=0) * 100.0
        if not stress_subset.empty
        else shares
    )

    # Top-5 historical stress episodes
    top5 = valid.nlargest(5, "emp_index").copy()
    top5["policy_response"] = top5.apply(_classify_bi_response, axis=1)
    top5_records = []
    for dt, row in top5.iterrows():
        top5_records.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "emp_index": float(row["emp_index"]),
                "usdidr": float(row["usdidr"]),
                "fx_reserves": float(row["fx_reserves"]),
                "d_fx_pct": float(row["d_fx_log"] * 100.0),
                "d_res_pct": float(row["d_res_log"] * 100.0),
                "d_spread_bps": float(row["d_spread"] * 100.0),
                "emp_fx_comp": float(row["emp_fx_comp"]),
                "emp_res_comp": float(row["emp_res_comp"]),
                "emp_rate_comp": float(row["emp_rate_comp"]),
                "policy_response": row["policy_response"],
            }
        )

    # Latest external resilience metrics
    res_series = monthly_df["fx_reserves"].dropna()
    latest_res_date = res_series.index[-1]
    latest_res = float(res_series.iloc[-1])
    prev_res_1m = float(res_series.iloc[-2]) if len(res_series) >= 2 else np.nan
    prev_res_12m = float(res_series.iloc[-13]) if len(res_series) >= 13 else np.nan

    res_mom_usd = latest_res - prev_res_1m
    res_mom_pct = (res_mom_usd / prev_res_1m) * 100.0 if prev_res_1m else np.nan
    res_yoy_usd = latest_res - prev_res_12m
    res_yoy_pct = (res_yoy_usd / prev_res_12m) * 100.0 if prev_res_12m else np.nan

    latest_emp_row = valid.iloc[-1]
    emp_6m_avg = float(valid["emp_index"].tail(6).mean())

    return {
        "valid_obs": int(len(valid)),
        "sample_start": valid.index.min().strftime("%Y-%m-%d"),
        "sample_end": valid.index.max().strftime("%Y-%m-%d"),
        "avg_component_share_pct": {
            "fx_depreciation": float(shares["emp_fx_comp"].mean()),
            "reserve_change": float(shares["emp_res_comp"].mean()),
            "rate_differential": float(shares["emp_rate_comp"].mean()),
        },
        "stress_component_share_pct": {
            "fx_depreciation": float(stress_shares["emp_fx_comp"].mean()),
            "reserve_change": float(stress_shares["emp_res_comp"].mean()),
            "rate_differential": float(stress_shares["emp_rate_comp"].mean()),
        },
        "top5_episodes": top5_records,
        "latest_resilience": {
            "reserves_date": latest_res_date.strftime("%Y-%m-%d"),
            "fx_reserves_usd_bn": latest_res,
            "reserves_mom_usd_bn": float(res_mom_usd),
            "reserves_mom_pct": float(res_mom_pct),
            "reserves_yoy_usd_bn": float(res_yoy_usd),
            "reserves_yoy_pct": float(res_yoy_pct),
            "emp_date": valid.index[-1].strftime("%Y-%m-%d"),
            "latest_emp": float(latest_emp_row["emp_index"]),
            "emp_6m_avg": emp_6m_avg,
            "latest_regime": str(latest_emp_row["regime_label"]),
            "bi_intervention_active": bool(latest_emp_row["bi_intervention_regime"]),
        },
        "decomposition_df": valid[
            ["usdidr", "fx_reserves", "emp_fx_comp", "emp_res_comp", "emp_rate_comp", "emp_index", "regime_label"]
        ],
    }


def compute_fx_hedging_analytics(
    daily_df: pd.DataFrame,
    notional_usd: float = 10_000_000.0,
    position: str = "Long USD (Importer)",
    tenor: str = "3M",
    basis_spread_bps: float = 0.0,
    garch_vol_annual: Optional[float] = None,
) -> Dict[str, Any]:
    """Build CIP FX Forward curve and run Corporate FX Treasury hedging simulation."""
    if tenor not in TENOR_DAYS:
        raise ValueError(f"Unsupported tenor '{tenor}'. Choose from {list(TENOR_DAYS.keys())}.")

    valid_rates = daily_df.dropna(subset=["usdidr", "indonia"]).copy()
    latest = valid_rates.iloc[-1]
    as_of_date = valid_rates.index[-1].strftime("%Y-%m-%d")

    spot = float(latest["usdidr"])
    i_idr_pct = float(latest["indonia"])

    if pd.notna(latest.get("sofr")):
        usd_rate_source = "SOFR"
        i_usd_pct = float(latest["sofr"])
    elif pd.notna(latest.get("effr")):
        usd_rate_source = "EFFR"
        i_usd_pct = float(latest["effr"])
    else:
        usd_rate_source = "UST_3M"
        i_usd_pct = float(latest["ust_3m"])

    i_idr_eff = (i_idr_pct + basis_spread_bps / 100.0) / 100.0
    i_usd = i_usd_pct / 100.0

    curve_rows = []
    for t_label, days in TENOR_DAYS.items():
        fwd = spot * (1.0 + i_idr_eff * (days / 360.0)) / (1.0 + i_usd * (days / 360.0))
        swap_pts = fwd - spot
        implied_carry_pa = ((fwd / spot) - 1.0) * (360.0 / days) * 100.0
        curve_rows.append(
            {
                "tenor": t_label,
                "days": days,
                "spot": spot,
                "forward_rate": float(fwd),
                "swap_points": float(swap_pts),
                "implied_carry_pct_pa": float(implied_carry_pa),
            }
        )
    forward_curve_df = pd.DataFrame(curve_rows)

    selected_row = forward_curve_df.loc[forward_curve_df["tenor"] == tenor].iloc[0]
    days_sel = int(selected_row["days"])
    fwd_sel = float(selected_row["forward_rate"])
    swap_pts_sel = float(selected_row["swap_points"])
    carry_pa_sel = float(selected_row["implied_carry_pct_pa"])

    # Volatility for unhedged spot projection distribution
    if garch_vol_annual is not None and np.isfinite(garch_vol_annual):
        vol_annual = float(garch_vol_annual)
        vol_source = "GARCH(1,1)"
    else:
        vol_annual = float(valid_rates["vol21_usdidr"].dropna().iloc[-1])
        vol_source = "21D Realized Vol"

    horizon_sigma = vol_annual * np.sqrt(days_sel / 360.0)
    z_map = {"P5": -1.6449, "P25": -0.6745, "P50": 0.0, "P75": 0.6745, "P95": 1.6449}

    is_importer = "Importer" in position or "Long" in position
    unhedged_dist = {}
    for label, z in z_map.items():
        proj_spot = spot * np.exp(z * horizon_sigma)
        # Positive P&L vs current spot: for importer, lower USD/IDR is favorable; for exporter, higher is favorable
        pnl_vs_spot_idr = (
            (spot - proj_spot) * notional_usd
            if is_importer
            else (proj_spot - spot) * notional_usd
        )
        unhedged_dist[label] = {
            "projected_spot": float(proj_spot),
            "cashflow_idr": float(proj_spot * notional_usd),
            "pnl_vs_spot_idr": float(pnl_vs_spot_idr),
        }

    hedged_cashflow_idr = fwd_sel * notional_usd
    hedge_swap_cost_idr = swap_pts_sel * notional_usd
    breakeven_spot = fwd_sel
    breakeven_direction = (
        f"Spot > {breakeven_spot:,.2f} (pelemahan IDR)"
        if is_importer
        else f"Spot < {breakeven_spot:,.2f} (penguatan IDR)"
    )

    return {
        "as_of_date": as_of_date,
        "spot": spot,
        "i_idr_pct": i_idr_pct,
        "i_usd_pct": i_usd_pct,
        "usd_rate_source": usd_rate_source,
        "basis_spread_bps": float(basis_spread_bps),
        "forward_curve": forward_curve_df,
        "simulation": {
            "notional_usd": float(notional_usd),
            "position": position,
            "tenor": tenor,
            "days": days_sel,
            "vol_annual": vol_annual,
            "vol_source": vol_source,
            "horizon_sigma": float(horizon_sigma),
            "hedged_forward_rate": fwd_sel,
            "swap_points": swap_pts_sel,
            "implied_carry_pct_pa": carry_pa_sel,
            "hedged_cashflow_idr": float(hedged_cashflow_idr),
            "hedge_swap_cost_idr": float(hedge_swap_cost_idr),
            "breakeven_spot": breakeven_spot,
            "breakeven_condition": breakeven_direction,
            "unhedged_distribution": unhedged_dist,
        },
    }


def _fit_garch11(returns: pd.Series, name: str) -> Dict[str, Any]:
    """Fit GARCH(1,1) on daily percentage returns and detect volatility regime."""
    ret_pct = (returns.dropna() * 100.0).astype(float)
    model = arch_model(ret_pct, vol="Garch", p=1, q=1, dist="normal", mean="Constant")
    res = model.fit(disp="off")

    cond_vol_daily_pct = res.conditional_volatility
    cond_vol_annual_pct = cond_vol_daily_pct * np.sqrt(252.0)

    latest_annual_pct = float(cond_vol_annual_pct.iloc[-1])
    q75 = float(cond_vol_annual_pct.quantile(0.75))
    q90 = float(cond_vol_annual_pct.quantile(0.90))

    if latest_annual_pct >= q90:
        regime = "High Stress / Volatility Clustering"
    elif latest_annual_pct >= q75:
        regime = "Elevated Volatility"
    else:
        regime = "Normal / Low Volatility"

    params = res.params
    alpha = float(params.get("alpha[1]", np.nan))
    beta = float(params.get("beta[1]", np.nan))

    return {
        "series": name,
        "converged": int(res.convergence_flag) == 0,
        "omega": float(params.get("omega", np.nan)),
        "alpha": alpha,
        "beta": beta,
        "persistence": alpha + beta,
        "latest_daily_vol_pct": float(cond_vol_daily_pct.iloc[-1]),
        "latest_annual_vol_pct": latest_annual_pct,
        "latest_annual_vol_decimal": latest_annual_pct / 100.0,
        "q75_annual_vol_pct": q75,
        "q90_annual_vol_pct": q90,
        "volatility_regime": regime,
        "conditional_vol_annual_series": cond_vol_annual_pct,
    }


def _extract_hac_table(ols_res: sm.regression.linear_model.RegressionResultsWrapper) -> pd.DataFrame:
    """Format statsmodels HAC OLS results into a tidy DataFrame."""
    rows = []
    for var in ols_res.params.index:
        rows.append(
            {
                "variable": var,
                "coef": float(ols_res.params[var]),
                "std_err_hac": float(ols_res.bse[var]),
                "t_stat": float(ols_res.tvalues[var]),
                "p_value": float(ols_res.pvalues[var]),
            }
        )
    return pd.DataFrame(rows)


def estimate_spillover_models(
    daily_df: pd.DataFrame, monthly_df: pd.DataFrame
) -> Dict[str, Any]:
    """Estimate GARCH(1,1) volatility and Newey-West HAC spillover regressions."""
    garch_usdidr = _fit_garch11(daily_df["ret_usdidr"], "USD/IDR")
    garch_dxy = _fit_garch11(daily_df["ret_dxy"], "DXY")

    # Daily FX spillover regression (Newey-West HAC, maxlags=5)
    reg_daily = pd.DataFrame(index=daily_df.index)
    reg_daily["y_ret_usdidr_pct"] = daily_df["ret_usdidr"] * 100.0
    reg_daily["ret_dxy_pct"] = daily_df["ret_dxy"] * 100.0
    reg_daily["d_ust_10y"] = daily_df["ust_10y"].diff()
    reg_daily["ust_slope_10y2y"] = daily_df["ust_slope_10y2y"]
    reg_daily["ret_brent_pct"] = daily_df["ret_brent"] * 100.0
    reg_daily["ret_coal_pct"] = daily_df["ret_coal"] * 100.0
    reg_daily["ret_gold_pct"] = daily_df["ret_gold"] * 100.0
    reg_daily["d_vix"] = daily_df["vix"].diff()
    reg_daily = reg_daily.dropna()

    x_cols_daily = [
        "ret_dxy_pct",
        "d_ust_10y",
        "ust_slope_10y2y",
        "ret_brent_pct",
        "ret_coal_pct",
        "ret_gold_pct",
        "d_vix",
    ]
    X_d = sm.add_constant(reg_daily[x_cols_daily])
    daily_ols = sm.OLS(reg_daily["y_ret_usdidr_pct"], X_d).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5}
    )

    # Monthly EMP spillover regression (Newey-West HAC, maxlags=3)
    reg_monthly = pd.DataFrame(index=monthly_df.index)
    reg_monthly["y_emp_index"] = monthly_df["emp_index"]
    reg_monthly["d_dxy_pct"] = np.log(monthly_df["dxy"] / monthly_df["dxy"].shift(1)) * 100.0
    reg_monthly["d_ust_10y"] = monthly_df["ust_10y"].diff()
    reg_monthly["ust_slope_10y2y"] = monthly_df["ust_slope_10y2y"]
    reg_monthly["d_brent_pct"] = np.log(monthly_df["brent"] / monthly_df["brent"].shift(1)) * 100.0
    reg_monthly["d_coal_pct"] = np.log(monthly_df["coal"] / monthly_df["coal"].shift(1)) * 100.0
    reg_monthly["d_gold_pct"] = np.log(monthly_df["gold"] / monthly_df["gold"].shift(1)) * 100.0
    reg_monthly["d_vix"] = monthly_df["vix"].diff()
    reg_monthly = reg_monthly.dropna()

    x_cols_monthly = [
        "d_dxy_pct",
        "d_ust_10y",
        "ust_slope_10y2y",
        "d_brent_pct",
        "d_coal_pct",
        "d_gold_pct",
        "d_vix",
    ]
    X_m = sm.add_constant(reg_monthly[x_cols_monthly])
    monthly_ols = sm.OLS(reg_monthly["y_emp_index"], X_m).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3}
    )

    return {
        "garch_usdidr": garch_usdidr,
        "garch_dxy": garch_dxy,
        "daily_fx_spillover": {
            "n_obs": int(daily_ols.nobs),
            "r_squared": float(daily_ols.rsquared),
            "adj_r_squared": float(daily_ols.rsquared_adj),
            "table": _extract_hac_table(daily_ols),
            "params": daily_ols.params.to_dict(),
        },
        "monthly_emp_spillover": {
            "n_obs": int(monthly_ols.nobs),
            "r_squared": float(monthly_ols.rsquared),
            "adj_r_squared": float(monthly_ols.rsquared_adj),
            "table": _extract_hac_table(monthly_ols),
            "params": monthly_ols.params.to_dict(),
        },
    }


def run_external_shock_simulation(
    daily_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    spillover_results: Optional[Dict[str, Any]] = None,
    shock_dxy_pct: float = 3.0,
    shock_ust10y_bps: float = 75.0,
    shock_brent_pct: float = 15.0,
    shock_vix_pts: float = 10.0,
    bi_intervention_intensity: float = 50.0,
) -> Dict[str, Any]:
    """Simulate external macro shock impact on USD/IDR, FX reserves, EMP, and BI policy rate."""
    if spillover_results is None:
        spillover_results = estimate_spillover_models(daily_df, monthly_df)

    fx_params = spillover_results["daily_fx_spillover"]["params"]
    emp_params = spillover_results["monthly_emp_spillover"]["params"]

    latest_daily = daily_df.dropna(subset=["usdidr", "indonia", "effr"]).iloc[-1]
    latest_spot = float(latest_daily["usdidr"])
    latest_indonia = float(latest_daily["indonia"])
    latest_effr = float(latest_daily["effr"])
    latest_spread = float(latest_daily["spread_idr_effr"])

    valid_monthly = monthly_df.dropna(subset=["emp_index", "fx_reserves"])
    latest_reserves = float(monthly_df["fx_reserves"].dropna().iloc[-1])
    baseline_emp = float(valid_monthly["emp_index"].iloc[-1])

    sigma_fx = float(valid_monthly["d_fx_log"].std(ddof=1))
    sigma_res = float(valid_monthly["d_res_log"].std(ddof=1))
    sigma_spread = float(valid_monthly["d_spread"].std(ddof=1))

    # Unmitigated FX depreciation pressure (%) from estimated spillover elasticities
    d_ust10y_pct_pts = shock_ust10y_bps / 100.0
    beta_dxy = max(float(fx_params.get("ret_dxy_pct", 0.25)), 0.15)
    beta_ust = max(float(fx_params.get("d_ust_10y", 0.20)), 0.10)
    beta_brent = float(fx_params.get("ret_brent_pct", 0.0))
    beta_vix = max(float(fx_params.get("d_vix", 0.03)), 0.02)

    unmitigated_fx_pct = (
        beta_dxy * shock_dxy_pct
        + beta_ust * d_ust10y_pct_pts
        + beta_brent * shock_brent_pct
        + beta_vix * shock_vix_pts
    )
    unmitigated_fx_pct = max(unmitigated_fx_pct, 0.0) if (
        shock_dxy_pct > 0 or shock_ust10y_bps > 0 or shock_vix_pts > 0
    ) else unmitigated_fx_pct

    # BI intervention dampens up to 65% of spot FX shock at 100% intensity
    intensity = np.clip(bi_intervention_intensity, 0.0, 100.0) / 100.0
    dampening_factor = 0.65 * intensity
    projected_fx_pct = unmitigated_fx_pct * (1.0 - dampening_factor)
    absorbed_fx_pct = unmitigated_fx_pct * dampening_factor

    projected_spot = latest_spot * (1.0 + projected_fx_pct / 100.0)
    unmitigated_spot = latest_spot * (1.0 + unmitigated_fx_pct / 100.0)

    # Reserve drain calibrated to absorbed FX pressure and historical reserve/FX volatility ratio
    reserve_elasticity = (sigma_res / sigma_fx) * 0.85
    projected_res_drain_pct = absorbed_fx_pct * reserve_elasticity
    projected_res_drain_usd_bn = latest_reserves * (projected_res_drain_pct / 100.0)
    projected_reserves_after = max(latest_reserves - projected_res_drain_usd_bn, 0.0)

    # Empirical EMP shock from monthly spillover model + structural stress channel
    emp_model_delta = (
        float(emp_params.get("d_dxy_pct", 0.0)) * shock_dxy_pct
        + float(emp_params.get("d_ust_10y", 0.0)) * d_ust10y_pct_pts
        + float(emp_params.get("d_brent_pct", 0.0)) * shock_brent_pct
        + float(emp_params.get("d_vix", 0.0)) * shock_vix_pts
    )
    structural_emp_delta = (
        (projected_fx_pct / 100.0) / sigma_fx
        + (projected_res_drain_pct / 100.0) / sigma_res
    )
    emp_spike = max(emp_model_delta, structural_emp_delta)
    projected_emp = baseline_emp + emp_spike

    # Implied BI rate / IndONIA adjustment (bps) to offset US rate pressure & FX risk premium
    implied_rate_hike_bps = round(
        max(0.0, 0.50 * shock_ust10y_bps + 25.0 * max(0.0, projected_fx_pct - 1.0)) / 25.0
    ) * 25.0
    projected_indonia = latest_indonia + implied_rate_hike_bps / 100.0

    return {
        "inputs": {
            "shock_dxy_pct": float(shock_dxy_pct),
            "shock_ust10y_bps": float(shock_ust10y_bps),
            "shock_brent_pct": float(shock_brent_pct),
            "shock_vix_pts": float(shock_vix_pts),
            "bi_intervention_intensity_pct": float(bi_intervention_intensity),
        },
        "baseline": {
            "spot_usdidr": latest_spot,
            "fx_reserves_usd_bn": latest_reserves,
            "emp_index": baseline_emp,
            "indonia_pct": latest_indonia,
            "effr_pct": latest_effr,
            "spread_idr_effr_pct": latest_spread,
        },
        "projections": {
            "unmitigated_fx_pct": float(unmitigated_fx_pct),
            "unmitigated_spot_usdidr": float(unmitigated_spot),
            "projected_fx_pct": float(projected_fx_pct),
            "projected_spot_usdidr": float(projected_spot),
            "fx_saved_idr": float(unmitigated_spot - projected_spot),
            "reserve_drain_pct": float(projected_res_drain_pct),
            "reserve_drain_usd_bn": float(projected_res_drain_usd_bn),
            "projected_reserves_usd_bn": float(projected_reserves_after),
            "emp_spike": float(emp_spike),
            "projected_emp_index": float(projected_emp),
            "implied_rate_hike_bps": float(implied_rate_hike_bps),
            "projected_indonia_pct": float(projected_indonia),
        },
    }


if __name__ == "__main__":
    daily_df, monthly_df = load_processed_data()

    print("=== 1. EMP DYNAMICS & TOP-5 STRESS EPISODES ===")
    emp_res = analyze_emp_dynamics(monthly_df)
    print("Latest Resilience:", emp_res["latest_resilience"])
    print("Top-5 Stress Episodes:")
    for ep in emp_res["top5_episodes"]:
        print(
            f"  {ep['date']} | EMP={ep['emp_index']:.2f} | USD/IDR={ep['usdidr']:,.1f} "
            f"| Res={ep['fx_reserves']:.2f}B | {ep['policy_response']}"
        )

    print("\n=== 2. GARCH(1,1) & SPILLOVER REGRESSION (HAC) ===")
    spill_res = estimate_spillover_models(daily_df, monthly_df)
    g_idr = spill_res["garch_usdidr"]
    print(
        f"GARCH(1,1) USD/IDR converged={g_idr['converged']} | "
        f"alpha={g_idr['alpha']:.4f}, beta={g_idr['beta']:.4f}, "
        f"persistence={g_idr['persistence']:.4f} | "
        f"Latest Annual Vol={g_idr['latest_annual_vol_pct']:.2f}% ({g_idr['volatility_regime']})"
    )
    print(
        f"Daily FX Spillover OLS (R2={spill_res['daily_fx_spillover']['r_squared']:.4f}, "
        f"N={spill_res['daily_fx_spillover']['n_obs']}):"
    )
    print(spill_res["daily_fx_spillover"]["table"].round(4).to_string(index=False))

    print("\n=== 3. FX HEDGING SIMULATOR (USD 10M, 3M TENOR) ===")
    hedge_res = compute_fx_hedging_analytics(
        daily_df,
        notional_usd=10_000_000.0,
        position="Long USD (Importer)",
        tenor="3M",
        garch_vol_annual=g_idr["latest_annual_vol_decimal"],
    )
    sim = hedge_res["simulation"]
    print(
        f"As of {hedge_res['as_of_date']} | Spot={hedge_res['spot']:,.2f} | "
        f"3M Fwd={sim['hedged_forward_rate']:,.2f} | Swap Pts={sim['swap_points']:,.2f} | "
        f"Carry={sim['implied_carry_pct_pa']:.2f}% p.a. | Breakeven={sim['breakeven_condition']}"
    )
    print(hedge_res["forward_curve"].round(2).to_string(index=False))

    print("\n=== 4. EXTERNAL SHOCK STRESS-TEST (DEFAULT SCENARIO) ===")
    shock_res = run_external_shock_simulation(daily_df, monthly_df, spill_res)
    print("Inputs:", shock_res["inputs"])
    print("Projections:", {k: round(v, 3) for k, v in shock_res["projections"].items()})
