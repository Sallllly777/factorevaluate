"""Ex post cohort outcomes only. Never use this table to construct a signal."""
import numpy as np
import pandas as pd


def delayed_outcomes(opens, factors, ledger):
    """Earliest observed open on or after intended sale; no fill of missing entries."""
    if not opens.index.equals(factors.index) or not opens.columns.equals(factors.columns):
        raise ValueError("Misaligned event inputs")
    price = opens * factors
    # Following observations are intentionally used for evaluation only.
    sell = price.bfill().shift(-2)
    outcomes = sell / price.shift(-1) - 1
    conditional = outcomes.copy()
    for e in ledger:
        sym = e["symbol"]
        dt = pd.Timestamp(e["last_active"])
        i = price.index.get_loc(dt)
        if i == 0 or price[sym].iloc[i+1:].notna().any():
            raise ValueError("Terminal event incompatible with calendar")
        if e["type"] == "exchange":
            conditional.loc[price.index[i-1], sym] = e["conditional_value"] / opens.loc[dt,sym] - 1
    return outcomes, conditional


def cohort_table(rank, k, days, opens, labels, later, scenario, ledger):
    """Equal capital per original slot. Unfilled buys keep cash. No return assigned to
    unresolved exits. Report unknowns and use a flat mark only for a separate scenario."""
    long = rank.gt(rank.count(axis=1)-k, axis=0)
    short = rank.le(k, axis=0)
    chosen = (long | short).loc[days]
    entered = chosen & opens.shift(-1).loc[days].notna()
    no_sale = entered & labels.loc[days].isna()
    pending = no_sale & scenario.loc[days].isna()
    weights = (long.astype(float)-short.astype(float)).loc[days].div(k.loc[days],axis=0)
    def bp(returns):
        return float((weights * returns.loc[days].fillna(0)).sum(axis=1).mean()*10000)
    marked = bp(labels)
    resumed = bp(later)
    converted = bp(scenario)
    details = []
    for e in ledger:
        sym = e["symbol"]
        i = opens.index.get_loc(pd.Timestamp(e["last_active"]))-1
        day = opens.index[i]
        if day in days and no_sale.loc[day,sym]:
            ret = scenario.loc[day,sym]
            details.append(dict(symbol=sym,signal=str(day.date()),weight=float(weights.at[day,sym]),
                                entry_open=float(opens.at[opens.index[i+1],sym]),
                                conditional_return=None if np.isnan(ret) else float(ret)))
    return dict(unresolved=int(pending.sum().sum()), resumed=int((no_sale & later.loc[days].notna()).sum().sum()),
                flat_mark_bp=marked, resume_only_bp=resumed, with_exchange_bp=converted,
                exchange_effect_bp=converted-resumed, details=details)
