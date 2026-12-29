# Finite-budget validation lock

2026-12-29 04:49:00 UTC (workspace clock)

Exploration used search.csv and extra.csv plus deterministic scouting. Fresh rows were chosen with knowledge of those results and the predictions. No fresh trajectories yet. All simulations exclude rho=.01. Seeds and sample sizes in fresh.in, arm 1 uses seed+1. Independent arms. Forecasts in forecast.csv are frozen for every row and budget. Only target=1 enters target comparisons. Use first post-update M probability ≥.1, gap = full minus reduced. Report confirmation by 20 consecutive updates as sensitivity. No eventual claims.

* Primary G=2, rho=.03, b=.30, A=1, C=5, lambda=15/11, eta=.016, sample SD, 100000 updates. Equation (4) plug-in predicts .744 vs .337. Meaningful if two-sided 95% Newcombe lower bound on gap exceeds .10. Quantitative pass if absolute error ≤.10 for each arm and the gap. These are point-estimate tolerances. Also score the gap alone.
* Secondary. Predict ≥24/32 simultaneous perturbation corners with estimated gap ≥.10 (formula flags 28), ≥.10 on all five slope grid points from −.06 through +.06 except −.06, and <.10 at both ±.18. Original scaling cells should have gaps below .05. Score three alternate balanced tests (.02,.025,.04) by same quantitative rule. Report all, including misses.
* Practical timing tests. Predict gaps above .50 at 1000 for small2 and small8 via local moments, with the same quantitative tolerance. These test a transient and do not test the singular limit.
* Descriptive MAEs at target N for rows 0–46 (central, slopes, corners, steps), 47–53 (original and alternate balance), 54–77 (transfer). Compare equation (4) wherever present, local moments, gap=0, and nearest development rates. Also score all nine common budgets for 0–46 to show horizon sensitivity. Report sensitivity to floors and ceilings. No selection by fresh outcomes for primary analyses. Other analyses exploratory.
