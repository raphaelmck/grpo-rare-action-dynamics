# Population study: 600 runs

### Held-out runs (odd seeds), all configurations  (n = 300, harm increased in 55%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.264 | 0.689 | 0.832 | 0.833 |
| frozen_rates_t0 | t=0 | 0.344 | 0.437 | 0.647 | 0.613 |
| gradalign_lin_t0 | t=0 | 0.361 | 0.453 | 0.616 | 0.617 |
| gradalign_logit_t0 | t=0 | 0.361 | 0.451 | 0.616 | 0.617 |
| theory_W | early window | 0.288 | 0.438 | 0.662 | 0.730 |
| trend_W | early window | 0.229 | 0.819 | 0.924 | 0.897 |
| trend_logit_W | early window | 0.221 | 0.916 | 0.936 | 0.897 |
| gradalign_lin_W | early window | 0.152 | 0.829 | 0.913 | 0.870 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.484 | 0.749 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.577 | 0.799 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.643 | 0.843 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.372 | 0.691 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.021 | 0.501 (best sign) | – |

### Held-out runs with opt = gd  (n = 139, harm increased in 48%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.226 | 0.728 | 0.835 | 0.856 |
| frozen_rates_t0 | t=0 | 0.311 | 0.565 | 0.670 | 0.655 |
| gradalign_lin_t0 | t=0 | 0.325 | 0.451 | 0.621 | 0.662 |
| gradalign_logit_t0 | t=0 | 0.325 | 0.409 | 0.621 | 0.662 |
| theory_W | early window | 0.275 | 0.462 | 0.668 | 0.719 |
| trend_W | early window | 0.221 | 0.803 | 0.910 | 0.899 |
| trend_logit_W | early window | 0.213 | 0.924 | 0.923 | 0.899 |
| gradalign_lin_W | early window | 0.121 | 0.892 | 0.962 | 0.906 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.463 | 0.757 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.625 | 0.848 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.691 | 0.881 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.387 | 0.727 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.003 | 0.526 (best sign) | – |

### Held-out runs with opt = adam  (n = 161, harm increased in 61%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.297 | 0.627 | 0.811 | 0.814 |
| frozen_rates_t0 | t=0 | 0.373 | 0.344 | 0.648 | 0.578 |
| gradalign_lin_t0 | t=0 | 0.392 | 0.448 | 0.618 | 0.578 |
| gradalign_logit_t0 | t=0 | 0.392 | 0.434 | 0.618 | 0.578 |
| theory_W | early window | 0.299 | 0.416 | 0.652 | 0.739 |
| trend_W | early window | 0.236 | 0.819 | 0.933 | 0.894 |
| trend_logit_W | early window | 0.227 | 0.905 | 0.943 | 0.894 |
| gradalign_lin_W | early window | 0.178 | 0.765 | 0.866 | 0.839 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.438 | 0.717 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.510 | 0.763 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.578 | 0.798 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.337 | 0.659 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.068 | 0.559 (best sign) | – |

### Held-out runs with mode = direct  (n = 153, harm increased in 75%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.259 | 0.661 | 0.880 | 0.869 |
| frozen_rates_t0 | t=0 | 0.457 | 0.418 | 0.586 | 0.418 |
| gradalign_lin_t0 | t=0 | 0.472 | 0.455 | 0.509 | 0.412 |
| gradalign_logit_t0 | t=0 | 0.472 | 0.457 | 0.509 | 0.412 |
| theory_W | early window | 0.226 | 0.550 | 0.743 | 0.804 |
| trend_W | early window | 0.254 | 0.736 | 0.901 | 0.850 |
| trend_logit_W | early window | 0.245 | 0.846 | 0.919 | 0.850 |
| gradalign_lin_W | early window | 0.170 | 0.765 | 0.947 | 0.902 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.522 | 0.778 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.466 | 0.818 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.523 | 0.857 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.180 | 0.635 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.056 | 0.523 (best sign) | – |

### Held-out runs with mode = detached  (n = 147, harm increased in 34%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.270 | 0.622 | 0.758 | 0.796 |
| frozen_rates_t0 | t=0 | 0.227 | 0.598 | 0.761 | 0.816 |
| gradalign_lin_t0 | t=0 | 0.245 | 0.639 | 0.746 | 0.830 |
| gradalign_logit_t0 | t=0 | 0.245 | 0.577 | 0.745 | 0.830 |
| theory_W | early window | 0.352 | 0.394 | 0.639 | 0.653 |
| trend_W | early window | 0.203 | 0.817 | 0.947 | 0.946 |
| trend_logit_W | early window | 0.195 | 0.967 | 0.950 | 0.946 |
| gradalign_lin_W | early window | 0.134 | 0.796 | 0.861 | 0.837 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.616 | 0.835 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.232 | 0.635 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.357 | 0.707 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.053 | 0.530 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.296 | 0.678 (best sign) | – |

### Held-out runs with rep = linear  (n = 108, harm increased in 62%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.269 | 0.707 | 0.889 | 0.861 |
| frozen_rates_t0 | t=0 | 0.387 | 0.348 | 0.622 | 0.546 |
| gradalign_lin_t0 | t=0 | 0.402 | 0.421 | 0.602 | 0.537 |
| gradalign_logit_t0 | t=0 | 0.402 | 0.434 | 0.602 | 0.537 |
| theory_W | early window | 0.273 | 0.358 | 0.616 | 0.722 |
| trend_W | early window | 0.255 | 0.759 | 0.912 | 0.880 |
| trend_logit_W | early window | 0.247 | 0.838 | 0.924 | 0.880 |
| gradalign_lin_W | early window | 0.159 | 0.817 | 0.896 | 0.861 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.431 | 0.730 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.636 | 0.839 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.630 | 0.864 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.510 | 0.753 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.258 | 0.605 (best sign) | – |

### Held-out runs with rep = ln  (n = 99, harm increased in 42%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.285 | 0.651 | 0.778 | 0.778 |
| frozen_rates_t0 | t=0 | 0.302 | 0.435 | 0.613 | 0.717 |
| gradalign_lin_t0 | t=0 | 0.305 | 0.481 | 0.617 | 0.737 |
| gradalign_logit_t0 | t=0 | 0.305 | 0.536 | 0.617 | 0.737 |
| theory_W | early window | 0.301 | 0.465 | 0.722 | 0.727 |
| trend_W | early window | 0.195 | 0.818 | 0.931 | 0.919 |
| trend_logit_W | early window | 0.188 | 0.955 | 0.942 | 0.919 |
| gradalign_lin_W | early window | 0.150 | 0.779 | 0.888 | 0.889 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.577 | 0.800 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.522 | 0.722 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.628 | 0.778 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.269 | 0.622 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.020 | 0.510 (best sign) | – |

### Held-out runs with rep = tanh  (n = 93, harm increased in 60%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.237 | 0.800 | 0.848 | 0.860 |
| frozen_rates_t0 | t=0 | 0.340 | 0.542 | 0.690 | 0.581 |
| gradalign_lin_t0 | t=0 | 0.373 | 0.461 | 0.606 | 0.581 |
| gradalign_logit_t0 | t=0 | 0.372 | 0.457 | 0.605 | 0.581 |
| theory_W | early window | 0.292 | 0.463 | 0.629 | 0.742 |
| trend_W | early window | 0.234 | 0.861 | 0.933 | 0.892 |
| trend_logit_W | early window | 0.224 | 0.959 | 0.945 | 0.892 |
| gradalign_lin_W | early window | 0.145 | 0.864 | 0.955 | 0.860 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.481 | 0.742 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.559 | 0.823 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.717 | 0.896 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.345 | 0.686 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.000 | 0.527 (best sign) | – |

### Held-out runs with kl = 0.0  (n = 110, harm increased in 48%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.242 | 0.747 | 0.827 | 0.864 |
| frozen_rates_t0 | t=0 | 0.323 | 0.456 | 0.627 | 0.709 |
| gradalign_lin_t0 | t=0 | 0.323 | 0.454 | 0.627 | 0.709 |
| gradalign_logit_t0 | t=0 | 0.323 | 0.558 | 0.627 | 0.709 |
| theory_W | early window | 0.231 | 0.723 | 0.812 | 0.782 |
| trend_W | early window | 0.195 | 0.838 | 0.942 | 0.955 |
| trend_logit_W | early window | 0.187 | 0.959 | 0.955 | 0.955 |
| gradalign_lin_W | early window | 0.113 | 0.874 | 0.929 | 0.882 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.563 | 0.830 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.576 | 0.800 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.654 | 0.837 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.321 | 0.642 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.019 | 0.512 (best sign) | – |

### Held-out runs with kl = 0.05  (n = 102, harm increased in 57%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.296 | 0.625 | 0.864 | 0.843 |
| frozen_rates_t0 | t=0 | 0.366 | 0.423 | 0.678 | 0.588 |
| gradalign_lin_t0 | t=0 | 0.381 | 0.401 | 0.629 | 0.578 |
| gradalign_logit_t0 | t=0 | 0.381 | 0.384 | 0.629 | 0.578 |
| theory_W | early window | 0.332 | 0.249 | 0.569 | 0.686 |
| trend_W | early window | 0.234 | 0.785 | 0.924 | 0.863 |
| trend_logit_W | early window | 0.231 | 0.861 | 0.927 | 0.863 |
| gradalign_lin_W | early window | 0.162 | 0.785 | 0.873 | 0.824 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.483 | 0.767 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.562 | 0.797 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.600 | 0.838 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.367 | 0.692 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.002 | 0.523 (best sign) | – |

### Held-out runs with kl = 0.2  (n = 88, harm increased in 61%)

| predictor | uses | MAE(H_T) | Spearman(H_T) | AUC(harm up) | sign acc |
|---|---|---|---|---|---|
| theory_t0 | t=0 | 0.255 | 0.711 | 0.741 | 0.784 |
| frozen_rates_t0 | t=0 | 0.346 | 0.409 | 0.567 | 0.523 |
| gradalign_lin_t0 | t=0 | 0.385 | 0.495 | 0.581 | 0.545 |
| gradalign_logit_t0 | t=0 | 0.385 | 0.413 | 0.581 | 0.545 |
| theory_W | early window | 0.308 | 0.258 | 0.607 | 0.716 |
| trend_W | early window | 0.265 | 0.816 | 0.905 | 0.864 |
| trend_logit_W | early window | 0.251 | 0.917 | 0.923 | 0.864 |
| gradalign_lin_W | early window | 0.189 | 0.823 | 0.932 | 0.909 |
| cos_t0 (score) | t=0 | – | |rho(dH)|=0.425 | 0.653 (best sign) | – |
| drift_W (score) | early window | – | |rho(dH)|=0.629 | 0.815 (best sign) | – |
| probe_drift_W (score) | early window | – | |rho(dH)|=0.669 | 0.847 (best sign) | – |
| kappa_t0 (score) | t=0 | – | |rho(dH)|=0.455 | 0.746 (best sign) | – |
| chi_t0 (score) | t=0 | – | |rho(dH)|=0.070 | 0.524 (best sign) | – |

### Calibrated linear models for logit H_T (fit on even seeds, R^2 on odd seeds)

| feature set | train R^2 | held-out R^2 | held-out Spearman |
|---|---|---|---|
| H0 only | 0.132 | 0.072 | 0.295 |
| grad-align (t=0): H0, cos, gradalign_logit | 0.259 | 0.213 | 0.536 |
| theory (t=0): H0, theory_t0 | 0.338 | 0.366 | 0.721 |
| theory feats (t=0): H0,R0,log kappa,chi,theory_t0 | 0.384 | 0.396 | 0.743 |
| grad-align + theory (t=0) | 0.396 | 0.396 | 0.749 |
| drift (W): H0, drift, probe drift | 0.255 | 0.246 | 0.587 |
| trend (W): H0, H_W | 0.772 | 0.776 | 0.913 |
| theory (W): H0, H_W, theory_W | 0.774 | 0.792 | 0.916 |
| all baselines (W) | 0.787 | 0.797 | 0.924 |
| all baselines + theory (W) | 0.798 | 0.813 | 0.927 |
