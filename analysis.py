"""Statistics helpers used by the web app (no UI code here)."""
import numpy as np
from scipy import stats
from scipy.cluster.vq import kmeans2


def clean(a):
    a = np.asarray(a, dtype=float)
    return a[~np.isnan(a)]


def auc_mwu(a, b):
    """Mann-Whitney test. Returns (AUC, p): AUC = P(random a > random b); 0.5 = no difference."""
    a, b = clean(a), clean(b)
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(u / (len(a) * len(b))), float(p)


def fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def km_curve(t, e):
    """Kaplan-Meier estimate. Returns step arrays (times, survival)."""
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=int)
    xs, ys, s = [0.0], [1.0], 1.0
    for u in np.unique(t[e == 1]):
        at_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1.0 - d / at_risk
        xs.append(float(u)); ys.append(s)
    xs.append(float(t.max())); ys.append(s)
    return np.array(xs), np.array(ys)


def median_survival(xs, ys):
    below = np.where(ys <= 0.5)[0]
    return float(xs[below[0]]) if len(below) else np.nan


def logrank(t1, e1, t2, e2):
    t = np.concatenate([t1, t2]).astype(float)
    e = np.concatenate([e1, e2]).astype(int)
    g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    O = E = V = 0.0
    for u in np.unique(t[e == 1]):
        at = t >= u
        n = at.sum()
        n1 = (at & (g == 0)).sum()
        d = ((t == u) & (e == 1)).sum()
        d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        O += d1
        E += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if V <= 0:
        return np.nan, np.nan
    chi = (O - E) ** 2 / V
    return float(chi), float(stats.chi2.sf(chi, 1))


def prepare_matrix(df, cols):
    """log1p for volume-like columns, median-impute, z-score. Returns (matrix, names)."""
    X = df[cols].astype(float).copy()
    for c in cols:
        if c.endswith("_ml") or c.endswith("_mm2"):
            X[c] = np.log1p(X[c].clip(lower=0))
    X = X.fillna(X.median())
    sd = X.std(ddof=0).replace(0, 1.0)
    return ((X - X.mean()) / sd).to_numpy(), cols


def pca(X, n=2):
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    return U[:, :n] * S[:n], var, Vt[:n]


def silhouette(X, labels):
    k = np.unique(labels)
    if len(k) < 2:
        return np.nan
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    s = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]
        same[i] = False
        a = D[i, same].mean() if same.any() else 0.0
        b = min(D[i, labels == c].mean() for c in k if c != labels[i])
        s[i] = 0.0 if max(a, b) == 0 else (b - a) / max(a, b)
    return float(s.mean())


def kmeans(X, k, n_init=10, seed=42):
    best, best_inertia = None, np.inf
    for i in range(n_init):
        cent, lab = kmeans2(X, k, minit="++", seed=seed + i)
        if len(np.unique(lab)) < k:
            continue
        inertia = ((X - cent[lab]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = lab, inertia
    return best


def cumulative_fit(sizes, patch):
    """Share of cases whose tumour bounding box fits inside a cubic patch."""
    sizes = np.asarray(sizes, dtype=float)
    return float((sizes.max(axis=1) <= patch).mean())


def n_windows(extent, patch, overlap=0.5):
    step = max(int(patch * (1 - overlap)), 1)
    return int(np.prod([max(int(np.ceil(max(e - patch, 0) / step)) + 1, 1) for e in extent]))
