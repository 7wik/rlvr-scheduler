"""Power of McNemar's exact test (two-sided, alpha=0.05).
Model: each task is independently 'b' (A yes, B no) w.p. pb, 'c' w.p. pc, else concordant.
Exact power = sum over n_d ~ Binomial(N, pb+pc) of P(reject | n_d), where
b | n_d ~ Binomial(n_d, pb/(pb+pc)) and the test is the exact binomial test of b vs n_d/2."""
import numpy as np
from scipy.stats import binom, binomtest, norm

ALPHA = 0.05

def reject_region(nd):
    # b values for which the two-sided exact McNemar test rejects
    if nd == 0:  # no discordant pairs: the test cannot reject (scipy >= 1.17 refuses binomtest with n = 0)
        return np.array([False])
    return np.array([binomtest(k, nd, 0.5).pvalue <= ALPHA for k in range(nd + 1)])

_cache = {}
def cond_power(nd, q):
    if nd not in _cache:
        _cache[nd] = reject_region(nd)
    r = _cache[nd]
    return binom.pmf(np.arange(nd + 1), nd, q)[r].sum()

def exact_power(N, pb, pc):
    pd = pb + pc; q = pb / pd
    nds = np.arange(N + 1)
    w = binom.pmf(nds, N, pd)
    return sum(w[i] * cond_power(i, q) for i in nds if w[i] > 1e-12)

def approx_N(pb, pc, power=0.8):
    # Connor (1987) normal-approximation sample size
    pd = pb + pc; d = pb - pc
    za, zb = norm.ppf(1 - ALPHA / 2), norm.ppf(power)
    return (za * np.sqrt(pd) + zb * np.sqrt(pd - d * d)) ** 2 / d ** 2

print("observed p-value b=12,c=7:", binomtest(12, 19, 0.5).pvalue)
pb, pc = 12 / 50, 7 / 50
print("power at N=50 for observed effect:", exact_power(50, pb, pc))
for N in [50, 100, 200, 300, 400, 500]:
    print("N", N, "power", round(exact_power(N, pb, pc), 3))
# smallest N with 80% exact power
for N in range(200, 400, 2):
    if exact_power(N, pb, pc) >= 0.8:
        print("exact N for 80%:", N, "expected discordant", N * (pb + pc)); break
print("Connor approx N:", approx_N(pb, pc))
# conditional: discordant pairs needed if q = 12/19
for nd in range(10, 200):
    if cond_power(nd, 12 / 19) >= 0.8:
        print("discordant needed (q=12/19):", nd); break
# minimum detectable difference at N=200/500 keeping 38% discordant
for N in [50, 200, 500]:
    pd = 0.38
    for d in np.arange(0.01, 0.38, 0.005):
        pb2, pc2 = (pd + d) / 2, (pd - d) / 2
        if exact_power(N, pb2, pc2) >= 0.8:
            print("N", N, "MDE (pd=0.38):", round(d, 3)); break
# MDE with fewer discordant (pd=0.20)
for N in [200, 500]:
    pd = 0.20
    for d in np.arange(0.01, 0.2, 0.005):
        if exact_power(N, (pd + d) / 2, (pd - d) / 2) >= 0.8:
            print("N", N, "MDE (pd=0.20):", round(d, 3)); break
