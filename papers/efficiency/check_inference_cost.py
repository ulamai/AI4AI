#!/usr/bin/env python3
"""Independent arithmetic checks for LLM Inference Cost Rechecked.

Run with Python 3.9 or later and the standard library. No network, downloads, model
weights or GPU are used. Failing any check raises an exception. All benchmark
inputs are transcriptions of published means. A numerical check of these inputs
is not a statistical validation of the data collection process.
"""
from fractions import Fraction as Q
from itertools import combinations
from math import ceil, log, sqrt


def check(ok, label):
    if not ok:
        raise ValueError(f"Check failed for {label}")


def close(x, expected, tolerance=0.0000005):
    check(abs(x - expected) < tolerance, f"{x} vs {expected}")


def combine(a, b, x):
    return tuple(i + x * (j - i) for i, j in zip(a, b))


def pooled(rows):
    return tuple(sum(col) / Q(len(rows)) for col in zip(*rows))


def multiplier(r):
    p, q, c, d = r
    return q * c / (p * d)


def loss(r, k):
    p, q, c, d = r
    return q * c - k * p * d


def coefficients(rows, k):
    diag = [loss(r, k) for r in rows]
    cross = {}
    for i, j in combinations(range(len(rows)), 2):
        p, q, c, d = rows[i]
        u, v, t, z = rows[j]
        cross[i, j] = q*t + v*c - k*(p*z + u*d)
    return diag, cross


def all_pass(rows, k=Q(2)):
    """Exact nonnegativity test on the entire convex hull, Theorem 1."""
    diag, cross = coefficients(rows, k)
    return min(diag) >= 0 and all(
        h >= 0 or h*h <= 4*diag[i]*diag[j]
        for (i, j), h in cross.items()
    )


def bracket(predicate, hi):
    """Bracket a monotone threshold with rational endpoints."""
    lo, hi = Q(0), Q(hi)
    check(predicate(lo) and not predicate(hi), "initial bisection endpoints")
    for _ in range(50):
        mid = (lo + hi) / 2
        if predicate(mid):
            lo = mid
        else:
            hi = mid
    check(predicate(lo) and not predicate(hi), "final bisection endpoints")
    return lo, hi


def permitted(math, code, share):
    return math + [combine(row, code, share) for row in math]


def favorable(rows, sign):
    # sign +1 favors candidate, -1 disfavors it.
    delta = Q(sign, 2000)
    half = Q(sign, 2)
    return [(p-delta, q+delta, c+half, d-half) for p, q, c, d in rows]


def edge_minimum(a, b):
    """Locate a stationary point numerically, independently of the sign test."""
    p, q, c, d = a
    dp, dq, dc, dd = (y-x for x, y in zip(a, b))
    f = (q*c, q*dc + dq*c, dq*dc)
    g = (p*d, p*dd + dp*d, dp*dd)
    aa = f[2]*g[1] - f[1]*g[2]
    bb = 2*(f[2]*g[0] - f[0]*g[2])
    cc = f[1]*g[0] - f[0]*g[1]
    candidates = [0.0, 1.0]
    if aa:
        discr = bb**2 - 4*aa*cc
        if discr >= 0:
            candidates += [(-bb+sign*sqrt(discr))/(2*aa) for sign in (-1, 1)]
    elif bb:
        candidates.append(float(-cc/bb))
    return min((float(multiplier(combine(a, b, x))), x)
               for x in candidates if 0 <= x <= 1)


# Li et al., https://arxiv.org/abs/2610.25876v1 Tables 1-2, v2 Tables 2-3.
# Probabilities in thousandths. Costs are response tokens. Row order is GSM8K,
# MATH-500, AMC23, OlympiadBench, AIME 2024, AIME 2025, LiveCodeBench v6.
base = [(875,676),(908,3713),(850,5963),(644,7363),(515,10485),(371,11140),(481,8905)]
october = [(929,264),(919,948),(910,1731),(685,2370),(563,4356),(426,5275),(485,5436)]
december = [(925,228),(915,905),(906,1396),(690,2133),(555,4179),(416,5157),(530,5146)]
attnpo = [(924,446),(928,1300),(896,2303),(687,2912),(572,5214),(381,5359)]


def comparison(baseline, new):
    check(len(baseline) == len(new), "aligned inputs")
    return [(Q(p,1000),Q(q,1000),Q(c),Q(d))
            for (p,c),(q,d) in zip(baseline,new)]


def math_audit():
    for idx, trained in enumerate((october, december)):
        rows = comparison(base, trained)
        math, code = rows[:6], rows[6]
        lo, hi = bracket(lambda k: all_pass(math,k), 4)
        edge, i, j = min((edge_minimum(math[i],math[j]),i,j)
                         for i,j in combinations(range(6),2))
        check((i,j) == (0,5), "worst pair")
        close(edge[0], float(lo), 1e-12)
        close(edge[0], (2.316318, 2.361153)[idx])
        close(edge[1]*100, (39.8041,53.4739)[idx], 0.00005)
        close(float(multiplier(pooled(math))), (2.803,2.975)[idx], 0.0005)
        # Round the lower endpoint down and the upper endpoint up.
        scale = 10**10
        lower = (lo*scale)//1
        upper = ceil(hi*scale)
        print(f"IGPO v{idx+1}, minimum M in [{lower/scale:.10f}, {upper/scale:.10f}],"
              f" AIME 2025 share {edge[1]:.8%}")
        for sign in (-1,0,1):
            alt = favorable(rows,sign)
            pred = lambda x: all_pass(permitted(alt[:6],alt[6],x))
            a,b = bracket(pred,1)
            check(multiplier(combine(alt[0],alt[6],b)) < 2, "GSM8K witness")
            print(f"  coding cutoff, rounding corner {sign:+d} = {float(a):.8%}")
            if sign == 0:
                close(float(a)*100, (11.447946,24.334430)[idx])
                # Caps at two decimal places in percent, rounded downward.
                cap = Q((1144,2433)[idx],10000)
                check(pred(cap) and not pred(cap+Q(1,10000)), "safe cap")
            if sign == -1:
                close(float(a)*100, (11.2400,23.8331)[idx], .00005)
        # Table 3 extra charges. Feasible axes against the entire simplex.
        for r in (pooled(math), math[0]):
            p,q,c,d = r
            common, extra = loss(r,2)/(2*p-q), loss(r,2)/(2*p)
            print(f"  b and h limits = {float(common):.5f}, {float(extra):.5f}")
            if r == math[0]:
                check(all_pass([(p,q,c+common,d+common) for p,q,c,d in math]),"b")
                check(all_pass([(p,q,c,d+extra) for p,q,c,d in math]),"h")
    check(all(abs(Q(100*i,160)-91) > Q(1,20) for i in range(161)), "AMC23 denominator")
    rows = comparison(attnpo,december[:6])
    close(float(multiplier(pooled(rows))), 1.258031)
    for sign in (0,1):
        a,b = coefficients(favorable(rows,sign),2)
        d,h = -max(a),-max(b.values())
        check(d > 0 and h > 0, "strict M < 2 for all AttnPO mixtures")
        check(d == Q(("8.794","6.95675")[sign]) and
              h == Q(("454.033","448.2995")[sign]), "AttnPO exact coefficients")
        print(f"AttnPO corner {sign}, minimum diagonal {d}, minimum cross {h}")
    crisp = comparison([(957,4884),(704,16492)], [(957,2107),(588,11804)])
    a,b = bracket(lambda x: all_pass([crisp[0],combine(*crisp,x)]),1)
    close(float(a),.07879,.000005)
    r = combine(*crisp,Q(8,100))
    check(r[3]/r[2] < Q(1,2) and multiplier(r)<2, "CRISP at eight percent")
    print(f"CRISP against 8B, AIME 2025 cutoff {float(a):.6%}")
    check((Q(1)+Q("0.1"))/Q("7.7")==Q(1,7),"CRISP 8B vs 32B quality")
    close((3958+2205)*1.708/(1.575*3022),2.212,.0005)
    close((3061+1370)*1.708/(1.672*3022),1.498,.0005)


def other_models():
    # https://arxiv.org/pdf/2612.00514v1 p.25 Table 12. Units of 0.01 point.
    lfm = [4560,6864,5140,3700,3842,2820,4129,7139,8036,3257,6801,4340,2300,
           1292,7346,3174,2847,9666,7303,9372,8910,6337,717,1390,50,707,9293,5283,6556]
    qwen = [3577,6653,5187,3800,2894,2897,1510,6283,7641,4267,6711,5120,3500,
            1798,6986,3443,3160,9208,4884,8920,8444,8040,1641,1750,-2800,1317,5259,6200,8711]
    check((sum(lfm),sum(qwen))==(143171,137001),"LFM3 totals")
    for skip in [(),(24,26),(24,25,26)]:
        def score(v):
            return sum(x for i,x in enumerate(v) if i not in skip)/(100*(len(v)-len(skip)))
        diff = score(lfm)-score(qwen)
        print(f"LFM3, Qwen, change ({29-len(skip)} scores) = "
              f"{score(lfm):.6f}, {score(qwen):.6f}, {diff:+.6f}")
        check((diff > 0) == (len(skip)==0),"LFM3 ranking")
    close(diff,-.04)
    # https://huggingface.co/incoai/Qwen3.8-27B-DFlash2
    # AR, MTP, DSpark and DFlash 2, all in output tokens/second.
    speeds = [
        [(68.9,178.5,185.3,236.1),(69,172.8,174.5,230.7),(69,151.9,159.9,214.6),
         (69,153.1,163.3,226.9),(68.9,134.9,137.6,184)],
        [(467.2,1022.1,1040.8,1328.7),(480,1023.5,1025.8,1368.3),
         (483.4,934.2,956.5,1291.5),(478,938.1,974.1,1328),(480.5,835.2,802.3,1090.2)],
        [(1329.8,1381.1,1506.5,1922.5),(1505.8,1415.6,1429,1951.8),
         (1546.5,1296.8,1330.1,1799),(1507.7,1314.9,1361.3,1886.8),
         (1507.4,1159.7,1115.5,1525.3)]]
    for concurrency, group in zip((1,8,32), speeds):
        ratios = [r[3]/max(r[:3]) for r in group]
        print(f"DFlash 2, concurrency {concurrency}", [round(x,3) for x in ratios])
        check(max(ratios) < 1.39 and min(ratios)>1,"DFlash comparison")
    close(8.86/3.95,2.24,.005)
    close(8.86/4.82,1.84,.005)
    close(6193859*11006/(6166407*8712),1.269,.0005)
    close(.600*52.58/(.619*22.35),2.280,.0005)
    close(60.2*56.015/(62.75*26.875),1.9995793,.0000001)
    dory = 98.69*165.6/(74.4*96.4)
    close(dory,2.279,.0005)
    close(dory*72/192,.855,.0005)
    check((Q("5.44")-Q(".015"))*50//1 == 271,"rounding a time allowance")


def agents_and_statistics():
    # https://arxiv.org/html/2604.22750v4, Tables 10 and 20.
    mini = [.47,.21,.34,.36]
    for oh in [[1.67,.74,2.84,.84],[1.67,4.09,12.01,.84]]:
        mean = 1-sum(x/y for x,y in zip(mini,oh))/4
        pooled_saving = 1-sum(mini)/sum(oh)
        print(f"Mean saving {mean:.4%}, pooled saving {pooled_saving:.4%}")
    z0,z1=.95*1603.4,.95*334.6
    close(91.3*z0/(90.1*(z1+200)),2.98,.005)
    close(91.3*(z0+200)/(90.1*z1),5.49,.005)
    check((4*1+2*7)/8 < .75*(1+7)/2,"unequal coverage example")
    # https://arxiv.org/html/2610.23056v1 Tables B.2-B.5.
    # GPQA, MMLU and the three MedQA variants.
    def mix(row):
        return (sum(row[:2])+sum(row[2:])/3)/3
    x,y = mix([53.67,83.18,83.03,82.76,69.34]),mix([52.86,83.93,84.68,81.74,69.99])
    t,u = mix([13.30,3.04,7.68,8.54,9.44]),mix([48.94,25.75,36.88,36.13,43.98])
    check(x < 74 and y < 74,"74% threshold")
    close(x*u/(y*t),4.56,.005)
    print(f"Three families, scores {x:.4f}, {y:.4f}, times {t:.4f}, {u:.4f}")
    # Tables 20 and 21 and equation (7) of the audited manuscript.
    close(.915/(.925*.435),2.274,.0005)
    close(.915/(.925*.470),2.105,.0005)
    close(1/.5394,1.854,.0005)
    e = sqrt(log(100)/2000)
    y0,y1 = 880/1000,900/1000
    c0,c1 = (880*.675+20*.8+100*.9)/1000,(880*.2+20*.3+100*.43)/1000
    lower = (y1-e)*(c0-e)/((y0+e)*(c1+e))
    upper = 1-.01**(1/1000)
    close(lower,2.19293,.000005)
    close(upper,.004595)
    print(f"Synthetic lower multiplier {lower:.8f}, upper loss probability {upper:.8f}")
    check(ceil(2*log(100)/.01**2)==92104,"sample bound")
    check(ceil(log(.01)/log(.95))==90,"deadline count")
    e = sqrt(log(600)/60)
    lb = (.416-e)*(11140-16384*e)/((.371+e)*(5157+16384*e))
    close(lb,.071,.0005)
    print(f"Hypothetical 30-block lower bounds {lb:.6f} and {.045-2*e:.6f}")


if __name__ == "__main__":
    math_audit()
    other_models()
    agents_and_statistics()
    print("All checks passed.")
