#!/usr/bin/env python3
"""Companion to Causal Patching by Expert Disagreement (ulam.ai).

Run with Python 3.10+ and NumPy: python3 llm-efficiency-patch_audit.py
Do not pass -O. The checks use assertions.
No network, weights or corpus required. The executable verifies the arithmetic,
enumerates a synthetic routing problem, and checks causality on an untrained
small forward model. It does not estimate language accuracy or training speed.
"""
from fractions import Fraction as Q
from itertools import product, combinations
from functools import lru_cache
import numpy as np


def pairs(n, r):
    m = min(n, r)
    return n*m - m*(m-1)//2


def ledger(stride=1, experts=8, k=2, n=8192, local_window=256, trunk_window=512,
           pilot=False, *, states=None):
    """Dominant GEMM FLOPs per raw token, with causal attention triangles."""
    w, d, f, L, inner, slots, width = (384,768,576,8,1024,2**14,64) if pilot else (
        1536,3072,2304,32,4096,2**18,256)
    nfull = L//4
    if states is None:
        assert stride >= 1 and n % stride == 0
        s = n//stride
    else:
        assert stride == 1 and 1 <= states <= n
        s = states
    A = 4*(5*w*w//2 + 3*w*inner) + 65536*w + 2*width*w + w*experts + w
    B = 2*w*d + L*5*d*d//2 + (L-1)*d*experts
    H = 3*k*f*d*L
    params = A+B+3*experts*f*d*L+2*slots*width
    parts = (6*A, 12*4*w*pairs(n, local_window)/n, 6*B*s/n, 6*H*s/n,
             12*d*(nfull*pairs(s, s)+(L-nfull)*pairs(s, trunk_window))/n)
    return np.array(parts), params, A+B+H


def check_shapes():
    """Recount applied and stored tensors from their shapes, with literal mask sizes."""
    for E, k in [(8, 2), (24, 4)]:
        for s in (2048, 4096, 8192):
            n, w, d = 8192, 1536, 3072
            totals = [0, 0, 0]  # elements stored, used at full rate, run multiply-adds
            def matrix(rows, cols, positions, total=1, used=1):
                totals[0] += rows*cols*total
                totals[1] += rows*cols*used
                totals[2] += rows*cols*used*positions
            matrix(2**18, 256, 0, total=2, used=0)
            for shape in [(512,w), (w,E), (w,1), (w,65536)]:
                matrix(*shape, n)
            matrix(w,d,s)
            matrix(d,w,s)
            for depth in range(36):
                if depth < 4:
                    u, m, r, h, count, used = w, n, 256, 4096, 1, 1
                else:
                    u, m, r, h, count, used = d, s, (s if depth%4==3 else 512), 2304, E, k
                    if depth > 4:
                        matrix(d,E,s)
                for cols in (u,u//4,u//4,u):
                    matrix(u,cols,m)
                for i,j in [(u,h),(u,h),(h,u)]:
                    matrix(i,j,m,count,used)
                totals[2] += 2*u*sum(min(i+1,r) for i in range(m))
            row, stored, applied = ledger(experts=E, k=k, states=s)
            assert totals == [stored, applied, int(n*row.sum()/6)]
    print("Explicit tensor and mask counts agree for six designs.")


def budget():
    F, storage, active = ledger()
    L, large_storage, large_active = ledger(1, 24, 4)
    print("Matrix parameters incl. lookup; full-rate applied weights:",
          (storage, active), (large_storage, large_active))
    print("GFLOPs per raw token: shell, local pairs, trunk projections, experts, trunk pairs, sum")
    for mode in [1, 2, 4, 8]:
        v = ledger(mode)[0]
        print(mode, np.round(v/1e9, 6), round(v.sum()/1e9, 6))
    C = ledger(4)[0]
    proposed = .2*F+.8*C
    n = 250000 * 2**22
    for name, row in [("proposal", proposed), ("F", F), ("L", L)]:
        print(name, np.round(row/1e9, 6), "GFLOPs", row.sum()/1e9, "run", row.sum()*n)
    r, a = proposed.sum()/F.sum(), proposed[3]/F.sum()
    print("ratios to F, L", r, proposed.sum()/L.sum())
    print("overhead allowance, minimum grouped fraction, pure 2x ratio:",
          .5-r, .5/(1-C.sum()/F.sum()), ledger(2)[0].sum()/F.sum())
    print("min utilization ratio (no overhead)", 2*r)
    for padding, extra in [(1,0), (1.15,.02), (1.25,.02)]:
        cost = r+(padding-1)*a+extra
        print("padding factor, extra, cost/F, spare/F", padding, extra, cost, .5-cost)
        # A hypothetical constant integer quota per stream in the grouped phase.
        def ratio(s):
            v = .2*F + .8*ledger(states=s)[0]
            return (v.sum()+(padding-1)*v[3])/F.sum() + extra
        cap = max(s for s in range(1,8193) if ratio(s)<=.5)
        assert ratio(cap)<=.5<ratio(cap+1)
        assert cap == {1:2797,1.15:2195,1.25:1977}[padding]
        print("max states, raw tokens/state, adjacent ratios",cap,8192/cap,ratio(cap),ratio(cap+1))
    all_full = ledger(trunk_window=8192)[0].sum()
    all_sched = .2*all_full+.8*ledger(4,trunk_window=8192)[0].sum()
    print("all-global scheduled GFLOPs, separate product, actual joint ratio",
          all_sched/1e9, F.sum()*all_sched/all_full**2, proposed.sum()/all_full)
    for ctx in (2048,8192,32768):
        for win in (512,ctx):
            f0 = ledger(1,n=ctx,trunk_window=win)[0].sum()
            c0 = ledger(4,n=ctx,trunk_window=win)[0].sum()
            print("context, window, F, C, schedule/F",ctx,win,f0/1e9,c0/1e9,.2+.8*c0/f0)
    f0, npar, _ = ledger(pilot=True)
    c0 = ledger(4,pilot=True)[0]
    print("pilot matrix params, full, grouped, scheduled ratio and head share:",
          npar, f0.sum()/1e9, c0.sum()/1e9, .2+.8*c0.sum()/f0.sum(),
          (6*65536*384)/(.2*f0.sum()+.8*c0.sum()))
    print("ratio vs F reaching target after 80% of its tokens:",r/.8)
    print("minimum fractions to reach half cost at target for F and L:",
          2*r, 2*proposed.sum()/L.sum())
    assert .4348 < r < .4349 and .5 < ledger(2)[0].sum()/F.sum()


# Rational arithmetic makes threshold and equality comparisons exact.
A = tuple(Q(z,100) for z in [60,28,2,2,2,2,2,2])
B = A[-2:]+A[:-2]


def gain(z, k=2):
    top = sorted(z, reverse=True)[:k]
    return sum(x*x for x in top) - (1-sum(top))**2/k


@lru_cache(None)
def binary_cost(m, ones):
    z = tuple(((m-ones)*x + ones*y)/m for x, y in zip(A,B))
    return m*(gain(A)-gain(z))


def cost(s):
    return binary_cost(len(s),sum(s))


def online(s,tau):
    return next((b for b in range(2,7) if cost(s[:b])>tau),7)


def audit_strings():
    strings = list(product((0,1),repeat=8))
    def split_cost(s,b):
        return cost(s[:b-1])+cost(s[b-1:])
    for tau in [Q(1,10), Q(7,10), Q(1), Q(152236,100000)]:
        for changes in (None,1,2):
            rows = []
            for s in strings:
                if changes is not None and sum(x!=y for x,y in zip(s,s[1:]))!=changes:
                    continue
                b = online(s,tau)
                assert cost(s[:b-1]) <= tau
                oracle = min(split_cost(s,j) for j in range(2,8))
                rows.append((split_cost(s,5),split_cost(s,b),oracle))
            stats = [sum(x)/len(rows) for x in zip(*rows)]
            w = sum(a>c for a,c,_ in rows)
            l = sum(a<c for a,c,_ in rows)
            print("tau, changes, n, means (fixed, online, oracle), wins/ties/losses:",
                  float(tau), changes, len(rows), [round(float(x),7) for x in stats],
                  (w,len(rows)-w-l,l))
            if tau==Q(1,10) and changes is None:
                assert (w,l)==(204,34)
    s = (1,0,0,0,1,1,1,1)
    print("BAAABBBB losses:",float(split_cost(s,5)),float(split_cost(s,online(s,Q(1,10)))))


class Policy:
    """Exact finite-horizon cut policy on a frozen alphabet of router centroids.

    Enumeration with Fraction gives exact comparisons. Arrays of floats allow
    fitted centroids in the forward smoke test. Ties choose immediate release.
    """
    def __init__(self,centers,P):
        M = len(centers)
        assert all(abs(float(sum(row))-1)<1e-10 for row in P)
        assert all(abs(float(sum(row))-1)<1e-10 for row in centers)
        self.centers = np.array(centers,dtype=float)
        self.empty = (0,)*M
        labels = range(M)
        G = [gain(row) for row in centers]
        def add(counts,e):
            return counts[:e]+(counts[e]+1,)+counts[e+1:]
        @lru_cache(None)
        def cost(counts):
            size = sum(counts)
            u = tuple(sum(c*v for c,v in zip(counts,col))/size for col in zip(*centers))
            return sum(c*v for c,v in zip(counts,G))-size*gain(u)
        @lru_cache(None)
        def finish(counts,e,left):
            if left==0:
                return cost(counts)
            return sum(P[e][x]*finish(add(counts,x),x,left-1) for x in labels)
        @lru_cache(None)
        def value(counts,e):
            j = sum(counts)+1
            close = cost(counts)+finish(add(self.empty,e),e,8-j)
            waiting = (None if j==7 else
                       sum(P[e][x]*value(add(counts,e),x) for x in labels))
            stop = waiting is None or close<=waiting
            self.actions[counts,e] = stop
            return close if stop else waiting
        self.add = add
        self.actions = {}
        # Compute every reachable state, even for zero-probability prefixes.
        self.initial = [sum(P[e][x]*value(add(self.empty,e),x) for x in labels)
                        for e in labels]
        self.expected = sum(self.initial)/M  # uniform initial label for diagnostics
        finish.cache_clear()
        value.cache_clear()
        cost.cache_clear()

    def cut(self,s):
        """Return the stopping time, or None if this prefix has no release yet."""
        assert 1 <= len(s) <= 8
        counts = self.add(self.empty,s[0])
        for j in range(2,min(len(s),7)+1):
            e = s[j-1]
            if self.actions[counts,e]:
                return j
            counts = self.add(counts,e)
        assert len(s)<7, "forced close failed"
        return None

    def decide(self,z):
        labels = ((z[:,None,:]-self.centers[None,:,:])**2).sum(-1).argmin(1)
        return self.cut(labels.tolist())


def calibrate(z):
    """Fit eight frozen prototypes and a Markov table from earlier router rows."""
    m = 8
    centers = .5*np.eye(m)+.5/m
    def classify(c):
        return ((z[:,None,:]-c[None,:,:])**2).sum(-1).argmin(1)
    for _ in range(4):
        a = classify(centers)
        for i in range(m):
            if (a==i).any():
                centers[i] = z[a==i].mean(0)
    words = classify(centers).reshape(-1,8)
    counts = np.ones((m,m))
    np.add.at(counts,(words[:,:-1],words[:,1:]),1)
    return Policy(centers,counts/counts.sum(1,keepdims=True))


def prefix_optimum(kinds, P):
    """Independent check using ordered prefix trees and a search over expert pairs.

    Compute a stop's UNCONDITIONAL expected contribution over all words with
    each exact prefix. Waiting is the sum of the best child contributions.
    No fitted policy, histogram-state recurrence or gain() identity is used.
    """
    m = len(kinds)
    labels = range(m)

    @lru_cache(None)
    def shared(word):
        mean = [sum(col)/len(word) for col in zip(*(kinds[j] for j in word))]
        # On support (i,j) minimize (p_i-mean_i)^2+(1-p_i-mean_j)^2.
        best = None
        sq = sum(sum(x*x for x in kinds[e]) for e in word)
        for i, j in combinations(range(len(mean)), 2):
            u = (1+mean[i]-mean[j])/2
            v = 1-u
            val = sq + len(word)*(u*u+v*v-2*(u*mean[i]+v*mean[j]))
            best = val if best is None else min(best, val)
        return best

    @lru_cache(None)
    def loss(ordered):
        # Sorting is only for memoization of within-segment sums.
        return shared(tuple(sorted(ordered))) - sum(shared((i,)) for i in ordered)
    stops = {}
    for word in product(labels, repeat=8):
        mass = Q(1,m)
        for x,y in zip(word,word[1:]):
            mass *= P[x][y]
        for j in range(2,8):
            key = word[:j]
            stops[key] = stops.get(key,Q(0))+mass*(loss(word[:j-1])+loss(word[j-1:]))
    for j in range(6,1,-1):
        for prefix in product(labels, repeat=j):
            stops[prefix] = min(stops[prefix],sum(stops[prefix+(i,)] for i in labels))
    return sum(stops[key] for key in product(labels,repeat=2))


def audit_dependence():
    """Equal adjacent-pair frequencies need not imply a first-order frame law."""
    words = [tuple(map(int,s)) for s in ("11001111","10011010","00110000","01100101")]
    for i in range(7):
        assert {w[i:i+2] for w in words} == set(product((0,1),repeat=2))
    pol = Policy([A,B],[[Q(1,2)]*2]*2)
    out = []
    for w in words:
        losses = {b:cost(w[:b-1])+cost(w[b-1:]) for b in range(2,8)}
        first = next((b for b in range(2,7) if w[b-1]!=w[0]),7)
        out.append((losses[pol.cut(w)],losses[5],losses[first],min(losses.values())))
    mean = [sum(col)/4 for col in zip(*out)]
    assert mean[0]==Q(207748,100000) and mean[1]==Q(18672,10000)
    print("matched one-step transitions: fitted, fixed, leading, causal optimum",
          [float(x) for x in mean], "excess over fixed",float(mean[0]/mean[1]-1))


def audit_stopping():
    """Exhaustively weight every word under uniform and persistent transitions."""
    C = tuple(Q(z,100) for z in [60,2,2,28,2,2,2,2])
    for m in (2,3):
        kinds = [A,B,C][:m]
        @lru_cache(None)
        def D(s):
            z = tuple(sum(col)/len(s) for col in zip(*(kinds[i] for i in s)))
            return len(s)*(gain(A)-gain(z))
        labels = range(m)
        mats = [[[Q(1,m) for _ in labels] for _ in labels],
                [[Q(4,5) if i==j else Q(1,5*(m-1)) for j in labels] for i in labels]]
        policies = [Policy(kinds,p) for p in mats]
        totals = [[Q(0)]*7 for _ in mats]
        for s in product(labels,repeat=8):
            c=[D(s[:b-1])+D(s[b-1:]) for b in range(2,8)]
            b0=next((j for j in range(2,7) if D(s[:j])>Q(1,10)),7)
            leader = [row.index(max(row)) for row in kinds]
            h=next((j for j in range(2,7) if leader[s[j-1]]!=leader[s[0]]),7)
            if m==2:
                assert h==b0
            reserve=next((j for j in range(2,7) if D(s[:j])>Q(7-j,10)),7)
            cuts = [5,h,b0,reserve]+[pol.cut(s) for pol in policies]
            row = [c[j-2] for j in cuts]+[min(c)]
            for j,P in enumerate(mats):
                weight = Q(1,m)
                for x,y in zip(s,s[1:]):
                    weight *= P[x][y]
                totals[j] = [x+weight*y for x,y in zip(totals[j],row)]
        for j,pol in enumerate(policies):
            assert pol.expected==totals[j][4+j]==min(totals[j][:-1])
            assert pol.expected==prefix_optimum(kinds,mats[j])
            print("types",m,"stay",float(mats[j][0][0]),
                  "fixed, top change, flat, reserve, DP-independent, DP-sticky, hindsight",
                  [round(float(x),8) for x in totals[j]])


def prob(z):
    x = np.exp(z-z.max(axis=-1,keepdims=True))
    return x/x.sum(axis=-1,keepdims=True)


def project(z,k=2):
    j = np.argsort(-z,kind="stable")[:k]
    q = np.zeros_like(z)
    q[j] = z[j]+(1-z[j].sum())/k
    return q


def disagreement(z):
    return sum(gain(row) for row in z)-len(z)*gain(z.mean(axis=0))


def check_projection():
    rng = np.random.default_rng(42)
    for k in (2,4):
        for _ in range(64):
            z = prob(rng.normal(size=8))
            p = project(z,k)
            candidates = []
            for J in combinations(range(8),k):
                q = np.zeros_like(z)
                j = list(J)
                q[j] = z[j]+(1-z[j].sum())/k
                candidates.append(np.sum((z-q)**2))
            assert abs(np.sum((p-z)**2)-min(candidates)) < 1e-12
    for _ in range(64):
        z = prob(rng.normal(size=(8,8)))
        for j in range(1,9):
            h = z[:j]
            v = np.sum((h-project(h.mean(0)))**2)-np.sum((h-np.array([project(t) for t in h]))**2)
            assert abs(v-disagreement(h))<1e-12
            if j>1:
                assert disagreement(h)>=disagreement(h[:-1])-1e-12
    print("128 support searches and 512 excess-cost identities passed.")


def norm(x):
    return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)


def rope(x,pos):
    phase = pos[:,None,None]*(10000.**(-np.arange(0,x.shape[-1],2)/x.shape[-1]))
    a,b = x[...,::2],x[...,1::2]
    c,s = np.cos(phase),np.sin(phase)
    return np.stack((a*c-b*s,a*s+b*c),-1).reshape(x.shape)


def swiglu(x,m):
    g,u,v = m
    a = x@g
    return (a/(1+np.exp(-a))*(x@u))@v


class Tiny:
    """Single-stream, float64, bias-free forward reference with deliberately small widths.
    Exactly two group updates per complete eight-token frame. One global layer per
    four trunk layers. This clear implementation favors inspectability over speed.
    """
    def __init__(self,seed=2026,policy=None):
        self.policy = policy
        rng = np.random.default_rng(seed)
        w,d,E,V = 16,32,8,64
        def weight(i,j):
            return rng.normal(size=(i,j))/np.sqrt(i)
        def attention(h):
            return (weight(h,h),weight(h,h//4),weight(h,h//4),weight(h,h))
        def ff(h,m):
            return (weight(h,m),weight(h,m),weight(m,h))
        self.emb = weight(V,w)
        self.bigram,self.trigram = weight(257,4),weight(257,4)
        self.lex,self.R,self.up,self.down,self.gate = (
            weight(8,w),weight(w,E),weight(w,d),weight(d,w),weight(w,1))
        self.local = [(attention(w),ff(w,32)) for _ in range(4)]
        self.trunk = [(attention(d),[ff(d,16) for _ in range(E)],
                       weight(d,E) if j else None) for j in range(4)]

    @staticmethod
    def attention(x, attn, pos, window):
        q,k,v,o = attn
        t,h = x.shape
        z = norm(x)
        q = rope((z@q).reshape(t,4,h//4),pos)
        k = rope((z@k).reshape(t,1,h//4),pos)
        v = (z@v).reshape(t,1,h//4)
        delta = np.arange(t)[:,None]-np.arange(t)
        scores = np.einsum("ihd,jhd->hij",q,k)/np.sqrt(h//4)
        weights = prob(np.where((delta>=0)&(delta<window),scores,-np.inf))
        return x+np.einsum("hij,jhd->ihd",weights,v).reshape(t,h)@o

    def forward(self,x,tau=.1,mode="policy",unsafe=False):
        """One nonempty prefix. True broadcasts. 'early' leaks just the cut."""
        assert unsafe in (False, True, "early")
        if mode=="policy" and self.policy is None:
            raise ValueError("Set net.policy using calibrate() with an earlier batch first.")
        assert len(x)>0 and mode in ("policy","adaptive","fixed","full")
        assert not unsafe or len(x)%8==0
        t = np.arange(len(x))
        padded = np.r_[0,0,x]
        a,b = padded[1:-1],padded[:-2]
        lex = np.c_[self.bigram[(131*a+x)%257],
                    self.trigram[(131**2*b+131*a+x)%257]]
        h = self.emb[x]+lex@self.lex
        for attn,m in self.local[:2]:
            y = self.attention(h,attn,t,8)
            h = y+swiglu(norm(y),m)
        z = prob(norm(h)@self.R)
        if mode=="full":
            spans = [(i,i+1,i) for i in t]
        else:
            spans = []
            for i in range(0,len(x),8):
                length = min(len(x)-i,8)
                if mode=="policy":
                    cut = self.policy.decide(z[i:i+8])
                elif mode=="fixed":
                    cut = 5 if length>=5 else None
                else:
                    cut = next((j for j in range(2,min(6,length)+1)
                                if disagreement(z[i:i+j])>tau),7 if length>=7 else None)
                if cut is None:
                    continue
                m = i+cut-1
                if unsafe=="early":
                    release = m-1, i+7
                elif unsafe:
                    release = i, m
                else:
                    release = m, i+7
                spans.append((i,m,release[0]))
                if length==8:
                    spans.append((m,i+8,release[1]))
        releases = np.array([s[2] for s in spans], dtype=int)
        memory = np.zeros((1,h.shape[1]))
        if spans:
            pos = np.array([j-1 for i,j,r in spans])
            first = np.array([project(z[i:j].mean(0)) for i,j,r in spans])
            u = np.array([.5*(h[i:j].mean(0)+h[j-1]) for i,j,r in spans])@self.up
            for layer,(attn,experts,R) in enumerate(self.trunk):
                y = self.attention(u,attn,pos,4 if layer%4!=3 else len(u))
                m = norm(y)
                gates = first if layer==0 else np.array([project(v) for v in prob(m@R)])
                u = y+np.array([sum(q[e]*swiglu(v,experts[e]) for e in np.flatnonzero(q))
                                 for v,q in zip(m,gates)])
            memory = np.vstack([memory,u@self.down])
        idx = np.searchsorted(releases,t,side="right")
        h = h+memory[idx]/(1+np.exp(-(h@self.gate)))
        for attn,m in self.local[2:]:
            y = self.attention(h,attn,t,8)
            h = y+swiglu(norm(y),m)
        return norm(h)@self.emb.T, releases


def check_causality():
    net = Tiny()
    prior_rng = np.random.default_rng(16)
    net.policy = calibrate(prob(prior_rng.normal(size=(8192,8))))
    assert len(net.policy.actions)==24016
    print("frozen policy states",len(net.policy.actions))
    for mode,unsafe in [("policy",False),("adaptive",False),("fixed",False),("full",False),
                        ("policy","early"),("policy",True)]:
        rng = np.random.default_rng(9)
        violations, changed, maxerr, tested = 0,0,0.,0
        prefix_error = 0.
        for _ in range(4):
            x = rng.integers(1,64,size=32)
            y,a = net.forward(x,mode=mode,unsafe=unsafe)
            assert np.isfinite(y).all()
            assert len(a)==(32 if mode=="full" else 8)
            if not unsafe and mode!="full":
                assert np.all((a[::2]%8>=1)&(a[::2]%8<=6))
                assert np.array_equal(a[1::2],np.arange(7,32,8))
            for i in range(1,len(x)):
                x1 = x.copy()
                x1[i:] = rng.integers(1,64,size=len(x)-i)
                y1,b = net.forward(x1,mode=mode,unsafe=unsafe)
                assert np.isfinite(y1).all()
                if not unsafe:
                    assert np.array_equal(a[a<i],b[b<i])
                    # Delete the suffix entirely, without padding out the last frame.
                    short, times = net.forward(x[:i],mode=mode)
                    assert np.array_equal(a[a<i],times) and np.isfinite(short).all()
                    prefix_error = max(prefix_error, np.max(np.abs(short-y[:i])))
                diff = np.max(np.abs(y1[:i]-y[:i]))
                maxerr = max(maxerr,diff)
                changed += int(np.any(a!=b))
                violations += int(diff>1e-10)
                tested += 1
        print(mode,"unsafe",unsafe,"violations",violations,"of",tested,
              "changed release schedules",changed,"max logit difference",maxerr)
        assert (violations>0 if unsafe else violations==0)
        if not unsafe:
            assert prefix_error<=1e-10
            print("  truncated prefixes",tested,"max logit difference",prefix_error)
        if mode in ("adaptive","policy"):
            assert changed>0


def check_workloads():
    """Recompute the five-task case from displayed values, checking every edge."""
    from math import sqrt
    c0 = [1767,13451,9887,5317,15817]
    c1 = [906,7377,3494,2252,3751]
    # Successes per thousand. Their common scale cancels from each ratio.
    q0 = [932,550,875,936,507]
    q1 = [938,560,875,924,508]
    def product_coeff(a,b,i,j):
        x,y = a[i]-a[j], b[i]-b[j]
        return a[j]*b[j], x*b[j]+y*a[j], x*y
    def evaluate(poly,t):
        a,b,c = poly
        return a+t*(b+t*c)
    maximum = (-1,None,None,None)
    for i,j in combinations(range(5),2):
        u = product_coeff(c1,q0,i,j)
        v = product_coeff(c0,q1,i,j)
        a = u[2]*v[1]-u[1]*v[2]
        b = 2*(u[2]*v[0]-u[0]*v[2])
        c = u[1]*v[0]-u[0]*v[1]
        candidates = [0.,1.]
        if a and b*b>=4*a*c:
            root = sqrt(b*b-4*a*c)
            candidates.extend(((-b+root)/(2*a),(-b-root)/(2*a)))
        elif not a and b:
            candidates.append(-c/b)
        for t in candidates:
            if 0<=t<=1:
                val = evaluate(u,t)/evaluate(v,t)
                maximum = max(maximum,(val,i,j,t))
    assert maximum[1:3]==(0,1) and round(maximum[3],5)==.25534
    assert round(maximum[0],5)==.53942
    print("worst relative cost, tasks (zero-based), first task share",maximum)
    for route in (False,True):
        cc,qq = c1.copy(),q1.copy()
        if route:
            cc[3],qq[3] = c0[3],q0[3]
        ratio = Q(sum(cc)*sum(q0),sum(c0)*sum(qq))
        slack = Q(sum(c0)*sum(qq)-2*sum(cc)*sum(q0),5*(2*sum(q0)-sum(qq)))
        assert round(slack)==(955 if route else 2151)
        assert round(float(ratio),4)==(.4488 if route else .3840)
        print("routed, equal-mixture relative cost, allowance",route,float(ratio),float(slack))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that the verification assertions are active.")
    check_shapes()
    budget()
    audit_strings()
    audit_stopping()
    audit_dependence()
    check_projection()
    check_causality()
    check_workloads()

