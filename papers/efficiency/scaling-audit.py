"""Numerical audit of Scaling Language Model Training, 27-page edition.

Run with python scaling-audit.py, using NumPy and SciPy.
Tested on Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.
This is a reimplementation based on the PDF. It does not import the paper's code.
No data files or network required. Printed comparisons are specific to the
mathematical models in the paper. The extra sensitivity tests are independent
calculations. No training of a large model is attempted.
"""
import os
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

from itertools import combinations, combinations_with_replacement, permutations, product
from math import ceil, comb, log, sqrt
from fractions import Fraction
import numpy as np
from scipy.special import expit, softmax
from scipy.optimize import linprog


def check(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def basic():
    print("Tables 1, 2, 4 and 10")
    hours_shown = [[92.6,463,6.17],[9259,4630,61.7],[926000,46300,617],
                   [92.6e6,463000,6173],[9.26e9,4.63e6,61728]]
    for e in range(9, 14):
        n = 10**e
        h=np.array([120.*n*n, 6*n*1e11, 8*n*1e9])/1.296e18
        np.testing.assert_allclose(h,hours_shown[e-9],rtol=.001)
        print(n, "parameters: hours", h)
    a=np.array([57.3,31.2,31.7,66.4,73.1,77.4,61.8,11.7,72.9,69.0,53.9])
    b=np.array([60.8,35.6,37.7,62.5,65.9,69.6,64.8,15.7,74.3,67.9,51.8])
    check(b-a,[3.5,4.4,6.,-3.9,-7.2,-7.8,3.,4.,1.4,-1.1,-2.1])
    print("Table 2 point differences",b-a)
    for j,s in enumerate([4096, 32768, 131072, 1048576]):
        assert round((2**24)/(1+.001*(s-1))) == [3292879,496852,127032,15985][j]
        assert round((s+1)/4097,2) == [1,8,31.99,255.94][j]
        assert 4*64*8*128*s/2**30 == [1,8,32,256][j]
        print("Length, pairs ratio, effective batch, KV GiB", s, (s+1)/4097,
              (2**24)/(1+.001*(s-1)), 4*64*8*128*s/2**30)
    for j,(a,tokens) in enumerate([(10**13, 2*10**14), (10**13, 4*10**13), (2*10**11, 4*10**13)]):
        hours = 6*a*tokens/1.296e18
        assert ceil(hours/2160)==[4286695,857339,17147][j]
        print("10T: hours, minimum integer devices for 90 days", hours, ceil(hours/(90*24)))


def schedules():
    print("Table 3. Mean, ordinary variance, swapped variance, P(D < -0.05)")
    groups = {}
    for u in combinations(range(1,9), 4):
        key = sum(u),sum(t*t for t in u)
        groups.setdefault(key, []).append(sum(i*j for i in u for j in range(i+1, 9) if j not in u))
    gaps = [abs(a-b) for entries in groups.values() for a,b in combinations(entries,2)]
    assert sorted(gaps) == [18]*4+[24]
    bits = np.array(list(product([0,1],repeat=8)))
    prob = 3.**(bits[:,:4].sum(1)+4-bits[:,4:].sum(1))/4**8
    u,v = [1,4,6,7],[2,3,5,8]
    left = np.argsort(u+v)[::-1]
    right = np.argsort(v+u)[::-1]

    def contrast(h, labels):
        def run(order):
            t = np.zeros(256)
            for i, j in enumerate(order):
                t += (8-i)*h*(labels[:,j]-expit(t))
            return t
        return (run(left)-run(right))/(24*h*h)

    expected = [[.123731,1280.50022,.030905],[.112678,11.055994,.027615],
                [.030459,.046614,.008468],[-.019480,.010613,.002899],
                [-.037282,.000502,.000706]]
    for h, row in zip([.001,.01,.1,.2,.75],expected):
        a = contrast(h,bits)
        b = contrast(h,bits[:,np.arange(8)^1])
        d = (a+b)/2
        mu = prob@d
        check(mu,prob@a)
        obs = [mu, prob@(a-mu)**2/2, prob@(d-mu)**2]
        check(obs,row,.0000051 if h==.001 else .00000051)
        print(h,*obs,prob[d < -.05].sum())
        if h == .001:
            check(prob[d < -.05].sum(), .206512451171875)

def calcs6():
    print("Table 6. Alternative multinomial enumeration of graded scores.")
    expected = [[1429,146218],[143,1593],[14,29],[2,2],[1,1],[25,25]]
    # Four atoms: (grade 1, score +), (1,-), (0,+), (0,-).
    # Common score offsets cancel on group centering.
    for p,want in zip([1e-4,.001,.01,.1,.5,.99],expected):
        ns=[]
        for f in [0,.01]:
            u = (1-p)*f/2
            v = (1-p)*(1-f)/2
            first=second=0.
            for k in range(1,8):
                for i in range(k+1):
                    for j in range(9-k):
                        mass = (comb(8,k)*comb(k,i)*comb(8-k,j)
                                *(p+u)**i*u**(k-i)*v**(8-k))
                        update = (i-k*(i+j)/8)*2/sqrt(k*(8-k))
                        first += mass*update
                        second += mass*update**2
            ns.append(ceil(second/first**2-1))
        assert want==ns
        print(p,ns)
    limit = .001/(9*.999)
    assert ceil(log(.05)/log(1-limit))==26934
    print("Audit threshold",limit,ceil(log(.05)/log(1-limit)))
    # Page 14, each row specifies the acceptance probability for each outcome.
    prob=np.array([.001,.00999,.98901])
    score=np.array([-1.,2.,-1.])/prob
    gold=np.array([1.,0.,0.])
    for rule,expected_gap in [([1,1,0],2.),([1,.01,.01],.01)]:
        check(prob@rule,.01099)
        gap=prob@((np.array(rule)-gold)*score)
        check(gap,expected_gap)
        print("Acceptance law",rule,"E[(Z-T)S]",gap)


def advantage(z):
    k = z.sum(axis=-1,keepdims=True)
    return (z-k/z.shape[-1])/np.sqrt(np.maximum(1,k*(z.shape[-1]-k)))


def law(z,p):
    return np.prod(np.where(z,p,1-np.asarray(p)),axis=1)


def masks():
    print("Table 7. Exact integration over label and audit masks.")
    cube = np.array(list(product([0,1],repeat=8)))
    target = advantage(cube)
    covers = (cube[:,None,:]>=cube[None,:,:]).all(axis=-1)
    benchmarks = [[.09511,.04147,.04120],[.18353,.18059,.17018],
                  [.37207,.48887,.37207],[.28170,.43419,.44174]]
    for case,e in enumerate([.01,.1,.5,.01]):
        p = np.array([.5,.5,e,e,e,1-e,1-e,1-e])
        q = p if case<3 else p[[2,5,0,3,4,1,6,7]]
        w = law(cube,p)
        true = law(cube,q)
        single = (cube-p)/np.sqrt(p*(1-p))
        basis = np.prod(np.where(cube[None,:,:],single[:,None,:],1),axis=2)
        co = basis.T@(target*w[:,None])
        check(basis@co,target)
        power = np.square(co).sum(1)
        first = power[(cube[:,2:].sum(1)==0)&(cube.sum(1)>0)].sum()
        rest = power[cube[:,2:].sum(1)>0].sum()
        x = max(.25,sqrt(first)/(sqrt(first)+sqrt(3*rest)))
        marginal = np.array([x,x]+[(1-x)/3]*6)
        probs = [np.zeros(256),law(cube,marginal),np.zeros(256)]
        probs[0][[0,255]] = [.75,.25]
        y = marginal[-1]
        probs[2][[0,192,255]] = [1-x,x-y,y]
        risks=[]
        for pi in probs:
            rho = pi@covers
            approx = np.zeros_like(target)
            mse = 0.
            for j in np.flatnonzero(pi>0):
                mask = covers[j]
                a = basis[:,mask]@(co[mask]/rho[mask,None])
                approx += pi[j]*a
                mse += pi[j]*(true@np.square(a-target).sum(1))
            check(approx,target)
            risks.append(mse)
        check(risks,benchmarks[case],5.01e-6)
        print("working e",e,"swapped",case==3,"risks",risks)
        if e==.5:
            for h in [2,3]:
                coverage = np.array([comb(h,t)/comb(8,t) for t in cube.sum(1)])
                keep=coverage>0
                print("cap, bias squared, variance, minimum MSE",h,power[~keep].sum(),
                      power[keep]@(1/coverage[keep]-1),power@(1-coverage))

    # Adaptive completion can improve on fixed ex ante marginals, Theorem 6.1.
    z=np.array(list(product([0,1],repeat=4)))
    a=advantage(z).reshape(4,4,4)
    v=a.var(axis=1).sum(axis=1)
    rates=.5*np.sqrt(v)/np.sqrt(v).mean()
    check(rates.mean(),.5)
    h=a.mean(1,keepdims=True)
    r=rates[:,None,None]
    check((1-r)*h+r*(h+(a-h)/r),a)
    check([v.mean(),np.mean(v*(1/rates-1))],[.10993591226347,.10982117611396])
    print("G=4 completion by first two bits",rates,"risk fixed / adaptive",
          v.mean(),np.mean(v*(1/rates-1)))

    # Verify hard-cap degree by finite differences of the contrast, no Fourier fit.
    for g in range(2,13):
        vals=1./np.sqrt(np.arange(1,g)*np.arange(g-1,0,-1))
        degree=1+max(j for j in range(g-1) if abs(np.diff(vals,n=j)[0])>1e-10)
        assert degree==2*(g//2)-1


def split_checks():
    # Theorem 4.2 with random observed stratum before quotas are chosen.
    # Enumerate ordered inclusion permutations, 3 documents, cost budget 4.
    x=np.array([-1.,0.,1.])
    for adapt in [False,True]:
        err=[]
        for block in (0,1):
            plan=(3,1) if adapt and block==0 else (2,2)
            for order in permutations(x):
                err.append(np.mean(order[:plan[block]])**2)
        print("Adaptive quota flag, error", adapt,np.mean(err))
        check(np.mean(err),1/12 if adapt else 1/6)
    print("Maximum feasible linear charge",Fraction(3840-528,512+32))

    # Independently test the estimator in (2) and its optional extra stage.
    # Each row of F contains three block contributions in four dimensions.
    rng=np.random.default_rng(3)
    f=rng.normal(size=(5,3,4))
    c=rng.normal(size=f.shape)
    contributions=np.concatenate([c[:,:1],f-c+np.pad(c[:,1:],((0,0),(0,1),(0,0)))],axis=1)
    residuals=np.cumsum(contributions[:,::-1],axis=1)[:,::-1]
    for quotas in [(5,4,3,1),(4,3,3,2),(4,2,2,2)]:
        estimates=[]
        for perm in permutations(range(5)):
            estimates.append(sum(contributions[list(perm[:k]),j].mean(0)
                                 for j,k in enumerate(quotas)))
        truth=f.sum(1).mean(0)
        check(np.mean(estimates,axis=0),truth)
        delta=np.diff(1/np.array((5,)+quotas))
        target=sum(d*np.cov(t.T) for d,t in zip(delta,residuals.transpose(1,0,2)))
        check(np.cov(np.array(estimates).T,ddof=0),target)
    print("Verified means and covariance matrices for 3 plans and 120 permutations each.")


def data(rng, n, prob):
    x=rng.integers(6,size=(n,33))
    mask=rng.random((n,32))<prob
    for i in range(32):
        x[mask[:,i],i+1]=x[mask[:,i],i]
    return np.eye(6)[x]


def grad(t, batch, decay, local=False):
    """Single-head softmax loss, output shape (documents,4,108)."""
    x=batch[:,:-1]
    q,v,r=t.reshape(3,6,6)
    xt=x.transpose(0,2,1)
    d=np.arange(32)
    pos=d[:,None]-d
    invalid=pos<0
    if local:
        invalid |= d[:,None]//8!=d//8
    alpha=softmax(np.where(invalid,-np.inf,(x@q)@xt-decay*pos),axis=2)
    keys=alpha@x
    dl=(softmax(x@r+keys@v,axis=2)-batch[:,1:])/32
    # Differentiate the attention probabilities by subtracting their weighted mean.
    dkeys=dl@v.T
    weights=alpha*((dkeys@xt)-(keys*dkeys).sum(2,keepdims=True))
    def reduce(a,b):
        return a.reshape(-1,4,8,6).transpose(0,1,3,2)@b.reshape(-1,4,8,6)
    return np.concatenate([reduce(x,weights@x),reduce(keys,dl),reduce(x,dl)],axis=2).reshape(-1,4,108)


def prefix():
    print("Table 5. All error ratios are relative to the 16-document estimator.")
    rng=np.random.default_rng(451)
    t=rng.standard_normal(108)*.3
    for _ in range(60):
        t-=2*grad(t,data(rng,32,.6),.18).sum(1).mean(0)

    # Independent loss-only implementation, with explicit causal ranges.
    test=data(rng,3,.6)
    def loss(theta,local):
        q,v,r=theta.reshape(3,6,6)
        losses=[]
        for i in range(32):
            start=i//8*8 if local else 0
            x=test[:,i]
            keys=test[:,start:i+1]
            scores=np.einsum("nd,nsd->ns",x@q,keys)-.18*np.arange(i-start,-1,-1)
            pred=softmax(x@r+np.einsum("ns,nsd->nd",softmax(scores,axis=1),keys)@v,axis=1)
            losses.append(-np.log((pred*test[:,i+1]).sum(1))/32)
        return np.array(losses).T.reshape(3,4,8).sum(2)
    for local in (True,False):
        for _ in range(2):
            d=rng.standard_normal(108)
            h=1e-5
            check(grad(t,test,.18,local)@d,(loss(t+h*d,local)-loss(t-h*d,local))/(2*h),1e-9)
    print("Block gradient checks passed.")

    def simulate(seed, count, prob, delta):
        rng=np.random.default_rng(seed)
        batches=[data(rng,64,prob) for _ in range(count//64)]
        return [np.concatenate([grad(t,batch,delta,local) for batch in batches])
                for local in [False,True]]

    # Check Prop 3.1 using two fixed empirical losses.
    rng=np.random.default_rng(901)
    domains=[data(rng,64,p) for p in [.6,.1]]
    def g(b,u):
        return grad(u,domains[b],.18).sum(1).mean(0)
    def hv(i):
        d=g(1-i,t)*1e-4
        return (g(i,t+d)-g(i,t-d))/2e-4
    bracket=hv(1)-hv(0)
    print("Bracket norm",np.linalg.norm(bracket))
    def path(J,h):
        point=t.copy()
        for i in range(8,0,-1):
            point-=h*i*g(int(i in J),point)
        return point
    for h in [.1,.05,.01,.005]:
        obs=(path({1,4,6,7},h)-path({2,3,5,8},h))/(24*h*h)
        print(h,"relative error",np.linalg.norm(obs-bracket)/np.linalg.norm(bracket))

    def features(f,l,j):
        return np.concatenate((l,f[:,1:j]),axis=1).transpose(0,2,1)
    def tilde(a):
        return a-a.mean(0)
    def fit(f,l):
        a=[]
        for j in range(1,4):
            X=tilde(features(f,l,j))
            y=tilde(f[:,j:].sum(1))
            a.append(np.linalg.lstsq(X.reshape(-1,j+3),y.ravel(),rcond=None)[0])
        return a
    def ts(f,l,A):
        return np.array([np.var(f[:,j:].sum(1)-features(f,l,j)@A[j-1],
                        axis=0,ddof=1).sum() for j in range(1,4)])
    plans=np.array([p[::-1] for p in combinations_with_replacement(range(1,33),3)])
    # Linear programming gives the optimal expected cost mixture directly.
    increments=np.diff(1/np.column_stack([np.full(len(plans),32),plans]),axis=1)
    expected=np.array([[.300,.265,.239,.241,.239],[.696,.701,.631,.631,.627],
                       [1.636,.245,.208,.210,.207],[.300,.619,.559,.552,.544],
                       [.696,1.645,1.473,1.444,1.430],[1.636,.572,.485,.480,.472]])
    direct=[np.r_[np.zeros(j),np.ones(4-j),np.zeros(j-1)] for j in range(1,4)]
    for j,(decay,copy) in enumerate([(.18,.6),(0,.6),(.18,.1)]):
        F,L=simulate(75,256,.6,decay)
        A=fit(F,L)
        T=ts(F,L,A)
        Tdirect=ts(F,L,direct)
        f,l=simulate(82,4096,copy,decay)
        stats=[]
        for u,w in zip(np.split(f,128),np.split(l,128)):
            base=u.sum(1).var(0,ddof=1).sum()/32
            stats.append(np.r_[base,np.square((u-w).sum(1).mean(0)).sum(),
                               ts(u,w,direct),ts(u,w,A)])
        stats=np.array(stats)
        for bi,b in enumerate((0,3)):
            def price(n):
                return n*(n+1)//2+n*b
            budget=16*price(32)
            extra=budget-128*price(8)
            c=np.diff([0,price(16),price(24),price(32)])
            cost=plans@c
            def best(T):
                j=np.argmin(np.where(cost<=extra,increments@T,np.inf))
                return increments[j]
            mix=linprog(increments@T,A_eq=np.array([np.ones(len(plans)),cost]),
                        b_eq=[1,extra],bounds=(0,None),method="highs")
            assert mix.success
            check(mix.x@cost,extra,1e-6)
            frac=extra/price(32)
            k=int(frac)
            coef=(1-(frac-k))/k+(frac-k)/(k+1)-1/32
            base=stats[:,0]
            vals=np.stack([stats[:,1],stats[:,2:5]@best(Tdirect),stats[:,5:]@best(T),
                           stats[:,5]*coef, stats[:,5:]@(mix.x@increments)],axis=1)
            ratio=vals.mean(0)/base.mean()
            check(ratio,expected[3*bi+j],.000501)
            mix_se=(vals[:,4]-ratio[4]*base).std(ddof=1)/sqrt(128)/base.mean()
            check(mix_se,[.002,.004,.001,.005,.010,.003][3*bi+j],.000501)
            diff=vals[:,4]-vals[:,3]
            gap=diff.mean()/base.mean()
            se=(diff-gap*base).std(ddof=1)/sqrt(128)/base.mean()
            # Increase the probability of k+1 full documents until MSE matches.
            add=-diff.mean()*k*(k+1)/stats[:,5].mean()
            assert 0<frac-k+add<1
            overhead=add*price(32)/budget
            print("b,decay,copy",b,decay,copy,"ratios",ratio,
                  "mix SE",mix_se,"paired gap SE",gap,se,"equivalent extra work (%)",100*overhead)
            # New sensitivity: also choose how many documents get local computation.
            # The input pilot is reused. No held-out batch enters plan selection.
            pilot=np.r_[F.sum(1).var(0,ddof=1).sum(),T]
            all_plans=np.array([p[::-1] for p in combinations_with_replacement(range(1,33),4)])
            work=all_plans@np.r_[4*price(8),c]
            inc=np.diff(1/np.column_stack([np.full(len(work),32),all_plans]),axis=1)
            # Allow the planner to skip all local work and evaluate only k complete
            # documents. In the printout a zero in column 1 denotes this choice.
            plain=np.arange(1,33)
            all_plans=np.vstack((all_plans,np.column_stack([0*plain,plain,plain,plain])))
            work=np.r_[work,plain*price(32)]
            inc=np.vstack((inc,np.column_stack([1/plain-1/32,0*plain,0*plain,0*plain])))
            scenarios=np.column_stack([32*base,stats[:,5:]])
            losses={}
            for name,mask in [('whole',all_plans[:,1]==all_plans[:,3]),
                              ('prefix',np.ones(len(work),dtype=bool))]:
                q=all_plans[mask]; a=inc[mask]; d=work[mask]
                fit_loss=a@pilot
                h=np.argmin(np.where(d<=budget,fit_loss,np.inf))
                res=linprog(fit_loss,A_eq=np.array([np.ones(len(d)),d]),
                            b_eq=[1,budget],bounds=(0,None),method="highs")
                assert res.success
                check(res.x@d,budget,1e-6)
                check(res.x.sum(),1.,1e-8)
                for typ,coeff in [('fixed',a[h]),('mix',res.x@a)]:
                    loss=scenarios@coeff
                    r=loss.mean()/base.mean()
                    err=(loss-r*base).std(ddof=1)/sqrt(128)/base.mean()
                    info=(q[h],d[h]) if typ=='fixed' else list(zip(q[res.x>1e-8],res.x[res.x>1e-8]))
                    print(" new",name,typ,"ratio,SE",r,err,info)
                    losses[name,typ]=loss
            if b==3:
                check(losses['prefix','mix'],losses['whole','mix'])
                check(losses['whole','mix'].mean()/base.mean(),[.491902,.959753,.443186][j],.00000051)
            for typ in ['fixed','mix']:
                diff=losses['prefix',typ]-losses['whole',typ]
                paired=diff.mean()/base.mean()
                print(" paired prefix minus whole",typ,paired,
                      (diff-paired*base).std(ddof=1)/sqrt(128)/base.mean())


def bandit():
    """Reconstruct working predictions by enumerating complete bit strings."""
    cube=np.array(list(product([0,1],repeat=8)))
    coeff=advantage(cube)
    lookup=np.zeros((9,9,9,8))
    counts=0
    for l in range(9):
        for m in range(9-l):
            design=np.repeat(np.eye(3),[l,m,8-l-m],axis=0)
            target=coeff@design
            prior=law(cube,design@np.array([.05,.5,.95]))
            base=prior@target
            j=cube[:,l:l+m].sum(1)
            part=np.zeros_like(target)
            for s in range(m+1):
                hit=(j==s)
                part[hit]=(prior[hit]@target[hit])/prior[hit].sum()
            v1=prior@((part-base)**2).sum(1)
            v2=prior@((part-target)**2).sum(1)
            x=r=.25
            if 0<m<8 and v1+v2>1.e-20:
                d=sqrt(v1*m)+sqrt(v2*(8-m))
                x=min(1.,(2-.05*(8-m))/m,max(.25,2*sqrt(v1/m)/d))
                r=(2-x*m)/(8-m)
            check(x*m+r*(8-m),2)
            observed=base+(part-base)/x
            all_checked=observed+(target-part)/r
            check((1-x)*base+(x-r)*observed+r*all_checked,target)
            def sq(z):
                return np.square(z).sum(1)
            check((1-x)*sq(base-target)+(x-r)*sq(observed-target)+r*sq(all_checked-target),
                  (1/x-1)*sq(base-target)+(1/r-1/x)*sq(part-target),2e-11)
            lookup[l,m,j]=np.column_stack([np.tile(base,(256,1)),part,np.full(256,x),np.full(256,r)])
            counts+=len(cube)
    print("Table 8. Verified count-vector / outcome combinations",counts)
    rows=[[.89582,.89479,.89481,.89481,.89489,.89492],
          [.50105,.89468,.88572,.89160,.89403,.89489],
          [.10418,.89464,.86949,.84082,.89391,.89486]]
    n=4096
    for reward, row in zip(([.1,.5,.9],[.1,.9,.5],[.9,.5,.1]),rows):
        p=np.array(reward)
        gen,choose=np.random.default_rng(311),np.random.default_rng(312)
        z=np.zeros((6,n,3))
        diff=np.zeros(n)
        total=np.zeros(6)
        for _ in range(128):
            probs=softmax(z,axis=-1)
            u=gen.random((n,8))
            label=(u>=probs[:,:,0,None]).astype(int)+(u>=1-probs[:,:,2,None])
            outcome=(gen.random((n,8))<p[label])
            coin=gen.random(n)
            adv=advantage(outcome)
            F=np.stack([(adv*(label==k)).sum(-1) for k in range(3)],axis=-1)
            num0=(label==0).sum(-1)
            num1=(label==1).sum(-1)
            obs1=(outcome&(label==1)).sum(-1)
            info=lookup[num0,num1,obs1]
            B=info[:,:,:3]
            H=info[:,:,3:6]
            x,y=info[:,:,6],info[:,:,7]
            nested=B+((coin<x)/x)[:,:,None]*(H-B)+((coin<y)/y)[:,:,None]*(F-H)
            whole=4*(coin<.25)[:,None]
            use=choose.random(n)<expit(-diff)
            Fhat=np.stack([B[0],whole*F[1],B[2]+whole*(F[2]-B[2]),nested[3],
                           np.where(use[:,None],nested[4],whole*F[4]),F[5]])
            # Only use full information when the chosen estimator paid for all labels.
            a=np.where(use,y[4],.25)
            paid=coin<a
            def size(v):
                return np.square(v[4,paid]).sum(1)
            loss=(1/x[4,paid]-1)*size(F-B)+(1/y[4,paid]-1/x[4,paid])*size(F-H)
            diff[paid]+=(loss-3*size(F))/a[paid]
            z+=.5*Fhat
            baseline=8*(coin<.25)
            load=num1*(coin<x)+(8-num1)*(coin<y)
            total+=[0,baseline.sum(),baseline.sum(),load[3].sum(),
                    np.where(use,load[4],baseline).sum(),8*n]
        final=softmax(z,axis=-1)@p
        check(final.mean(1),row,5.01e-6)
        print("success",p,"means",final.mean(1),"labels",total/(128*n))
        print("  below .5",np.sum(final<.5,axis=1))
        if p[0]==.9:
            check(np.sum(final<.5,axis=1),[4096,0,74,185,1,0])
        for i in [3,1]:
            delta=final[4]-final[i]
            print("  adaptive vs",("nested" if i==3 else "zero"),delta.mean(),delta.std(ddof=1)/sqrt(n))


if __name__=="__main__":
    basic()
    schedules()
    split_checks()
    prefix()
    calcs6()
    masks()
    bandit()
    print("All assertions passed.")
