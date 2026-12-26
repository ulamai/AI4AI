#!/usr/bin/env python3
"""Tenfold Language Model Efficiency, ulam.ai. Python 3.12.16 and NumPy 2.3.5.

Run: python3 tenfold_eff_audit.py
Optional: python3 tenfold_eff_audit.py --lib /path/to/CPython/Lib
Uses only local .py source text, never imports the corpus, and makes no network calls.
The code experiment is a count-model control. No trained neural network is assumed.
In cost(), B is the global interval G. In score() and bank(), B is the
memory episode length R, and the frame length G for the outer mixture is max(16, R).
refresh sets the actual interval between searches, lag the minimum copy distance.
"""
import argparse
import ast
from collections import Counter, defaultdict
import itertools
from math import log, ceil, exp
from pathlib import Path
import re
import sys
import sysconfig
import zlib
import numpy as np


def pairs(n, window):
    return sum(min(i+1, window) for i in range(n))


def cost(B, d=4096, L=32, f=11008, V=32768, n=8192, w=768, g=2048):
    """Return stored weights and matrix training FLOPs per input token."""
    def block(u, h):
        return 2*u*u + 2*u*(u//4) + 3*u*h
    if B is None:
        p = L*block(d,f)+V*d
        j = (L//4)*pairs(n,n)+(L-L//4)*pairs(n,1024)
        return p, np.array([0.,0.,6*p,12*d*j/n])
    assert n%B==0 and B>0
    s = n//B
    local = 4*block(w,g)+V*w
    global_ = L*block(d,f)+2*w*d+d*(8+4*B*128)
    return local+global_, np.array([6*local,48*w*pairs(n,256)/n,
                                     6*global_/B,12*d*L*pairs(s,s)/n])


def budgets():
    p, v=cost(None)
    ref = sum(v)
    print("reference",p,v/1e9,ref/1e9)
    for name,args in [("wide",()),("narrow",(3072,24,8192))]:
        for B in (4,8,16,32):
            p, v=cost(B,*args)
            r=sum(v)/ref
            print(name,B,"stored",p,"parts",np.round(v/1e9,6),"GFLOP",sum(v)/1e9,
                  "fraction",r,"multiplier",1/r,"max exposure with .01 extras",.09/r)
        for B in (8,16):
            p,v=cost(B,*args)
            r=sum(v)/ref
            print(name,B,"full warm/cool allowance (wide ref price)",
                  (.10-r)/(1-r) if r<=.10 else "infeasible")
    pilot = dict(d=1024, L=8, f=2752, w=192, g=512)
    baseline = cost(None, **pilot)[1].sum()
    for B in (None,8,16):
        p,v = cost(B, **pilot)
        r=v.sum()/baseline
        print("pilot", B, "weights", p, "GFLOP", v.sum()/1e9, "fraction",r,
              "candidate headroom in reference units", .1-r if B else "n/a")
    for n in (2048,8192,32768,131072):
        r=cost(16,n=n)[1].sum()/cost(None,n=n)[1].sum()
        print("wide B16 length",n,"ratio",r)
    r=cost(16)[1].sum()/ref
    print("wide B16: 10% full rate plus 1% extra",.1+.9*r+.01)
    print("wide B16: minimum utilization ratio for 10x if +1%",10*(r+.01))
    print("wide B16: maximum full-rate fraction, exposure 1.2 and +1%",(.09/1.2-r)/(1-r))


def sources():
    print("Cartesia: endpoint, first crossing threshold T, earlier 8T, overhead",
          11*4.36/4.44,10*4.44/4.36,8*4.36/4.44,1.1*4.36/4.44-1)
    for c,l in [(1e18,3.392),(3e18,3.221),(1e19,3.042),(3e19,2.904),(1e23,2.234)]:
        print("Marin",c,l,"multiplier, 10x target loss",
              (117.8/(l-1.65))**(1/.0966)/c,1.65+117.8*(10*c)**(-.0966))
    for a,b,printed in [(81.48,.0922,2.252),(88.90,.0941,2.213)]:
        l=1.6+a*1e23**(-b)
        print("Marin extrapolation, formula and issue table:",l,printed,
              "implied factors",[(117.8/(value-1.65))**(1/.0966)/1e23 for value in (l,printed)])
    print("Fang implied FLOPs",[2.48e22*((a-.25)/(.9407-a))**(log(10)/.7968)
                                for a in (.716,.821)])
    for a,b,c,d in [(47.72,53.15,50.60,60.73),(69.75,75.06,79.91,84.53)]:
        print("PrefixLM / recurrence interaction",(d-c)-(b-a))
    print("PRESELECT one-use proxy",300/(30+30),300/(90+30))
    f,m = .95,32
    gain = m/(f+m*(1-f))
    print("replay, variance gain at rho=.05, largest rho for tenfold",
          gain,gain/(1+(m-1)*.05),(gain/10-1)/(m-1))
    print("Fang sigmoid",(((.821-.25)/(.9407-.821))/((.716-.25)/(.9407-.716)))**(log(10)/.7968))
    print("TokenGate allowable extra ms",(1533.6-10*137.2)/9)
    print("sparse steps: conditional speed and ceiling",48/(38+10/2.2),48/38)
    print("zero regressions, one-sided 1% margin, 20 contrasts:",
          ceil(log(.05/20)/log(.99)))


def normalized(x):
    return x/x.sum(axis=-1,keepdims=True)


def likelihoods(rows, prior):
    """Columns are probabilities of the observed token under each mode, q first.
    Returns natural log scores for q, beta=0, 1/8, 1, outer mixture, and
    hindsight scores for best fixed mode (bounds only the persistent chain)
    and best mode per step (bounds all mixtures over these modes).
    """
    betas=np.array([0.,.125,1.])[:,None]
    p=np.repeat(np.asarray(prior)[None,:],3,axis=0)
    ll=np.zeros(3)
    for v in rows:
        post=p*v
        mass=post.sum(1)
        ll+=np.log(mass)
        p=(1-betas)*post/mass[:,None]+betas*prior
    logrows=np.log(rows)
    fixed=logrows.sum(0)
    a=np.r_[fixed[0],ll]
    mix=np.logaddexp.reduce(a)-log(4)
    assert mix+log(4)+1e-10 >= max(a)
    assert abs(ll[0]-np.logaddexp.reduce(np.log(prior)+fixed))<1e-9
    return np.r_[a,mix,max(fixed),logrows.max(axis=1).sum()]


def enumerate_test():
    """Exhaust an adaptive binary model and every latent path. Test missing mass,
    causality of prefix probabilities, a copy overlap, and class normalization."""
    prior=np.array([.5,.3,.2])
    def row(pre,x):
        p=.2 if sum(pre)%2 else .65
        q=p if x else 1-p
        copy=.05*q+.95*(x==(pre[-1] if pre else 0))
        tilt=q*(2 if x else 1)/(1+p)
        return np.array([q,copy,tilt])
    def rows(word):
        return np.array([row(word[:i],x) for i,x in enumerate(word)])
    totals=np.zeros(5)
    pref=defaultdict(float)
    for word in itertools.product(range(2),repeat=5):
        seq=rows(word)
        scores=np.exp(likelihoods(seq,prior)[:5])
        totals+=scores
        for n in range(1,5):
            pref[word[:n]]+=scores[-1]
        for j,beta in enumerate((0,.125,1)):
            total=0.
            for path in itertools.product(range(3),repeat=5):
                mass=prior[path[0]]*seq[0,path[0]]
                for i in range(1,5):
                    a,b=path[i-1:i+1]
                    mass*=((1-beta)*(a==b)+beta*prior[b])*seq[i,b]
                total+=mass
            assert abs(total-scores[1+j])<1e-12
    assert np.max(abs(totals-1))<1e-12
    for s,probability in pref.items():
        assert abs(probability-exp(likelihoods(rows(s),prior)[4]))<1e-12
    # Keep one outer mixture for five symbols, restarting only the inner chain.
    def nested(word):
        joint=np.zeros(4)
        for i in range(0,len(word),2):
            joint+=likelihoods(rows(word)[i:i+2],prior)[:4]
        return np.mean(np.exp(joint))
    for k in range(5):
        for s in itertools.product(range(2),repeat=k):
            assert abs(nested(s)-sum(nested(s+(i,)) for i in range(2)))<1e-12
    rng=np.random.default_rng(42)
    for _ in range(100):
        q=normalized(rng.random(64))
        group=rng.integers(0,8,size=64)
        weight=np.exp(rng.normal(size=(4,8)))
        Z=weight@np.bincount(group,weights=q,minlength=8)
        f=q*weight[:,group]/Z[:,None]
        assert np.allclose(f.sum(1),1,rtol=0,atol=1e-12)
    print("32 words x 3 chains x 243 paths, 30 marginals, 31 nested prefixes, 100 tilts passed.")



def symbol_test():
    """Check a four-part token code at a fixed, uniform local distribution."""
    K=32
    a,b,c=np.indices((K,K,K))
    # Three coordinate weights isolate any single token.
    def normalize(x):
        return x/x.sum()
    i,j,k=7,22,6
    m=3100.
    single=normalize(np.where(a==i,m,1.)*np.where(b==j,m,1.)*np.where(c==k,m,1.))
    assert abs(single[i,j,k]-(m/(m+K-1))**3)<1e-12
    target=normalize((a==b).astype(float))
    def tv(x,y):
        return np.abs(x-y).sum()/2
    distance=tv(normalize(np.where((a-b)%K==0,m,1.)),target)
    assert abs(distance-1/101)<1e-12
    full_tv=tv(.25/target.size+.75*normalize(np.where(a==b,m,1.)),target)
    assert abs(full_tv-(31/128+3/404))<1e-12
    print("first-position TV in prior concentration limit",full_tv)
    # The unmodified, three-coordinate scores at a uniform q are products.
    rng=np.random.default_rng(108)
    for _ in range(50):
        weights=normalized(rng.random(8))
        p,q,r=normalized(rng.random((3,8,K)))
        x=np.einsum("m,mi,mj,mk->ijk",weights,p,q,r,optimize=True)
        assert tv(x,target)>=.5-1e-12
    print("32^3 token codes: single token mass",single[i,j,k],
          "diagonal TV with difference coordinate",distance,
          "50 product-mixture checks passed.")


TRAIN = """abc argparse ast calendar cmd code codecs colorsys configparser contextlib
copy copyreg difflib enum filecmp fileinput fnmatch fractions functools glob graphlib
ipaddress keyword pathlib pprint queue random shlex string tempfile""".split()
TEST = "bisect csv dataclasses heapq inspect statistics textwrap uuid".split()
RX = re.compile(rb"[A-Za-z_][A-Za-z_0-9]*|[0-9]{1,3}| +|\t+|.",re.S)


def corpus(base,docs):
    def get(files):
        print("files",len(files),"bytes",sum(map(len,files)),"CRC32 concatenated",
              format(zlib.crc32(b"".join(files)),"08x"))
        return files
    if docs:
        topicfile=(base/"pydoc_data"/"topics.py").read_bytes()
        topics=ast.literal_eval(ast.parse(topicfile).body[-1].value)
        train,test=[],[]
        for n,key in enumerate(sorted(topics)):
            (test if n%4==0 else train).append(topics[key].encode("utf-8"))
    else:
        train,test=([ (base/(name+".py")).read_bytes() for name in names]
                    for names in (TRAIN,TEST))
    train,test=get(train),get(test)
    counts=Counter(c for text in train for c in RX.findall(text) if len(c)>1)
    choices=sorted(counts,key=lambda c:(-counts[c],c))[:1792]
    vocab=[bytes([i]) for i in range(256)]+choices
    lookup={c:i for i,c in enumerate(vocab)}
    assert len(lookup)==2048
    def encode(text):
        ids=[]
        for c in RX.findall(text):
            if c in lookup:
                ids.append(lookup[c])
            else:
                ids.extend(c)
        assert b"".join(vocab[j] for j in ids)==text
        return ids
    tr=list(map(encode,train))
    te=list(map(encode,test))
    print("vocabulary",len(vocab),"tokens train, test",sum(map(len,tr)),sum(map(len,te)))
    return tr,te,list(map(len,test))


def count_model(files,V=2048):
    counts=defaultdict(Counter)
    for x in files:
        for i,y in enumerate(x):
            for r in range(min(i,2)+1):
                counts[tuple(x[i-r:i])][y]+=1
    totals={s:(sum(v.values()),len(v)) for s,v in counts.items()}
    def q(x,i):
        p=1/V
        for r in range(min(i,2)+1):
            s=tuple(x[i-r:i])
            if s in counts:
                n,m=totals[s]
                p=(counts[s][x[i]]+m*p)/(n+m)
        return p
    return q


def adaptive(x,base):
    """Online suffix interpolation of orders 0 to 8. Reset for each stream.
    The update for the observed continuation always follows its prediction."""
    data={}
    result=base.copy()
    for i,token in enumerate(x):
        prob=result[i]
        for r in range(min(i,8)+1):
            s=tuple(x[i-r:i])
            if s in data:
                n,counts=data[s]
                d=len(counts)
                prob=(counts.get(token,0)+d*prob)/(n+d)
                counts[token]=counts.get(token,0)+1
                data[s]=(n+1,counts)
            else:
                data[s]=(1,{token:1})
        result[i]=prob
    assert np.all((0<result)&(result<=1))
    return result


def bank(x,B,lag=None):
    """Return three offsets for copying. Only insert a continuation when the entire
    source block is known. Search l=8 down to 2, most recent first, without repeats."""
    if lag is None: lag=B
    assert lag>=B
    table=defaultdict(list)
    cursor=0
    for start in range(0,len(x),B):
        while cursor+lag<=start:
            for n in range(2,min(cursor,8)+1):
                table[tuple(x[cursor-n:cursor])].append(cursor)
            cursor+=1
        chosen=[]
        for n in range(min(8,start),1,-1):
            for j in reversed(table.get(tuple(x[start-n:start]),[])):
                if j not in chosen:
                    chosen.append(j)
                    if len(chosen)==3:
                        break
            if len(chosen)==3:
                break
        assert all(j+lag<=start for j in chosen)
        yield start,chosen


def score(x,B,q,lag=None,refresh=None):
    if refresh is None: refresh=B
    assert refresh%B==0 and max(B,16)%refresh==0
    # Vectorized over blocks. Trailing padding has likelihood one in each mode.
    prior=np.array([.5,1/6,1/6,1/6])
    blocks=(len(x)+B-1)//B
    rows=np.ones((blocks*B,4))
    rows[:len(q)]=q[:,None]
    found=0
    starts=(len(x)+refresh-1)//refresh
    offsets=np.full((starts,3),-1,dtype=np.int64)
    for start,chosen in bank(x.tolist(),refresh,lag):
        offsets[start//refresh,:len(chosen)]=chosen
        found+=bool(chosen)
    # Continue each copy for refresh positions, resetting the filter every B.
    index=np.arange(len(x))
    for k in range(3):
        j=offsets[index//refresh,k]
        valid=j>=0
        src=j[valid]+index[valid]%refresh
        assert np.all(src<(index[valid]//refresh)*refresh)
        rows[index[valid],k+1]=.05*q[valid]+.95*(x[valid]==x[src])
    rows=rows.reshape(blocks,B,4)
    betas=np.array([0.,.125,1.])[None,:,None]
    p=np.broadcast_to(prior,(blocks,3,4))
    ll=np.zeros((blocks,3))
    for t in range(B):
        post=p*rows[:,t,None,:]
        mass=post.sum(-1)
        ll+=np.log(mass)
        p=(1-betas)*post/mass[:,:,None]+betas*prior
    if B==2:
        # Only one transition. This identity holds within each episode,
        # before accumulating log likelihoods across a frame.
        partial=np.logaddexp(log(.875)+ll[:,0],log(.125)+ll[:,2])
        assert np.allclose(ll[:,1],partial,rtol=0,atol=1e-10)
    logrows=np.log(rows)
    fixed=logrows.sum(1)
    a=np.column_stack([fixed[:,0],ll])
    mix=np.logaddexp.reduce(a,axis=1)-log(4)
    assert np.all(mix+log(4)+1e-10 >= a.max(1))
    result=np.column_stack([a,mix,fixed.max(1),logrows.max(2).sum(1)])
    for i in {0,blocks//2,blocks-1}:
        assert np.allclose(likelihoods(rows[i],prior),result[i],rtol=0,atol=1e-9)
    # Outer choice shared across a 16-token frame (or one longer episode).
    group=max(16//B,1)
    per_frame=np.add.reduceat(a,np.arange(0,len(a),group),axis=0)
    outer=np.logaddexp.reduce(per_frame,axis=1)-log(4)
    assert np.all(outer+log(4)+1e-10>=per_frame.max(1))
    return -np.r_[result.sum(0),outer.sum()]/log(2),found,starts


def check_full_head():
    """For one synthetic frame compare filtering to all 8^4 mode paths.
    Check d log P/d local logits through the shared softmax, copies and tilts."""
    rng=np.random.default_rng(2026)
    labels=np.array([1,4,0,5])
    times=np.arange(4)
    copies=np.array([[1,1,-1],[2,4,-1],[3,0,4],[5,4,5]])
    group=np.array([0,2,1,1,0,2])
    logits=rng.normal(size=(4,6))
    weight=np.exp(rng.normal(size=(4,4,3)))[:,:,group]
    prior=normalized(np.exp(rng.normal(size=8)))
    def emissions(z):
        q=normalized(np.exp(z))
        tilted=normalized(q[:,None,:]*weight)
        y=q[times,labels]
        copy=np.where(copies<0,y[:,None],.05*y[:,None]+.95*(copies==labels[:,None]))
        rows=np.column_stack([y,copy,tilted[times,:,labels]])
        return rows,q,tilted
    def objective(z):
        rows,_,_=emissions(z)
        ll=likelihoods(rows[:2],prior)[:4]+likelihoods(rows[2:],prior)[:4]
        return np.logaddexp.reduce(ll)-log(4)
    rows,q,tilted=emissions(logits)
    paths=np.array(list(itertools.product(range(8),repeat=4)))
    factors=rows[times,paths].prod(axis=1)
    local=rows[:,0].prod()
    masses=np.zeros(len(paths))
    for beta in (0.,.125,1.):
        weights=prior[paths[:,0]]*prior[paths[:,2]]
        for k in (1,3):
            weights*=((1-beta)*(paths[:,k-1]==paths[:,k])+beta*prior[paths[:,k]])
        assert abs(weights.sum()-1)<1e-12
        masses+=weights*factors
    total=local+masses.sum()
    assert abs(log(total/4)-objective(logits))<1e-12
    posterior=np.array([np.bincount(path,weights=masses,minlength=8) for path in paths.T])
    posterior[:,0]+=local
    posterior/=total
    score=np.eye(6)[labels]-q
    deriv=np.empty((4,8,6))
    deriv[:,0,:]=score
    share=np.where(copies<0,1.,.05*rows[:,0:1]/rows[:,1:4])
    deriv[:,1:4,:]=share[:,:,None]*score[:,None,:]
    deriv[:,4:,:]=np.eye(6)[labels,None,:]-tilted
    analytic=np.einsum("tm,tmv->tv",posterior,deriv)
    numeric=np.empty_like(logits)
    for pos in np.ndindex(logits.shape):
        dz=np.zeros_like(logits)
        dz[pos]=1e-5
        numeric[pos]=(objective(logits+dz)-objective(logits-dz))/2e-5
    error=np.max(np.abs(analytic-numeric))
    assert error<1e-8
    print("8^4 paths per chain, 24 local logit derivatives, maximum error",error)


def check_queries():
    """Compare indexed lookup against direct comparisons of observed prefixes."""
    rng=np.random.default_rng(17)
    cases=0
    for _ in range(10):
        x=rng.integers(0,3,size=79).tolist()
        for refresh,lag in [(1,1),(2,2),(2,16),(16,16)]:
            for start,actual in bank(x,refresh,lag):
                prefix=x[:start]
                candidates=[]
                for j in range(2,len(prefix)-lag+1):
                    n=0
                    while n<min(8,j) and prefix[j-n-1]==prefix[-1-n]:
                        n+=1
                    if n>=2:
                        candidates.append((n,j))
                assert actual==[j for n,j in sorted(candidates,reverse=True)[:3]]
                cases+=1
    print(cases,"independent prefix scans agree.")



def experiment(base,docs):
    print("Documentation" if docs else "Python source")
    tr,te,lengths=corpus(base,docs)
    q=count_model(tr)
    streams=[]
    for j,x in enumerate(te):
        for i in range(0,len(x),8192):
            seq=x[i:i+8192]
            streams.append((j,np.array(seq),np.array([q(seq,t) for t in range(len(seq))])))
    print("bits/byte: local, persistent, switch, iid, short guard, hindsight fixed, hindsight token, frame guard")
    original={}
    for B in (1,2,4,8,16,32,64):
        scores=np.zeros((len(te),8))
        found=blocks=0
        for j,seq,p in streams:
            u,a,b=score(seq,B,p)
            scores[j]+=u
            found+=a
            blocks+=b
        original[B]=scores
        means=scores.sum(axis=0)/sum(lengths)
        assert np.all(scores[:,4]<=scores[:,0]+2*np.array([ceil(len(x)/B) for x in te])+1e-6)
        assert np.all(scores[:,7]<=scores[:,0]+2*np.array([ceil(len(x)/max(B,16)) for x in te])+1e-6)
        print(B, np.round(means,7), "hits/blocks",found,blocks,
              "files improved (frame guard)",sum(scores[:,7]<scores[:,0]))
        if B==16 and not docs:
            for name,n,row in zip(TEST,lengths,scores):
                print(name,n,np.round(row/n,6))


    def total(inputs,refresh,lag):
        result=np.zeros((len(te),8))
        for j,seq,p in inputs:
            result[j]+=score(seq,2,p,lag=lag,refresh=refresh)[0]
        return result
    def report(name,s):
        print(name, "local, mixture, token hindsight",np.round(s.sum(0)[[0,7,6]]/sum(lengths),9))
    def margin(name,fast,stale):
        d=stale[:,6]-fast[:,7]
        leave=(sum(d)-d)/(sum(lengths)-np.asarray(lengths))
        print(name,"hindsight minus fast",sum(d)/sum(lengths),
              "fast wins",int(sum(d>0)), "out of", len(d),
              "leave-one-out",min(leave),max(leave))
    fixed=total(streams,2,16)
    stale=total(streams,16,16)
    # Identical individual emissions even when the posterior resets more often.
    assert np.allclose(stale[:,6],original[16][:,6],atol=1.e-7,rtol=0.)
    assert np.allclose(stale[:,3],original[16][:,3],atol=1.e-7,rtol=0.)
    report("fixed local, search 2 lag 16",fixed)
    report("fixed local, search 16 lag 16",stale)
    margin("original",original[2],stale)
    margin("fixed lag",fixed,stale)
    online=[(j,x,adaptive(x.tolist(),p)) for j,x,p in streams]
    quick=total(online,2,2)
    delayed=total(online,2,16)
    slow=total(online,16,16)
    report("adaptive, search 2 lag 2",quick)
    report("adaptive, search 2 lag 16",delayed)
    report("adaptive, search 16 lag 16",slow)
    margin("adaptive",quick,slow)
    margin("adaptive fixed lag",delayed,slow)
    print("adaptive plus frequent copies beats adaptive alone on",
          sum(quick[:,7]<quick[:,0]),"of",len(te),"files")
    # Avoid replacing the training counts outright with sparse stream counts.
    pooled=[(j,x,(p+p_online)*.5)
            for (j,x,p),(_,_,p_online) in zip(streams,online)]
    combined=total(pooled,2,2)
    same_lag=total(pooled,2,16)
    slow=total(pooled,16,16)
    report("pooled, search 2 lag 2",combined)
    report("pooled, search 2 lag 16",same_lag)
    report("pooled, search 16 lag 16",slow)
    margin("pooled fixed lag",same_lag,slow)
    print("pooled plus frequent copies beats pooled alone on",
          sum(combined[:,7]<combined[:,0]),"of",len(te),"files")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep the numerical checks enabled.")
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--lib",type=Path,default=Path(sysconfig.get_path("stdlib")))
    opts.add_argument("--no-corpus",action="store_true")
    args=opts.parse_args()
    print(sys.version.split()[0],np.__version__)
    budgets()
    sources()
    enumerate_test()
    symbol_test()
    check_full_head()
    check_queries()
    if not args.no_corpus:
        experiment(args.lib,False)
        experiment(args.lib,True)
