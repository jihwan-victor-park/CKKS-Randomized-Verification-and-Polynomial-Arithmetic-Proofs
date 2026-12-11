"""Follow-up to experiment 1: why are naive search's errors all shifted together?

Prints the mean score error for several key sets and queries. If it changes with the keys
but not with the query, the shift comes from the rotation keys.
"""

import numpy as np
from common import ClientCrypto, Setup, synthetic, parse_config
cfg = parse_config()
crypto=ClientCrypto(cfg["ckks"])
rng=np.random.default_rng(1)
_,docs=synthetic(20,256,4410)
qs=rng.normal(size=(4,256)); qs/=np.linalg.norm(qs,axis=1,keepdims=True)
for keyset in range(5):
    s=Setup(crypto,"naive",docs)
    for q in qs:
        _,sc=s.run(q); e=sc-docs@q
        print(f"keys {keyset}: mean error {e.mean():+.2e}  spread across docs {e.std():.1e}")
# a single rotation of a fresh encryption of zero, averaged over many: error by slot
from ciphersearch.ckks_backend import Evaluation
s=Setup(crypto,"packed",docs)
acc=[]
for _ in range(60):
    ct=crypto.encrypt_query(qs[0]); r=s.ev.rotate(ct,1)
    acc.append(crypto.decrypt(r)-np.roll(crypto.decrypt(ct),-1))
acc=np.array(acc); m=acc.mean(0)
print("one rotation: mean error at slots 0..5",["%+.1e"%x for x in m[:6]],"typical |mean| elsewhere %.1e"%np.median(np.abs(m[10:])))
