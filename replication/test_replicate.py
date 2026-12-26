import os, sys, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'))
from replicate import *; import m2_audit as A
rng=np.random.default_rng(0); N=4; S=rng.normal(size=(3,16)); S/=np.linalg.norm(S,axis=1,keepdims=True); p=rng.uniform(0,6,6)
for q in (0,1):
    assert np.allclose(probs(S,"M2",p,q), np.abs(S@A.unitary(p,N,q).T)**2)          # matches certified M2 circuit
    P0=probs(S,"M2",np.zeros(5),q); Z=probs(S,"Z",None,0); B=np.zeros_like(P0); 
    for x in range(16): B[:,XOR(N,q)[x]]+=Z[:,x]
    assert np.allclose(P0,B)                                                         # zero M2 equals XOR map
    y=rng.integers(0,16,(5,7)); assert (noisy(y,N,np.random.default_rng(1),q,0.)!=-1).all()
v=ground("XXZ",8,1.); print("XXZ N=8 Delta=1 E/N (Pauli units /4 = -0.4564 expected):",end=" ")
z=spins(8); E=(v**2*(z*np.roll(z,-1,1)).sum(1)).sum()*3/8/4; print(round(E,4)); assert abs(E+0.456387)<1e-4
w=ground("ISING",8,1.); z=spins(8); e=-(w**2*(z*np.roll(z,-1,1)).sum(1)).sum()-sum(w@w[np.arange(256)^(1<<i)] for i in range(8))
ex=-2*sum(abs(np.sin((2*k+1)*np.pi/16)) for k in range(4))*1.0*1; ex=-sum(np.sqrt(2+2*np.cos((2*k+1)*np.pi/8)) for k in range(8)); print("Ising N=8 h=1 E:",round(e,6),"exact",round(ex,6)); assert abs(e-ex)<1e-6
print("tests ok")
