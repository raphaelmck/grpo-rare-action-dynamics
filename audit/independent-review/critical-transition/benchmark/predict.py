from law import *
rng=np.random.default_rng(1)
print('A=2 C=3 b=.06807 G=8 SD-normalized. c*=1/P with P=bA g1/((C-A) g2)')
g1,g2=lone(1.7),lone(.3); P=B0*2*g1/(1*g2); print('P',P,'c*',1/P)
for eta in (.2,1.,4.,12.):
    s0,th=params(eta); S=draw(200000,s0,th,rng); print(f'eta={eta} s0={s0:.5f} theta={th:.4f} mean S {s0/(1-math.exp(-th)):.5f}')
    for c in (2,4,6,7.35,9,12,20): print(f'   c={c}: P(establish)={est(c,s0,th):.4f} (MC of S {np.mean(S<1/c):.4f})  P(ever drawn)={disc(c,s0):.4f}')
