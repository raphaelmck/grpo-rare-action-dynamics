"""Reviewer's own evaluation of the target's formulas. Imports nothing from the target directory."""
import math, numpy as np
from itertools import product
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.stats import norm
class Model:
    def __init__(s,G=2,A=1.,C=2.,b=.25,rew=(0.,-1.7,.3),eps=0.,normalize=True,control=False):
        s.G,s.A,s.C,s.b,s.control=G,A,C,b,control
        s.cnt=[];s.coef=[];s.gF=[];s.gM=[]
        for nf,nm in product(range(G+1),repeat=2):
            nh=G-nf-nm
            if nh<0 or G in (nh,nf,nm): continue
            mean=(nh*rew[0]+nf*rew[1]+nm*rew[2])/G
            var=(nh*(rew[0]-mean)**2+nf*(rew[1]-mean)**2+nm*(rew[2]-mean)**2)/(G-1)
            sc=math.sqrt(var)+eps if normalize else 1.
            gF=nf/G*(rew[1]-mean)/sc; gM=nm/G*(rew[2]-mean)/sc
            if control and nh==0: gF=gM=0.
            s.cnt.append((nh,nf,nm)); s.coef.append(math.comb(G,nf)*math.comb(G-nf,nm)); s.gF.append(gF); s.gM.append(gM)
        s.cnt=np.array(s.cnt);s.coef=np.array(s.coef,float);s.gF=np.array(s.gF);s.gM=np.array(s.gM)
        i=[tuple(c) for c in s.cnt].index((G-1,1,0)); j=[tuple(c) for c in s.cnt].index((G-1,0,1))
        s.a=-A*s.gF[i]; s.v=C*s.gM[j]; s.d0=1-A/C; s.R0=s.v/s.a; s.cstar=s.d0*s.v/(b*s.a); s.sig2=s.d0*s.v/2
    def rates(s,f,m):
        h=1-f-m; nh,nf,nm=s.cnt.T
        F=nf>0; M=nm>0
        al=np.sum(s.coef[F]*h**nh[F]*f**(nf[F]-1.)*m**nm[F]*(-s.A*s.gF[F]))
        be=np.sum(s.coef[M]*h**nh[M]*f**nf[M]*m**(nm[M]-1.)*(s.C*s.gM[M]))
        return al,be
    def geom(s,rho,c): de=c*rho; r=s.A*(1+de)/s.C; return de,r,1-r
    def pol(s,u,V,rho,c):
        de,r,d=s.geom(rho,c); h0=1-s.b-rho
        lx=math.log(s.b/h0)-u+r*V; ly=math.log(rho/h0)-(1+de)*u+V
        mx=max(0,lx,ly); Z=math.exp(-mx)+math.exp(lx-mx)+math.exp(ly-mx); return math.exp(lx-mx)/Z,math.exp(ly-mx)/Z
    def l0(s,rho,c,umax=70.):
        """solve (2) backwards for g=e^{de u} l"""
        de,r,d=s.geom(rho,c)
        def rhs(u,g):
            V=-(math.log(g[0])-de*u)/d; f,m=s.pol(u,V,rho,c); al,be=s.rates(f,m)
            return [de*g[0]-d*rho/s.b*be/al]
        o=solve_ivp(rhs,(umax,0),[d*rho*s.R0/(s.b*de)],rtol=1e-11,atol=1e-13,method='LSODA'); return o.y[0,-1]
    def Ib(s):
        def f(u): fb=s.b*math.exp(-u)/(1-s.b+s.b*math.exp(-u)); al,be=s.rates(fb,0.); return be/al/s.R0-1
        return quad(f,0,60,epsabs=1e-12,limit=200)[0]
    def K(s): return s.cstar*s.Ib()-s.A*s.v/(s.C*s.b*s.a)
    def logbudget(s,rho,c,eta,x):
        de,r,d=s.geom(rho,c); return -(1-r*de/d)/de*math.log(x*math.sqrt(s.sig2*eta))
