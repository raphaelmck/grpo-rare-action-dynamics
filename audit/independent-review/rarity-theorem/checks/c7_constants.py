"""Sharp constants of THEORY section 4: Beta formula for unequal A,C and the crossover integral I(k), against my mean flow."""
import numpy as np
from scipy.special import beta as Beta
from scipy.integrate import solve_ivp
from model import *
tab=groups([0,-1.7,.3]); b=.06807; a=1-b
al=-drift(np.array([1-1e-9,1e-9,0]),tab)[1]/1e-9; be=drift(np.array([1-1e-9,0,1e-9]),tab)[2]/1e-9
def I(k,A,B,C):
    g=A/(A-B)
    def rhs(v,z):
        s=max(z[0],0.); return [(A-B)*b/be*(al*np.exp(-(C-B)*v)-k*a*s**g*np.exp(-C*v)),a/be*s**(g-1)*np.exp(-C*v)]
    return solve_ivp(rhs,[0,60],[0,0],rtol=1e-10,atol=1e-14,method='LSODA').y[1,-1]
for A,B,C in ((2,1,2),(2,2/3,2),(1.5,.6,2.7),(2.5,1.4,1.7)):
    g=A/(A-B); P=(A-B)*b*al/((C-B)*be); I0=a*P**(g-1)/(be*(C-B))*Beta(C/(C-B),g)
    r=1e-6; print(f'A,B,C={A,round(B,3),C} gamma={g:.3f} closed form {I0:.6g} ODE {I(0,A,B,C):.6g} flow at rho=1e-6 {r**g*hit([a-r,b,r],np.array([[A,B],[B,C]]),tab):.6g}')
    for k in (1e2,1e4): 
        kap=k*r**g; print(f'   k={k:g}: I(k) {I(k,A,B,C):.6g} flow {r**g*hit([a-r,b,r],np.array([[A,B],[B,C]]),tab,kap):.6g}')
