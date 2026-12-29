import itertools as it
for j,(rho,b,C,s,l) in enumerate(it.product([.005,.02,.04],[.06807,.15,.25,.4],[2,4,8],[.002,.01,.04],[.5,.8,1,1.05,1.1,1.2,1.3,1.4,1.6])):
    if l*l<C:print(j,729370000+10*j,72,2,rho,b,1,l,C,s*8**.5,1.7,.3,0)
