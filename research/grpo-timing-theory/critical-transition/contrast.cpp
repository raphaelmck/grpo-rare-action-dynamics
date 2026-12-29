// Independent finite-horizon G=2 timing check. No code for eventual failure.
#include <cmath>
#include <cstdio>
#include <random>
#include <cassert>
#include <algorithm>
int main(){
 for(int control=0; control<2; ++control){
 std::mt19937_64 g(49281964ULL+control);
 auto uniform=[&](){return (double(g()>>12)+.5)*0x1p-52;};
 if(!control)puts("control,rho,c,step,threshold,budget_log,reps,events");
 for(double rho:{.0125}){
   double step=4*rho*rho,delta=4*rho/(1+4*rho),lam=1+delta,r=lam/2;
   double eta=step*sqrt(8.),omega=1-r*delta/(1-r);
   double cut[]={.25,.75,1.},cap[3];
   for(int k=0;k<1;k++)cap[k]=expm1(-omega/delta*log(cut[k]*sqrt(step/2)));
   int count[3]={},reps=2048;
   for(int i=0;i<reps;i++){
     double x=log(.25/(.75-rho)),y=log(rho/(.75-rho)),t=0;
     for(;;){
       double f=exp(x),m=exp(y),den=1+f+m;
       if(m>=.1*den){
         for(int k=0;k<1;k++)count[k]+=t<=cap[k];
         break;
       }
       double change=f+m+(1-control)*f*m,p=2*change/(den*den);
       assert(p>0 && p<1);
       t+=eta*(1+floor(log(uniform())/log1p(-p)));
       if(t>cap[0])break;
       double a=uniform()*change;
       // unnormalized mixed-pair probabilities f, m, f*m
       if(a<f){ x-=step; y-=lam*step;}
       else if(a<f+m){x+=lam*step;y+=2*step;}
       else{x+=delta*step;y+=(2-lam)*step;}
     }
   }
   for(int k=0;k<1;k++)printf("%d,%.8g,%.14g,%.10g,%.6g,%.12g,%d,%d\n",control,rho,delta/rho,step,cut[k],log1p(cap[k]),reps,count[k]);
 }
}
}
