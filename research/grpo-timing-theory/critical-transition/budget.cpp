// Independent finite-horizon G=2 timing check. No code for eventual failure.
#include <cmath>
#include <cstdio>
#include <random>
#include <cassert>
#include <algorithm>
int main(){
 std::mt19937_64 g(7840501201ULL);
 auto uniform=[&](){return (double(g()>>12)+.5)*0x1p-52;};
 puts("rho,c,step,threshold,budget_log,reps,events");
 for(double rho:{.025,.0125,.00625}){
   double step=32*rho*rho,delta=4*rho,lam=1+delta,r=lam/2;
   double eta=step*sqrt(8.),omega=1-r*delta/(1-r);
   double cut[]={.25,.75,1.},cap[3];
   for(int k=0;k<3;k++)cap[k]=expm1(-omega/delta*log(cut[k]*sqrt(step/2)));
   int count[3]={},reps=2048;
   for(int i=0;i<reps;i++){
     double x=log(.25/(.75-rho)),y=log(rho/(.75-rho)),t=0;
     for(;;){
       double f=exp(x),m=exp(y),den=1+f+m;
       if(m>=.1*den){
         for(int k=0;k<3;k++)count[k]+=t<=cap[k];
         break;
       }
       double change=f+m+f*m,p=2*change/(den*den);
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
   for(int k=0;k<3;k++)printf("%.8g,4,%.10g,%.6g,%.12g,%d,%d\n",rho,step,cut[k],log1p(cap[k]),reps,count[k]);
 }
}
