// G=2, fixed SD, mixed groups only. Skip runs of HF with a thinning envelope.
// Counters n and j are numbers of F and M increments. FM increments both.
#include <cmath>
#include <cstdio>
#include <random>
#include <cassert>
#include <algorithm>
using namespace std;
int main(){
 mt19937_64 gen(4912273012ULL);
 auto uniform=[&](){return (double(gen()>>12)+.5)*0x1p-52;};
 puts("rho,c,step,reps,wins");
 for(double rho:{.025,.0125,.00625}){
 for(double scale:{32.,4.,.5}){
   if(scale==.5 && rho<.012) continue;
   double s=scale*rho*rho;
   for(double z:{0.,-1.,1.}){
    if(z!=0 && scale!=4.)continue;
    double c=4*(1+z*sqrt(s/2)),delta=c*rho;
    const double limitR=log(1.e-10*(-expm1(-delta*s)));
    const double limitW=log(1.e-10*(-expm1(-(1+delta)*s)));
    long long wins=0;
    int reps=2048;
    const double certain=log(2e10/(-expm1(-(1-delta)*s)));
    const double lr=log(rho/.25),lw=log(rho/(.75-rho));
    for(int rep=0;rep<reps;rep++){
      long long n=0,j=0;
      for(int pass=0;;pass++){
        assert(pass<20000000);
        double R=lr+s*((1-delta)*j-delta*n),W=lw+s*(2*j-(1+delta)*n);
        if(min(R,W)>-log(9.) && exp(-R)+exp(-W)<=9.) {wins++;break;}
        if(R<limitR && W<limitW)break;
        if(R>certain){wins++;break;}
        // Marginal mixed-event odds HM/HF and FM/HF are exp(R), exp(W).
        double r=exp(R),w=exp(W),p=(r+w)/(1+r+w);
        double skips=floor(log(uniform())/(-log1p(r+w)));
        // On repeated HF the candidate probabilities decrease. No hit can occur.
        // Skip no further than the point where both remaining hazards are negligible.
        if(skips>1.+max((R-limitR)/(delta*s),(W-limitW)/((1+delta)*s)))break;
        n+=(long long)skips;
        r*=exp(-delta*s*skips); w*=exp(-(1+delta)*s*skips);
        double t=uniform()*p*(1+r+w);
        if(t<r)++j;
        else if(t<r+w){++n;++j;}
        else ++n;
      }
    }
    printf("%.10g,%.15g,%.15g,%d,%lld\n",rho,c,s,reps,wins);fflush(stdout);
   }
 }
 }
}
