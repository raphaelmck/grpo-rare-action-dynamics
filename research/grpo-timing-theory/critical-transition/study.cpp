// Fixed-step outer window, exact conditional mixed group simulation.
// G=2 and G=8, SD normalization, A=1 C=2. Null runs counted in log space.
#include <cmath>
#include <random>
#include <cstdio>
#include <vector>
#include <cassert>
#include <algorithm>
using namespace std;
struct Group {double logmult,u,v; int f,m;};
int main(){
 mt19937_64 gen(4912273011ULL);
 auto uniform=[&](){return (double(gen()>>12)+.5)*0x1p-52;};
 puts("G,rho,c,step,id,event,w");
 for(int G:{2,8}){
  for(double step:{1.,.25}){
  if(G==8 && step!=1.)continue;
  double eta=step*G*sqrt(double(G))/(G-1);
  vector<Group> options;
  double minU=1e9;
  for(int f=0;f<=G;f++)for(int m=0;m<=G-f;m++){
   int h=G-f-m;
   if(max({h,f,m})==G)continue;
   double lm=lgamma(G+1)-lgamma(h+1)-lgamma(f+1)-lgamma(m+1);
   double mean=(-1.7*f+.3*m)/G;
   double sd=sqrt((h*mean*mean+f*pow(-1.7-mean,2)+m*pow(.3-mean,2))/(G-1));
   double u=eta*f*(mean+1.7)/(sd*G),v=2*eta*m*(.3-mean)/(sd*G);
   options.push_back({lm,u,v,f,m});
   if(!m) minU=min(minU,u);
   if(h==G-1)assert(abs(u+v/2-step)<1e-12);
  }
  for(double rho:{.02,.005,.00125}) for(double c:{-4.,0.,2.,4.,6.}){
   if(G==8 && c!=4.) continue;
   if(step==.25 && c!=2. && c!=4. && c!=6.)continue;
   double lam=1+c*rho,r=lam/2;
   double cut=c>0?log(1e-9*(-expm1(-c*rho*minU))):-INFINITY;
   for(int id=0;id<4096;id++){
   double a=.75-rho,U=0,V=0,lt=-INFINITY;
   int event=1;
   for(int n=0;;n++){
    assert(n<1000000);
    double x=log(.25/a)-U+r*V,y=log(rho/a)-lam*U+V;
    double L=max({0.,x,y});
    double z=L+log(exp(-L)+exp(x-L)+exp(y-L));
    if(y-z>=log(.1)) break;
    if(c>0 && y-x+(G-1)*z<=cut){event=0;break;}
    double bins[45],ref=-INFINITY,total=0;
    int j=0;
    for(auto g:options){
     bins[j]=g.logmult+g.f*x+g.m*y;
     ref=max(ref,bins[j++]);
    }
    for(int i=0;i<j;i++){total+=exp(bins[i]-ref);bins[i]=total;}
    double logp=min(0.,ref+log(total)-G*z);
    double lw=log(-log(uniform()))-(logp<-35?logp:log(-log1p(-exp(logp))));
    if(lw<35)lw=log(1+floor(exp(lw)));
    lt=max(lt,lw)+log1p(exp(-abs(lt-lw)));
    int i=0;double choice=uniform()*total;
    while(i+1<j && choice>=bins[i])++i;
    U+=options[i].u;V+=options[i].v;
   }
   lt+=log(eta);
   printf("%d,%.10g,%.6g,%.6g,%d,%d,%.12g\n",G,rho,c,step,id,event,event?rho*(lt+log1p(exp(-lt))):INFINITY);
   }
  }
  }
 }
}
