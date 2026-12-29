// Fixed-step law at A=B=1, C=2. Exact mixed group enumeration in log space.
#include <cmath>
#include <random>
#include <cstdio>
#include <vector>
#include <cassert>
#include <algorithm>
using namespace std;
struct Group {double logmult,u,v; int f,m;};
int main(){
 mt19937_64 gen(88662111);
 auto uniform=[&](){return (double(gen()>>12)+.5)*0x1p-52;};
 puts("G,rho,id,scaled_log_time,scaled_U");
 for(int G:{2,8}){
  double eta=G*sqrt(double(G))/(G-1);
  vector<Group> options;
  for(int f=0;f<=G;f++)for(int m=0;m<=G-f;m++){
   int h=G-f-m;
   if(max({h,f,m})==G)continue;
   double lm=lgamma(G+1)-lgamma(h+1)-lgamma(f+1)-lgamma(m+1);
   double mean=(-1.7*f+.3*m)/G;
   double sd=sqrt((h*mean*mean+f*pow(-1.7-mean,2)+m*pow(.3-mean,2))/(G-1));
   double u=eta*f*(mean+1.7)/(sd*G),v=2*eta*m*(.3-mean)/(sd*G);
   options.push_back({lm,u,v,f,m});
   if(h==G-1)assert(abs(u+v/2-1)<1e-12);
  }
  for(double rho:{.01,.0025,.000625,.00015625})for(int id=0;id<4096;id++){
   double a=.85-rho,U=0,V=0,lt=-INFINITY;
   while(true){
    double x=log(.15/a)-U+.5*V,y=log(rho/a)-U+V;
    double L=max({0.,x,y});
    double z=L+log(exp(-L)+exp(x-L)+exp(y-L));
    if(y-z>=log(.1)) break;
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
   printf("%d,%.10g,%d,%.12g,%.12g\n",G,rho,id,rho*(lt+log1p(exp(-lt))),rho*U);
  }
 }
}
