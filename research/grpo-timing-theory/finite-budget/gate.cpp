// Post-validation diagnostic for the primary cell only. Skip homogeneous pairs.
#include <cstdio>
#include <random>
#include <cmath>
#include <cassert>
int main(){
 const double rho=.03,b=.30,l=1+4./11,C=5,s=.016/sqrt(8.);
 assert(rho!=.01);
 puts("condition,n,hits,initial_1000_FM,all_FM,calibrate_both_by128,see_FM_by128");
 const int n=4096;
 const char* labels[]={"full","reduced","early","late","matched"};
 for(int a=0;a<5;a++){
   std::mt19937_64 rng(1739670+a);
   auto u=[&](){return (double(rng()>>12)+.5)*0x1p-52;};
   int hits=0,early=0,total=0,both=0,seen=0;
   for(int rep=0;rep<n;rep++){
      double x=log(b/(1-b-rho)),y=log(rho/(1-b-rho));int t=0;
      bool hf=false,hm=false,fm=false;
      while(t<100000){
        double X=exp(x),Y=exp(y),den=1+X+Y,sum=X+Y+X*Y,q=2*sum/(den*den);
        double dt=1+floor(log(u())/log1p(-q));
        if(dt>100000-t)break;
        t+=int(dt);
        double v=u()*sum;
        if(v>=X+Y){
          total++;early+=t<=1000;fm|=t<=128;
          if(a==1||(a==2&&t>1000)||(a==3&&t<=1000))continue;
          if(a==4)v=u()*(X+Y);
        }
        if(v<X){hf|=t<=128;x-=s;y-=l*s;}
        else if(v<X+Y){hm|=t<=128;x+=l*s;y+=C*s;}
        else{x+=(l-1)*s;y+=(C-l)*s;}
        if(9*exp(y)>=1+exp(x)){hits++;break;}
      }
      both+=hf&&hm;seen+=fm;
   }
   printf("%s,%d,%d,%d,%d,%d,%d\n",labels[a],n,hits,early,total,both,seen);
 }
}
