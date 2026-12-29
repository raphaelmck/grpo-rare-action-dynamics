// Independent cross-check. Explicit iid draws, centered rewards, no holding times.
#include <cmath>
#include <random>
#include <cstdio>
#include <cassert>
#include <algorithm>
int main(){
 int id,n,G,mode; unsigned long long seed;
 double rho,b,A,l,C,eta,dF,dM;
 puts("id,n,N,full,reduced");
 while(scanf("%d%llu%d%d%lf%lf%lf%lf%lf%lf%lf%lf%d",&id,&seed,&n,&G,&rho,&b,&A,&l,&C,&eta,&dF,&dM,&mode)==13){
  assert(rho!=.01);
  int N=id<47?100000:(id==53?3000:(id==59||id==71?1000:(id==73?10000:0)));
  if(!N)continue;
  n=(id==0||id>=53)?512:32;
  int totals[2]={},part[2]={};
  for(int arm=0;arm<2;arm++){
   std::mt19937 rng(17348900+id*100+arm);
   for(int rep=0;rep<n;rep++){
    double x=log(b/(1-b-rho)),y=log(rho/(1-b-rho));
    for(int t=1;t<=N;t++){
     double X=exp(x),Y=exp(y),den=1+X+Y;int i=0,j=0;
     for(int k=0;k<G;k++){
      double u=(rng()+.5)*0x1p-32*den;
      if(u<X)i++;else if(u<X+Y)j++;
     }
     if(i==G||j==G||i+j==0)continue;
     double avg=(j*dM-i*dF)/G;
     double scale=mode==2?1:sqrt((i*dF*dF+j*dM*dM-G*avg*avg)/(G-1))+(mode==1?.0001:0.);
     double corr=arm*i*j*(dF+dM)/G;
     double gF=(i*(-dF-avg)+corr)/G/scale;
     double gM=(j*(dM-avg)-corr)/G/scale;
     x+=eta*A*(gF+l*gM);y+=eta*(A*l*gF+C*gM);
     if(exp(y)/(1+exp(x)+exp(y))>=.1){totals[arm]++;break;}
    }
    if(rep==31)part[arm]=totals[arm];
   }
  }
  if(id==0)printf("0,32,%d,%d,%d\n",N,part[0],part[1]);
  printf("%d,%d,%d,%d,%d\n",id,n,N,totals[0],totals[1]);
 }
}
