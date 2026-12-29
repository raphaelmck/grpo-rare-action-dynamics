// CPU, single process, no learned parameters or network calls.
// Skip null groups by their exact geometric holding times. Times are floating
// point for the large exponents. The neural design uses exact-sized integers.
#include <cstdio>
#include <cmath>
#include <random>
#include <cassert>
#include <algorithm>
using namespace std;
struct RNG{
 mt19937_64 gen;
 double u(){return (double(gen()>>12)+.5)*0x1p-52;}
 double wait(double q){return q>=1?1:1+floor(log(u())/log1p(-q));}
};
constexpr double b=.15;
void trial(const char* type, int k, double lambda, double rho, double eta, int id, int cell){
 RNG rng{mt19937_64(8420100000ULL+100000ULL*cell+id)};
 double a=1-b-rho,x0=log(b/k/a),y0=log(rho/a);
 double x[4]={x0,x0,x0,x0},y=y0,theta=0,psi=0;
 int streak=0,events=0;
 long double n=0,hit=0;
 while(streak<20){
  assert(++events<500000);
  double f[4]={},w=exp(y),F=0;
  for(int j=0;j<k;j++){f[j]=exp(x[j]);F+=f[j];}
  double h=1/(1+w+F),m=w*h;
  F*=h;
  bool rein=type[0]=='R';
  double q=rein?F+m:2*(F*(h+m)+h*m);
  assert(q>0 && q<=1);
  double skips=rng.wait(q)-1;
  if(streak && skips>=20-streak){n+=20-streak;break;}
  if(streak)streak+=int(skips);
  n+=skips+1;
  double z=rng.u()*q;
  // intervals: HM, HF, MF. REINFORCE only M or F.
  bool winner=rein?z<m:(z<2*h*m || z>=2*h*(m+F));
  bool loser=rein?!winner:z>=2*h*m;
  int i=0;
  if(loser && k>1){
   double t=rng.u()*F;
   while(i+1<k && t>=f[i]*h){t-=f[i]*h;i++;}
  }
  double gF=loser?-sqrt(.125):0, gM=winner?sqrt(.125):0;
  if(rein){double rew=winner?.3:-1.7;gF=rew*(double(loser)-F);gM=rew*(double(winner)-m);}
  if(type[0]=='K'){
   for(int j=0;j<k;j++) x[j]+=eta*((1+(i==j))*gF+gM);
   y+=eta*(gF+2*gM);
  }else if(type[0]=='N'){
   double slope=.5+(lambda-.5)*(theta*theta)/(1+theta*theta);
   theta+=eta*(-gF-slope*gM); psi+=eta*sqrt(2.)*gM;
   x[0]=x0-theta;
   y=y0-.5*theta-(lambda-.5)*(theta-atan(theta))+sqrt(2.)*psi;
  }else{
   x[0]+=2*eta*(gF+lambda*gM); y+=2*eta*(lambda*gF+gM);
  }
  F=0; for(int j=0;j<k;j++) F+=exp(x[j]);
  m=exp(y)/(1+F+exp(y));
  if(m>=.1){if(!hit)hit=n;streak++;}else streak=0;
 }
 printf("%s,%d,%.8g,%.10g,%.8g,%d,%d,%.16Lg,%.16Lg\n",type,k,lambda,rho,eta,cell,id,hit,n);
}
int main(){
 puts("kind,k,lambda,rho,eta,cell,path,hit,confirm");
 int cell=0;
 auto sample=[&](const char* type,int k,double l,double rho,double eta,int reps){
   cell++;for(int i=0;i<reps;i++)trial(type,k,l,rho,eta,i,cell);
 };
 for(double l:{.25,.5}) for(double rho:{.02,.01,.005,.0025})sample("Design",1,l,rho,.125,8192);
 for(double rho:{1e-3,1e-4,1e-5,1e-6,1e-7}){
   for(int k:{1,2,3})sample("K",k,double(k)/(k+1),rho,.1,768);
   for(double l:{.25,.625})sample("Nonlinear",1,l,rho,.1,768);
   sample("Reinforce",1,.5,rho,.1,768);
 }
 for(double eta:{.2,.05,.0125})sample("Fixed",1,.5,1e-5,eta,1536);
}
