// Reviewer's independent simulator of the frozen rho=.01 holdout. Written without opening the target's code.
// G=2, rewards 0,-1.7,.3, sample SD, no offset, A=1, C=2, B=1+delta.
// mode 0: event chain. State = integer counts of competitor steps i and winner steps j; log odds recomputed from
//         the counts at every event. Null groups enter through an exact geometric wait. Elapsed groups in long double.
// mode 1: literal algorithm, one group at a time, two iid draws, generic centered/SD advantages, logits updated.
// Hit = first post-update winner mass >= pstar. Success = eta*groups <= exp(L)-1.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include <atomic>
struct Rng{ uint64_t s[4]; // xoshiro256++ seeded by splitmix64
  static uint64_t mix(uint64_t&z){z+=0x9E3779B97F4A7C15ull;uint64_t x=z;x=(x^(x>>30))*0xBF58476D1CE4E5B9ull;x=(x^(x>>27))*0x94D049BB133111EBull;return x^(x>>31);}
  Rng(uint64_t seed,uint64_t arm,uint64_t path){uint64_t z=seed;z=mix(z)^(arm*0xD1342543DE82EF95ull);z=mix(z)^(path*0xA0761D6478BD642Full);for(auto&q:s)q=mix(z);}
  static uint64_t rl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
  uint64_t next(){uint64_t r=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return r;}
  double u(){return ((next()>>11)+.5)*0x1p-53;} };
struct Par{double rho,b,delta,s1,L,pstar;int control;};
struct Out{int hit;double logT;long long nHF,nHM,nFM;double U,V;};
Out chain(const Par&p,Rng&g){
  const double A=1,C=2,B=A+p.delta,h0=1-p.b-p.rho,x0=log(p.b/h0),y0=log(p.rho/h0),eta=p.s1*sqrt(8.);
  const long double lim=expm1l((long double)p.L)/eta; long double n=0; long long hf=0,hm=0,fm=0;
  for(;;){
    long long i=hf+(p.control?0:fm), j=hm+(p.control?0:fm); double U=i*(A*p.s1),V=j*(C*p.s1);
    double x=x0-U+B/C*V, y=y0-B/A*U+V, w=1/(1+exp(x)+exp(y)),h=w,f=w*exp(x),m=w*exp(y);
    if(m>=p.pstar) return {1,(double)logl(1+eta*n),hf,hm,fm,U,V};
    double a=2*h*f,c=2*h*m,d=2*f*m,q=a+c+d;                 // all non-null pairs, both arms
    long double W=floorl(logl((long double)g.u())/log1pl(-(long double)q))+1; n+=W;
    if(n>lim) return {0,INFINITY,hf,hm,fm,U,V};
    double r=g.u()*q; if(r<a)hf++; else if(r<a+c)hm++; else fm++;
  }}
Out literal(const Par&p,Rng&g){
  const double A=1,C=2,B=A+p.delta,h0=1-p.b-p.rho,eta=p.s1*sqrt(8.); const double R[3]={0,-1.7,.3};
  double x=log(p.b/h0),y=log(p.rho/h0); const double lim=expm1(p.L)/eta;
  for(double n=1;n<=lim;n++){
    double w=1/(1+exp(x)+exp(y)),pr[3]={w,w*exp(x),w*exp(y)}; int k[2];
    for(int&t:k){double r=g.u();t=r<pr[0]?0:r<pr[0]+pr[1]?1:2;}
    double mu=(R[k[0]]+R[k[1]])/2,sd=sqrt((R[k[0]]-mu)*(R[k[0]]-mu)+(R[k[1]]-mu)*(R[k[1]]-mu)); double G[3]={0,0,0};
    if(sd>0&&!(p.control&&k[0]+k[1]==3&&k[0]!=0&&k[1]!=0)) for(int t:k)G[t]+=(R[t]-mu)/sd/2;
    x+=eta*(A*G[1]+B*G[2]); y+=eta*(B*G[1]+C*G[2]);
    w=1/(1+exp(x)+exp(y)); if(w*exp(y)>=p.pstar) return {1,log1p(eta*n),0,0,0,0,0};
  } return {0,INFINITY,0,0,0,0,0};}
int main(int c,char**v){ // mode rho delta s1 L control seed paths dumpfile
  int mode=atoi(v[1]); Par p{atof(v[2]),.25,atof(v[3]),atof(v[4]),atof(v[5]),.1,atoi(v[6])}; uint64_t seed=strtoull(v[7],0,10); int N=atoi(v[8]);
  std::vector<Out> o(N); std::atomic<int> nx{0}; std::vector<std::thread> T;
  for(int t=0;t<10;t++)T.emplace_back([&]{for(int i;(i=nx++)<N;){Rng g(seed,p.control,i);o[i]=mode?literal(p,g):chain(p,g);}}); for(auto&t:T)t.join();
  long k=0;double sf=0,sm=0,si=0;for(auto&q:o){k+=q.hit;sf+=q.nHF;sm+=q.nHM;si+=q.nFM;}
  double ph=double(k)/N; printf("mode %d rho %g delta %.10g s1 %g L %.8g control %d seed %llu paths %d hits %ld frac %.5f se %.5f meanHF %.1f meanHM %.1f meanFM %.1f\n",mode,p.rho,p.delta,p.s1,p.L,p.control,(unsigned long long)seed,N,k,ph,sqrt(ph*(1-ph)/N),sf/N,sm/N,si/N);
  if(c>9){FILE*F=fopen(v[9],"w");fprintf(F,"path,hit,log1pT,nHF,nHM,nFM\n");for(int i=0;i<N;i++)fprintf(F,"%d,%d,%.10g,%lld,%lld,%lld\n",i,o[i].hit,o[i].logT,o[i].nHF,o[i].nHM,o[i].nFM);fclose(F);} }
