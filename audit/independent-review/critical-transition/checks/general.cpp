// Reviewer's event-chain simulator for any group size G and rewards. All mixed count types enumerated at every event.
// args: G b A C gapF gapM eps rho delta eta L pstar lone(0/1) seed paths dump. lone=1 zeroes the update on every mixed
// group with two or more non-H draws (it still costs one group of time).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include <atomic>
struct Rng{uint64_t s[4];static uint64_t mix(uint64_t&z){z+=0x9E3779B97F4A7C15ull;uint64_t x=z;x=(x^(x>>30))*0xBF58476D1CE4E5B9ull;x=(x^(x>>27))*0x94D049BB133111EBull;return x^(x>>31);}
 Rng(uint64_t a,uint64_t p){uint64_t z=a;z=mix(z)^(p*0xA0761D6478BD642Full);for(auto&q:s)q=mix(z);} static uint64_t rl(uint64_t x,int k){return(x<<k)|(x>>(64-k));}
 double u(){uint64_t r=rl(s[0]+s[3],23)+s[0],t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rl(s[3],45);return((r>>11)+.5)*0x1p-53;}};
struct Ty{int h,f,m;double c,dU,dV;};
int main(int c,char**v){int G=atoi(v[1]);double b=atof(v[2]),A=atof(v[3]),C=atof(v[4]),gF=atof(v[5]),gM=atof(v[6]),eps=atof(v[7]),rho=atof(v[8]),de=atof(v[9]),eta=atof(v[10]),L=atof(v[11]),ps=atof(v[12]);int lone=atoi(v[13]);uint64_t seed=strtoull(v[14],0,10);int N=atoi(v[15]);
 double B=A*(1+de),h0=1-b-rho,x0=log(b/h0),y0=log(rho/h0);std::vector<Ty>T;
 for(int f=0;f<=G;f++)for(int m=0;f+m<=G;m++){int h=G-f-m;if(h==G||f==G||m==G)continue;double mu=(gM*m-gF*f)/G,va=(h*mu*mu+f*(gF+mu)*(gF+mu)+m*(gM-mu)*(gM-mu))/(G-1),sd=sqrt(va)+eps;
  double lc=lgamma(G+1)-lgamma(h+1)-lgamma(f+1)-lgamma(m+1);Ty t{h,f,m,exp(lc),eta*A*f/G*(gF+mu)/sd,eta*C*m/G*(gM-mu)/sd};if(lone&&f+m>1)t.dU=t.dV=0;T.push_back(t);}
 struct Out{int hit;double lt;long long lf,lm,mx;};std::vector<Out>o(N);std::atomic<int>nx{0};std::vector<std::thread>th;double Le=L-log(eta);
 for(int k=0;k<10;k++)th.emplace_back([&]{std::vector<double>p(T.size());for(int i;(i=nx++)<N;){Rng g(seed,i);double U=0,V=0,ln=-1e300;long long lf=0,lm=0,mx=0;Out R;
  for(;;){double x=x0-U+B/C*V,y=y0-B/A*U+V,M=fmax(0,fmax(x,y)),w=exp(-M)/(exp(-M)+exp(x-M)+exp(y-M)),z=exp(-M)+exp(x-M)+exp(y-M),f=exp(x-M)/z,m=exp(y-M)/z;
   if(m>=ps){R={1,log1p(exp(ln+log(eta))),lf,lm,mx};if(ln+log(eta)>30)R.lt=ln+log(eta);break;}
   double ph[33],pf[33],pm[33];ph[0]=pf[0]=pm[0]=1;for(int j=1;j<=G;j++){ph[j]=ph[j-1]*w;pf[j]=pf[j-1]*f;pm[j]=pm[j-1]*m;}
   double q=0;for(size_t j=0;j<T.size();j++)q+=p[j]=T[j].c*ph[T[j].h]*pf[T[j].f]*pm[T[j].m];
   double E=-log(g.u()),lw; if(q>1e-12){double W=floor(E/-log1p(-fmin(q,1-1e-16)))+1;lw=log(W);}else lw=log(E)-log(q);
   ln=ln>lw?ln+log1p(exp(lw-ln)):lw+log1p(exp(ln-lw)); if(ln>Le+log1p(-exp(-L))){R={0,INFINITY,lf,lm,mx};break;}
   double r=g.u()*q;size_t j=0;while(j+1<T.size()&&r>=p[j])r-=p[j++];U+=T[j].dU;V+=T[j].dV;if(T[j].f+T[j].m>1)mx++;else if(T[j].f)lf++;else lm++;}
  o[i]=R;}});for(auto&t:th)t.join();
 long k=0;double a=0,d=0,e=0;for(auto&q:o){k+=q.hit;a+=q.lf;d+=q.lm;e+=q.mx;}double P=double(k)/N;
 printf("G %d b %g A %g C %g gaps %g/%g rho %g delta %.9g eta %.9g L %.8g lone %d seed %llu paths %d hits %ld frac %.5f se %.5f loneF %.1f loneM %.1f multi %.1f\n",G,b,A,C,gF,gM,rho,de,eta,L,lone,(unsigned long long)seed,N,k,P,sqrt(P*(1-P)/N),a/N,d/N,e/N);
 if(c>16){FILE*F=fopen(v[16],"w");for(auto&q:o)fprintf(F,"%d %.8g\n",q.hit,q.lt);fclose(F);} }
