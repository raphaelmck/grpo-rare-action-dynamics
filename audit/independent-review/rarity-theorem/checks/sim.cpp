// Independent sampled-GRPO simulator. One prompt, K actions, G draws, Gram update of contrasts.
// args: K G lam|-1(tabular) kappa eta rho b reps budget seed noise normalize level streak rewards(K)
// lam used only when K==3 with A=C=2. Output: median,mean first hit; median confirm; #hits (eta units).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
int main(int c,char**v){
 int i=1;int K=atoi(v[i++]),G=atoi(v[i++]);double lam=atof(v[i++]),kap=atof(v[i++]),eta=atof(v[i++]),rho=atof(v[i++]),b=atof(v[i++]);
 int reps=atoi(v[i++]);double budget=atof(v[i++]);unsigned long seed=atol(v[i++]);double noise=atof(v[i++]);int norm=atoi(v[i++]);double level=atof(v[i++]);int need=atoi(v[i++]);
 std::vector<double> r(K);for(auto&x:r)x=atof(v[i++]);
 std::vector<std::vector<double>> S(K-1,std::vector<double>(K-1,1));for(int j=0;j<K-1;j++)S[j][j]=2;if(lam>-1&&K==3)S[0][1]=S[1][0]=2*lam;
 std::vector<double> first,conf;long hits=0,cf=0;
 for(int rep=0;rep<reps;rep++){
  std::mt19937_64 g(seed*1000003UL+rep);std::uniform_real_distribution<double>U(0,1);std::normal_distribution<double>Z;
  std::vector<double>y(K-1),p(K),q(K);q[0]=1-b-rho;for(int j=1;j<K-1;j++)q[j]=b/(K-2);q[K-1]=rho;for(int j=0;j<K-1;j++)y[j]=log(q[j+1]/q[0]);
  double t=0,t1=-1,t2=-1;int run=0;
  while(t<budget){
   double s=1;for(double x:y)s+=exp(x);p[0]=1/s;double rest=0;for(int j=0;j<K-1;j++){p[j+1]=exp(y[j])/s;rest+=p[j+1];}
   if(p[K-1]>=level){if(t1<0)t1=t;}
   std::vector<int>a(G);double skip=0;
   if(kap==0){ // wait for the first group that is not all H
     double lg=G*log1p(-rest);double w=lg>-1e-300?1e300:floor(log(U(g))/lg);if(w<0)w=0;skip=w;
     if(p[K-1]>=level&&run+skip>=need){t2=t+need-run;break;} run=p[K-1]>=level?run+(int)skip:0;
     t+=skip;if(t>=budget)break;
     double u=U(g)*(-expm1(lg)),acc=0;int j=0;double hp=1;for(;j<G-1;j++){acc+=hp*rest;if(u<acc)break;hp*=p[0];}
     for(int k=0;k<j;k++)a[k]=0;
     double z=U(g)*rest;int e=1;while(e<K-1&&z>=p[e]){z-=p[e];e++;}a[j]=e;
     for(int k=j+1;k<G;k++){z=U(g);e=0;while(e<K-1&&z>=p[e]){z-=p[e];e++;}a[k]=e;}
   }else for(int k=0;k<G;k++){double z=U(g);int e=0;while(e<K-1&&z>=p[e]){z-=p[e];e++;}a[k]=e;}
   std::vector<double>R(G);double mu=0;for(int k=0;k<G;k++){R[k]=r[a[k]]+(noise?noise*Z(g):0);mu+=R[k]/G;}
   double ss=0;for(double&x:R){x-=mu;ss+=x*x;}double sd=sqrt(ss/(G-1));if(norm)for(double&x:R)x=sd>1e-13?x/(sd+1e-4):0;else for(double&x:R)x*=double(G)/(G-1);
   std::vector<double>d(K,0.);double tot=0;for(int k=0;k<G;k++){double e=(R[k]+(kap?kap*(q[a[k]]/p[a[k]]-1):0))/G;d[a[k]]+=e;tot+=e;}
   for(int j=0;j<K;j++)d[j]-=p[j]*tot;
   for(int j=0;j<K-1;j++)for(int k=0;k<K-1;k++)y[j]+=eta*S[j][k]*d[k+1];
   t+=1;s=1;for(double x:y)s+=exp(x);double m=exp(y[K-2])/s;
   if(m>=level){if(t1<0)t1=t;run++;if(run>=need){t2=t;break;}}else run=0;
  }
  if(t1>=0)hits++;if(t2>=0)cf++;first.push_back(t1<0?1e300:t1*eta);conf.push_back(t2<0?1e300:t2*eta);
 }
 auto mean=[&](std::vector<double>&x){double s=0;for(double z:x)s+=z;return s/x.size();};double mf=mean(first);
 std::sort(first.begin(),first.end());std::sort(conf.begin(),conf.end());int n=reps;
 printf("%.6g %.6g %.6g %.6g %.6g %ld %ld\n",first[n/2],mf,conf[n/2],first[n/20],first[n-1-n/20],hits,cf);
}
