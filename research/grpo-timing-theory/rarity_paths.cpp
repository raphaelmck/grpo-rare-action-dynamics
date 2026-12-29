// CPU only. Compile with c++ -std=c++17 -O3 -pthread.
// stdin: cell index, rho, lambda, kappa, eta, mode, budget, n, stream
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#include <cassert>
using I=long long;
constexpr double b=.06807;
struct Reward {double f,m;};
Reward r[9][9];
void init(){
    for(int f=0;f<=8;++f) for(int m=0;m<=8-f;++m){
        if(f==8||m==8||m+f==0) continue;
        double mean=(.3*m-1.7*f)/8,df=-1.7-mean,dm=.3-mean;
        double sd=std::sqrt(((8-f-m)*mean*mean+f*df*df+m*dm*dm)/7);
        r[f][m]={f*df/(8*(sd+.0001)),m*dm/(8*(sd+.0001))};
    }
}
struct Cell {int id; double rho,l,k,eta; int mode; I budget; int reps,stream;};
struct Job {Cell c; int rep;};
struct Result {I first,t; bool event;};
struct Draw {
    std::mt19937_64 gen;
    double u(){return (double(gen()>>12)+.5)*0x1p-52;}
};
Result path(Job job){
    auto c=job.c;
    Draw rng{std::mt19937_64(2622120000ULL+10000ULL*c.stream+job.rep)};
    const double m0=c.rho, h0=1-b-m0;
    double x=std::log(b/h0),y=std::log(m0/h0),f=b,m=m0,h=h0;
    double u[3]={},v[3]={},w[3]={},b1=1.,b2=1.;
    int streak=0; I first=0,t=0;
    while(t<c.budget && streak<20){
        int nf=0,nm=0;
        if(c.mode==0 && c.k==0){
            // Exact geometric number of idle all-H groups, then first non-H
            // position conditional on success in a group. Track the full streak.
            double q=f+m;
            double wait=std::floor(std::log(rng.u())/(8*std::log1p(-q)));
            I idle=std::min<I>(I(std::min(wait,double(c.budget))),c.budget-t);
            if(streak && idle>=20-streak) return {first,t+20-streak,true};
            if(streak) streak+=int(idle);
            t+=idle;
            if(t==c.budget) break;
            double z=rng.u()*(-std::expm1(8*std::log1p(-q)));
            int j=0;
            while(j<7 && z>=q){z=(z-q)/h; ++j;}
            if(rng.u()*q<m) nm++; else nf++;
            for(++j;j<8;++j){double a=rng.u(); nm+=a<m; nf+=a>=m&&a<q;}
        }else if(c.mode==0){
            // Read a single uniform against bins h^j*(1-h), j=0,...,7.
            double z=rng.u(),q=f+m,h2=h*h,h4=h2*h2;
            if(z>=h4*h4){
                z=1-z;
                int j=0;
                while(j<7 && z>=q){z=(z-q)/h;++j;}
                if(rng.u()*q<m) nm++; else nf++;
                for(++j;j<8;++j){double a=rng.u(); nm+=a<m; nf+=a>=m&&a<q;}
            }
        }else{
            // Same eight uniforms at each step in matched optimizer arms.
            for(int j=0;j<8;++j){double a=rng.u(); nm+=a<m; nf+=a>=m&&a<f+m;}
        }
        auto g=r[nf][nm];
        if(c.k){
            double df=nf?(c.k/8)*nf*(b/f-1):0,dm=nm?(c.k/8)*nm*(m0/m-1):0;
            double sum=df+dm+(c.k/8)*(8-nf-nm)*(h0/h-1);
            g.f+=df-f*sum; g.m+=dm-m*sum;
        }
        if(c.mode<2){
            x+=2*c.eta*(g.f+c.l*g.m);
            y+=2*c.eta*(c.l*g.f+g.m);
            double a=std::exp(x),d=std::exp(y);
            h=1/(1+a+d); f=a*h; m=d*h;
        }else{
            // Three free logits, trainable offsets from fixed log p0.
            double grad[]={-g.f-g.m,g.f,g.m};
            if(b1>1e-18) b1*=.9; if(b2>1e-18) b2*=.999;
            double corr=c.eta/(1-b1),inv=1/(1-b2);
            for(int j=0;j<3;++j){
                u[j]=.9*u[j]+.1*grad[j];
                v[j]=.999*v[j]+.001*grad[j]*grad[j];
                w[j]=(1-c.eta*(c.mode==3?.01:0.))*w[j]+corr*u[j]/(std::sqrt(v[j]*inv)+1e-8);
            }
            double a=b*std::exp(w[1]-w[0]),d=m0*std::exp(w[2]-w[0]);
            double norm=1/(h0+a+d);
            h=h0*norm;f=a*norm;m=d*norm;
        }
        ++t;
        if(!(m>0 && f>0 && h>0 && m<=1)){std::fprintf(stderr,"bad state %d %d\n",c.id,job.rep);std::abort();}
        if(m>=.1){if(!first) first=t; ++streak;} else streak=0;
    }
    return {first,t,streak==20};
}
int main(int argc,char**argv){
    init(); Cell c; std::vector<Job> jobs;
    while(std::scanf("%d %lf %lf %lf %lf %d %lld %d %d",&c.id,&c.rho,&c.l,&c.k,&c.eta,&c.mode,&c.budget,&c.reps,&c.stream)==9)
        for(int i=0;i<c.reps;++i) jobs.push_back({c,i});
    std::vector<Result> results(jobs.size());
    std::atomic<size_t> cursor{0};
    std::vector<std::thread> pool;
    for(int i=0;i<(argc>1?std::atoi(argv[1]):6);++i) pool.emplace_back([&]{
        while(true){auto j=cursor.fetch_add(1); if(j>=jobs.size())break; results[j]=path(jobs[j]);}
    });
    for(auto& th:pool) th.join();
    for(size_t j=0;j<jobs.size();++j){
        auto a=results[j]; std::printf("%d %d %lld %lld %d\n",jobs[j].c.id,jobs[j].rep,a.first,a.t,a.event);
    }
}
