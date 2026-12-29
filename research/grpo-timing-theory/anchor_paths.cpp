// Matched three-logit SGD. Every seed supplies the same groups of uniforms
// across treatments until each arm's confirmation or the common cap.
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <algorithm>
using Vec=std::array<double,3>;
constexpr int G=8,N=1024;
Vec reward[9][9];
void setup(){
    for(int f=0;f<=G;++f) for(int m=0;m<=G-f;++m){
        Vec n={double(G-f-m),double(f),double(m)}, r={0,-1.7,.3};
        double mu=(-1.7*f+.3*m)/G,s=0;
        for(int i=0;i<3;++i) s+=n[i]*(r[i]-mu)*(r[i]-mu);
        for(int i=0;i<3;++i) reward[f][m][i]=n[i]*(r[i]-mu)/G/(sqrt(s/(G-1))+.0001);
    }
}
struct Arm {char label; double k,s; bool omit;};
constexpr Arm arms[]={{'A',.1,1,false},{'B',.1,.1,false},{'C',.01,1,false},
                      {'D',0,1,false},{'O',.1,1,true}};
struct Result {double T,E; bool hit;};
Result run(double b,double rho,Arm arm,double eta,int seed){
    const int budget=int(1600/eta+.5),early=int(40/eta+.5);
    std::mt19937 rng(381210+seed);
    Vec q={1-b*arm.s-rho,b*arm.s,rho},initial={1-b-rho,b,rho},p=initial,z={};
    int streak=0,t=0;
    double E=0;
    while(t<budget && streak<20){
        int f=0,m=0;
        for(int l=0;l<G;++l){
            double a=(rng()+.5)*0x1p-32;
            if(a>=1-p[2]) ++m; else if(a>=p[0]) ++f;
        }
        if(t<early) E+=eta*G*p[2];
        Vec n={double(G-f-m),double(f),double(m)},g=reward[f][m];
        double sum=0;
        for(int i=0;i<3;++i) if(n[i] && !(arm.omit && i==1)){
            double d=arm.k*n[i]/G*(q[i]/p[i]-1);
            g[i]+=d; sum+=d;
        }
        double norm=0;
        for(int i=0;i<3;++i){
            z[i]+=eta*(g[i]-sum*p[i]);
            p[i]=initial[i]*exp(z[i]); norm+=p[i];
        }
        for(auto &a:p) a/=norm;
        streak=p[2]>=.1?streak+1:0; ++t;
    }
    return {eta*t,E,streak==20};
}
int main(){
    setup();
    puts("b rho eta arm hit mean_capped_t median_capped_t mean_early_exposure mean_paired_t_minus_A se paired_E_A_minus_arm se");
    for(auto [b,rho]:{std::pair{.06807,.005},std::pair{.02314,.005},std::pair{.02314,.00503}}){
        for(double eta:{.2,.05}){
            std::array<Result,N> A;
            for(auto arm:arms){
                double t=0,e=0,d=0,d2=0,x=0,x2=0;
                int hits=0;
                std::array<double,N> times;
                for(int j=0;j<N;++j){
                    auto a=run(b,rho,arm,eta,j);
                    if(arm.label=='A') A[j]=a;
                    hits+=a.hit; t+=a.T; e+=a.E; times[j]=a.T;
                    double dt=a.T-A[j].T,de=A[j].E-a.E;
                    d+=dt; d2+=dt*dt; x+=de; x2+=de*de;
                }
                std::sort(times.begin(),times.end());
                auto se=[](double a,double b){return sqrt((b-a*a/N)/N/(N-1));};
                printf("%.5f %.5f %g %c %d %.4f %.4f %.5f %.4f %.4f %.6f %.6f\n",
                    b,rho,eta,arm.label,hits,t/N,(times[N/2-1]+times[N/2])/2,e/N,d/N,se(d,d2),x/N,se(x,x2));
            }
        }
    }
}
