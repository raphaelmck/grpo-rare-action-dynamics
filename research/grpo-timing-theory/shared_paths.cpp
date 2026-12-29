// Random prompt, 8 iid draws, sampled k3, shared competitor direction.
// A=2, lambda=.5, residual miss kernel diagonal 1.5, off-diagonal 1.5*c.
#include <cmath>
#include <array>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cassert>
using V=std::array<double,3>;
constexpr int N=512;
V rew[9][9];
void setup(){
    for(int f=0;f<=8;f++)for(int m=0;m<=8-f;m++){
        V n={double(8-f-m),double(f),double(m)},r={0,-1.7,.3};
        double mu=(-1.7*f+.3*m)/8,s=0;
        for(int i=0;i<3;i++)s+=n[i]*(r[i]-mu)*(r[i]-mu);
        for(int i=0;i<3;i++)rew[f][m][i]=n[i]*(r[i]-mu)/8/(sqrt(s/7)+.0001);
    }
}
struct Task { double b,rho,c; bool hetero; };
struct Arm { double s1,s2; bool omit; };
struct Obs { double time,exposure; bool hit; };
Obs run(Task t,Arm a,double eta,int seed){
    std::mt19937 rng(seed);
    double k=.1,X=0,w[2]={},expo=0;
    V p[2],base[2],ref[2];
    for(int j=0;j<2;j++){
        double b=(t.hetero && j==1) ? t.rho*(.02314/.00503) : t.b;
        double m=t.rho*(t.hetero?(j==0?1.3:.7):1.);
        base[j]=p[j]={1-b-m,b,m};
        double q=b*(j?a.s2:a.s1);
        ref[j]={1-q-m,q,m};
    }
    int n=0,streak=0;
    int cap=int(8/(eta*t.rho)+.5),early=int(.1/(eta*t.rho)+.5);
    while(n<cap && streak<20){
        int j=rng()>>31;
        if(n<early)expo+=8*eta*p[j][2];
        int f=0,m=0;
        for(int l=0;l<8;l++){
            double u=(rng()+.5)*0x1p-32;
            if(u>=1-p[j][2])++m;
            else if(u>=p[j][0])++f;
        }
        V count={double(8-f-m),double(f),double(m)};
        V g=rew[f][m];
        double sum=0;
        for(int i=0;i<3;i++)if(count[i] && !(a.omit&&i==1)){
            double d=k*count[i]/8*(ref[j][i]/p[j][i]-1);
            g[i]+=d;sum+=d;
        }
        for(int i=0;i<3;i++)g[i]-=p[j][i]*sum;
        X+=eta*(2*g[1]+g[2]);
        double mean=0;
        for(int i=0;i<2;i++){
            w[i]+=eta*1.5*(j==i?1:t.c)*g[2];
            double h=base[i][0],f=base[i][1]*exp(X),m=base[i][2]*exp(.5*X+w[i]);
            double norm=h+f+m;
            assert(norm>0 && std::isfinite(norm));
            p[i]={h/norm,f/norm,m/norm};
            mean+=.5*p[i][2];
        }
        ++n;streak=mean>=.1?streak+1:0;
    }
    return {n*eta*t.rho,expo,streak==20};
}
int main(){
    setup();
    puts("b rho c het eta scale1 scale2 omit hit median mean se exposure before_0.95_scaled_time");
    for(Task t:{Task{.06807,.005,1,false},Task{.02314,.00503,1,false},
                Task{.02314,.00503,0,false},Task{.06807,.005,.5,true}}){
        for(double eta:{.2,.05,.0125}){
            for(Arm a:{Arm{1,1,false},Arm{.1,.1,false},Arm{1,.1,false},Arm{1,1,true}}){
                if(!t.hetero&&a.s1!=a.s2)continue;
                std::array<double,N> ts;
                double mu=0,q=0,exp=0;int hits=0,early=0;
                for(int j=0;j<N;++j){
                    auto obs=run(t,a,eta,853123+j);
                    ts[j]=obs.time;mu+=obs.time;q+=obs.time*obs.time;
                    exp+=obs.exposure;hits+=obs.hit;early+=obs.hit&&obs.time<=.95;
                }
                std::sort(ts.begin(),ts.end());
                printf("%.5f %.5f %.2f %d %.4f %.1f %.1f %d %d %.6f %.6f %.6f %.6f %d\n",
                       t.b,t.rho,t.c,t.hetero,eta,a.s1,a.s2,a.omit,hits,
                       (ts[N/2-1]+ts[N/2])/2,mu/N,sqrt((q-mu*mu/N)/N/(N-1)),exp/N,early);
            }
        }
    }
}
