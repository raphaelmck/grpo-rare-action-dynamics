// Independent paths, one tabular prompt. Compile as C++17.
#include <cmath>
#include <cstdio>
#include <random>
#include <array>
#include <algorithm>
using Vec=std::array<double,3>;
constexpr int N=1024, G=8;
constexpr double b=.06807;
Vec table[9][9];
void init(){
    for(int f=0;f<=G;++f) for(int m=0;m<=G-f;++m){
        Vec n={double(G-f-m),double(f),double(m)}, r={0,-1.7,.3};
        double mu=(-1.7*f+.3*m)/G,s=0;
        for(int i=0;i<3;++i) s+=n[i]*(r[i]-mu)*(r[i]-mu);
        for(int i=0;i<3;++i) table[f][m][i]=n[i]*(r[i]-mu)/G/(sqrt(s/(G-1))+.0001);
    }
}
void test(double rho,double k,int mode,double eta,int budget){
    int hits=0,discovery=0;
    double exposure=0,observed=0;
    std::array<int,N> times;
    for(int j=0;j<N;++j){
        std::mt19937 rng(830000+j);
        Vec q={1-b-rho,b,rho},p=q,z={},u={},v={};
        double c1=1,c2=1;
        int streak=0,t=0;
        bool found=false;
        while(t<budget && streak<20){
            int f=0,m=0;
            for(int l=0;l<G;++l){
                double a=(rng()+.5)*0x1p-32;
                if(a<p[2]) ++m;
                else if(a<p[2]+p[1]) ++f;
            }
            if(t<600){exposure+=G*p[2]; observed+=m;}
            found |= m>0 && m<G;
            Vec n={double(G-f-m),double(f),double(m)},g=table[f][m];
            double sum=0;
            for(int i=0;i<3;++i) if(n[i]){
                double d=k*n[i]/G*(mode==1?log(q[i]/p[i]):q[i]/p[i]-1);
                g[i]+=d; sum+=d;
            }
            c1*=.9; c2*=.999;
            double norm=0;
            for(int i=0;i<3;++i){
                g[i]-=sum*p[i];
                if(mode>=2){
                    u[i]=.9*u[i]+.1*g[i]; v[i]=.999*v[i]+.001*g[i]*g[i];
                    g[i]=u[i]/(1-c1)/(sqrt(v[i]/(1-c2))+(mode==2?1e-8:1e-4));
                }
                z[i]+=eta*g[i]; p[i]=q[i]*exp(z[i]); norm+=p[i];
            }
            for(auto &a:p) a/=norm;
            streak=p[2]>=.1?streak+1:0; ++t;
        }
        discovery+=found;
        hits+=streak==20;
        times[j]=streak==20?t:budget+1;
    }
    std::sort(times.begin(),times.end());
    printf("%g %g %d %g %d %d %d %d %d %d %.5f %.5f\n",rho,k,mode,eta,budget,discovery,hits,times[N/4],times[N/2],times[3*N/4],exposure/N,observed/N);
}
int main(){
    init();
    puts("rho k mode eta budget discovered hits q25 q50 q75 exposure600_stopped count600_stopped");
    for(double r:{.005,.0025,.00125}) for(double k:{0.,.001,.01,.1}) test(r,k,0,.2,6000);
    for(int mode:{1,2,3}) for(double k:{0.,.001,.01,.1}) test(.005,k,mode,mode==1?.2:.015,2400);
}
