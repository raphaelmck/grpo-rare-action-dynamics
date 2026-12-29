// CPU experiment, one softmax policy, readout is an identical held-out copy.
// Each parent group is drawn by eight uniforms. Enumerations never advance it.
#include <array>
#include <algorithm>
#include <cstdio>
#include <cassert>
#include <cmath>
#include <random>
using Vec=std::array<double,3>;
constexpr int N=192;
constexpr Vec p0={.92693,.06807,.005};
struct Count {int n[3]; Vec r; double mult;};
Count grid[45];
int indexOf[9][9];
void init(){
    int k=0;
    for(int f=0;f<=8;++f)for(int m=0;m<=8-f;++m){
        indexOf[f][m]=k;
        Count &c=grid[k++];
        c.n[0]=8-f-m;c.n[1]=f;c.n[2]=m;
        Vec r={0.,-1.7,.3};
        double mean=(-1.7*f+.3*m)/8,ss=0;
        c.mult=40320;
        for(int i=0;i<3;i++){
            ss+=c.n[i]*(r[i]-mean)*(r[i]-mean);
            for(int j=2;j<=c.n[i];j++)c.mult/=j;
        }
        for(int i=0;i<3;i++)
            c.r[i]=c.n[i]==8?0.:c.n[i]*(r[i]-mean)/(8*(sqrt(ss/7)+.0001));
    }
}
struct State {Vec p=p0,mu={},v={},step={};};
struct Config {bool adam; double eta,bc1,bc2; Vec ref;};
State update(const Config &cfg,const State &s,const Count &c,bool drop){
    State out=s; Vec g=c.r;
    if(drop){g[0]+=c.r[2];g[2]-=c.r[2];}
    double sum=0,norm=0;
    for(int i=0;i<3;++i){
        double w=.1*c.n[i]/8*(cfg.ref[i]/s.p[i]-1);
        g[i]+=w;sum+=w;
    }
    for(int i=0;i<3;++i){
        g[i]-=s.p[i]*sum;
        if(cfg.adam){
            out.mu[i]=.9*s.mu[i]+.1*g[i];
            out.v[i]=.999*s.v[i]+.001*g[i]*g[i];
            g[i]=out.mu[i]/cfg.bc1/(sqrt(out.v[i]/cfg.bc2)+1e-8);
        }
        out.step[i]=cfg.eta*g[i];
        out.p[i]*=exp(out.step[i]);norm+=out.p[i];
    }
    for(auto &p:out.p)p/=norm;
    return out;
}
struct Streak {
    int count=0;bool hit=false;
    void push(double l){count=l>=.1?count+1:0;hit|=count>=20;}
};
// Both signs, two arms, four prechosen slopes, family error .05 per pair.
constexpr double slopes[]={32,128,512,2048};
struct Band {
    Streak lower,upper;
    bool miss=false;
    void tick(double z,double b,double p){
        lower.push(z-b);upper.push(z+b);miss|=fabs(z-p)>b+1e-11;
    }
};
struct Point {double prob,y,h,r,dl;};
void run(bool adam,int arm,int seed){
    std::mt19937 rng(seed),sample(seed+400000);
    Config cfg={adam,adam?.005:.08,1,1,p0};
    if(arm){cfg.ref[0]+=.9*p0[1];cfg.ref[1]*=.1;}
    State s;
    double b1=1,b2=1,coef=0,ip=0,br=0,en=0,real=0,lin=0,cheap=0,design=0,part=0;
    double vY=0,vR=0,vC=0,vTot=0,vTime=0,vLin=0,range2=0,cg[4]={};
    int forks=0,draw=0;
    double si=0,sii=0,sh=0,shh=0;
    Streak truth;Band mgf,range;
    for(int t=1;t<=2400;++t){
        if(t%100==1)draw=t+std::uniform_int_distribution<int>(0,99)(sample);
        b1*=.9;b2*=.999;cfg.bc1=1-b1;cfg.bc2=1-b2;
        int f=0,m=0;
        for(int j=0;j<8;++j){
            double u=(rng()+.5)*0x1p-32;
            if(u>=1-s.p[2])m++;
            else if(u>=s.p[0])f++;
        }
        int id=indexOf[f][m];
        double powers[3][9];
        for(int i=0;i<3;++i){
            powers[i][0]=1;
            for(int j=1;j<=8;++j)powers[i][j]=powers[i][j-1]*s.p[i];
        }
        Point pts[45];double mass=0,I=0,D=0,H=0,W=0,lo=1,hi=-1;
        State next;
        for(int j=0;j<45;++j){
            const Count &c=grid[j];
            auto full=update(cfg,s,c,false);
            auto minus=c.r[2]>0?update(cfg,s,c,true):full;
            if(j==id)next=full;
            Point &o=pts[j];
            o.prob=c.mult*powers[0][c.n[0]]*powers[1][c.n[1]]*powers[2][c.n[2]];
            o.r=c.r[2];o.y=full.p[2]-minus.p[2];
            o.dl=full.p[2]-s.p[2];
            o.h=0;
            for(int i=0;i<3;++i)o.h+=s.p[2]*((i==2)-s.p[i])*(full.step[i]-minus.step[i]);
            lo=std::min(lo,o.dl);hi=std::max(hi,o.dl);
            mass+=o.prob;I+=o.prob*o.y;H+=o.prob*o.h;
            W+=o.prob*o.r;D+=o.prob*o.dl;
        }
        assert(fabs(mass-1)<2e-13);
        double pos[4]={},neg[4]={};
        for(auto o:pts){
            double d=o.dl-D,y=o.y-I,h=o.h-H,c=coef*(o.r-W);
            vY+=o.prob*y*y;vR+=o.prob*(y-h)*(y-h);
            vC+=o.prob*(y-c)*(y-c);vTot+=o.prob*d*d;
            for(int j=0;j<4;++j){
                double z=slopes[j]*d;
                pos[j]+=o.prob*std::expm1(z);
                neg[j]+=o.prob*std::expm1(-z);
            }
        }
        const auto &a=pts[id];
        en+=I;ip+=D;br+=a.dl-a.y;real+=a.y;
        cheap+=a.y-coef*(a.r-W);
        lin+=a.y-a.h+H;part+=a.y-a.h;
        if(a.r>0){coef=a.y/a.r;forks++;}
        if(t==draw){design+=100*I;part+=100*H;}
        si+=I;sii+=I*I;sh+=H;shh+=H*H;
        if(t%100==0){
            vTime+=100*sii-si*si;vLin+=100*shh-sh*sh;
            si=sii=sh=shh=0;
        }
        double width=1e9,hw=1e9;
        range2+=(hi-lo)*(hi-lo);
        for(int j=0;j<4;++j){
            cg[j]+=std::log1p(std::max({pos[j],neg[j],0.}));
            width=std::min(width,(std::log(320.)+cg[j])/slopes[j]);
            hw=std::min(hw,std::log(320.)/slopes[j]+slopes[j]*range2/8);
        }
        s=next;truth.push(s.p[2]);
        assert(fabs(real+br-(s.p[2]-p0[2]))<1e-12);
        mgf.tick(p0[2]+ip,width,s.p[2]);
        range.tick(p0[2]+ip,hw,s.p[2]);
        if(t==600||t==2400){
            printf("%d %d %d %d %d",adam,arm,seed,t,forks);
            for(double x:{en,real,cheap,lin,design,part,vY,vC,vR,vTime,vR+vLin,
                          vTot,s.p[2]-p0[2]-ip,width,hw})printf(" %.15g",x);
            printf(" %d %d %d %d %d %d %d\n",truth.hit,mgf.lower.hit,mgf.upper.hit,mgf.miss,
                   range.lower.hit,range.upper.hit,range.miss);
        }
    }
}
int main(){
    init();
    puts("adam arm seed t forks enumI natural cheap linear time partial vY vC vR vTime vPart vTot noise width hw hit lo hi bad hlo hhi hbad");
    for(bool adam:{false,true})for(int arm:{0,1})for(int j=0;j<N;++j)run(adam,arm,991010+j);
}
