// Inputs: id seed n G rho b A lambda C eta gapF gapM mode
// mode 0 sample SD, 1 SD + 1e-4, 2 raw centered; baseline H=0.
#include <cstdio>
#include <random>
#include <cmath>
#include <algorithm>
#include <cassert>
using namespace std;
struct Delta{double x,y;};
int main(){
 int id,n,G,mode; unsigned long long seed;
 double rho,b,A,l,C,eta,dF,dM;
 puts("id,arm,hit,confirm,n");
 while(scanf("%d%llu%d%d%lf%lf%lf%lf%lf%lf%lf%lf%d",&id,&seed,&n,&G,&rho,&b,&A,&l,&C,&eta,&dF,&dM,&mode)==13){
  double B=A*l;
  assert(rho!=.01 && rho>0 && rho<.1 && A*C>B*B && G<=16 && G>=2 && b+rho<1);
  for(int arm=0;arm<2;arm++){
   mt19937_64 gen(seed+arm);
   auto uniform=[&](){return (double(gen()>>12)+.5)*0x1p-52;};
   Delta move[17][17]={};
   for(int i=0;i<=G;i++)for(int j=0;j+i<=G;j++){
    int k=G-i-j;
    if(max({i,j,k})==G)continue;
    double mean=(-dF*i+dM*j)/G;
    double sd=sqrt((i*pow(-dF-mean,2)+j*pow(dM-mean,2)+k*mean*mean)/(G-1));
    double s=mode==2?1.:sd+(mode==1?.0001:0.);
    // Exact pairwise expansion of the centered group update.
    double common=arm?0.:i*j*(dF+dM);
    double gf=-(i*k*dF+common)/(G*G*s),gm=(j*k*dM+common)/(G*G*s);
    move[i][j]={eta*(A*gf+B*gm),eta*(B*gf+C*gm)};
   }
   for(int rep=0;rep<n;rep++){
    double x=log(b/(1-b-rho)),y=log(rho/(1-b-rho));
    constexpr int cap=1000000;
    int t=0,hit=cap+1,done=cap+1,streak=0;
    while(t<cap){
     double X=exp(x),Y=exp(y),h=1/(1+X+Y),f=X*h,m=Y*h;
     double q=G==2?2*(h*(f+m)+(1-arm)*f*m):-expm1(-G*log1p(X+Y))-pow(f,G)-pow(m,G);
     assert(q>0 && q<=1);
     double skip=floor(log(uniform())/log1p(-q));
     if(streak && skip>=20-streak){done=min(cap+1,t+20-streak);break;}
     if(skip>=cap-t)break;
     t+=int(skip)+1;
     if(streak)streak+=int(skip);
     int i=0,j=0;
     if(G==2){
       double z=uniform()*q;
       i=z<2*h*f || z>=2*h*(f+m);
       j=z>=2*h*f;
     }else{
       // Conditional on not all H: draw index of first non-H. Reject all F or all M.
       do{
         double z=uniform()*(-expm1(-G*log1p(X+Y)));
         int a=0;
         while(a+1<G && z>=f+m){z=(z-f-m)/h;++a;}
         i=uniform()*(f+m)<f; j=1-i;
         for(++a;a<G;a++){double v=uniform();i+=v<f;j+=v>=f && v<f+m;}
       }while(i==G||j==G);
     }
     x+=move[i][j].x;y+=move[i][j].y;
     if(exp(y)*9>=1+exp(x)){hit=min(t,hit);if(++streak==20){done=t;break;}}
     else streak=0;
    }
    printf("%d,%d,%d,%d,%d\n",id,arm,hit,done,rep);
   }
  }
  fflush(stdout);
 }
}
