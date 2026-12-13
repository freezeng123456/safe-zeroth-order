// Enclose the policy on each candidate pilot norm, radial error, axial coordinate and profile.
// clang++ -std=c++17 -O3 -ffp-contract=off -pthread check.cpp -o check
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <thread>
#include <vector>
#include <string>
using namespace std;
constexpr double eps=0x1p-44;
inline double dn(double x){return x-eps;}
inline double up(double x){return x+eps;}
inline double sq(double x){return x*x;}
inline double pos(double x){return max(0.,x);}
struct I{
    double l,h;
    I():l(0),h(0){}
    I(double x):l(dn(x)),h(up(x)){}
    I(double a,double b):l(a),h(b){}
    double radius()const{return max(abs(l),abs(h));}
};
I operator+(I a,I b){return {dn(a.l+b.l),up(a.h+b.h)};}
I operator-(I a,I b){return {dn(a.l-b.h),up(a.h-b.l)};}
I operator*(I a,I b){
    double s=a.l*b.l,t=a.l*b.h,u=a.h*b.l,v=a.h*b.h;
    return {dn(min(min(s,t),min(u,v))),up(max(max(s,t),max(u,v)))};
}
I operator/(I a,I b){
    assert(b.l>.00001);
    return a*I(dn(1/b.h),up(1/b.l));
}
I Sqr(I a){
    double y=pos(max(a.l,-a.h));
    return {dn(y*y),up(sq(a.radius()))};
}
I root(I x){assert(x.l>0);return {dn(sqrt(x.l)),up(sqrt(x.h))};}
I positive(I a){return {pos(a.l),pos(a.h)};}
I clip(I a){return {clamp(a.l,0.,1.),clamp(a.h,0.,1.)};}
I hull(I a,I b){return {min(a.l,b.l),max(a.h,b.h)};}
I cap(I a,I b){return {min(a.l,b.l),min(a.h,b.h)};}
// Convex interpolation preserves tight upper and lower bounds.
I mix(I a,I b,I f){
    double l=(b.l>a.l?f.l:f.h),h=(b.h>a.h?f.h:f.l);
    return {dn(dn((1.-l)*a.l)+dn(l*b.l))-eps,up(up((1.-h)*a.h)+up(h*b.h))+eps};
}
struct Cell{I r,mass; double tail[5];};
struct Axis{I y,mass;};
struct Pair{I f,b;};
vector<Cell> bin;
vector<Axis> axisgrid;
I table[6][21];
double rare;
const I C(3.123), E=I(.233)+I(1.)/6., B(.541), S(.96), g(.09);
const double W[5]={0.,.004,.012,.035,.06};
void load(int n,int nz){
    ifstream dat("mass"+to_string(n)+".dat"),axs("axis"+to_string(nz)+".dat"),act("policy.tsv");
    int n1,nw,n2;
    dat>>n1>>nw>>rare;
    assert(n1==n&&nw==5);
    bin.resize(n);
    for(auto &b:bin){dat>>b.r.l>>b.r.h>>b.mass.l>>b.mass.h;
        for(double &z:b.tail)dat>>z;}
    axs>>n2;axisgrid.resize(n2);
    for(auto &z:axisgrid)axs>>z.y.l>>z.y.h>>z.mass.l>>z.mass.h;
    for(int i=0;i<6;i++)for(auto &a:table[i]){
        int u;act>>u;assert(i<3?(u>=0&&u<=1000):abs(u)<=490);
        a=i<3?I(u)/1000.:I(u)/5000.;
    }
    assert(dat&&axs&&act);
}
I interpol(int i,int j,I T){
    // Equal to the first ramp on the left and second ramp on the right.
    I u=clip((T-.63)/.07),v=clip((T-.70)/.07);
    I ans=mix(table[i][j],table[i+1][j],u);
    if(T.h<.70-eps)return ans;
    I rhs=mix(table[i+1][j],table[i+2][j],v);
    return T.l>.70+eps?rhs:hull(ans,rhs);
}
// slope of (t-B)_+^2 between t and a, increasing in each argument.
I sec(double x,double y){
    I lo=I(min(x,y))-B,hi=I(max(x,y))-B;
    if(hi.h<=0)return 0.;
    if(lo.l>=0)return lo+hi;
    if(lo.h>=0 || hi.l<0 || hi.l-lo.h<.004)
        return {0.,up(2*pos(hi.h))};
    return Sqr(hi)/(hi-lo);
}
I gap(I t){return t*.5-(I(.233)*.5+I(1.)/24.)-1.5*Sqr(positive(t-B));}
I gaprange(I a){
    I g0=hull(gap(a.l),gap(a.h));
    I v=B+I(1.)/6.;
    return (a.l<=v.h&&a.h>=v.l)?hull(g0,gap(v)):g0;
}
I J(I q){return 2.*Sqr(1.-C/4.)*q*(1.-q)/(1.+3.*q);}
struct Envelope{
    I T,L,Z,d,h,k,j,az,bz,ar,br,lb,ub,l2;
    Pair tab[21];
    void init(I m,I de,I e){
        d=de;Z=I(0.,(Sqr(e)-Sqr(d)).h);
        L=I(root(Sqr(m)-Z).l,m.h);
        T=L+d;T.l=max(T.l,(m-e).l);T.h=min(T.h,(m+e).h);
        assert(T.h<.95&&T.l>.42);
        h=S*T; k=1.+3.*Sqr(T); j=1.+3.*Sqr(L);
        // sA=T+az, sB=CT/k−bz. Endpoint deviations from ideal A and B lengths.
        az=T*positive((2.199-k)/k);
        bz=T*positive((C-1.5*k)/k);
        ar=d+az;
        br=d+T*cap(.5,(C-k)/k);
        I db=C*d*(1.-3.*T*L)/(j*k);
        lb=db+T*(k-C)/k+az;
        ub=db-bz;
        l2=Z*Sqr(C/j);
        I D=(Sqr(S)+Sqr(g))*.5, a0=h+I(.233)*.5+I(1.)/24.;
        I G=gaprange(h);
        for(int t=0;t<=20;t++){
            I F=clip(interpol(0,t,T)),b=interpol(3,t,T);
            I s=cap(.95,mix(T+az,cap(T*1.5,C*T/k),F));
            I r=s/S;
            I H=t==0?I(.525):a0+((I(t)-6.)/10.)*G;
            I K=I(max(.525-eps,H.l),max(.525+eps,H.h))-.003541;
            I R=1.-root(1.+.5*r*(r*D-K));
            I guard=r*g;
            I low=guard-R,high=guard+R;
            I safe=cap(high,I(max(b.l,low.l),max(b.h,low.h)));
            tab[t]={F,safe};
        }
    }
    Pair at(double w)const{
        w=clamp(w,0.,20.);
        int t=min(19,int(w)); I x=clip(I(w)-double(t));
        return {mix(tab[t].f,tab[t+1].f,x),mix(tab[t].b,tab[t+1].b,x)};
    }
    double risk(Pair p,I z,I q,I jl,I jh)const{
        I f=clip(p.f), b=p.b, v=z*b;
        I da=mix(ar,br,f),db=mix(lb,ub,f);
        I t=Sqr(L)+L*da;
        I ha=.5*(Z+Sqr(da))+1.5*Sqr(positive(E-(t+v)))-v;
        I hb=.5*(l2+j*Sqr(db))-(C-3.*t)*v+1.5*Sqr(v)-1.5*Sqr(positive(B-(t+v)));
        I add=.5*Sqr(b);
        return up(add.h+max((mix(ha,hb,I(q.l,q.l))-jl).h,(mix(ha,hb,I(q.h,q.h))-jh).h));
    }
    double integrate(const vector<Axis>& grid,I q,I jl,I jh)const{
        I G=gaprange(h); assert(G.l>.04);
        double sum=0;
        for(const Axis &ax:grid){
            I z=ax.y,t=S*L+g*z;assert(t.l>.386);
            I slope=I(sec(t.l,h.l).l,sec(t.h,h.h).h);
            I A=.5-1.5*slope;
            I num=(1.+q*A)*(g*z-S*d)-(1.-q)*1.5*Sqr(positive(E-t))+I(-.000886,.000886);
            I w=10.*(q+num/G)+5.;
            double a=clamp(w.l,0.,20.),b=clamp(w.h,0.,20.);
            double val=max(risk(at(a),z,q,jl,jh),risk(at(b),z,q,jl,jh));
            for(int i=int(a)+1;i<b;i++)val=max(val,risk(tab[i],z,q,jl,jh));
            sum=up(sum+up(val*(val>0?ax.mass.h:ax.mass.l)));
        }
        return sum;
    }
};
int main(int argc,char** argv){
    assert(argc>=8);
    int n=stoi(argv[1]),nz=stoi(argv[2]),nd=stoi(argv[3]),nq=stoi(argv[4]),threads=stoi(argv[5]),begin=stoi(argv[6]),end=stoi(argv[7]);
    load(n,nz);
    vector<vector<double>> sums(n,vector<double>(nq));
    atomic<int> idx(0);
    auto work=[&](){
        while(true){
            int im=idx.fetch_add(1);
            if(im>=n)return;
            Cell c=bin[im];
            vector<Axis> grid=axisgrid;
            for(Axis &a:grid)a.y=a.y*root(1.-Sqr(c.r));
            vector<double> last(nq,-10.);
            for(int iw=0;iw<5;iw++){
                I e=I(.005198)+W[iw];
                int nn=iw==0?nd:max(4,nd/2);
                vector<double> high(nq,-10.);
                for(int id=0;id<nn;id++){
                    I d=e*(2.*(I(double(id),double(id+1))/I(nn))-1.);
                    Envelope env;env.init(c.r,d,e);
                    for(int iq=begin;iq<end;iq++){
                        I q=clip(I(double(iq),double(iq+1))/I(nq));
                        double val=env.integrate(grid,q,J(q.l),J(q.h));
                        high[iq]=max(high[iq],val);
                    }
                }
                for(int iq=begin;iq<end;iq++){
                    double v=max(high[iq],last[iq]);
                    if(iw==0)sums[im][iq]=v;
                    else sums[im][iq]=up(sums[im][iq]+up(up(v-last[iq])*c.tail[iw-1]));
                    last[iq]=v;
                }
            }
        }
    };
    vector<thread> jobs;
    for(int t=0;t<threads;t++)jobs.emplace_back(work);
    for(auto &job:jobs)job.join();
    double best=-1.;
    for(int i=begin;i<end;i++){
        double total=up(.8*rare);
        for(int m=0;m<n;m++){
            double v=up(sums[m][i]+up(.8*bin[m].tail[4]));
            total=up(total+up(v*(v>0.?bin[m].mass.h:bin[m].mass.l)));
        }
        I q=clip(I(double(i),double(i+1))/I(nq));
        double score=up(total-(q*(I(65.)/256.-.253746)).l);
        best=max(best,score);
        cout<<i<<" "<<setprecision(14)<<score<<" "<<up(score+65./256.)<<"\n";
    }
    cerr<<"max excess "<<setprecision(12)<<best<<" over bins "<<begin<<" to "<<end-1<<endl;
}

