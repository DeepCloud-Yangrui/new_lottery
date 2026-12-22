// Rolling implementation of F001..F032. All rows refer to the prefix before t.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>
#include <numeric>
using namespace std;
struct Gap {
 int last=-1,n=0,sum=0,sq=0,counts[3000]={};
 void add(int t){
    if(last>=0){int g=t-last-1; n++; sum+=g; sq+=g*g; counts[g]++;}
    last=t;
 }
};
struct Pair { int v[35][35]={};
 void update(const int *b,int sign){
    for(int i=0;i<5;i++) for(int j=0;j<5;j++) if(i!=j)v[b[i]][b[j]]+=sign;
 }
};
struct Triples {
 int c[35][35][35]={},hist[35][201]={},peak[35]={};
 void update(const int *b,int sign){
    for(int i=0;i<3;i++) for(int j=i+1;j<4;j++) for(int k=j+1;k<5;k++){
       int &h=c[b[i]][b[j]][b[k]];
       for(int z:{b[i],b[j],b[k]}){
          if(h)hist[z][h]--;
          if(h+sign)hist[z][h+sign]++;
          peak[z]=max(peak[z],h+sign);
          while(peak[z] && !hist[z][peak[z]])peak[z]--;
       }
       h+=sign;
    }
 }
};
uint64_t near5(int *v,int i,const int *tie){
 int best[5]={},score[5]={};
 for(int j=0;j<35;j++)if(j!=i){
   int s=36*(v[j]+1)-tie[j];
   if(s<=score[4])continue;
   int k=4;
   while(k && s>score[k-1]){score[k]=score[k-1];best[k]=best[k-1];k--;}
   score[k]=s;best[k]=j;
 }
 uint64_t r=0;
 for(int j:best)r|=1ULL<<j;
 return r;
}
extern "C" int screen(const int (*a)[5],const int (*tie)[35],double (*out)[32],double (*raw)[32][35],int n){
 if(n<1 || n>800)return 1;
 vector<Gap> gaps(35);
 vector<Triples> tri(1);
 vector<array<int,35>> prefix(2061+n);
 vector<array<int,35>> x(2060+n);
 Pair all,tail,fifty,prev;
 int transition[35][35]={};
 double ew[35]={},decay=exp2(-.1),norm=0;
 const double p=1./7,p2=10./595,p3=10./6545;
 const double s2=sqrt(200*p2*(1-p2)),s3=sqrt(200*p3*(1-p3));
 for(int t=0;t<2060+n;t++){
    prefix[t+1]=prefix[t];
    for(int i:a[t]){prefix[t+1][i]++;x[t][i]=1;}
 }
 for(int t=1;t<=2059+n;t++){
    for(int i:a[t-1])gaps[i].add(t-1);
    norm=norm*decay+1;
    for(int i=0;i<35;i++)ew[i]=ew[i]*decay+x[t-1][i];
    if(t<2060)continue;
    int row=t-2060;
    for(int l=row?t-1:t-200;l<t;l++){
       if(row){
         all.update(a[l-200],-1);tail.update(a[l-100],-1);fifty.update(a[l-50],-1);
         prev.update(a[l-200],-1);tri[0].update(a[l-200],-1);
         for(int j:a[l-201])for(int k:a[l-200])transition[j][k]--;
       }
       all.update(a[l],1);tri[0].update(a[l],1);
       if(l>=t-100)tail.update(a[l],1);
       if(l>=t-50)fifty.update(a[l],1);
       if(row)prev.update(a[l-50],1);
       else if(l<t-50)prev.update(a[l],1);
       for(int j:a[l-1])for(int k:a[l])transition[j][k]++;
    }
    double f[32][35];
    for(int i=0;i<35;i++){
       auto cnt=[&](int w,int s=0){return prefix[t-s][i]-prefix[t-s-w][i];};
       auto freq=[&](int w,int s=0){return cnt(w,s)/double(w);};
       int k=0;auto add=[&](double v){f[k++][i]=v;};
       for(int w:{5,10,20,50,100,t})add(freq(w));
       add(freq(5)-freq(50));add((freq(100)-p)/sqrt(p*(1-p)/100));
       add(freq(10)-freq(10,10));add(freq(30)-freq(30,30));add(freq(20)-freq(100));
       add(ew[i]/norm);add(freq(10)-2*freq(10,10)+freq(10,20));add(freq(20)-freq(t));
       const Gap& g=gaps[i]; if(!g.n)return 2;
       int d=t-1-g.last,less=0,q=0,acc=0;
       for(int j=0;j<d;j++)less+=g.counts[j];
       while((acc+g.counts[q])*10<9*g.n){acc+=g.counts[q];q++;}
       double mu=double(g.sum)/g.n,sd=sqrt(double(g.sq*g.n-g.sum*g.sum))/g.n;
       add(d);add(mu);add(d/(1+mu));add(sd);add((less+.5*g.counts[d])/g.n);add(q);
       int sq=0,tot=cnt(100);double entropy=0;
       for(int j=0;j<100;j+=10){int h=cnt(10,j);sq+=h*h;if(h){double r=double(h)/tot;entropy-=r*log(r);}}
       add(sqrt(10*sq-tot*tot)/100);add(sd/(1+mu));
       int b=20*cnt(5),c=5*cnt(20),e=cnt(100);
       add(-sqrt(3*(b*b+c*c+e*e)-(b+c+e)*(b+c+e))/300);add(entropy/log(10.));
       int lo=50,hi=0;
       for(int j=0;j<200;j+=50){int h=cnt(50,j);lo=min(lo,h);hi=max(hi,h);}
       add(-(hi-lo)/50.);
       int last=0,mx=0,diff=0;double strength=0,trans=0;
       for(int j:a[t-1]){
          last+=all.v[i][j];
          int den=prefix[t-1][j]-prefix[t-201][j];
          trans+=den?transition[j][i]/double(den):p;
       }
       for(int j=0;j<35;j++){
          int h=all.v[i][j],dv=2*tail.v[i][j]-h;
          mx=max(mx,h);diff+=dv*dv;strength+=max(0.,h-200*p2);
       }
       add(last/(200.*(5-x[t-1][i])));add((mx-200*p2)/s2);add(-sqrt(diff/34.)/100);
       add((tri[0].peak[i]-200*p3)/s3);add(strength/s2);
       int joint=__builtin_popcountll(near5(fifty.v[i],i,tie[row])&near5(prev.v[i],i,tie[row]));
       add(1-joint/double(10-joint));add(trans/5);
       if(k!=32)return 3;
    }
    for(int j=0;j<32;j++){
       double v[35];int ord[35];
       for(int i=0;i<35;i++){
          v[i]=nearbyint(f[j][i]*1e11);
          if(raw)raw[row][j][i]=v[i]/1e11;
          ord[i]=i;
       }
       sort(ord,ord+35,[&](int i,int k){return v[i]<v[k];});
       int ss=0,num=0;
       for(int i=0;i<35;){
          int k=i+1;while(k<35 && v[ord[k]]==v[ord[i]])k++;
          int rank=i+k-35;
          ss+=rank*rank*(k-i);
          for(;i<k;i++)num+=rank*x[t][ord[i]];
       }
       out[row][j]=ss?num/sqrt(ss*30./7):0;
    }
 }
 return 0;
}
