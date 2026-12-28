#include <pgm/pgm_index_dynamic.hpp>
#include <random>
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <cassert>
using namespace std;
using U=uint64_t;
using P=pgm::PGMIndex<U,64,4>;
using D=pgm::DynamicPGMIndex<U,U,P>;
using C=chrono::steady_clock;
constexpr int N=32768,L=512;
struct Window {
 U shift;
 vector<pair<U,U>> exceptions;
 U at(U i) const {
 auto it=lower_bound(exceptions.begin(),exceptions.end(),make_pair(i,U(0)));
 return it!=exceptions.end() && it->first==i?it->second:shift;
 }
};
void put(ostream& f,U x){f.write((char*)&x,8);}
U get(istream& f){U x; f.read((char*)&x,8);assert(f);return x;}
int main(int argc,char** argv){
 U seed=stoull(argv[1]);
 mt19937_64 rng(seed);
 vector<U>b(N),target(N);
 for(int i=0;i<N;i++) b[i]=256*(i+1)+rng()%32;
 for(int w=0;w<8;w++){
 U shift=30+rng()%40;
 for(int i=w*L;i<(w+1)*L;i++)target[i]=b[i]+shift+(rng()%10?0:1+rng()%50);
 }
 for(int m=0;m<5;m++){
 D d;
 for(U x:b)d.insert_or_assign(x,x);
 vector<U>keys=b,truth=b;
 P pg(keys);
 vector<Window>wins;
 for(int w=0;w<8;w++){
 int a=w*L;
 copy_n(target.begin()+a,L,truth.begin()+a);
 auto start=C::now();
 if(m<2){
 for(int i=a;i<a+L;i++){
 if(m==0){d.erase(keys[i]);d.insert_or_assign(target[i],target[i]);}
 keys[i]=target[i];
 }
 if(m==1)pg=P(keys);
 }else{
 U shift=0;
 if(m==3)shift=target[a]-b[a];
 if(m==4){
 for(int i=a;i<a+L;i++)shift+=target[i]-b[i];
 shift=(shift+L/2)/L;
 }
 Window h{shift,{}};
 for(int i=a;i<a+L;i++)if(target[i]-b[i]!=shift)h.exceptions.emplace_back(i,target[i]-b[i]);
 wins.push_back(move(h));
 }
 double update=chrono::duration<double,milli>(C::now()-start).count();
 ofstream f(argv[2],ios::binary);
 put(f,m);put(f,N);put(f,wins.size());
 for(auto k:keys)put(f,k);
 for(auto&h:wins){put(f,h.shift);put(f,h.exceptions.size());for(auto [i,v]:h.exceptions){put(f,i);put(f,v);}}
 auto bytes=f.tellp();f.close();
 ifstream in(argv[2],ios::binary);
 assert(get(in)==U(m));assert(get(in)==N);
 vector<Window>decoded(get(in));
 vector<U>r(N);
 for(auto&k:r)k=get(in);
 for(auto&h:decoded){h.shift=get(in);U n=get(in);while(n--){U i=get(in);h.exceptions.emplace_back(i,get(in));}}
 for(int i=0;i<N;i++)assert(r[i]+(i/L<int(decoded.size())?decoded[i/L].at(i):0)==truth[i]);
 auto has=[&](U q){
 if(m==0)return d.find(q)!=d.end();
 U k=m==1?q:(q/256)*256;
 auto pos=pg.search(k);
 auto it=lower_bound(keys.begin()+pos.lo,keys.begin()+pos.hi,k);
 if(it==keys.end())return false;
 int i=it-keys.begin();
 return *it+(i/L<int(wins.size())?wins[i/L].at(i):0)==q;
 };
 size_t errors=0;
 start=C::now();
 for(int i=0;i<N;i++){
 errors+=!has(truth[i]);errors+=has(truth[i]+1);errors+=has(b[i])!=(truth[i]==b[i]);
 }
 double query=chrono::duration<double,milli>(C::now()-start).count();
 cout<<seed<<","<<m<<","<<w<<","<<bytes<<","<<update<<","<<query<<","<<3*N<<","<<errors<<endl;
 }
 }
}
