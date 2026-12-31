#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef _Float16 half;
/*
 * The same fully connected ReLU network, computed in eight ways that differ only
 * in the number format and in how the products are added:
 *   0 double                     4 half, 8 lanes, fused
 *   1 single, 8 lanes, fused     5 half, 32 lanes, fused
 *   2 half, one by one           6 half, products added in pairs (a tree)
 *   3 half, one by one, fused    7 half numbers, sums kept in single
 * Lanes: every 8th (or 32nd) product goes to the same running sum, as in a vector
 * unit; the running sums are added in pairs at the end. Fused: product and sum
 * are rounded once. The bias is added last.
 *
 * Usage: ways NET READINGS OUT     (binary files written by check.py)
 */
#define SUM(T,NAME,FMA) \
static T NAME(const T*w,const T*x,int n,int lanes,int fused){ \
  T s[32]; for(int l=0;l<lanes;l++) s[l]=0; \
  int i=0; \
  for(;i+lanes<=n;i+=lanes) for(int l=0;l<lanes;l++){ \
    if(fused) s[l]=FMA(w[i+l],x[i+l],s[l]); else { T p=w[i+l]*x[i+l]; s[l]=s[l]+p; } } \
  for(;i<n;i++){ int l=i%lanes; if(fused) s[l]=FMA(w[i],x[i],s[l]); else { T p=w[i]*x[i]; s[l]=s[l]+p; } } \
  for(int k=lanes;k>1;k/=2) for(int l=0;l<k/2;l++) s[l]=s[2*l]+s[2*l+1]; \
  return s[0]; }
SUM(half,dot16,__builtin_fmaf16)
SUM(float,dot32,__builtin_fmaf)
SUM(double,dot64,__builtin_fma)
static half tree16(const half*w,const half*x,int n){
  half p[2048]; for(int i=0;i<n;i++) p[i]=w[i]*x[i];
  while(n>1){ int m=n/2; for(int i=0;i<m;i++) p[i]=p[2*i]+p[2*i+1]; if(n&1) p[m++]=p[n-1]; n=m; }
  return p[0]; }
typedef struct{int r,c;float*w,*b;half*wh,*bh;double*wd,*bd;}Layer;
static Layer L[16];static int nl;
static void*need(size_t n){void*p=malloc(n);if(!p)exit(2);return p;}
static void rd(void*p,size_t s,size_t n,FILE*f){if(fread(p,s,n,f)!=n){fprintf(stderr,"short file\n");exit(3);}}
int main(int argc,char**argv){
  /* ways net.bin windows.bin out.bin : windows are doubles, out holds one alarm margin per window and way */
  FILE*f=fopen(argv[1],"rb");int h[1];rd(h,4,1,f);nl=h[0];
  for(int k=0;k<nl;k++){int d[2];rd(d,4,2,f);Layer*a=&L[k];a->r=d[0];a->c=d[1];size_t n=(size_t)d[0]*d[1];
    a->w=need(n*4);a->b=need(d[0]*4);rd(a->w,4,n,f);rd(a->b,4,d[0],f);
    a->wh=need(n*2);a->bh=need(d[0]*2);a->wd=need(n*8);a->bd=need(d[0]*8);
    for(size_t i=0;i<n;i++){a->wh[i]=(half)a->w[i];a->wd[i]=a->w[i];}
    for(int i=0;i<d[0];i++){a->bh[i]=(half)a->b[i];a->bd[i]=a->b[i];}}
  fclose(f);
  f=fopen(argv[2],"rb");int d[2];rd(d,4,2,f);int nw=d[0],nx=d[1];double*X=need(sizeof(double)*nw*nx);rd(X,8,(size_t)nw*nx,f);fclose(f);
  FILE*o=fopen(argv[3],"wb");
  static double hd[2][2048];static float hs[2][2048];static half hh[2][2048];
  for(int q=0;q<nw;q++){const double*x=X+(size_t)q*nx;double m[8];
    /* 0 double */
    for(int i=0;i<nx;i++)hd[0][i]=x[i];
    for(int k=0;k<nl;k++){for(int i=0;i<L[k].r;i++){double v=dot64(L[k].wd+(size_t)i*L[k].c,hd[k&1],L[k].c,8,1)+L[k].bd[i];hd[~k&1][i]=(k<nl-1&&v<0)?0:v;}}
    m[0]=hd[nl&1][1]-hd[nl&1][0];
    /* 1 single, 8 lanes, fused */
    for(int i=0;i<nx;i++)hs[0][i]=(float)x[i];
    for(int k=0;k<nl;k++){for(int i=0;i<L[k].r;i++){float v=dot32(L[k].w+(size_t)i*L[k].c,hs[k&1],L[k].c,8,1)+L[k].b[i];hs[~k&1][i]=(k<nl-1&&v<0)?0:v;}}
    m[1]=(double)hs[nl&1][1]-hs[nl&1][0];
    /* 2..5 half: one by one; one by one fused; 8 lanes fused; 32 lanes fused */
    static const int la[4]={1,1,8,32},fu[4]={0,1,1,1};
    for(int z=0;z<5;z++){for(int i=0;i<nx;i++)hh[0][i]=(half)x[i];
      for(int k=0;k<nl;k++){for(int i=0;i<L[k].r;i++){const half*wr=L[k].wh+(size_t)i*L[k].c;half v=z<4?dot16(wr,hh[k&1],L[k].c,la[z],fu[z]):tree16(wr,hh[k&1],L[k].c);v=v+L[k].bh[i];hh[~k&1][i]=(k<nl-1&&v<0)?0:v;}}
      m[2+z]=(double)hh[nl&1][1]-(double)hh[nl&1][0];}
    /* 6 half numbers, sums kept in single */
    for(int i=0;i<nx;i++)hs[0][i]=(float)(half)x[i];
    for(int k=0;k<nl;k++){static float wr[2048];for(int i=0;i<L[k].r;i++){for(int j=0;j<L[k].c;j++)wr[j]=(float)L[k].wh[(size_t)i*L[k].c+j];
        float v=dot32(wr,hs[k&1],L[k].c,8,1)+(float)L[k].bh[i];v=(float)(half)v;hs[~k&1][i]=(k<nl-1&&v<0)?0:v;}}
    m[7]=(double)hs[nl&1][1]-hs[nl&1][0];
    fwrite(m,8,8,o);}
  fclose(o);return 0;}
