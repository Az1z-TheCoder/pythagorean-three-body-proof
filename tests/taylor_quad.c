// Fast NON-rigorous quad-precision Taylor integrator for the planar three-body problem (Pythagorean data),
// used for exploration and for the figure only; no part of the proof depends on it.
// Build: gcc -O2 -o taylor_quad taylor_quad.c -lquadmath -lm
// Usage: ./taylor_quad T tol [perturbation index dt_out]   (dt_out <= 0: one line per step)
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <quadmath.h>
typedef __float128 R;
#define NB 3
#define P 28            /* Taylor order */
static const R mass[NB] = {3.0Q, 4.0Q, 5.0Q};
/* state coefficients: x[b][k], y[b][k], vx[b][k], vy[b][k] */
static R X[NB][P+2], Y[NB][P+2], VX[NB][P+2], VY[NB][P+2];
static R DX[3][P+2], DY[3][P+2], S[3][P+2], U[3][P+2], FX[3][P+2], FY[3][P+2];
static const int PI_[3] = {0,0,1}, PJ_[3] = {1,2,2};

static void taylor(const R *st) {
  for (int b=0;b<NB;b++){ X[b][0]=st[4*b]; Y[b][0]=st[4*b+1]; VX[b][0]=st[4*b+2]; VY[b][0]=st[4*b+3]; }
  for (int k=0;k<=P;k++){
    for (int p=0;p<3;p++){
      int i=PI_[p], j=PJ_[p];
      DX[p][k]=X[j][k]-X[i][k]; DY[p][k]=Y[j][k]-Y[i][k];
      R s=0; for(int a=0;a<=k;a++) s+=DX[p][a]*DX[p][k-a]+DY[p][a]*DY[p][k-a];
      S[p][k]=s;
      if(k==0){ U[p][0]=1.0Q/(S[p][0]*sqrtq(S[p][0])); }
      else { R acc=0; for(int a=1;a<=k;a++) acc+=(-1.5Q*a-(k-a))*S[p][a]*U[p][k-a]; U[p][k]=acc/(k*S[p][0]); }
      R fx=0,fy=0; for(int a=0;a<=k;a++){ fx+=DX[p][a]*U[p][k-a]; fy+=DY[p][a]*U[p][k-a]; }
      FX[p][k]=fx; FY[p][k]=fy;
    }
    R ax[NB]={0,0,0}, ay[NB]={0,0,0};
    for(int p=0;p<3;p++){ int i=PI_[p], j=PJ_[p];
      ax[i]+=mass[j]*FX[p][k]; ay[i]+=mass[j]*FY[p][k];
      ax[j]-=mass[i]*FX[p][k]; ay[j]-=mass[i]*FY[p][k]; }
    for(int b=0;b<NB;b++){
      X[b][k+1]=VX[b][k]/(k+1); Y[b][k+1]=VY[b][k]/(k+1);
      VX[b][k+1]=ax[b]/(k+1); VY[b][k+1]=ay[b]/(k+1);
    }
  }
}
static R stepsize(R tol){
  R h=1e30Q;
  for(int k=P-1;k<=P;k++){
    R m=0;
    for(int b=0;b<NB;b++){ R v;
      v=fabsq(X[b][k]); if(v>m)m=v; v=fabsq(Y[b][k]); if(v>m)m=v;
      v=fabsq(VX[b][k]); if(v>m)m=v; v=fabsq(VY[b][k]); if(v>m)m=v; }
    if(m>0){ R hh=powq(tol/m,1.0Q/k); if(hh<h)h=hh; }
  }
  return 0.7Q*h;
}
static void eval(R h, R *st){
  for(int b=0;b<NB;b++){
    R x=0,y=0,vx=0,vy=0;
    for(int k=P;k>=0;k--){ x=x*h+X[b][k]; y=y*h+Y[b][k]; vx=vx*h+VX[b][k]; vy=vy*h+VY[b][k]; }
    st[4*b]=x; st[4*b+1]=y; st[4*b+2]=vx; st[4*b+3]=vy;
  }
}
static R energy(const R*st){
  R T=0,V=0;
  for(int b=0;b<NB;b++) T+=0.5Q*mass[b]*(st[4*b+2]*st[4*b+2]+st[4*b+3]*st[4*b+3]);
  for(int p=0;p<3;p++){ int i=PI_[p],j=PJ_[p]; R dx=st[4*j]-st[4*i], dy=st[4*j+1]-st[4*i+1]; V-=mass[i]*mass[j]/sqrtq(dx*dx+dy*dy); }
  return T+V;
}
int main(int argc,char**argv){
  R tend = argc>1? strtoflt128(argv[1],NULL):70.0Q;
  R tol  = argc>2? strtoflt128(argv[2],NULL):1e-33Q;
  R pert = argc>3? strtoflt128(argv[3],NULL):0.0Q;   /* perturb x1 */
  int pidx = argc>4? atoi(argv[4]):0;
  R dtout = argc>5? strtoflt128(argv[5],NULL):0.5Q;
  R st[12]={1,3,0,0, -2,-1,0,0, 1,-1,0,0};
  st[pidx]+=pert;
  R t=0, tnext=0; long nsteps=0;
  R dmin[3]={1e30Q,1e30Q,1e30Q}, tmin[3]={0,0,0};
  R hmin=1e30Q;
  char buf[64];
  while(t<tend){
    taylor(st);
    R h=stepsize(tol);
    if(t+h>tend) h=tend-t;
    if(h<hmin) hmin=h;
    /* output at multiples of dtout inside this step */
    while(dtout>0 && tnext<=t+h && tnext<=tend){
      R s2[12]; eval(tnext-t,s2);
      printf("T %.6f", (double)tnext);
      for(int i=0;i<12;i++){ quadmath_snprintf(buf,sizeof buf,"%.28Qe",s2[i]); printf(" %s",buf); }
      printf(" E %.3e\n",(double)(energy(s2)+769.0Q/60.0Q));
      tnext+=dtout;
    }
    /* track pair distance minima using sub-sampling of the step */
    for(int q=0;q<=8;q++){
      R s2[12]; eval(h*q/8,s2);
      for(int p=0;p<3;p++){ int i=PI_[p],j=PJ_[p]; R dx=s2[4*j]-s2[4*i], dy=s2[4*j+1]-s2[4*i+1]; R d=sqrtq(dx*dx+dy*dy);
        if(d<dmin[p]){dmin[p]=d; tmin[p]=t+h*q/8;} }
    }
    eval(h,st); t+=h; nsteps++;
    if(dtout<=0){ printf("T %.12f", (double)t); for(int i=0;i<12;i++){ quadmath_snprintf(buf,sizeof buf,"%.20Qe",st[i]); printf(" %s",buf);} printf(" E 0\n"); }
  }
  fprintf(stderr,"steps %ld hmin %.3e\n",nsteps,(double)hmin);
  for(int p=0;p<3;p++) fprintf(stderr,"pair %d-%d dmin %.6e at t=%.6f\n",PI_[p]+1,PJ_[p]+1,(double)dmin[p],(double)tmin[p]);
  printf("FINAL");
  for(int i=0;i<12;i++){ quadmath_snprintf(buf,sizeof buf,"%.30Qe",st[i]); printf(" %s",buf); }
  printf("\n");
  return 0;
}
