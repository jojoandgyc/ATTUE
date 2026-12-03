/* Exact fixed-reference contact raster. Compile without fast-math/FMA.
 * This preserves the Python candidate set, SAT inequalities and source times.
 * It neither estimates motion nor changes the reference grid or clear policy. */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    double ox, oy, res, tx, ty, c, s, a, b, ac, as, support;
} Patch;

static Patch patch(double ox, double oy, double res,
                   double rx, double ry, double heading,
                   double sx, double sy, double syaw) {
    double cc=cos(syaw), ss=sin(syaw);
    Patch p;
    p.ox=ox; p.oy=oy; p.res=res;
    p.tx=cc*(rx-sx)+ss*(ry-sy);
    p.ty=-ss*(rx-sx)+cc*(ry-sy);
    p.c=cos(heading-syaw); p.s=sin(heading-syaw);
    p.a=(res/2)/res; p.b=(res/2)/res;
    p.ac=fabs(p.c); p.as=fabs(p.s); p.support=(p.ac+p.as)/2;
    return p;
}

static int evidence(const int8_t *grid, int rows, int cols,
                    const Patch *p, double x, double y) {
    const double eps=1e-10;
    double xx=(p->tx+p->c*x-p->s*y-p->ox)/p->res;
    double yy=(p->ty+p->s*x+p->c*y-p->oy)/p->res;
    if(!isfinite(xx) || !isfinite(yy)) return -1;
    double i0=floor(xx), j0=floor(yy);
    int clear=1, occupied=0;
    for(int dj=-1; dj<=1; ++dj) for(int di=-1; di<=1; ++di) {
        double i=i0+di, j=j0+dj, dx=i+.5-xx, dy=j+.5-yy;
        int overlap=(fabs(dx)<.5+p->a*p->ac+p->b*p->as-eps &&
                     fabs(dy)<.5+p->a*p->as+p->b*p->ac-eps &&
                     fabs(p->c*dx+p->s*dy)<p->a+p->support-eps &&
                     fabs(-p->s*dx+p->c*dy)<p->b+p->support-eps);
        if(!overlap) continue;
        if(i>=0 && j>=0 && i<cols && j<rows) {
            int code=grid[(size_t)j*cols+(size_t)i];
            if(code==1) occupied=1;
            if(code!=0) clear=0;
        } else clear=0;
    }
    return occupied ? 1 : clear ? 0 : -1;
}

/* geometry: source origin x,y,res; fixed world origin x,y; pose x,y,yaw. */
static int valid(int rows,int cols,int wr,int wc,const double *g) {
    if(rows<=0 || cols<=0 || wr<=0 || wc<=0 || !(g[2]>0)) return 0;
    for(int k=0;k<8;++k) if(!isfinite(g[k])) return 0;
    return (size_t)wr<=SIZE_MAX/(size_t)wc;
}

int attue_contact_observe_v1(int rows,int cols,int wr,int wc,
        const int8_t *codes,uint8_t *world,double *times,
        const double *g,double stamp) {
    if(!valid(rows,cols,wr,wc,g) || !isfinite(stamp)) return -1;
    size_t size=(size_t)wr*wc;
    uint8_t *candidate=calloc(size,1);
    if(!candidate) return -2;
    double c=cos(g[7]), s=sin(g[7]);
    /* This is exactly the original known-cell 9-neighbour candidate set,
     * including positive free observations and neighbours at map boundaries. */
    for(int r=0;r<rows;++r) for(int col=0;col<cols;++col) {
        if(codes[(size_t)r*cols+col]<0) continue;
        double x=g[0]+(col+.5)*g[2], y=g[1]+(r+.5)*g[2];
        double ci=floor((g[5]+c*x-s*y-g[3])/g[2]);
        double ri=floor((g[6]+s*x+c*y-g[4])/g[2]);
        if(!isfinite(ci) || !isfinite(ri)) continue;
        for(int dr=-1;dr<=1;++dr) for(int dc=-1;dc<=1;++dc) {
            double rr=ri+dr, cc=ci+dc;
            if(rr>=0 && cc>=0 && rr<wr && cc<wc)
                candidate[(size_t)rr*wc+(size_t)cc]=1;
        }
    }
    Patch p=patch(g[0],g[1],g[2],0,0,0,g[5],g[6],g[7]);
    for(size_t index=0;index<size;++index) {
        if(!candidate[index]) continue;
        int r=(int)(index/(size_t)wc), col=(int)(index%(size_t)wc);
        double x=g[3]+(col+.5)*g[2], y=g[4]+(r+.5)*g[2];
        int code=evidence(codes,rows,cols,&p,x,y);
        if(code==0) { world[index]=0; times[index]=NAN; }
        else if(code==1) {
            if(world[index]==0) times[index]=stamp;
            world[index]=1;
        }
    }
    free(candidate);
    return 0;
}

int attue_contact_output_v1(int rows,int cols,int wr,int wc,
        const int8_t *codes,const uint8_t *world,const double *g,uint8_t *output) {
    if(!valid(rows,cols,wr,wc,g)) return -1;
    double c=cos(g[7]), s=sin(g[7]);
    Patch p=patch(g[3],g[4],g[2],g[5],g[6],g[7],0,0,0);
    for(int r=0;r<rows;++r) for(int col=0;col<cols;++col) {
        size_t index=(size_t)r*cols+col;
        int code=codes[index];
        output[index]=(code==1);
        if(code!=-1) continue;
        double x=g[0]+(col+.5)*g[2], y=g[1]+(r+.5)*g[2];
        double ci=floor((g[5]+c*x-s*y-g[3])/g[2]);
        double ri=floor((g[6]+s*x+c*y-g[4])/g[2]);
        if(!(ri>=-1 && ci>=-1 && ri<=wr && ci<=wc)) continue;
        int nearby=0;
        for(int dr=-1;dr<=1;++dr) for(int dc=-1;dc<=1;++dc) {
            double rr=ri+dr, cc=ci+dc;
            if(rr>=0 && cc>=0 && rr<wr && cc<wc && world[(size_t)rr*wc+(size_t)cc])
                nearby=1;
        }
        if(nearby && evidence((const int8_t *)world,wr,wc,&p,x,y)==1)
            output[index]=1;
    }
    return 0;
}
