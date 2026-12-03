/* Instantaneous RGB-D raster. Input geometry is projected in Python by the
 * same calibrated double-precision transform as the NumPy reference. */
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

enum { FLOOR=1, HIT=2, STATIC=4, PERSON=8 };
enum { RAW_BOX=1, HIGH_TORSO=4 };

static int compare_double(const void *a, const void *b) {
    double x=*(const double *)a, y=*(const double *)b;
    return (x>y)-(x<y);
}
static double median(double *values, size_t n) {
    qsort(values,n,sizeof(*values),compare_double);
    return .5*(values[(n-1)/2]+values[n/2]);
}

/* limits: grid x0,y0,res; camera x,y; min/max Z, maximum floor depth,
 * low/high floor and maximum vehicle height. Box: raw l,t,r,b and bounded
 * lattice row_first,row_end,col_first,col_end. Return 0 on success. */
int attue_raster_v3(int rows,int cols,int map_rows,int map_cols,int nboxes,
        const double *limits,const double *local,const double *z,
        const double *u,const double *v,const int32_t *ray_bins,const double *boxes,
        const uint8_t *person,const uint8_t *witness,const int32_t *cell_bins,const double *cell_dist,
        int8_t *grid,int8_t *semantic,uint8_t *dynamic,uint8_t *background) {
    if(rows<=0 || cols<=0 || map_rows<=0 || map_cols<=0 || nboxes < -1) return -1;
    const size_t n=(size_t)rows*cols, m=(size_t)map_rows*map_cols;
    if(n>SIZE_MAX/(3*sizeof(double))) return -1;
    const double x0=limits[0],y0=limits[1],res=limits[2],mx=limits[3],my=limits[4];
    const double zmin=limits[5],zmax=limits[6],zfloor=limits[7];
    const double low=limits[8],high=limits[9],top=limits[10];
    const double pi=3.14159265358979323846;
    uint8_t *cells=calloc(m,1);
    uint8_t *labels=calloc(n,1);
    double *torso=NULL;
    int result=-1;
    if(!cells || !labels) goto finish;
    if(nboxes>0) {
        torso=malloc(n*sizeof(*torso));
        if(!torso) goto finish;
    }
    for(int b=0;b<nboxes;b++) {
        const double *p=boxes+8*(size_t)b;
        double l=p[0],t=p[1],r=p[2],d=p[3],w=r-l,h=d-t;
        if(!(p[4]>=0 && p[4]<=p[5] && p[5]<=rows &&
             p[6]>=0 && p[6]<=p[7] && p[7]<=cols)) goto finish;
        int r0=(int)p[4],r1=(int)p[5],c0=(int)p[6],c1=(int)p[7];
        size_t nt=0;
        for(int row=r0;row<r1;row++) for(int col=c0;col<c1;col++) {
            size_t i=(size_t)row*cols+col;
            double px=u[i],py=v[i],dist=z[i];
            if(px>=l && px<=r && py>=t && py<=d) labels[i]|=RAW_BOX;
            if(px>=l+.35*w && px<l+.65*w && py>=t+.30*h && py<t+.55*h &&
                    dist>=zmin && dist<=zmax && local[i*3+2]>high) {
                double gx=floor((local[i*3]-x0)/res),gy=floor((local[i*3+1]-y0)/res);
                if(gx>=0 && gx<map_cols && gy>=0 && gy<map_rows) torso[nt++]=dist;
            }
        }
        double med_t=nt ? median(torso,nt) : -100.;
        for(int row=r0;row<r1;row++) for(int col=c0;col<c1;col++) {
            size_t i=(size_t)row*cols+col;
            double px=u[i],py=v[i],dist=z[i];
            if(px>=l+.35*w && px<l+.65*w && py>=t+.30*h && py<t+.55*h && fabs(dist-med_t)<=.15)
                labels[i]|=HIGH_TORSO;
        }
    }
    double nearest[720];
    for(int j=0;j<720;j++) nearest[j]=INFINITY;
    for(size_t i=0;i<n;i++) {
        const double dist=z[i],x=local[i*3],y=local[i*3+1],height=local[i*3+2];
        const int valid=dist>=zmin && dist<=zmax;
        const int body=height>high && height<=top;
        background[i]=nboxes>=0 && valid && body && dist<3.5 && !(labels[i]&RAW_BOX) && !person[i];
        if(!valid) continue;
        double gx=floor((x-x0)/res),gy=floor((y-y0)/res);
        if(!(gx>=0 && gx<map_cols && gy>=0 && gy<map_rows)) continue;
        size_t cell=(size_t)gy*map_cols+(size_t)gx;
        if(dist<=zfloor && height>=low && height<=high) cells[cell]|=FLOOR;
        if(person[i]) cells[cell]|=PERSON;
        if(body && !person[i]) cells[cell]|=STATIC;
        if(body || (height>high && (labels[i]&HIGH_TORSO))) {
            cells[cell]|=HIT;
            int k=ray_bins[i];
            if(k<0) {
                k=(int)((atan2(y-my,x-mx)+pi)/(pi/360.));
                if(k<0) k=0;
                if(k>719) k=719;
            }
            if(k>=720) goto finish;
            double radius=hypot(x-mx,y-my);
            if(radius<nearest[k]) nearest[k]=radius;
        }
    }
    for(size_t j=0;j<m;j++) {
        if(cell_bins[j]<0 || cell_bins[j]>=720) goto finish;
        grid[j]=(cells[j]&HIT) ? 1 :
            ((cells[j]&FLOOR) && witness[j] && cell_dist[j]<=nearest[cell_bins[j]]) ? 0 : -1;
        dynamic[j]=grid[j]==1 && (cells[j]&PERSON);
        semantic[j]=(grid[j]==1 && (nboxes<0 || (dynamic[j] && !(cells[j]&STATIC)))) ? -1 : grid[j];
    }
    result=0;
finish:
    free(torso); free(labels); free(cells);
    return result;
}
