// Same replicate partition, validation and ordered reduction as Rust.
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static size_t n;
static double *data, means[80];
static int block;
static double mean(const double *w) {
    double s[8]={0}, t[8]={0};
    size_t i=0;
    for (;i+8<=n;i+=8) {
        for (int j=0;j<8;j++) {
            s[j]+=w[i+j];
            t[j]+=w[i+j]*data[i+j];
        }
    }
    for (;i<n;i++) {
        s[0]+=w[i]; t[0]+=w[i]*data[i];
    }
    double a=0,b=0;
    for(int j=0;j<8;j++) {
        a+=s[j]; b+=t[j];
    }
    if(!(a>0) || !isfinite(a) || !isfinite(b/a)) abort();
    return b/a;
}
static void *worker(void *arg) {
    int start=*(int*)arg;
    for(int i=start;i<start+block && i<80;i++) means[i]=mean(data+(i+2)*n);
    return NULL;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000.+t.tv_nsec*1e-6;
}
int main(int argc,char **argv) {
    if(argc!=3) return 1;
    FILE *f=fopen(argv[1],"rb");
    if(!f || fseek(f,0,SEEK_END)) return 2;
    n=ftell(f)/(82*sizeof(double));
    rewind(f);
    data=malloc(n*82*sizeof(double));
    if(!data || fread(data,sizeof(double),82*n,f)!=82*n) return 3;
    fclose(f);
    int threads=atoi(argv[2]);
    if(threads<1 || threads>80) return 4;
    block=(80+threads-1)/threads;
    printf("{\"ms\":[");
    for(int run=0;run<13;run++) {
        double start=now(); for(size_t i=0;i<n;i++) if(data[n+i]<0) abort(); double m=mean(data+n);
        pthread_t jobs[80];
        int ids[80], k=0;
        for(int i=0;i<80;i+=block) {
            ids[k]=i;
            if(pthread_create(&jobs[k],NULL,worker,&ids[k])) abort();
            k++;
        }
        for(int i=0;i<k;i++) if(pthread_join(jobs[i],NULL)) abort();
        double var=0;
        for(int j=0;j<80;j++) {double d=means[j]-m;var+=d*d;}
        var*=4./80;
        double elapsed=now()-start;
        if(run>=2) printf("%s%.12g",run==2?"":",",elapsed);
        if(run==12) printf("],\"checksum\":[%.17g,%.17g]}\n",m,var);
    }
    free(data);
}
