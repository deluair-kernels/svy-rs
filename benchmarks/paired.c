// Benchmark-only implementation for the ordered, four-column WR panel.
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double *w, *y;
static size_t n, groups, *offset;
typedef struct { double w, wy; } Sum;
static Sum *sums;

static void load(const char *path) {
    FILE *f = fopen(path, "r");
    char line[256];
    if (!f || !fgets(line, sizeof line, f) ||
        strcmp(line, "strata,psu,finalwgt,age\n")) abort();
    size_t capacity = 16384;
    w = malloc(capacity * sizeof *w);
    y = malloc(capacity * sizeof *y);
    offset = malloc((capacity + 1) * sizeof *offset);
    unsigned long last_h = 0, last_u = 0;
    while (fgets(line, sizeof line, f)) {
        if (n == capacity) {
            capacity *= 2;
            w = realloc(w, capacity * sizeof *w);
            y = realloc(y, capacity * sizeof *y);
            offset = realloc(offset, (capacity + 1) * sizeof *offset);
        }
        if (!w || !y || !offset) abort();
        char *p;
        unsigned long h = strtoul(line, &p, 10);
        if (*p++ != ',') abort();
        unsigned long u = strtoul(p, &p, 10);
        if (*p++ != ',') abort();
        w[n] = strtod(p, &p);
        if (*p++ != ',') abort();
        y[n] = strtod(p, &p);
        if (*p != '\n' || w[n] < 0 || !isfinite(w[n]) || !isfinite(y[n])) abort();
        if (!n || h != last_h || u != last_u) {
            if (n && ((groups % 2) ? h != last_h : h <= last_h)) abort();
            offset[groups++] = n;
            last_h = h;
            last_u = u;
        }
        n++;
    }
    if (ferror(f) || !n || groups % 2) abort();
    fclose(f);
    offset[groups] = n;
    sums = calloc(groups, sizeof *sums);
    if (!sums) abort();
}

typedef struct { size_t start, end; } Job;
static void *work(void *arg) {
    Job job = *(Job *)arg;
    for (size_t g = job.start; g < job.end; g++) {
        size_t i = offset[g], end = offset[g+1];
        double a[8] = {0}, b[8] = {0};
        for (; i + 8 <= end; i += 8) {
            for (int j = 0; j < 8; j++) {
                a[j] += w[i+j];
                b[j] += w[i+j] * y[i+j];
            }
        }
        for (; i < end; i++) {
            a[0] += w[i];
            b[0] += w[i] * y[i];
        }
        Sum s = {0};
        for (int j = 0; j < 8; j++) {
            s.w += a[j];
            s.wy += b[j];
        }
        sums[g] = s;
    }
    return NULL;
}

static void estimate(int workers, double *point, double *variance) {
    pthread_t threads[64];
    Job jobs[64];
    size_t block = 2 * ((groups/2 + workers-1) / workers);
    int k = 0;
    for (size_t i = block; i < groups; i += block) {
        jobs[k] = (Job){i, i+block < groups ? i+block : groups};
        if (pthread_create(&threads[k], NULL, work, &jobs[k])) abort();
        k++;
    }
    work(&(Job){0,block});
    for (int i = 0; i < k; i++) if (pthread_join(threads[i], NULL)) abort();
    double mass = 0, total = 0, v = 0;
    for (size_t i = 0; i < groups; i++) {
        mass += sums[i].w;
        total += sums[i].wy;
    }
    double m = total / mass;
    for (size_t i = 0; i < groups; i += 2) {
        Sum a = sums[i], b = sums[i+1];
        double z = ((a.wy-b.wy) - m*(a.w-b.w)) / mass;
        v += z*z;
    }
    if (!isfinite(m) || !isfinite(v)) abort();
    *point = m;
    *variance = v;
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000. + t.tv_nsec*1e-6;
}
int main(int argc, char **argv) {
    if (argc != 4) return 1;
    int workers = atoi(argv[2]), batch = atoi(argv[3]);
    if (workers < 1 || workers > 64 || batch < 0) return 1;
    load(argv[1]);
    double m, v;
    estimate(workers, &m, &v);
    printf("{\"ms\":[");
    if (batch) for (int i = 0; i < 7; i++) {
        double start = now();
        for (int j = 0; j < batch; j++) {
            estimate(workers, &m, &v);
            __asm__ volatile("" : : "m"(m), "m"(v) : "memory");
        }
        printf("%s%.15g", i ? "," : "", (now()-start)/batch);
    }
    printf("],\"point\":[%.17g],\"covariance\":[%.17g]}\n",m,v);
    free(sums); free(offset); free(y); free(w);
}
