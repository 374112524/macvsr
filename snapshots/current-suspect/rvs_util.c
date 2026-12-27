#include "rvs_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <errno.h>
#include <pthread.h>
#include <unistd.h>

typedef struct { int start, end; rvs_row_fn fn; void *arg; } rvs_par_task;
static void *rvs_par_worker(void *vp) {
    rvs_par_task *t = (rvs_par_task *)vp;
    for (int i = t->start; i < t->end; i++) t->fn(t->arg, i);
    return NULL;
}
int rvs_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 4;
}
void rvs_parallel_rows(int nrows, int nthreads, rvs_row_fn fn, void *arg) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > nrows) nthreads = nrows;
    if (nthreads <= 1) { for (int i = 0; i < nrows; i++) fn(arg, i); return; }
    pthread_t th[64];
    rvs_par_task tasks[64];
    if (nthreads > 64) nthreads = 64;
    for (int t = 0; t < nthreads; t++) {
        tasks[t].start = (int)((long long)nrows * t / nthreads);
        tasks[t].end = (int)((long long)nrows * (t + 1) / nthreads);
        tasks[t].fn = fn; tasks[t].arg = arg;
        pthread_create(&th[t], NULL, rvs_par_worker, &tasks[t]);
    }
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
}


static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
    return p;
}

static const char *skip_string(const char *p, const char *end) {
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end) {
        if (*p == '\\') { p += 2; continue; }
        if (*p == '"') return p + 1;
        p++;
    }
    return NULL;
}

static const char *skip_value(const char *p, const char *end);

static const char *skip_object(const char *p, const char *end) {
    if (p >= end || *p != '{') return NULL;
    p++;
    for (;;) {
        p = skip_ws(p, end);
        if (p >= end) return NULL;
        if (*p == '}') return p + 1;
        p = skip_string(p, end);
        if (!p) return NULL;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return NULL;
        p++;
        p = skip_ws(p, end);
        p = skip_value(p, end);
        if (!p) return NULL;
        p = skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') return p + 1;
        return NULL;
    }
}

static const char *skip_array(const char *p, const char *end) {
    if (p >= end || *p != '[') return NULL;
    p++;
    int depth = 1;
    while (p < end && depth > 0) {
        if (*p == '"') { p = skip_string(p, end); if (!p) return NULL; continue; }
        if (*p == '[' || *p == '{') depth++;
        else if (*p == ']' || *p == '}') depth--;
        p++;
    }
    return depth == 0 ? p : NULL;
}

static const char *skip_value(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return skip_string(p, end);
    if (*p == '{') return skip_object(p, end);
    if (*p == '[') return skip_array(p, end);
    /* number / true / false / null */
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}

static int parse_string(const char **pp, const char *end, char *out, size_t outsz) {
    const char *p = skip_ws(*pp, end);
    if (p >= end || *p != '"') return 0;
    p++;
    size_t n = 0;
    while (p < end && *p != '"') {
        char c = *p++;
        if (c == '\\' && p < end) c = *p++;
        if (n + 1 < outsz) out[n++] = c;
    }
    if (p >= end) return 0;
    out[n] = 0;
    *pp = p + 1;
    return 1;
}

static int parse_int(const char **pp, const char *end, int64_t *out) {
    const char *p = skip_ws(*pp, end);
    char *ep = NULL;
    long long v = strtoll(p, &ep, 10);
    if (ep == p) return 0;
    *out = v;
    *pp = ep;
    return 1;
}

static int dtype_from_name(const char *s) {
    if (!strcmp(s, "F32")) return RVS_DT_F32;
    if (!strcmp(s, "BF16")) return RVS_DT_BF16;
    if (!strcmp(s, "F16")) return RVS_DT_F16;
    if (!strcmp(s, "I8")) return RVS_DT_I8;
    if (!strcmp(s, "U8")) return RVS_DT_U8;
    return RVS_DT_OTHER;
}

int rvs_st_open(rvs_st_file *f, const char *path, char *err, size_t err_size) {
    memset(f, 0, sizeof(*f));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (err) snprintf(err, err_size, "cannot open %s: %s", path, strerror(errno));
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        if (err) snprintf(err, err_size, "stat %s failed", path);
        close(fd);
        return 0;
    }
    size_t sz = (size_t)st.st_size;
    void *map = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) {
        if (err) snprintf(err, err_size, "mmap %s failed", path);
        return 0;
    }
    f->map = map;
    f->map_size = sz;
    if (sz < 8) {
        if (err) snprintf(err, err_size, "file too small: %s", path);
        rvs_st_close(f);
        return 0;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, map, 8);
    if (hlen > sz - 8) {
        if (err) snprintf(err, err_size, "bad header length in %s", path);
        rvs_st_close(f);
        return 0;
    }
    const char *hdr = (const char *)map + 8;
    const char *end = hdr + hlen;
    f->data_base = 8 + (size_t)hlen;
    int cap = 1024;
    f->entries = calloc((size_t)cap, sizeof(rvs_st_entry));
    const char *p = skip_ws(hdr, end);
    if (p >= end || *p != '{') { rvs_st_close(f); if (err) snprintf(err, err_size, "bad header json"); return 0; }
    p++;
    for (;;) {
        p = skip_ws(p, end);
        if (p < end && *p == '}') break;
        if (p >= end) break;
        char name[512];
        if (!parse_string(&p, end, name, sizeof(name))) { rvs_st_close(f); if (err) snprintf(err, err_size, "bad key"); return 0; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { rvs_st_close(f); if (err) snprintf(err, err_size, "bad obj"); return 0; }
        p++;
        p = skip_ws(p, end);
        if (!strcmp(name, "__metadata__")) {
            p = skip_object(p, end);
            if (!p) { rvs_st_close(f); if (err) snprintf(err, err_size, "bad metadata"); return 0; }
        } else if (p < end && *p == '{') {
            p++;
            rvs_st_entry e;
            memset(&e, 0, sizeof(e));
            int64_t off0 = 0, off1 = 0;
            for (;;) {
                p = skip_ws(p, end);
                if (p < end && *p == '}') { p++; break; }
                char field[64];
                if (!parse_string(&p, end, field, sizeof(field))) { rvs_st_close(f); return 0; }
                p = skip_ws(p, end);
                if (p >= end || *p != ':') { rvs_st_close(f); return 0; }
                p++;
                p = skip_ws(p, end);
                if (!strcmp(field, "dtype")) {
                    char dt[32];
                    if (!parse_string(&p, end, dt, sizeof(dt))) { rvs_st_close(f); return 0; }
                    e.dtype = dtype_from_name(dt);
                } else if (!strcmp(field, "shape")) {
                    if (p >= end || *p != '[') { rvs_st_close(f); return 0; }
                    p++;
                    p = skip_ws(p, end);
                    while (p < end && *p != ']') {
                        int64_t v;
                        if (!parse_int(&p, end, &v)) { rvs_st_close(f); return 0; }
                        if (e.ndim < 8) e.shape[e.ndim++] = v;
                        p = skip_ws(p, end);
                        if (p < end && *p == ',') { p++; p = skip_ws(p, end); }
                    }
                    if (p < end && *p == ']') p++;
                } else if (!strcmp(field, "data_offsets")) {
                    if (p >= end || *p != '[') { rvs_st_close(f); return 0; }
                    p++;
                    if (!parse_int(&p, end, &off0)) { rvs_st_close(f); return 0; }
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                    if (!parse_int(&p, end, &off1)) { rvs_st_close(f); return 0; }
                    p = skip_ws(p, end);
                    if (p < end && *p == ']') p++;
                } else {
                    p = skip_value(p, end);
                    if (!p) { rvs_st_close(f); return 0; }
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == '}') { p++; break; }
                rvs_st_close(f);
                return 0;
            }
            e.name = strdup(name);
            e.offset = (size_t)off0;
            e.nbytes = (size_t)(off1 - off0);
            if (f->count >= cap) {
                cap *= 2;
                f->entries = realloc(f->entries, (size_t)cap * sizeof(rvs_st_entry));
            }
            f->entries[f->count++] = e;
        } else {
            p = skip_value(p, end);
            if (!p) { rvs_st_close(f); return 0; }
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == '}') break;
    }
    return 1;
}

void rvs_st_close(rvs_st_file *f) {
    if (!f) return;
    for (int i = 0; i < f->count; i++) free(f->entries[i].name);
    free(f->entries);
    if (f->map && f->map != MAP_FAILED) munmap(f->map, f->map_size);
    memset(f, 0, sizeof(*f));
}

const rvs_st_entry *rvs_st_find(const rvs_st_file *f, const char *name) {
    for (int i = 0; i < f->count; i++)
        if (!strcmp(f->entries[i].name, name)) return &f->entries[i];
    return NULL;
}

const void *rvs_st_data(const rvs_st_file *f, const rvs_st_entry *e) {
    return (const uint8_t *)f->map + f->data_base + e->offset;
}

static const char *rvs_dtype_name(int dt) {
    switch (dt) {
    case RVS_DT_F32: return "F32";
    case RVS_DT_BF16: return "BF16";
    case RVS_DT_F16: return "F16";
    case RVS_DT_I8: return "I8";
    case RVS_DT_U8: return "U8";
    default: return "UNKNOWN";
    }
}

static int sb_reserve(char **buf, size_t *cap, size_t need) {
    if (need <= *cap) return 1;
    size_t nc = *cap ? *cap * 2 : 4096;
    while (nc < need) nc *= 2;
    char *nb = (char *)realloc(*buf, nc);
    if (!nb) return 0;
    *buf = nb; *cap = nc;
    return 1;
}

int rvs_st_write_safetensors(const char *path, const rvs_st_out_entry *entries, int count,
                             char *err, size_t err_size) {
    size_t cap = 1 << 20, len = 0;
    char *hdr = (char *)malloc(cap);
    if (!hdr) { if (err) snprintf(err, err_size, "oom"); return 0; }
    hdr[len++] = '{';
    size_t off = 0;
    for (int i = 0; i < count; i++) {
        const rvs_st_out_entry *e = &entries[i];
        char line[512];
        int n = snprintf(line, sizeof(line), "%s\"%s\":{\"dtype\":\"%s\",\"shape\":[",
                         i ? "," : "", e->name, rvs_dtype_name(e->dtype));
        if (!sb_reserve(&hdr, &cap, len + (size_t)n + 256)) { free(hdr); if (err) snprintf(err, err_size, "oom"); return 0; }
        memcpy(hdr + len, line, (size_t)n); len += (size_t)n;
        for (int d = 0; d < e->ndim; d++) {
            n = snprintf(line, sizeof(line), "%s%lld", d ? "," : "", (long long)e->shape[d]);
            if (!sb_reserve(&hdr, &cap, len + (size_t)n + 256)) { free(hdr); if (err) snprintf(err, err_size, "oom"); return 0; }
            memcpy(hdr + len, line, (size_t)n); len += (size_t)n;
        }
        n = snprintf(line, sizeof(line), "],\"data_offsets\":[%zu,%zu]}", off, off + e->nbytes);
        if (!sb_reserve(&hdr, &cap, len + (size_t)n + 256)) { free(hdr); if (err) snprintf(err, err_size, "oom"); return 0; }
        memcpy(hdr + len, line, (size_t)n); len += (size_t)n;
        off += e->nbytes;
    }
    if (!sb_reserve(&hdr, &cap, len + 2)) { free(hdr); if (err) snprintf(err, err_size, "oom"); return 0; }
    hdr[len++] = '}';
    FILE *f = fopen(path, "wb");
    if (!f) { if (err) snprintf(err, err_size, "cannot write %s", path); free(hdr); return 0; }
    static char fbuf[1 << 20];
    setvbuf(f, fbuf, _IOFBF, sizeof(fbuf));
    uint64_t hlen = (uint64_t)len;
    int ok = fwrite(&hlen, 8, 1, f) == 1 && fwrite(hdr, 1, len, f) == len;
    free(hdr);
    for (int i = 0; ok && i < count; i++) {
        if (entries[i].nbytes && fwrite(entries[i].data, 1, entries[i].nbytes, f) != entries[i].nbytes) ok = 0;
    }
    if (fclose(f) != 0) ok = 0;
    if (!ok && err) snprintf(err, err_size, "write failed: %s", path);
    return ok;
}

/* ---- persistent parallel memcpy ----
 * Weight tensors are copied out of an mmap'd safetensors file. Most of that cost is
 * minor page faults on the source, which parallelise well: 5 GB went 0.90 s -> 0.21 s
 * with 4 threads (8 threads measured the same, so 4 is enough). */
#define RVS_PCPY_THREADS 4
#define RVS_PCPY_MIN 8000000u

typedef struct {
    uint8_t *dst;
    const uint8_t *src;
    size_t bytes;
} PcopyJob;

static struct {
    pthread_t th[RVS_PCPY_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t wakeup, finished;
    PcopyJob job;
    unsigned gen;
    int ndone;
    int ready;
} pc;

static void *pcopy_worker(void *vp) {
    int idx = (int)(intptr_t)vp;
    unsigned seen = 0;
    for (;;) {
        PcopyJob j;
        pthread_mutex_lock(&pc.mu);
        while (pc.gen == seen) pthread_cond_wait(&pc.wakeup, &pc.mu);
        seen = pc.gen;
        j = pc.job;
        pthread_mutex_unlock(&pc.mu);

        size_t ch = (j.bytes + RVS_PCPY_THREADS - 1) / RVS_PCPY_THREADS;
        size_t off = (size_t)idx * ch;
        if (off < j.bytes) {
            size_t n = j.bytes - off < ch ? j.bytes - off : ch;
            memcpy(j.dst + off, j.src + off, n);
        }

        pthread_mutex_lock(&pc.mu);
        if (++pc.ndone == RVS_PCPY_THREADS) pthread_cond_signal(&pc.finished);
        pthread_mutex_unlock(&pc.mu);
    }
    return NULL;
}

static void pcopy_init_once(void) {
    pthread_mutex_init(&pc.mu, NULL);
    pthread_cond_init(&pc.wakeup, NULL);
    pthread_cond_init(&pc.finished, NULL);
    int ok = 1;
    for (int i = 0; i < RVS_PCPY_THREADS; i++) {
        if (pthread_create(&pc.th[i], NULL, pcopy_worker, (void *)(intptr_t)i) != 0) ok = 0;
    }
    pc.ready = ok;
}

void rvs_parallel_copy(void *dst, const void *src, size_t bytes) {
    if (bytes < RVS_PCPY_MIN) { memcpy(dst, src, bytes); return; }
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, pcopy_init_once);
    if (!pc.ready) { memcpy(dst, src, bytes); return; }
    pthread_mutex_lock(&pc.mu);
    pc.job.dst = (uint8_t *)dst;
    pc.job.src = (const uint8_t *)src;
    pc.job.bytes = bytes;
    pc.ndone = 0;
    pc.gen++;
    pthread_cond_broadcast(&pc.wakeup);
    while (pc.ndone < RVS_PCPY_THREADS) pthread_cond_wait(&pc.finished, &pc.mu);
    pthread_mutex_unlock(&pc.mu);
}
