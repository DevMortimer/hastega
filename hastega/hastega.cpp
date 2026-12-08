// Native zero-fork C++17 engine for text dataset preparation and tokenization.
// Components: Parquet string decoder, tokenizer.json loader with SIMD BPE encoder, Best-Fit Decreasing packer; C++17 and pthreads only.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pthread.h>
#include <queue>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
namespace {
inline uint16_t rd_le16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t rd_le32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t rd_le64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline void wr_le64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }
int64_t parse_pos_i64(const char* s, const char** endp = nullptr) {
    while (*s == ' ' || *s == '\t') ++s;
    if (*s < '0' || *s > '9') { if (endp) *endp = s; return -1; }
    int64_t v = 0;
    while (*s >= '0' && *s <= '9') { if (v < (INT64_MAX - 9) / 10) v = v * 10 + (*s - '0'); ++s; }
    if (endp) *endp = s;
    return v;
}
#ifdef __linux__
bool read_sys_file(const char* p, char* b, size_t cap) {
    int fd = ::open(p, O_RDONLY); if (fd < 0) return false;
    ssize_t n = ::read(fd, b, cap - 1); ::close(fd);
    if (n <= 0) return false; b[n] = '\0'; return true;
}
void chk_cg_v2(const std::string& d, int& best) {
    char b[128]; if (!read_sys_file((d + "/cpu.max").c_str(), b, sizeof(b))) return;
    const char* e = nullptr; int64_t q = parse_pos_i64(b, &e), p = parse_pos_i64(e);
    if (q > 0 && p > 0) { int l = static_cast<int>(std::max<int64_t>(1, q / p)); if (best <= 0 || l < best) best = l; }
}
void chk_cg_v1(const std::string& d, int& best) {
    char qb[64], pb[64];
    if (!read_sys_file((d + "/cpu.cfs_quota_us").c_str(), qb, sizeof(qb)) || !read_sys_file((d + "/cpu.cfs_period_us").c_str(), pb, sizeof(pb))) return;
    int64_t q = parse_pos_i64(qb), p = parse_pos_i64(pb);
    if (q > 0 && p > 0) { int l = static_cast<int>(std::max<int64_t>(1, q / p)); if (best <= 0 || l < best) best = l; }
}
int cgroup_cpu_quota() {
    int best = 0; chk_cg_v2("/sys/fs/cgroup", best); chk_cg_v1("/sys/fs/cgroup/cpu", best); chk_cg_v1("/sys/fs/cgroup/cpu,cpuacct", best);
    char cg[4096]; if (!read_sys_file("/proc/self/cgroup", cg, sizeof(cg))) return best;
    for (const char* cur = cg; *cur;) {
        const char* nl = std::strchr(cur, '\n'); std::string ln = nl ? std::string(cur, static_cast<size_t>(nl - cur)) : std::string(cur);
        cur = nl ? (nl + 1) : (cur + ln.size());
        size_t c1 = ln.find(':'), c2 = (c1 != std::string::npos) ? ln.find(':', c1 + 1) : std::string::npos;
        if (c2 == std::string::npos) continue;
        std::string ctrl = ln.substr(c1 + 1, c2 - c1 - 1), rel = ln.substr(c2 + 1);
        if (!rel.empty() && rel[0] != '/') rel.insert(rel.begin(), '/');
        if (ctrl.empty()) {
            for (std::string d = "/sys/fs/cgroup" + (rel == "/" ? "" : rel); d.size() > 14; d.resize(d.rfind('/'))) chk_cg_v2(d, best);
        } else if (ctrl == "cpu" || ctrl.find(",cpu,") != std::string::npos || ctrl.rfind("cpu,", 0) == 0 || (ctrl.size() > 4 && ctrl.compare(ctrl.size() - 4, 4, ",cpu") == 0)) {
            for (const char* b : {"/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"})
                for (std::string d = std::string(b) + (rel == "/" ? "" : rel); d.size() > std::strlen(b); d.resize(d.rfind('/'))) chk_cg_v1(d, best);
        }
    }
    return best;
}
#endif
int effective_threads(int32_t req) {
    if (const char* ev = std::getenv("HASTEGA_THREADS"); ev && *ev) {
        const char* ep = nullptr; int64_t v = parse_pos_i64(ev, &ep);
        while (*ep == ' ' || *ep == '\t') ++ep;
        if (v > 0 && *ep == '\0') { int cap = static_cast<int>(std::min<int64_t>(v, 256)); return (req > 0) ? std::max(1, std::min<int>(req, cap)) : cap; }
    }
    int av = 0;
#ifdef __linux__
    cpu_set_t set; CPU_ZERO(&set); if (::sched_getaffinity(0, sizeof(set), &set) == 0) av = CPU_COUNT(&set);
#endif
    if (av <= 0) { long n = ::sysconf(_SC_NPROCESSORS_ONLN); av = (n > 0) ? static_cast<int>(n) : 1; }
#ifdef __linux__
    if (int q = cgroup_cpu_quota(); q > 0) av = std::min(av, q);
#endif
    return std::max(1, std::min(req > 0 ? static_cast<int>(req) : 64, std::max(1, av)));
}
struct ParallelRange {
    void (*fn)(int tid, int nthreads, void* ctx); void* ctx;
    int tid; int nthreads;
};
void* parallel_trampoline(void* arg) {
    auto* r = static_cast<ParallelRange*>(arg); r->fn(r->tid, r->nthreads, r->ctx);
    return nullptr;
}
void run_parallel(int nthreads, void (*fn)(int tid, int nthreads, void* ctx), void* ctx) {
    if (nthreads <= 1) { fn(0, 1, ctx); return; }
    std::vector<pthread_t> threads(static_cast<size_t>(nthreads - 1));
    std::vector<ParallelRange> args(static_cast<size_t>(nthreads));
    for (int i = 0; i < nthreads; ++i) args[i] = {fn, ctx, i, nthreads};
    for (int i = 1; i < nthreads; ++i) pthread_create(&threads[i - 1], nullptr, parallel_trampoline, &args[i]);
    fn(0, nthreads, ctx);
    for (int i = 1; i < nthreads; ++i) pthread_join(threads[i - 1], nullptr);
}
struct HugePool {
    static constexpr size_t kMinKeep = 16ULL << 20, kMaxBytes = 1536ULL << 20, kMaxEnt = 64;
    pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    struct Ent { void* p; size_t cap; };
    std::vector<Ent> freelist; size_t total = 0; bool warmed = false;
    void* take(size_t need, size_t* out_cap) {
        pthread_mutex_lock(&mu);
        size_t best = SIZE_MAX, best_cap = SIZE_MAX, lim = std::max<size_t>(need * 2, need + (size_t(128) << 20));
        for (size_t i = 0; i < freelist.size(); ++i)
            if (freelist[i].cap >= need && freelist[i].cap <= lim && freelist[i].cap < best_cap) { best = i; best_cap = freelist[i].cap; }
        void* p = nullptr;
        if (best != SIZE_MAX) { p = freelist[best].p; *out_cap = freelist[best].cap; total -= *out_cap; freelist[best] = freelist.back(); freelist.pop_back(); }
        pthread_mutex_unlock(&mu); return p;
    }
    bool give(void* p, size_t cap) {
        if (cap < kMinKeep) return false;
        pthread_mutex_lock(&mu);
        bool kept = (freelist.size() < kMaxEnt && total + cap <= kMaxBytes);
        if (kept) { freelist.push_back({p, cap}); total += cap; }
        pthread_mutex_unlock(&mu); return kept;
    }
    void prewarm() {
        pthread_mutex_lock(&mu); if (warmed) { pthread_mutex_unlock(&mu); return; } warmed = true; pthread_mutex_unlock(&mu);
        long pages = ::sysconf(_SC_PHYS_PAGES), psz = ::sysconf(_SC_PAGESIZE);
        if (pages <= 0 || psz <= 0) return;
        uint64_t ram = static_cast<uint64_t>(pages) * static_cast<uint64_t>(psz);
        if (ram < (4ULL << 30)) return;
        const int nt = effective_threads(12);
        auto warm_one = [&](size_t cap) {
            void* p = ::mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) return;
#ifdef MADV_HUGEPAGE
            ::madvise(p, cap, MADV_HUGEPAGE);
#endif
            struct Tctx { uint8_t* p; size_t cap; } tc{static_cast<uint8_t*>(p), cap};
            run_parallel(nt, [](int tid, int nth, void* vc) {
                auto* c = static_cast<Tctx*>(vc); size_t a = (c->cap * tid) / nth, b = (c->cap * (tid + 1)) / nth;
                for (size_t i = a; i < b; i += 4096) c->p[i] = 0;
            }, &tc);
            if (!give(p, cap)) ::munmap(p, cap);
        };
        warm_one(512ULL << 20);
    }
    ~HugePool() { for (const auto& e : freelist) ::munmap(e.p, e.cap); }
};
HugePool g_hpool;
void* alloc_huge_raw(size_t nbytes, int* is_mmap, size_t* actual_cap = nullptr, bool need_zero = false) {
    size_t sz = std::max<size_t>(4096, nbytes);
    void* p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) { *is_mmap = 1; if (actual_cap) *actual_cap = sz; return p; }
    *is_mmap = 0; if (actual_cap) *actual_cap = sz; return need_zero ? std::calloc(1, sz) : std::malloc(sz);
}
void* alloc_huge(size_t nbytes, int* is_mmap, size_t* actual_cap = nullptr, bool need_zero = false) {
    size_t sz = std::max<size_t>(4096, nbytes);
    if (sz >= (2ULL << 20)) sz = (sz + (2ULL << 20) - 1u) & ~((2ULL << 20) - 1u);
    if (!need_zero) { size_t cap = 0; if (void* p = g_hpool.take(sz, &cap)) { *is_mmap = 1; if (actual_cap) *actual_cap = cap; return p; } }
    return alloc_huge_raw(sz, is_mmap, actual_cap, need_zero);
}
struct SnapTag { uint32_t offmask; uint16_t hi; uint8_t len; uint8_t adv; };
struct SnapTags {
    SnapTag t[256];
    constexpr SnapTags() : t{} {
        for (unsigned g = 0; g < 256; ++g) {
            const unsigned k = g & 3;
            const unsigned ln = (k == 1) ? (((g >> 2) & 7) + 4) : ((g >> 2) + 1);
            const unsigned adv = (k == 0) ? (ln <= 60 ? (ln + 1) : 0) : (k == 1 ? 2 : (k == 2 ? 3 : 5));
            t[g] = {k == 0 ? 0u : (k == 1 ? 0xFFu : (k == 2 ? 0xFFFFu : 0xFFFFFFFFu)),
                    static_cast<uint16_t>(k == 1 ? ((g & 0xE0u) << 3) : 0u),
                    static_cast<uint8_t>(ln), static_cast<uint8_t>(adv)};
        }
    }
};
constexpr SnapTags kSnapTags{};
struct SnapShuf {
    uint8_t m[16][16], step[16];
    constexpr SnapShuf() : m{}, step{} {
        for (unsigned off = 1; off < 16; ++off) {
            step[off] = static_cast<uint8_t>((16u / off) * off);
            for (unsigned j = 0; j < 16; ++j) m[off][j] = static_cast<uint8_t>(j % off);
        }
    }
};
constexpr SnapShuf kSnapShuf{};
bool snappy_uncompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t expected_len) {
    const uint8_t* p = src; const uint8_t* end = src + src_len;
    size_t uncomp_len = 0; uint32_t shift = 0;
    while (p < end && shift < 35) {
        uint8_t b = *p++; uncomp_len |= static_cast<size_t>(b & 0x7F) << shift;
        if ((b & 0x80) == 0) break; shift += 7;
    }
    if (uncomp_len != expected_len) return false;
    uint8_t* out = dst; uint8_t* out_end = dst + expected_len;
    while (p < end) {
        uint8_t tag = *p++; uint32_t kind = tag & 3;
        if (kind == 0) {
            size_t len = (tag >> 2);
            if (len < 60) { len += 1; } else {
                size_t extra = len - 59; if (static_cast<size_t>(end - p) < extra) return false;
                len = 0; for (size_t i = 0; i < extra; ++i) len |= static_cast<size_t>(p[i]) << (8 * i);
                p += extra; len += 1;
            }
            if (static_cast<size_t>(end - p) < len || static_cast<size_t>(out_end - out) < len) return false;
            std::memcpy(out, p, len); p += len; out += len;
        } else {
            size_t len = 0, off = 0;
            if (kind == 1) { if (p >= end) return false; len = ((tag >> 2) & 7) + 4; off = (static_cast<size_t>(tag & 0xE0) << 3) | static_cast<size_t>(*p++); }
            else if (kind == 2) { if (end - p < 2) return false; len = (tag >> 2) + 1; off = rd_le16(p); p += 2; }
            else { if (end - p < 4) return false; len = (tag >> 2) + 1; off = rd_le32(p); p += 4; }
            if (off == 0 || off > static_cast<size_t>(out - dst) || static_cast<size_t>(out_end - out) < len) return false;
            const uint8_t* copy_src = out - off;
            if (off >= 8 && static_cast<size_t>(out_end - out) >= len + 8) {
                size_t rem = len; uint8_t* d = out; const uint8_t* s = copy_src;
                while (rem > 0) { wr_le64(d, rd_le64(s)); d += 8; s += 8; rem = (rem > 8) ? (rem - 8) : 0; }
                out += len;
            } else if (off >= len) { std::memcpy(out, copy_src, len); out += len; }
            else { for (size_t i = 0; i < len; ++i) out[i] = copy_src[i]; out += len; }
        }
    }
    return out == out_end;
}
inline bool def_levels_all_valid(const uint8_t* src, size_t len, int32_t count);
bool snappy_uncompress_plain_fused(
    const uint8_t* src, size_t src_len, size_t expected_len, int32_t num_values, int32_t max_def,
    uint8_t* dst_base, int32_t* out_offs, uint64_t& out_bpos, std::vector<uint8_t>& ring
) {
    const uint8_t* p = src; const uint8_t* end = src + src_len;
    size_t uncomp_len = 0; uint32_t shift = 0;
    while (p < end && shift < 35) { uint8_t b = *p++; uncomp_len |= static_cast<size_t>(b & 0x7F) << shift; if (!(b & 0x80)) break; shift += 7; }
    if (uncomp_len != expected_len) return false;
    constexpr size_t kWin = 65536, kFlush = 393216, kBufSz = kFlush + kWin + 256;
    if (ring.size() < kBufSz) ring.resize(kBufSz);
    uint8_t* const buf = ring.data(); uint8_t* const buf_flush = buf + kFlush; uint8_t* out = buf;
    size_t buf_parsed = 0, shifted = 0; bool hdr_done = (max_def == 0);
    int32_t row_idx = 0; uint64_t bpos = 0; uint32_t rem_str = 0, len_have = 0; uint8_t len_hdr[4] = {};
    auto flush = [&](bool is_final) -> bool {
        size_t buf_w = static_cast<size_t>(out - buf);
        if (!hdr_done) {
            if (buf_w < 4) return !is_final;
            uint32_t dlen = rd_le32(buf);
            if (4u + dlen > buf_w) return !is_final && (buf_w < kBufSz - 256);
            if (!def_levels_all_valid(buf + 4, dlen, num_values)) return false;
            buf_parsed = 4u + dlen; hdr_done = true;
        }
        size_t lim = is_final ? buf_w : (buf_w > kWin ? (buf_w - kWin) : 0);
        if (lim > buf_parsed) {
            size_t q = buf_parsed;
            if (rem_str > 0) {
                size_t tk = std::min<size_t>(rem_str, lim - q);
                std::memcpy(dst_base + bpos, buf + q, tk); bpos += tk; q += tk; rem_str -= static_cast<uint32_t>(tk);
            }
            while (q < lim && row_idx < num_values) {
                uint32_t slen = 0;
                if (len_have == 0 && lim - q >= 4) { slen = rd_le32(buf + q); q += 4; }
                else { while (q < lim && len_have < 4) len_hdr[len_have++] = buf[q++]; if (len_have < 4) break; slen = rd_le32(len_hdr); len_have = 0; }
                out_offs[row_idx++] = static_cast<int32_t>(bpos);
                size_t av = lim - q;
                if (slen <= av) { if (slen) std::memcpy(dst_base + bpos, buf + q, slen); bpos += slen; q += slen; }
                else { if (av) std::memcpy(dst_base + bpos, buf + q, av); bpos += av; q += av; rem_str = slen - static_cast<uint32_t>(av); break; }
            }
            buf_parsed = q;
        }
        if (!is_final && buf_w > kWin) {
            size_t kf = std::min(buf_parsed, buf_w - kWin);
            if (kf == 0) return false;
            std::memmove(buf, buf + kf, buf_w - kf); out -= kf; buf_parsed -= kf; shifted += kf;
        }
        return true;
    };
    while (end - p >= 72) {
        if (__builtin_expect(out >= buf_flush, 0)) { if (!flush(false)) return false; }
        const uint8_t tag = *p; const SnapTag e = kSnapTags.t[tag]; const size_t len = e.len;
        const size_t off = (rd_le32(p + 1) & e.offmask) | e.hi;
        const bool is_copy = (tag & 3) != 0; const size_t avail = static_cast<size_t>(out - buf);
#ifdef __AVX2__
        const size_t eff_off = is_copy ? off : 32u;
        if (__builtin_expect((e.adv == 0) | ((tag & 3) == 3) | (eff_off < 32u) | (eff_off > avail), 0)) {
#else
        const size_t eff_off = is_copy ? off : 16u;
        if (__builtin_expect((e.adv == 0) | ((tag & 3) == 3) | (eff_off < 16u) | (eff_off > avail), 0)) {
#endif
            if ((tag & 3) == 3) return false;
            if (is_copy) {
                if (off == 0 || off > avail) return false;
                const uint8_t* from = out - off; p += e.adv;
                if (off >= 16u) {
                    std::memcpy(out, from, 16);
                    if (len > 16) { std::memcpy(out + 16, from + 16, 16); if (len > 32) { std::memcpy(out + 32, from + 32, 16); std::memcpy(out + 48, from + 48, 16); } }
                } else {
#ifdef __SSSE3__
                    const __m128i pat = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSnapShuf.m[off])));
                    const size_t st = kSnapShuf.step[off]; _mm_storeu_si128(reinterpret_cast<__m128i*>(out), pat);
                    for (size_t i = st; i < len; i += st) _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), pat);
#elif defined(__ARM_NEON)
                    const uint8x16_t pat = vqtbl1q_u8(vld1q_u8(from), vld1q_u8(kSnapShuf.m[off]));
                    const size_t st = kSnapShuf.step[off]; vst1q_u8(out, pat);
                    for (size_t i = st; i < len; i += st) vst1q_u8(out + i, pat);
#else
                    for (size_t i = 0; i < len; ++i) out[i] = from[i];
#endif
                }
                out += len;
            } else if (e.adv != 0) {
                std::memcpy(out, p + 1, 16);
                if (len > 16) { std::memcpy(out + 16, p + 17, 16); if (len > 32) { std::memcpy(out + 32, p + 33, 16); std::memcpy(out + 48, p + 49, 16); } }
                p += e.adv; out += len;
            } else {
                const size_t extra = len - 60; ++p;
                const size_t llit = (rd_le32(p) & (0xFFFFFFFFu >> (32 - 8 * extra))) + 1u; p += extra;
                if (llit > static_cast<size_t>(end - p) || shifted + static_cast<size_t>(out - buf) + llit > expected_len) return false;
                if (static_cast<size_t>(out - buf) + llit + 80 > kBufSz && (!flush(false) || static_cast<size_t>(out - buf) + llit + 80 > kBufSz)) return false;
                std::memcpy(out, p, llit); p += llit; out += llit;
            }
            continue;
        }
        const uint8_t* sp = is_copy ? (out - off) : (p + 1); p += e.adv;
#ifdef __AVX2__
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp)));
        if (__builtin_expect(len > 32, 0)) _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 32), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sp + 32)));
#else
        std::memcpy(out, sp, 16);
        if (__builtin_expect(len > 16, 0)) { std::memcpy(out + 16, sp + 16, 16); if (len > 32) { std::memcpy(out + 32, sp + 32, 16); std::memcpy(out + 48, sp + 48, 16); } }
#endif
        out += len;
    }
    while (p < end) {
        if (out >= buf_flush && !flush(false)) return false;
        uint8_t tag = *p++; uint32_t kind = tag & 3;
        if (kind == 0) {
            size_t len = (tag >> 2);
            if (len < 60) len += 1; else { size_t ex = len - 59; if (static_cast<size_t>(end - p) < ex) return false; len = 0; for (size_t i = 0; i < ex; ++i) len |= static_cast<size_t>(p[i]) << (8 * i); p += ex; len += 1; }
            if (static_cast<size_t>(end - p) < len || shifted + static_cast<size_t>(out - buf) + len > expected_len) return false;
            if (static_cast<size_t>(out - buf) + len + 80 > kBufSz && (!flush(false) || static_cast<size_t>(out - buf) + len + 80 > kBufSz)) return false;
            std::memcpy(out, p, len); p += len; out += len;
        } else {
            if (kind == 3) return false;
            size_t len = 0, off = 0;
            if (kind == 1) { if (p >= end) return false; len = ((tag >> 2) & 7) + 4; off = (static_cast<size_t>(tag & 0xE0) << 3) | static_cast<size_t>(*p++); }
            else { if (end - p < 2) return false; len = (tag >> 2) + 1; off = rd_le16(p); p += 2; }
            if (off == 0 || off > static_cast<size_t>(out - buf) || shifted + static_cast<size_t>(out - buf) + len > expected_len) return false;
            if (static_cast<size_t>(out - buf) + len + 80 > kBufSz && (!flush(false) || static_cast<size_t>(out - buf) + len + 80 > kBufSz)) return false;
            const uint8_t* cs = out - off;
            if (off >= len) std::memcpy(out, cs, len); else for (size_t i = 0; i < len; ++i) out[i] = cs[i];
            out += len;
        }
    }
    if (shifted + static_cast<size_t>(out - buf) != expected_len || !flush(true) || row_idx != num_values || rem_str != 0 || len_have != 0 || buf_parsed != static_cast<size_t>(out - buf)) return false;
    out_offs[num_values] = static_cast<int32_t>(bpos); out_bpos = bpos; return true;
}
inline bool read_varint(const uint8_t*& p, const uint8_t* end, uint64_t& val) {
    val = 0; uint32_t shift = 0;
    while (p < end && shift < 64) {
        uint8_t b = *p++; val |= static_cast<uint64_t>(b & 0x7F) << shift;
        if ((b & 0x80) == 0) return true; shift += 7;
    }
    return false;
}
inline int64_t unzigzag(uint64_t n) { return static_cast<int64_t>((n >> 1) ^ (~(n & 1) + 1)); }
bool skip_thrift(const uint8_t*& p, const uint8_t* end, uint8_t ftype) {
    uint64_t v = 0;
    switch (ftype) {
        case 1: case 2: return true;
        case 3: if (p >= end) return false; p += 1; return true;
        case 4: case 5: case 6: return read_varint(p, end, v);
        case 7: if (end - p < 8) return false; p += 8; return true;
        case 8: if (!read_varint(p, end, v) || static_cast<size_t>(end - p) < v) return false; p += v; return true;
        case 9: case 10: {
            if (p >= end) return false; uint8_t b = *p++;
            uint64_t sz = (b >> 4) & 0xF; uint8_t et = b & 0xF;
            if (sz == 15 && !read_varint(p, end, sz)) return false;
            for (uint64_t i = 0; i < sz; ++i) if (!skip_thrift(p, end, et)) return false;
            return true;
        }
        case 11: {
            if (!read_varint(p, end, v)) return false;
            if (v > 0) {
                if (p >= end) return false; uint8_t kv = *p++;
                uint8_t kt = (kv >> 4) & 0xF, vt = kv & 0xF;
                for (uint64_t i = 0; i < v; ++i) if (!skip_thrift(p, end, kt) || !skip_thrift(p, end, vt)) return false;
            }
            return true;
        }
        case 12: {
            while (p < end) {
                uint8_t b = *p++; if (b == 0) return true;
                uint8_t d = (b >> 4) & 0xF, ft = b & 0xF; if (d == 0 && !read_varint(p, end, v)) return false;
                if (!skip_thrift(p, end, ft)) return false;
            }
            return false;
        }
        default: return false;
    }
}
struct ParquetPageInfo {
    int32_t type = -1, uncomp_size = 0, comp_size = 0, num_values = 0;
    int32_t encoding = -1, def_enc = -1, def_len = 0, rep_len = 0; bool is_compressed = true;
    size_t payload_off = 0;
};
bool parse_page_header(const uint8_t* base, size_t& pos, size_t end_off, ParquetPageInfo& out) {
    const uint8_t* p = base + pos; const uint8_t* end = base + end_off;
    int64_t fid = 0; uint64_t v = 0;
    while (p < end) {
        uint8_t b = *p++;
        if (b == 0) { out.payload_off = static_cast<size_t>(p - base); pos = out.payload_off; return true; }
        uint8_t d = (b >> 4) & 0xF, ft = b & 0xF;
        if (d == 0) { if (!read_varint(p, end, v)) return false; fid = unzigzag(v); } else fid += d;
        if ((fid == 1 || fid == 2 || fid == 3) && ft == 5) {
            if (!read_varint(p, end, v)) return false; int32_t iv = static_cast<int32_t>(unzigzag(v));
            if (fid == 1) out.type = iv; else if (fid == 2) out.uncomp_size = iv;
            else out.comp_size = iv;
        } else if ((fid == 5 || fid == 7 || fid == 8) && ft == 12) {
            int64_t sfid = 0;
            while (p < end) {
                uint8_t sb = *p++; if (sb == 0) break;
                uint8_t sd = (sb >> 4) & 0xF, sft = sb & 0xF;
                if (sd == 0) { if (!read_varint(p, end, v)) return false; sfid = unzigzag(v); } else sfid += sd;
                if (sft == 5) {
                    if (!read_varint(p, end, v)) return false; int32_t iv = static_cast<int32_t>(unzigzag(v));
                    if (fid == 5) { if (sfid == 1) out.num_values = iv; else if (sfid == 2) out.encoding = iv; else if (sfid == 3) out.def_enc = iv; }
                    else if (fid == 7) { if (sfid == 1) out.num_values = iv; else if (sfid == 2) out.encoding = iv; }
                    else if (fid == 8) { if (sfid == 1) out.num_values = iv; else if (sfid == 4) out.encoding = iv; else if (sfid == 5) out.def_len = iv; else if (sfid == 6) out.rep_len = iv; }
                } else if (sft == 1 || sft == 2) {
                    if (fid == 8 && sfid == 7) out.is_compressed = (sft == 1);
                } else { if (!skip_thrift(p, end, sft)) return false; }
            }
        } else { if (!skip_thrift(p, end, ft)) return false; }
    }
    return false;
}
bool decode_rle_hybrid(const uint8_t* src, size_t src_len, int bit_width, int32_t count, uint32_t* out) {
    if (bit_width == 0) { std::memset(out, 0, static_cast<size_t>(count) * sizeof(uint32_t)); return true; }
    if (bit_width > 32) return false; const uint8_t* p = src;
    const uint8_t* end = src + src_len; int32_t written = 0;
    const uint32_t byte_w = static_cast<uint32_t>((bit_width + 7) / 8);
    const uint64_t mask = (bit_width == 32) ? 0xFFFFFFFFULL : ((1ULL << bit_width) - 1ULL);
    while (written < count && p < end) {
        uint64_t hdr = 0; if (!read_varint(p, end, hdr)) return false;
        if ((hdr & 1) == 0) {
            int32_t run = static_cast<int32_t>(hdr >> 1); if (static_cast<size_t>(end - p) < byte_w) return false;
            uint32_t val = 0;
            for (uint32_t i = 0; i < byte_w; ++i) val |= static_cast<uint32_t>(p[i]) << (8 * i);
            p += byte_w; int32_t n = std::min(run, count - written);
            for (int32_t i = 0; i < n; ++i) out[written + i] = val;
            written += n;
        } else {
            int32_t groups = static_cast<int32_t>(hdr >> 1);
            size_t packed_bytes = static_cast<size_t>(groups) * static_cast<size_t>(bit_width);
            if (static_cast<size_t>(end - p) < packed_bytes) return false; uint64_t bitbuf = 0;
            int bits = 0; const uint8_t* bp = p;
            const uint8_t* bp_end = p + packed_bytes; int32_t take = std::min(groups * 8, count - written);
            for (int32_t i = 0; i < take; ++i) {
                while (bits < bit_width && bp < bp_end) { bitbuf |= static_cast<uint64_t>(*bp++) << bits; bits += 8; }
                out[written + i] = static_cast<uint32_t>(bitbuf & mask); bitbuf >>= bit_width;
                bits -= bit_width;
            }
            p += packed_bytes; written += take;
        }
    }
    return written == count;
}
inline bool def_levels_all_valid(const uint8_t* src, size_t len, int32_t count) {
    if (len < 2) return false; const uint8_t* p = src;
    const uint8_t* end = src + len; uint64_t hdr = 0;
    if (!read_varint(p, end, hdr)) return false;
    return ((hdr & 1) == 0 && static_cast<int32_t>(hdr >> 1) >= count && p < end && *p == 1);
}
struct ParquetChunkDesc {
    uint64_t data_off; uint64_t data_len;
    uint64_t off_index; uint64_t val_off;
    int32_t num_rows; int32_t null_count;
};
struct ChunkedParquetCtx {
    const uint8_t* mm = nullptr; const std::vector<ParquetPageInfo>* pages = nullptr;
    const std::vector<size_t>* page_order = nullptr;
    const std::vector<const uint8_t*>* dict_ptrs = nullptr; const std::vector<uint32_t>* dict_lens = nullptr;
    uint8_t* data_pool = nullptr; int32_t* off_pool = nullptr;
    const std::vector<uint64_t>* page_data_cap = nullptr; const std::vector<uint64_t>* page_data_base = nullptr;
    const std::vector<uint64_t>* page_off_base = nullptr; ParquetChunkDesc* chunks = nullptr;
    int32_t codec = 0; int32_t max_def = 0;
    std::atomic<int> err{0};
    std::atomic<size_t> next_page{0};
    std::vector<std::vector<uint8_t>> page_null_bitmaps;
};
void parquet_chunked_worker(int, int, void* vctx) {
    auto* ctx = static_cast<ChunkedParquetCtx*>(vctx); const auto& pages = *ctx->pages;
    const size_t np = pages.size(); const auto& dptrs = *ctx->dict_ptrs;
    const auto& dlens = *ctx->dict_lens; const uint32_t dsize = static_cast<uint32_t>(dlens.size());
    std::vector<uint8_t> scratch, ring; std::vector<uint32_t> tmp_u32;
    while (true) {
        size_t ord_i = ctx->next_page.fetch_add(1, std::memory_order_relaxed);
        if (ord_i >= np || ctx->err.load(std::memory_order_relaxed)) break;
        size_t pi = (*ctx->page_order)[ord_i]; const auto& info = pages[pi];
        const uint8_t* comp_ptr = ctx->mm + info.payload_off;
        uint8_t* dst_base = ctx->data_pool + (*ctx->page_data_base)[pi];
        int32_t* out_offs = ctx->off_pool + (*ctx->page_off_base)[pi];
        const uint64_t dst_cap = (*ctx->page_data_cap)[pi];
        if (info.type == 0 && info.encoding == 0 && ctx->codec == 1 && info.uncomp_size > 16384 &&
            static_cast<uint64_t>(info.uncomp_size) <= dst_cap && (ctx->max_def == 0 || info.def_enc == 3)) {
            uint64_t bpos = 0;
            if (snappy_uncompress_plain_fused(comp_ptr, static_cast<size_t>(info.comp_size),
                    static_cast<size_t>(info.uncomp_size), info.num_values, ctx->max_def, dst_base, out_offs, bpos, ring)) {
                ctx->chunks[pi] = {(*ctx->page_data_base)[pi], bpos, (*ctx->page_off_base)[pi], UINT64_MAX, info.num_values, 0};
                continue;
            }
        }
        bool all_valid = true; int32_t num_nulls = 0; std::vector<uint8_t> valid_flags;
        const uint8_t* val_ptr = nullptr; size_t val_len = 0; bool in_place = false;
        if (info.type == 0) {
            uint8_t* uncomp_dst = nullptr;
            if (info.encoding == 0 && static_cast<uint64_t>(info.uncomp_size) <= dst_cap) { uncomp_dst = dst_base; in_place = true; }
            else { scratch.resize(static_cast<size_t>(info.uncomp_size)); uncomp_dst = scratch.data(); }
            if (ctx->codec == 0) {
                if (info.comp_size != info.uncomp_size) { ctx->err = -2; return; }
                std::memcpy(uncomp_dst, comp_ptr, static_cast<size_t>(info.uncomp_size));
            } else if (!snappy_uncompress(comp_ptr, static_cast<size_t>(info.comp_size), uncomp_dst, static_cast<size_t>(info.uncomp_size))) {
                ctx->err = -3; return;
            }
            size_t off = 0;
            if (ctx->max_def == 1) {
                if (info.def_enc != 3 || info.uncomp_size < 4) { ctx->err = -5; return; }
                uint32_t dlen = rd_le32(uncomp_dst); off = 4;
                if (off + dlen > static_cast<size_t>(info.uncomp_size)) { ctx->err = -6; return; }
                if (!def_levels_all_valid(uncomp_dst + off, dlen, info.num_values)) {
                    tmp_u32.resize(static_cast<size_t>(info.num_values));
                    if (!decode_rle_hybrid(uncomp_dst + off, dlen, 1, info.num_values, tmp_u32.data())) { ctx->err = -7; return; }
                    valid_flags.resize(static_cast<size_t>(info.num_values));
                    for (int32_t i = 0; i < info.num_values; ++i) { valid_flags[i] = static_cast<uint8_t>(tmp_u32[i] != 0); num_nulls += (tmp_u32[i] == 0); }
                    all_valid = (num_nulls == 0);
                }
                off += dlen;
            }
            val_ptr = uncomp_dst + off; val_len = static_cast<size_t>(info.uncomp_size) - off;
        } else { ctx->err = -13; return; }
        uint64_t bpos = 0;
        if (info.encoding == 0) {
            const uint8_t* q = val_ptr; const uint8_t* qend = val_ptr + val_len;
            for (int32_t i = 0; i < info.num_values; ++i) {
                out_offs[i] = static_cast<int32_t>(bpos);
                if (!all_valid && !valid_flags[i]) continue;
                if (qend - q < 4) { ctx->err = -14; return; }
                uint32_t slen = rd_le32(q); q += 4;
                if (static_cast<size_t>(qend - q) < slen) { ctx->err = -15; return; }
                if (slen) { if (in_place) std::memmove(dst_base + bpos, q, slen); else std::memcpy(dst_base + bpos, q, slen); }
                q += slen; bpos += slen;
            }
            out_offs[info.num_values] = static_cast<int32_t>(bpos);
        } else if (info.encoding == 2 || info.encoding == 8) {
            int32_t non_null = info.num_values - num_nulls; tmp_u32.resize(static_cast<size_t>(non_null));
            if (non_null > 0) {
                if (val_len < 1) { ctx->err = -16; return; }
                if (!decode_rle_hybrid(val_ptr + 1, val_len - 1, val_ptr[0], non_null, tmp_u32.data())) { ctx->err = -17; return; }
            }
            size_t di = 0;
            for (int32_t i = 0; i < info.num_values; ++i) {
                out_offs[i] = static_cast<int32_t>(bpos);
                if (all_valid || valid_flags[i]) {
                    uint32_t idx = tmp_u32[di++]; if (idx >= dsize) { ctx->err = -18; return; }
                    uint32_t slen = dlens[idx]; if (bpos + slen > dst_cap) { ctx->err = -20; return; }
                    if (slen) std::memcpy(dst_base + bpos, dptrs[idx], slen); bpos += slen;
                }
            }
            out_offs[info.num_values] = static_cast<int32_t>(bpos);
        } else { ctx->err = -19; return; }
        if (!all_valid) {
            auto& bm = ctx->page_null_bitmaps[pi]; bm.assign(static_cast<size_t>((info.num_values + 7) / 8), 0xFF);
            for (int32_t i = 0; i < info.num_values; ++i) if (!valid_flags[i]) bm[i >> 3] &= static_cast<uint8_t>(~(1u << (i & 7)));
        }
        ctx->chunks[pi] = {(*ctx->page_data_base)[pi], bpos, (*ctx->page_off_base)[pi], UINT64_MAX, info.num_values, num_nulls};
    }
}
} // namespace
extern "C" {
void hastega_free_buf(void* p) { std::free(p); }
void hastega_free_huge(void* p, uint64_t sz, int is_mmap) {
    if (!p) return;
    size_t n = std::max<size_t>(4096, static_cast<size_t>(sz));
    if (is_mmap) { if (!g_hpool.give(p, n)) ::munmap(p, n); } else std::free(p);
}
struct ParquetChunkedResult {
    void* data_pool; uint64_t data_pool_bytes;
    int32_t data_pool_mmap; int32_t num_chunks;
    void* off_pool; void* val_pool;
    ParquetChunkDesc* chunks; int64_t num_rows;
    int32_t status;
};
int hastega_parquet_decode_string_chunks(
    const char* path, int64_t start_offset, int64_t compressed_size,
    int32_t codec, int32_t max_def_level, int64_t expected_rows,
    int32_t num_threads, ParquetChunkedResult* res
) {
    std::memset(res, 0, sizeof(*res));
    if (codec != 0 && codec != 1) { res->status = -100; return -100; }
    if (max_def_level != 0 && max_def_level != 1) { res->status = -101; return -101; }
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) { res->status = -102; return -102; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || start_offset < 0 || start_offset + compressed_size > st.st_size) {
        ::close(fd); res->status = -103; return -103;
    }
    const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const size_t map_off = static_cast<size_t>(start_offset) & ~(page_sz - 1u);
    const size_t map_len = static_cast<size_t>(start_offset + compressed_size) - map_off;
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(map_off)); ::close(fd);
    if (mapped == MAP_FAILED) { res->status = -104; return -104; }
    const uint8_t* mm = static_cast<const uint8_t*>(mapped);
    size_t pos = static_cast<size_t>(start_offset) - map_off, end_off = map_len;
    ParquetPageInfo dict_page{}; bool has_dict = false; std::vector<ParquetPageInfo> data_pages; data_pages.reserve(128);
    while (pos < end_off) {
        ParquetPageInfo info{};
        if (!parse_page_header(mm, pos, end_off, info) || pos + static_cast<size_t>(info.comp_size) > end_off) { ::munmap(mapped, map_len); res->status = -105; return -105; }
        pos += static_cast<size_t>(info.comp_size);
        if (info.type == 2) { if (has_dict) { ::munmap(mapped, map_len); res->status = -107; return -107; } dict_page = info; has_dict = true; }
        else if (info.type == 0) data_pages.push_back(info);
        else { ::munmap(mapped, map_len); res->status = -108; return -108; }
    }
    std::vector<uint8_t> dict_raw; std::vector<const uint8_t*> dict_ptrs; std::vector<uint32_t> dict_lens;
    if (has_dict) {
        dict_raw.resize(static_cast<size_t>(dict_page.uncomp_size)); const uint8_t* cp = mm + dict_page.payload_off;
        if (codec == 0) std::memcpy(dict_raw.data(), cp, static_cast<size_t>(dict_page.uncomp_size));
        else if (!snappy_uncompress(cp, static_cast<size_t>(dict_page.comp_size), dict_raw.data(), static_cast<size_t>(dict_page.uncomp_size))) { ::munmap(mapped, map_len); res->status = -110; return -110; }
        dict_ptrs.resize(static_cast<size_t>(dict_page.num_values)); dict_lens.resize(static_cast<size_t>(dict_page.num_values));
        const uint8_t* q = dict_raw.data(), *qend = q + dict_raw.size();
        for (int32_t i = 0; i < dict_page.num_values; ++i) {
            if (qend - q < 4) { ::munmap(mapped, map_len); res->status = -111; return -111; }
            uint32_t sl = rd_le32(q); q += 4;
            if (static_cast<size_t>(qend - q) < sl) { ::munmap(mapped, map_len); res->status = -112; return -112; }
            dict_ptrs[i] = q; dict_lens[i] = sl; q += sl;
        }
    }
    const size_t np = data_pages.size(); std::vector<uint64_t> page_cap(np), page_dbase(np), page_obase(np);
    uint64_t total_pool = 0, total_offs = 0; int64_t total_rows = 0;
    for (size_t i = 0; i < np; ++i) {
        page_dbase[i] = total_pool; page_obase[i] = total_offs;
        uint64_t cap = static_cast<uint64_t>(data_pages[i].uncomp_size);
        if (data_pages[i].encoding == 2 || data_pages[i].encoding == 8) {
            uint64_t dcap = std::max<uint64_t>(dict_raw.size(), static_cast<uint64_t>(data_pages[i].num_values) * 64ULL);
            cap = (static_cast<uint64_t>(data_pages[i].num_values) <= static_cast<uint64_t>(dict_lens.size())) ? (dict_raw.size() + 64) : std::max(cap, dcap);
        }
        cap = (cap + 63ULL) & ~63ULL; page_cap[i] = cap;
        total_pool += cap; total_offs += static_cast<uint64_t>(data_pages[i].num_values) + 1ULL; total_rows += data_pages[i].num_values;
    }
    if (expected_rows >= 0 && total_rows != expected_rows) { ::munmap(mapped, map_len); res->status = -113; return -113; }
    int is_mmap = 0; size_t pool_cap = 0; uint8_t* data_pool = static_cast<uint8_t*>(alloc_huge(static_cast<size_t>(total_pool), &is_mmap, &pool_cap));
    int32_t* off_pool = static_cast<int32_t*>(std::malloc(static_cast<size_t>(total_offs) * sizeof(int32_t)));
    auto* chunks = static_cast<ParquetChunkDesc*>(std::malloc(np * sizeof(ParquetChunkDesc)));
    if (!data_pool || !off_pool || !chunks) {
        ::munmap(mapped, map_len); hastega_free_huge(data_pool, pool_cap, is_mmap); std::free(off_pool); std::free(chunks);
        res->status = -114; return -114;
    }
    std::vector<size_t> page_order(np);
    for (size_t i = 0; i < np; ++i) page_order[i] = i;
    std::sort(page_order.begin(), page_order.end(), [&](size_t a, size_t b) { return data_pages[a].uncomp_size > data_pages[b].uncomp_size; });
    ChunkedParquetCtx ctx{};
    ctx.mm = mm; ctx.pages = &data_pages; ctx.page_order = &page_order; ctx.dict_ptrs = &dict_ptrs; ctx.dict_lens = &dict_lens;
    ctx.data_pool = data_pool; ctx.off_pool = off_pool;
    ctx.page_data_cap = &page_cap; ctx.page_data_base = &page_dbase; ctx.page_off_base = &page_obase;
    ctx.chunks = chunks; ctx.codec = codec; ctx.max_def = max_def_level; ctx.page_null_bitmaps.resize(np);
    int nt = std::max(1, std::min(effective_threads(num_threads), static_cast<int>(np))); run_parallel(nt, parquet_chunked_worker, &ctx);
    ::munmap(mapped, map_len);
    if (ctx.err.load() != 0) {
        hastega_free_huge(data_pool, pool_cap, is_mmap); std::free(off_pool); std::free(chunks);
        res->status = ctx.err.load(); return res->status;
    }
    size_t total_val_bytes = 0;
    for (size_t i = 0; i < np; ++i) total_val_bytes += ctx.page_null_bitmaps[i].size();
    uint8_t* val_pool = nullptr;
    if (total_val_bytes > 0) {
        val_pool = static_cast<uint8_t*>(std::malloc(total_val_bytes)); size_t vpos = 0;
        for (size_t i = 0; i < np; ++i) {
            if (!ctx.page_null_bitmaps[i].empty()) {
                chunks[i].val_off = vpos;
                std::memcpy(val_pool + vpos, ctx.page_null_bitmaps[i].data(), ctx.page_null_bitmaps[i].size());
                vpos += ctx.page_null_bitmaps[i].size();
            }
        }
    }
    res->data_pool = data_pool; res->data_pool_bytes = pool_cap; res->data_pool_mmap = is_mmap;
    res->num_chunks = static_cast<int32_t>(np); res->off_pool = off_pool; res->val_pool = val_pool;
    res->chunks = chunks; res->num_rows = total_rows; res->status = 0; return 0;
}
} // extern "C"
// Component 3: Multi-Chunk Parallel Exact BFD Packer
namespace {
struct ListChunkDesc {
    const void* offsets_ptr; const int32_t* values_ptr;
    int64_t array_offset; int64_t num_rows;
    int32_t is_large; int32_t _pad;
};
struct FragChunked {
    const int32_t* src_ptr; int32_t len;
};
struct BatchPackOut {
    std::vector<int32_t> bin_tok_lens; std::vector<int32_t> bin_doc_counts;
    std::vector<FragChunked> ordered_frags; int64_t total_tokens = 0;
    int64_t total_docs = 0;
};
struct BfdPackCtx {
    const ListChunkDesc* chunks = nullptr; int32_t num_chunks = 0;
    std::vector<int64_t>* chunk_row_ends = nullptr; int64_t num_rows = 0;
    int32_t seq_length = 0; int32_t split_overflow = 0;
    int32_t batch_rows = 1000; int64_t num_batches = 0;
    std::vector<BatchPackOut>* batches = nullptr;
    std::atomic<int64_t> next_batch{0};
    std::vector<int64_t>* bin_bases = nullptr; std::vector<int64_t>* tok_bases = nullptr;
    std::vector<int64_t>* doc_bases = nullptr; void* out_ids_offs = nullptr;
    bool out_large = false;
    int32_t* out_ids_vals = nullptr;
    int32_t* out_sl_offs = nullptr;
    int32_t* out_sl_vals = nullptr;
};
void bfd_pack_pass1_worker(int, int, void* vctx) {
    auto* ctx = static_cast<BfdPackCtx*>(vctx);
    const int32_t S = ctx->seq_length; const bool use_2lvl = (S <= 4096); const auto& ends = *ctx->chunk_row_ends;
    std::vector<FragChunked> frags; std::vector<int32_t> head(static_cast<size_t>(S + 1), -1), tail(static_cast<size_t>(S + 1), -1);
    std::vector<int32_t> next_bin, bin_head, bin_tail, bin_cnt, frag_next, bins_len, touched_spaces;
    const size_t nwords = static_cast<size_t>((S + 63) / 64); std::vector<uint64_t> bits(nwords, 0);
    while (true) {
        int64_t bi = ctx->next_batch.fetch_add(1, std::memory_order_relaxed); if (bi >= ctx->num_batches) break;
        int64_t r0 = bi * ctx->batch_rows, r1 = std::min(r0 + ctx->batch_rows, ctx->num_rows);
        frags.clear(); frags.reserve(static_cast<size_t>(r1 - r0));
        size_t ci = static_cast<size_t>(std::upper_bound(ends.begin(), ends.end(), r0) - ends.begin());
        for (int64_t r = r0; r < r1 && ci < static_cast<size_t>(ctx->num_chunks); ++ci) {
            int64_t cstart = (ci == 0) ? 0 : ends[ci - 1], cend = ends[ci], local_end = std::min(r1, cend) - cstart;
            const ListChunkDesc& ch = ctx->chunks[ci];
            for (int64_t lr = r - cstart; lr < local_end; ++lr) {
                int64_t ar = lr + ch.array_offset, o0, o1;
                if (ch.is_large) { const auto* op = static_cast<const int64_t*>(ch.offsets_ptr); o0 = op[ar]; o1 = op[ar + 1]; }
                else { const auto* op = static_cast<const int32_t*>(ch.offsets_ptr); o0 = op[ar]; o1 = op[ar + 1]; }
                int64_t len = o1 - o0; if (len <= 0) continue;
                const int32_t* vp = ch.values_ptr + o0;
                if (len <= S) frags.push_back({vp, static_cast<int32_t>(len)});
                else if (ctx->split_overflow == 0) frags.push_back({vp, S});
                else for (int64_t pos = 0, rem = len; rem > 0;) { int32_t tk = static_cast<int32_t>(std::min<int64_t>(rem, S)); frags.push_back({vp + pos, tk}); pos += tk; rem -= tk; }
            }
            r = std::min(r1, cend);
        }
        auto& out = (*ctx->batches)[static_cast<size_t>(bi)]; if (frags.empty()) continue;
        std::stable_sort(frags.begin(), frags.end(), [](const FragChunked& a, const FragChunked& b) { return a.len > b.len; });
        uint64_t l1 = 0, l2[64] = {0}; if (!use_2lvl) std::fill(bits.begin(), bits.end(), 0ULL);
        next_bin.clear(); bin_head.clear(); bin_tail.clear(); bin_cnt.clear(); bins_len.clear(); touched_spaces.clear();
        frag_next.assign(frags.size(), -1); bin_head.reserve(frags.size()); bin_tail.reserve(frags.size());
        bin_cnt.reserve(frags.size()); bins_len.reserve(frags.size()); next_bin.reserve(frags.size());
        auto find_best = [&](int32_t L) -> int32_t {
            if (L >= S) return -1;
            if (use_2lvl) {
                int w = L >> 6, b = L & 63; uint64_t m = l2[w] & (~0ULL << b);
                if (m) return (w << 6) + __builtin_ctzll(m);
                if (w + 1 < 64) { uint64_t m1 = l1 & (~0ULL << (w + 1)); if (m1) { int w2 = __builtin_ctzll(m1); return (w2 << 6) + __builtin_ctzll(l2[w2]); } }
                return -1;
            }
            size_t w = static_cast<size_t>(L >> 6); uint64_t m = bits[w] & (~0ULL << (L & 63));
            if (m) return static_cast<int32_t>((w << 6) + __builtin_ctzll(m));
            for (size_t ww = w + 1; ww < nwords; ++ww) if (bits[ww]) return static_cast<int32_t>((ww << 6) + __builtin_ctzll(bits[ww]));
            return -1;
        };
        auto set_bit = [&](int32_t sp) { if (use_2lvl) { int w = sp >> 6; l2[w] |= (1ULL << (sp & 63)); l1 |= (1ULL << w); } else bits[static_cast<size_t>(sp >> 6)] |= (1ULL << (sp & 63)); };
        auto clr_bit = [&](int32_t sp) { if (use_2lvl) { int w = sp >> 6; l2[w] &= ~(1ULL << (sp & 63)); if (l2[w] == 0) l1 &= ~(1ULL << w); } else bits[static_cast<size_t>(sp >> 6)] &= ~(1ULL << (sp & 63)); };
        for (int32_t fi = 0; fi < static_cast<int32_t>(frags.size()); ++fi) {
            int32_t L = frags[fi].len, sp = find_best(L), bidx, rem;
            if (sp >= 0) { bidx = head[sp]; int32_t nxt = next_bin[bidx]; head[sp] = nxt; if (nxt < 0) { tail[sp] = -1; clr_bit(sp); } rem = sp - L; }
            else { bidx = static_cast<int32_t>(bin_head.size()); bin_head.push_back(-1); bin_tail.push_back(-1); bin_cnt.push_back(0); bins_len.push_back(0); next_bin.push_back(-1); rem = S - L; }
            if (bin_head[bidx] < 0) bin_head[bidx] = bin_tail[bidx] = fi; else { frag_next[bin_tail[bidx]] = fi; bin_tail[bidx] = fi; }
            ++bin_cnt[bidx]; bins_len[bidx] += L;
            if (rem > 0) { next_bin[bidx] = -1; if (head[rem] < 0) { head[rem] = tail[rem] = bidx; set_bit(rem); touched_spaces.push_back(rem); } else { next_bin[tail[rem]] = bidx; tail[rem] = bidx; } }
        }
        for (int32_t sp : touched_spaces) { head[sp] = -1; tail[sp] = -1; }
        out.bin_tok_lens = bins_len; out.bin_doc_counts = bin_cnt; out.ordered_frags.reserve(frags.size());
        int64_t ttoks = 0;
        for (size_t b = 0; b < bin_head.size(); ++b) { ttoks += bins_len[b]; for (int32_t fi = bin_head[b]; fi >= 0; fi = frag_next[fi]) out.ordered_frags.push_back(frags[fi]); }
        out.total_tokens = ttoks; out.total_docs = static_cast<int64_t>(out.ordered_frags.size());
    }
}
void bfd_pack_pass2_worker(int, int, void* vctx) {
    auto* ctx = static_cast<BfdPackCtx*>(vctx);
    while (true) {
        int64_t bi = ctx->next_batch.fetch_add(1, std::memory_order_relaxed);
        if (bi >= ctx->num_batches) break;
        const auto& bo = (*ctx->batches)[static_cast<size_t>(bi)];
        int64_t bbase = (*ctx->bin_bases)[static_cast<size_t>(bi)];
        int64_t tpos = (*ctx->tok_bases)[static_cast<size_t>(bi)];
        int64_t dpos = (*ctx->doc_bases)[static_cast<size_t>(bi)];
        size_t fi = 0;
        for (size_t b = 0; b < bo.bin_tok_lens.size(); ++b) {
            if (ctx->out_large) static_cast<int64_t*>(ctx->out_ids_offs)[bbase + b] = tpos;
            else static_cast<int32_t*>(ctx->out_ids_offs)[bbase + b] = static_cast<int32_t>(tpos);
            ctx->out_sl_offs[bbase + b] = static_cast<int32_t>(dpos);
            int32_t ndocs = bo.bin_doc_counts[b];
            for (int32_t d = 0; d < ndocs; ++d) {
                const FragChunked& f = bo.ordered_frags[fi++];
                std::memcpy(ctx->out_ids_vals + tpos, f.src_ptr, static_cast<size_t>(f.len) * sizeof(int32_t));
                tpos += f.len;
                ctx->out_sl_vals[dpos++] = f.len;
            }
        }
    }
}
} // namespace
extern "C" {
struct BfdPackResult {
    void *ids_offsets_ptr, *ids_values_ptr; uint64_t ids_values_bytes;
    int32_t ids_values_mmap, large_offsets; void *sl_offsets_ptr, *sl_values_ptr;
    int64_t num_bins, total_tokens, total_docs; int32_t status;
};
int hastega_bfd_pack_arrow_chunked(
    const ListChunkDesc* chunks, int32_t num_chunks, int32_t seq_length,
    int32_t split_overflow, int32_t batch_rows, int32_t num_threads, BfdPackResult* res
) {
    std::memset(res, 0, sizeof(*res));
    if (seq_length <= 0 || batch_rows <= 0 || num_chunks < 0) { res->status = -1; return -1; }
    std::vector<int64_t> chunk_ends(static_cast<size_t>(num_chunks));
    int64_t num_rows = 0;
    for (int32_t i = 0; i < num_chunks; ++i) { num_rows += chunks[i].num_rows; chunk_ends[i] = num_rows; }
    int64_t num_batches = (num_rows + batch_rows - 1) / batch_rows;
    if (num_batches == 0) {
        res->ids_offsets_ptr = std::calloc(1, sizeof(int32_t)); res->ids_values_ptr = std::malloc(4);
        res->ids_values_bytes = 4; res->ids_values_mmap = 0;
        res->sl_offsets_ptr = std::calloc(1, sizeof(int32_t)); res->sl_values_ptr = std::malloc(4);
        res->status = 0; return 0;
    }
    std::vector<BatchPackOut> batches(static_cast<size_t>(num_batches));
    BfdPackCtx ctx{};
    ctx.chunks = chunks; ctx.num_chunks = num_chunks; ctx.chunk_row_ends = &chunk_ends;
    ctx.num_rows = num_rows; ctx.seq_length = seq_length; ctx.split_overflow = split_overflow;
    ctx.batch_rows = batch_rows; ctx.num_batches = num_batches; ctx.batches = &batches;
    int nt = std::max(1, std::min<int>(effective_threads(num_threads), static_cast<int>(num_batches)));
    run_parallel(nt, bfd_pack_pass1_worker, &ctx);
    std::vector<int64_t> bin_bases(static_cast<size_t>(num_batches)), tok_bases(static_cast<size_t>(num_batches)), doc_bases(static_cast<size_t>(num_batches));
    int64_t total_bins = 0, total_toks = 0, total_docs = 0;
    for (int64_t i = 0; i < num_batches; ++i) {
        bin_bases[i] = total_bins; tok_bases[i] = total_toks; doc_bases[i] = total_docs;
        total_bins += static_cast<int64_t>(batches[i].bin_tok_lens.size()); total_toks += batches[i].total_tokens; total_docs += batches[i].total_docs;
    }
    bool out_large = total_toks >= 0x7FFFFFFFLL;
    uint64_t vals_bytes = std::max<uint64_t>(4096, static_cast<uint64_t>(total_toks) * sizeof(int32_t));
    int vals_mmap = 0; size_t vals_cap = 0;
    void* ids_offs = std::malloc(static_cast<size_t>(total_bins + 1) * (out_large ? sizeof(int64_t) : sizeof(int32_t)));
    int32_t* ids_vals = static_cast<int32_t*>(alloc_huge(static_cast<size_t>(vals_bytes), &vals_mmap, &vals_cap));
    int32_t* sl_offs = static_cast<int32_t*>(std::malloc(static_cast<size_t>(total_bins + 1) * sizeof(int32_t)));
    int32_t* sl_vals = static_cast<int32_t*>(std::malloc(std::max<size_t>(4, static_cast<size_t>(total_docs) * sizeof(int32_t))));
    if (!ids_offs || !ids_vals || !sl_offs || !sl_vals) {
        std::free(ids_offs); hastega_free_huge(ids_vals, vals_cap, vals_mmap); std::free(sl_offs); std::free(sl_vals);
        res->status = -2; return -2;
    }
    ctx.bin_bases = &bin_bases; ctx.tok_bases = &tok_bases; ctx.doc_bases = &doc_bases;
    ctx.out_ids_offs = ids_offs; ctx.out_large = out_large; ctx.out_ids_vals = ids_vals;
    ctx.out_sl_offs = sl_offs; ctx.out_sl_vals = sl_vals;
    ctx.next_batch.store(0, std::memory_order_relaxed);
    run_parallel(nt, bfd_pack_pass2_worker, &ctx);
    if (out_large) static_cast<int64_t*>(ids_offs)[total_bins] = total_toks;
    else static_cast<int32_t*>(ids_offs)[total_bins] = static_cast<int32_t>(total_toks);
    sl_offs[total_bins] = static_cast<int32_t>(total_docs);
    res->ids_offsets_ptr = ids_offs; res->ids_values_ptr = ids_vals;
    res->ids_values_bytes = vals_cap; res->ids_values_mmap = vals_mmap;
    res->large_offsets = out_large ? 1 : 0;
    res->sl_offsets_ptr = sl_offs; res->sl_values_ptr = sl_vals;
    res->num_bins = total_bins; res->total_tokens = total_toks; res->total_docs = total_docs;
    res->status = 0;
    return 0;
}
} // extern "C"
// Component 2A: Parallel tokenizer.json Loader
namespace {
static uint16_t g_uni_s1[4352];
static uint8_t g_uni_s2[256][128];
static bool g_uni_ready = false;
static uint8_t g_ascii_cls[128];
static int16_t g_byte_level_inv[324];
static bool g_static_tables_ready = false;
void init_static_tables() {
    if (g_static_tables_ready) return;
    for (int i = 0; i < 324; ++i) g_byte_level_inv[i] = -1;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = direct ? b : (256 + extra++);
        g_byte_level_inv[cp] = static_cast<int16_t>(b);
    }
    for (int i = 0; i < 128; ++i) g_ascii_cls[i] = 0;
    for (int i = 'A'; i <= 'Z'; ++i) g_ascii_cls[i] = 1;
    for (int i = 'a'; i <= 'z'; ++i) g_ascii_cls[i] = 2;
    for (int i = '0'; i <= '9'; ++i) g_ascii_cls[i] = 5;
    g_ascii_cls[' '] = 6; g_ascii_cls['\t'] = 6; g_ascii_cls['\n'] = 6;
    g_ascii_cls['\r'] = 6; g_ascii_cls['\v'] = 6; g_ascii_cls['\f'] = 6;
    g_static_tables_ready = true;
}
inline uint8_t uni_info(uint32_t cp) {
    if (cp < 128u) return g_ascii_cls[cp];
    if (cp >= 0x110000u) return 0;
    uint8_t b = g_uni_s2[g_uni_s1[cp >> 8]][(cp & 0xFFu) >> 1];
    return (cp & 1u) ? (b >> 4) : (b & 0x0Fu);
}
inline int decode_utf8(const uint8_t* p, const uint8_t* end, uint32_t& cp) {
    uint8_t b0 = p[0];
    if (b0 < 0x80u) { cp = b0; return 1; }
    if ((b0 & 0xE0u) == 0xC0u && end - p >= 2) { cp = ((b0 & 0x1Fu) << 6) | (p[1] & 0x3Fu); return 2; }
    if ((b0 & 0xF0u) == 0xE0u && end - p >= 3) { cp = ((b0 & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu); return 3; }
    if ((b0 & 0xF8u) == 0xF0u && end - p >= 4) { cp = ((b0 & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu); return 4; }
    cp = 0xFFFDu;
    return 1;
}
inline uint64_t hash_bytes(const uint8_t* p, size_t len) {
    uint64_t h = 0xCBF29CE484222325ULL ^ (len * 0x9E3779B97F4A7C15ULL);
    size_t i = 0;
    while (i + 8 <= len) { h ^= rd_le64(p + i); h *= 0x100000001B3ULL; i += 8; }
    while (i < len) { h ^= p[i++]; h *= 0x100000001B3ULL; }
    h ^= h >> 33; h *= 0xFF51AFD7ED558CCDULL; h ^= h >> 33;
    return h;
}
inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}
inline bool parse_json_string(const uint8_t*& p, const uint8_t* end, std::vector<uint8_t>& out, bool invert_bl, bool* valid_bl = nullptr) {
    out.clear();
    if (valid_bl) *valid_bl = true;
    auto push_cp = [&](uint32_t cp) {
        if (invert_bl) {
            if (cp < 324u && g_byte_level_inv[cp] >= 0) out.push_back(static_cast<uint8_t>(g_byte_level_inv[cp]));
            else if (valid_bl) *valid_bl = false;
        } else {
            if (cp < 0x80u) out.push_back(static_cast<uint8_t>(cp));
            else if (cp < 0x800u) { out.push_back(static_cast<uint8_t>(0xC0u | (cp >> 6))); out.push_back(static_cast<uint8_t>(0x80u | (cp & 0x3Fu))); }
            else if (cp < 0x10000u) { out.push_back(static_cast<uint8_t>(0xE0u | (cp >> 12))); out.push_back(static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu))); out.push_back(static_cast<uint8_t>(0x80u | (cp & 0x3Fu))); }
            else { out.push_back(static_cast<uint8_t>(0xF0u | (cp >> 18))); out.push_back(static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu))); out.push_back(static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu))); out.push_back(static_cast<uint8_t>(0x80u | (cp & 0x3Fu))); }
        }
    };
    auto hex4 = [&](const uint8_t* h, uint32_t& v) -> bool {
        v = 0;
        for (int i = 0; i < 4; ++i) {
            uint8_t c = h[i]; uint32_t d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else return false;
            v = (v << 4) | d;
        }
        return true;
    };
    while (p < end) {
        const uint8_t* run = p;
        while (p < end && *p >= 0x20u && *p < 0x80u && *p != '"' && *p != '\\') ++p;
        if (p > run) {
            if (!invert_bl) { out.insert(out.end(), run, p); }
            else {
                size_t old = out.size(); out.resize(old + static_cast<size_t>(p - run));
                uint8_t* dst = out.data() + old;
                for (const uint8_t* q = run; q < p; ++q) {
                    int16_t b = g_byte_level_inv[*q];
                    if (b >= 0) *dst++ = static_cast<uint8_t>(b); else if (valid_bl) *valid_bl = false;
                }
                out.resize(static_cast<size_t>(dst - out.data()));
            }
            if (p >= end) break;
        }
        uint8_t c = *p;
        if (c == '"') { ++p; return true; }
        if (c == '\\') {
            ++p; if (p >= end) return false;
            uint8_t e = *p++;
            switch (e) {
                case '"': push_cp('"'); break; case '\\': push_cp('\\'); break; case '/': push_cp('/'); break;
                case 'b': push_cp('\b'); break; case 'f': push_cp('\f'); break; case 'n': push_cp('\n'); break;
                case 'r': push_cp('\r'); break; case 't': push_cp('\t'); break;
                case 'u': {
                    if (end - p < 4) return false;
                    uint32_t cp = 0; if (!hex4(p, cp)) return false; p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        uint32_t lo = 0;
                        if (hex4(p + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u)); p += 6;
                        }
                    }
                    push_cp(cp); break;
                }
                default: return false;
            }
        } else if (c < 0x80u) {
            ++p;
            if (invert_bl) {
                if (g_byte_level_inv[c] >= 0) out.push_back(static_cast<uint8_t>(g_byte_level_inv[c]));
                else if (valid_bl) *valid_bl = false;
            } else out.push_back(c);
        } else {
            uint32_t cp = 0; int step = decode_utf8(p, end, cp); p += step; push_cp(cp);
        }
    }
    return false;
}
inline void skip_ws(const uint8_t*& p, const uint8_t* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
}
inline bool parse_json_uint(const uint8_t*& p, const uint8_t* end, uint32_t& val) {
    skip_ws(p, end);
    if (p >= end || *p < '0' || *p > '9') return false;
    uint32_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') { v = v * 10u + static_cast<uint32_t>(*p - '0'); ++p; }
    val = v;
    return true;
}
bool skip_json_value(const uint8_t*& p, const uint8_t* end) {
    skip_ws(p, end);
    if (p >= end) return false;
    uint8_t c = *p;
    if (c == '"') {
        ++p;
        while (p < end) { if (*p == '\\') { p += 2; continue; } if (*p == '"') { ++p; return true; } ++p; }
        return false;
    }
    if (c == '{' || c == '[') {
        const uint8_t close_c = (c == '{') ? '}' : ']';
        int depth = 1;
        bool in_str = false, esc = false;
        ++p;
#ifdef __AVX2__
        const __m256i vq = _mm256_set1_epi8('"'), vb = _mm256_set1_epi8('\\');
        const __m256i vo = _mm256_set1_epi8(static_cast<char>(c)), vc = _mm256_set1_epi8(static_cast<char>(close_c));
        while (end - p >= 32) {
            __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            __m256i m = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(x, vq), _mm256_cmpeq_epi8(x, vb)),
                _mm256_or_si256(_mm256_cmpeq_epi8(x, vo), _mm256_cmpeq_epi8(x, vc)));
            uint32_t bm = static_cast<uint32_t>(_mm256_movemask_epi8(m));
            if (esc) { bm &= ~1u; esc = false; }
            while (bm) {
                int bit = __builtin_ctz(bm);
                bm &= bm - 1;
                uint8_t ch = p[bit];
                if (in_str) {
                    if (ch == '\\') { if (bit < 31) bm &= ~(1u << (bit + 1)); else esc = true; }
                    else if (ch == '"') in_str = false;
                } else if (ch == '"') {
                    in_str = true;
                } else if (ch == c) {
                    ++depth;
                } else if (ch == close_c) {
                    if (--depth == 0) { p += bit + 1; return true; }
                }
            }
            p += 32;
        }
#endif
        while (p < end) {
            uint8_t ch = *p++;
            if (esc) { esc = false; continue; }
            if (in_str) { if (ch == '\\') esc = true; else if (ch == '"') in_str = false; }
            else if (ch == '"') in_str = true;
            else if (ch == c) ++depth;
            else if (ch == close_c) { if (--depth == 0) return true; }
        }
        return false;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    return true;
}
inline int parse_byte_fallback_tok(const uint8_t* s, size_t len) {
    if (len != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return -1;
    auto hex = [](uint8_t c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    int hi = hex(s[3]), lo = hex(s[4]);
    return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
}
// vstate: 0 unchecked, 1 the merge walk of this token's own bytes yields this token alone, 2 it does not.
struct VocabSlot { uint64_t hash; uint32_t off; uint16_t len; uint32_t id; uint8_t vstate = 0; };
struct AddedTok { std::string content; uint32_t id; };
struct SharedSmallSlot { uint64_t w; std::atomic<uint64_t> packed; };
struct alignas(64) SharedSmallSet { SharedSmallSlot s[4]; };
struct SharedMed16Slot { std::atomic<uint64_t> tag; uint64_t w0, w1, packed; };
struct alignas(64) SharedMed16Set { SharedMed16Slot s[4]; };
static constexpr size_t SM_SET_BITS = 18, SM_SETS = 1u << SM_SET_BITS;
static constexpr size_t M16_SET_BITS = 17, M16_SETS = 1u << M16_SET_BITS, M16_WAYS = 4;
struct BpeEngine {
    int32_t regex_mode = -1;
    bool needs_nfc = false;
    bool ignore_merges = false;
    bool is_metaspace = false;
    bool nl_cross_merge = false;
    bool plain_ascii_fast = false;
    bool plain_cd_ok = false;
    uint32_t meta_token_id = UINT32_MAX;
    uint32_t vocab_size = 0;
    uint64_t content_hash = 0;
    uint32_t byte_token_id[256];
    uint32_t ascii_char_id[128];
    int32_t single_byte_id[256];
    uint8_t meta_cross_left[256] = {0};
    uint64_t pair_span[256] = {0}; // bit (a << 7 | b): some merge rule joins a token ending in ASCII a to one starting with ASCII b
    uint8_t* vocab_arena = nullptr;
    VocabSlot* vocab_slots = nullptr;
    uint64_t vocab_mask = 0;
    std::atomic<uint64_t>* pair_slots = nullptr; // rank << 40 | left id << 20 | right id: 8 bytes per merge rule
    uint64_t pair_mask = 0;
    std::vector<uint32_t> merged_by_rank;
    SharedSmallSet* sm_cache = nullptr; int sm_mmap = 0; size_t sm_bytes = 0;
    SharedMed16Set* m16_cache = nullptr; int m16_mmap = 0; size_t m16_bytes = 0;
    std::vector<AddedTok> added;
    uint8_t added_first[256] = {0};
    uint64_t added_bloom2[1024] = {0};
    std::vector<uint32_t> added_by_first[256];
    uint8_t distinct_first_bytes[4] = {0};
    int num_distinct_first = 0;
    ~BpeEngine() { std::free(vocab_arena); std::free(vocab_slots); delete[] pair_slots; if (sm_cache) { if (sm_mmap) ::munmap(sm_cache, sm_bytes); else std::free(sm_cache); } if (m16_cache) { if (m16_mmap) ::munmap(m16_cache, m16_bytes); else std::free(m16_cache); } }
    inline VocabSlot* find_vocab_slot(const uint8_t* ptr, size_t len) const {
        if (len > 65535) return nullptr;
        uint64_t h = hash_bytes(ptr, len);
        uint64_t idx = h & vocab_mask;
        const uint8_t* arena = vocab_arena;
        while (true) {
            const VocabSlot& s = vocab_slots[idx];
            if (s.id == UINT32_MAX) return nullptr;
            if (s.hash == h && s.len == len && std::memcmp(arena + s.off, ptr, len) == 0) return const_cast<VocabSlot*>(&s);
            idx = (idx + 1) & vocab_mask;
        }
    }
    inline uint32_t lookup_vocab(const uint8_t* ptr, size_t len) const {
        const VocabSlot* s = find_vocab_slot(ptr, len);
        return s ? s->id : UINT32_MAX;
    }
    static constexpr uint64_t kPairKeyMask = (1ULL << 40) - 1;
    static inline uint64_t pair_key(uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 20) | b; }
    inline void prefetch_pair(uint32_t a, uint32_t b) const {
        __builtin_prefetch(&pair_slots[hash_u64(pair_key(a, b)) & pair_mask], 0, 1);
    }
    inline bool lookup_pair(uint32_t a, uint32_t b, uint32_t& rank) const {
        uint64_t key = pair_key(a, b);
        for (uint64_t idx = hash_u64(key) & pair_mask;; idx = (idx + 1) & pair_mask) {
            uint64_t v = pair_slots[idx].load(std::memory_order_relaxed);
            if (v == UINT64_MAX) return false;
            if ((v & kPairKeyMask) == key) { rank = static_cast<uint32_t>(v >> 40); return true; }
        }
    }
    inline void insert_pair_atomic(uint32_t a, uint32_t b, uint32_t rank) {
        uint64_t key = pair_key(a, b), val = (static_cast<uint64_t>(rank) << 40) | key;
        for (uint64_t idx = hash_u64(key) & pair_mask;; idx = (idx + 1) & pair_mask) {
            uint64_t cur = pair_slots[idx].load(std::memory_order_relaxed);
            while (true) {
                if (cur == UINT64_MAX) { if (pair_slots[idx].compare_exchange_weak(cur, val, std::memory_order_relaxed)) return; continue; }
                if ((cur & kPairKeyMask) != key) break;
                if (rank >= (cur >> 40)) return;
                if (pair_slots[idx].compare_exchange_weak(cur, val, std::memory_order_relaxed)) return;
            }
        }
    }
};
struct MParsed { uint32_t a, b, m; };
struct MergeParseCtx {
    const uint8_t* base = nullptr; std::vector<size_t> slice_starts;
    std::vector<std::vector<MParsed>> slice_parsed; std::vector<uint32_t> slice_rank_bases;
    std::vector<uint8_t> slice_meta_left; bool list_format = true; BpeEngine* eng = nullptr;
    std::atomic<int> nl_cross{0}, byte_merge{0}, err{0};
};
void merges_parse_worker(int tid, int, void* vctx) {
    auto* ctx = static_cast<MergeParseCtx*>(vctx);
    const uint8_t* p = ctx->base + ctx->slice_starts[tid], *end = ctx->base + ctx->slice_starts[tid + 1];
    BpeEngine* eng = ctx->eng; auto& out_v = ctx->slice_parsed[tid];
    out_v.reserve((ctx->slice_starts[tid + 1] - ctx->slice_starts[tid]) / 8 + 64);
    std::vector<uint8_t> ta, tb, tab, raw; ta.reserve(64); tb.reserve(64); tab.reserve(128);
    const bool inv_bl = !eng->is_metaspace;
    while (p < end) {
        skip_ws(p, end); if (p >= end) break; if (*p == ',') { ++p; continue; } if (*p == ']') break;
        bool va = true, vb = true;
        if (ctx->list_format) {
            if (*p != '[') { ctx->err = -10; return; } ++p; skip_ws(p, end);
            if (p >= end || *p != '"') { ctx->err = -11; return; } ++p;
            if (!parse_json_string(p, end, ta, inv_bl, &va)) { ctx->err = -12; return; }
            skip_ws(p, end); if (p >= end || *p != ',') { ctx->err = -13; return; } ++p; skip_ws(p, end);
            if (p >= end || *p != '"') { ctx->err = -14; return; } ++p;
            if (!parse_json_string(p, end, tb, inv_bl, &vb)) { ctx->err = -15; return; }
            skip_ws(p, end); if (p >= end || *p != ']') { ctx->err = -16; return; } ++p;
        } else {
            if (*p != '"') { ctx->err = -17; return; } ++p;
            if (!parse_json_string(p, end, raw, false, nullptr)) { ctx->err = -18; return; }
            const uint8_t* sp = static_cast<const uint8_t*>(std::memchr(raw.data(), ' ', raw.size()));
            if (!sp) { out_v.push_back({UINT32_MAX, 0, 0}); continue; }
            ta.clear(); tb.clear();
            if (eng->is_metaspace) { const uint8_t* rb = raw.data(); ta.assign(rb, sp); tb.assign(sp + 1, rb + raw.size()); }
            else {
                const uint8_t* q = raw.data(), *rend = raw.data() + raw.size();
                while (q < sp) { uint32_t cp = 0; q += decode_utf8(q, sp, cp); if (cp < 324u && g_byte_level_inv[cp] >= 0) ta.push_back(static_cast<uint8_t>(g_byte_level_inv[cp])); else va = false; }
                for (q = sp + 1; q < rend;) { uint32_t cp = 0; q += decode_utf8(q, rend, cp); if (cp < 324u && g_byte_level_inv[cp] >= 0) tb.push_back(static_cast<uint8_t>(g_byte_level_inv[cp])); else vb = false; }
            }
        }
        uint32_t ida = UINT32_MAX, idb = UINT32_MAX, idm = UINT32_MAX;
        if (va && vb) {
            ida = eng->lookup_vocab(ta.data(), ta.size()); idb = eng->lookup_vocab(tb.data(), tb.size());
            if (ida != UINT32_MAX && idb != UINT32_MAX) {
                tab.clear(); tab.insert(tab.end(), ta.begin(), ta.end()); tab.insert(tab.end(), tb.begin(), tb.end());
                idm = eng->lookup_vocab(tab.data(), tab.size());
                if (idm != UINT32_MAX && eng->is_metaspace) {
                    if (ta.back() < 0x80u && tb[0] < 0x80u) {
                        const uint32_t ix = static_cast<uint32_t>(ta.back()) << 7 | tb[0];
                        __atomic_fetch_or(&eng->pair_span[ix >> 6], 1ULL << (ix & 63), __ATOMIC_RELAXED);
                    }
                    bool b_m = tb.size() >= 3 && tb[0] == 0xE2u && tb[1] == 0x96u && tb[2] == 0x81u;
                    bool a_m = ta.size() >= 3 && ta[ta.size() - 3] == 0xE2u && ta[ta.size() - 2] == 0x96u && ta[ta.size() - 1] == 0x81u;
                    if (b_m && !a_m && !ta.empty()) ctx->slice_meta_left[static_cast<size_t>(tid) * 256u + ta.back()] = 1;
                    if ((std::memchr(ta.data(), '\n', ta.size()) != nullptr) != (std::memchr(tb.data(), '\n', tb.size()) != nullptr)) ctx->nl_cross.store(1, std::memory_order_relaxed);
                    if (parse_byte_fallback_tok(ta.data(), ta.size()) >= 0 || parse_byte_fallback_tok(tb.data(), tb.size()) >= 0) ctx->byte_merge.store(1, std::memory_order_relaxed);
                }
            }
        }
        out_v.push_back((idm != UINT32_MAX) ? MParsed{ida, idb, idm} : MParsed{UINT32_MAX, 0, 0});
    }
}
void merges_insert_worker(int tid, int, void* vctx) {
    auto* ctx = static_cast<MergeParseCtx*>(vctx); BpeEngine* eng = ctx->eng;
    uint32_t rank = ctx->slice_rank_bases[tid];
    for (const auto& e : ctx->slice_parsed[tid]) {
        if (e.a != UINT32_MAX) { eng->merged_by_rank[rank] = e.m; eng->insert_pair_atomic(e.a, e.b, rank); }
        ++rank;
    }
}
} // namespace
// Component 2B: AVX2 + ASCII-Fast Pre-Tokenizer, Incremental-Rank BPE, Zero-Copy Chunked Output
namespace {
inline bool is_L(uint8_t c) { return c >= 1 && c <= 3; }
inline bool is_LN(uint8_t c) { return (c >= 1 && c <= 3) || c == 5; }
inline bool is_U(uint8_t c) { return c == 1 || c == 3 || c == 4; }
inline bool is_D(uint8_t c) { return c == 2 || c == 3 || c == 4; }
inline bool is_WS(uint8_t c) { return c == 6; }
inline bool is_NL(uint32_t cp) { return cp == '\r' || cp == '\n'; }
inline bool is_not_rnl_LN(uint32_t cp, uint8_t c) { return !is_NL(cp) && !is_LN(c); }
inline bool is_not_ws_LN(uint8_t c) { return c != 6 && !is_LN(c); }
inline size_t match_contraction(const uint8_t* p, const uint8_t* end) {
    if (p >= end || p[0] != '\'' || end - p < 2) return 0;
    uint8_t c1 = p[1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (end - p >= 3) {
        uint8_t c2 = p[2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}
inline const uint8_t* match_u_star_d_plus(const uint8_t* q, const uint8_t* end) {
    const uint8_t* p = q;
    const uint8_t* last_d_end = nullptr;
    while (p < end) {
        uint32_t cp = 0; int step = decode_utf8(p, end, cp);
        uint8_t c = uni_info(cp) & 7u;
        if (is_U(c)) {
            p += step;
            if (is_D(c)) last_d_end = p;
        } else if (c == 2u) {
            p += step;
            while (p < end) {
                uint32_t cp2 = 0; int st2 = decode_utf8(p, end, cp2);
                if (!is_D(uni_info(cp2) & 7u)) break;
                p += st2;
            }
            return p;
        } else break;
    }
    return last_d_end;
}
inline const uint8_t* match_u_plus_d_star(const uint8_t* q, const uint8_t* end) {
    if (q >= end) return nullptr;
    uint32_t cp = 0; int step = decode_utf8(q, end, cp);
    if (!is_U(uni_info(cp) & 7u)) return nullptr;
    const uint8_t* p = q + step;
    while (p < end) {
        uint32_t cp2 = 0; int st2 = decode_utf8(p, end, cp2);
        if (!is_U(uni_info(cp2) & 7u)) break;
        p += st2;
    }
    while (p < end) {
        uint32_t cp2 = 0; int st2 = decode_utf8(p, end, cp2);
        if (!is_D(uni_info(cp2) & 7u)) break;
        p += st2;
    }
    return p;
}
inline const uint8_t* scan_lower_ascii(const uint8_t* p, const uint8_t* end) {
    while (end - p >= 8) {
        uint64_t v = rd_le64(p);
        uint64_t hi = v & 0x8080808080808080ULL;
        uint64_t lo = v & 0x7F7F7F7F7F7F7F7FULL;
        uint64_t ge_a = (lo + 0x1F1F1F1F1F1F1F1FULL) & 0x8080808080808080ULL;
        uint64_t le_z = (lo + 0x0505050505050505ULL) & 0x8080808080808080ULL;
        uint64_t bad = (hi | ~ge_a | le_z) & 0x8080808080808080ULL;
        if (bad) return p + (__builtin_ctzll(bad) >> 3);
        p += 8;
    }
    while (p < end && static_cast<uint8_t>(*p - 'a') <= 25u) ++p;
    return p;
}
inline const uint8_t* finish_ascii_word(const uint8_t* p, const uint8_t* end, int32_t mode) {
    if (p == end) return p;
    if (*p < 0x80u) {
        if (mode == 1) return p;
        if (mode == 2) return (*p == '\'') ? (p + match_contraction(p, end)) : p;
        if (static_cast<uint8_t>(*p - 'A') > 25u) return p;
    }
    return nullptr;
}
inline const uint8_t* next_pretok_end(const uint8_t* pos, const uint8_t* end, int32_t mode) {
    uint8_t b0 = pos[0];
    if (b0 < 0x80u) {
        if (b0 == ' ' && pos + 1 < end) {
            uint8_t b1 = pos[1];
            if (static_cast<uint8_t>(b1 - 'a') <= 25u) {
                if (const uint8_t* r = finish_ascii_word(scan_lower_ascii(pos + 2, end), end, mode)) return r;
            } else if (static_cast<uint8_t>(b1 - 'A') <= 25u) {
                if (pos + 2 == end) return end;
                uint8_t b2 = pos[2];
                if (static_cast<uint8_t>(b2 - 'a') <= 25u) {
                    if (const uint8_t* r = finish_ascii_word(scan_lower_ascii(pos + 3, end), end, mode)) return r;
                } else if (b2 < 0x80u && static_cast<uint8_t>(b2 - 'A') > 25u) {
                    return (mode == 2 && b2 == '\'') ? (pos + 2 + match_contraction(pos + 2, end)) : (pos + 2);
                }
            } else if (static_cast<uint8_t>(b1 - '0') <= 9u) {
                return pos + 1;
            }
        } else if (static_cast<uint8_t>(b0 - 'a') <= 25u) {
            if (const uint8_t* r = finish_ascii_word(scan_lower_ascii(pos + 1, end), end, mode)) return r;
        } else if (static_cast<uint8_t>(b0 - 'A') <= 25u && pos + 1 < end && static_cast<uint8_t>(pos[1] - 'a') <= 25u) {
            if (const uint8_t* r = finish_ascii_word(scan_lower_ascii(pos + 2, end), end, mode)) return r;
        } else if (static_cast<uint8_t>(b0 - '0') <= 9u) {
            if (mode != 2) return pos + 1;
            const uint8_t* p = pos + 1;
            if (p < end && static_cast<uint8_t>(*p - '0') <= 9u) ++p;
            if (p < end && static_cast<uint8_t>(*p - '0') <= 9u) ++p;
            if (p == end || *p < 0x80u || (p - pos == 3)) return p;
        } else if (g_ascii_cls[b0] == 0u && (pos + 1 == end || pos[1] == ' ' || static_cast<uint8_t>(pos[1] - '0') <= 9u)) {
            return pos + 1;
        } else if (b0 == '\n') {
            const uint8_t* p = pos + 1;
            while (p < end && *p == '\n') ++p;
            if (p == end || (*p < 0x80u && g_ascii_cls[*p] != 6u)) return p;
        }
    }
    uint32_t cp0 = 0;
    int len0 = decode_utf8(pos, end, cp0);
    uint8_t c0 = uni_info(cp0) & 7u;
    if (mode == 0) {
        if (cp0 == '\'') { size_t cl = match_contraction(pos, end); if (cl) return pos + cl; }
        if (is_L(c0)) {
            const uint8_t* p = pos + len0;
            while (p < end) { uint32_t cp = 0; int st = decode_utf8(p, end, cp); if (!is_L(uni_info(cp) & 7u)) break; p += st; }
            return p;
        }
        if (is_not_rnl_LN(cp0, c0) && pos + len0 < end) {
            uint32_t cp1 = 0; int len1 = decode_utf8(pos + len0, end, cp1);
            if (is_L(uni_info(cp1) & 7u)) {
                const uint8_t* p = pos + len0 + len1;
                while (p < end) { uint32_t cp = 0; int st = decode_utf8(p, end, cp); if (!is_L(uni_info(cp) & 7u)) break; p += st; }
                return p;
            }
        }
        if (c0 == 5u) return pos + len0;
        if (is_not_ws_LN(c0)) {
            const uint8_t* p = pos + len0;
            while (p < end) { uint32_t cp = 0; int st = decode_utf8(p, end, cp); if (!is_not_ws_LN(uni_info(cp) & 7u)) break; p += st; }
            while (p < end && (*p == '\r' || *p == '\n')) ++p;
            return p;
        }
        if (cp0 == ' ' && pos + 1 < end) {
            uint32_t cp1 = 0; int len1 = decode_utf8(pos + 1, end, cp1);
            if (is_not_ws_LN(uni_info(cp1) & 7u)) {
                const uint8_t* p = pos + 1 + len1;
                while (p < end) { uint32_t cp = 0; int st = decode_utf8(p, end, cp); if (!is_not_ws_LN(uni_info(cp) & 7u)) break; p += st; }
                while (p < end && (*p == '\r' || *p == '\n')) ++p;
                return p;
            }
        }
    } else {
        const uint8_t* m1 = nullptr;
        if (is_not_rnl_LN(cp0, c0) && pos + len0 < end) m1 = match_u_star_d_plus(pos + len0, end);
        if (!m1) m1 = match_u_star_d_plus(pos, end);
        if (m1) { if (mode == 2) m1 += match_contraction(m1, end); return m1; }
        const uint8_t* m2 = nullptr;
        if (is_not_rnl_LN(cp0, c0) && pos + len0 < end) m2 = match_u_plus_d_star(pos + len0, end);
        if (!m2) m2 = match_u_plus_d_star(pos, end);
        if (m2) { if (mode == 2) m2 += match_contraction(m2, end); return m2; }
        if (c0 == 5u) {
            const uint8_t* p = pos + len0;
            if (mode == 2) {
                for (int k = 1; k < 3 && p < end; ++k) {
                    uint32_t cp = 0; int st = decode_utf8(p, end, cp);
                    if ((uni_info(cp) & 7u) != 5u) break;
                    p += st;
                }
            }
            return p;
        }
        if (is_not_ws_LN(c0)) {
            const uint8_t* p = pos + len0;
            while (p < end) { uint32_t cp = 0; int st = decode_utf8(p, end, cp); if (!is_not_ws_LN(uni_info(cp) & 7u)) break; p += st; }
            while (p < end && (*p == '\r' || *p == '\n' || *p == '/')) ++p;
            return p;
        }
        if (cp0 == ' ' && pos + 1 < end) {
            uint32_t cp1 = 0; int len1 = decode_utf8(pos + 1, end, cp1);
            if (is_not_ws_LN(uni_info(cp1) & 7u)) {
                const uint8_t* p = pos + 1 + len1;
                while (p < end) { uint32_t cp = 0; int st = decode_utf8(p, end, cp); if (!is_not_ws_LN(uni_info(cp) & 7u)) break; p += st; }
                while (p < end && (*p == '\r' || *p == '\n' || *p == '/')) ++p;
                return p;
            }
        }
    }
    if (is_WS(c0)) {
        const uint8_t* p = pos;
        const uint8_t* last_nl_end = nullptr;
        const uint8_t* prev_ws = pos;
        int ws_count = 0;
        while (p < end) {
            uint32_t cp = 0; int st = decode_utf8(p, end, cp);
            if (!is_WS(uni_info(cp) & 7u)) break;
            prev_ws = p; p += st; ++ws_count;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end) return last_nl_end;
        if (p == end) return p;
        return (ws_count >= 2) ? prev_ws : p;
    }
    return pos + len0;
}
static constexpr uint32_t SMALL_TOK_LIMIT = 1u << 19;
static constexpr uint32_t MED16_TOK_LIMIT = 1u << 21;
struct alignas(64) MedSlot {
    uint64_t hash;
    uint32_t toks[4];
    uint8_t blen;
    uint8_t ntoks;
    uint8_t bytes[38];
};
static_assert(sizeof(MedSlot) == 64, "MedSlot must be 64 bytes");
static constexpr size_t MED_CACHE_SIZE = 1024;
static constexpr size_t MED_CACHE_MASK = MED_CACHE_SIZE - 1;
struct LongHeapItem {
    uint32_t rank; int32_t pos;
    bool operator>(const LongHeapItem& o) const { return (rank != o.rank) ? (rank > o.rank) : (pos > o.pos); }
};
struct ThreadCaches {
    std::vector<MedSlot> med;
    std::vector<uint32_t> long_sym;
    std::vector<int32_t> long_prev, long_next;
    std::vector<LongHeapItem> long_heap;
    ThreadCaches() : med(MED_CACHE_SIZE) {}
};
inline uint64_t load_le_small(const uint8_t* p, size_t len) { uint64_t w = 0; std::memcpy(&w, p, len); return w; }
inline uint64_t load_le_small_fast(const uint8_t* p, size_t len, bool safe8) {
    return safe8 ? (rd_le64(p) & (~0ULL >> (64u - (len << 3)))) : load_le_small(p, len);
}
inline uint64_t small_hash(uint64_t w, size_t len) { return (w ^ (static_cast<uint64_t>(len) << 56)) * 0x9E3779B97F4A7C15ULL; }
inline uint64_t m16_set_index(uint64_t w0, uint64_t w1, size_t len) {
    return ((w0 ^ (w1 * 0x9E3779B97F4A7C15ULL) ^ (len << 56)) * 0xBF58476D1CE4E5B9ULL) >> (64 - M16_SET_BITS);
}
struct SlabArena {
    struct Slab { int32_t* ptr; size_t cap, used, alloc_bytes; int is_mmap; };
    std::vector<Slab> slabs; size_t default_cap = 16 * 1024 * 1024;
    int32_t* ensure_space(size_t need) {
        if (slabs.empty() || slabs.back().used + need > slabs.back().cap) {
            size_t cap = std::max(default_cap, need + (1 << 20)), ab = 0; int is_mm = 0;
            auto* p = static_cast<int32_t*>(alloc_huge(cap * sizeof(int32_t), &is_mm, &ab));
            slabs.push_back({p, ab / sizeof(int32_t), 0, ab, is_mm});
        }
        return slabs.back().ptr + slabs.back().used;
    }
    void commit(size_t n) { slabs.back().used += n; }
};
inline bool pair_span_joined(const BpeEngine& eng, uint8_t a, uint8_t b) {
    const uint32_t ix = (static_cast<uint32_t>(a) << 7) | b;
    return ((eng.pair_span[ix >> 6] >> (ix & 63)) & 1u) != 0;
}
inline const uint8_t* next_metaspace_end(const BpeEngine& eng, const uint8_t* pos, const uint8_t* end) {
    const uint8_t b0 = *pos;
    if (!eng.nl_cross_merge && b0 == '\n') {
        const uint8_t* p = pos + 1;
        while (p < end && *p == '\n') ++p;
        return p;
    }
    if (b0 < 0x80u) {
        if (b0 == ' ' && pos + 1 < end && static_cast<uint8_t>((pos[1] | 0x20u) - 'a') <= 25u) {
            const uint8_t* p = scan_lower_ascii(pos + 2, end);
            if (p == end) return p;
            const uint8_t c = *p;
            if ((c == ' ' && !eng.meta_cross_left[p[-1]]) || (c == '\n' && !eng.nl_cross_merge) ||
                (c < 0x80u && c != ' ' && !pair_span_joined(eng, p[-1], c))) return p;
        } else if (static_cast<uint8_t>((b0 | 0x20u) - 'a') <= 25u) {
            const uint8_t* p = scan_lower_ascii(pos + 1, end);
            if (p == end) return p;
            const uint8_t c = *p;
            if ((c == ' ' && !eng.meta_cross_left[p[-1]]) || (c == '\n' && !eng.nl_cross_merge) ||
                (c < 0x80u && c != ' ' && !pair_span_joined(eng, p[-1], c))) return p;
        } else if (b0 != ' ') {
            if (pos + 1 == end) return end;
            const uint8_t c = pos[1];
            if ((c == ' ' && !eng.meta_cross_left[b0]) || (c == '\n' && !eng.nl_cross_merge) ||
                (c < 0x80u && c != ' ' && !pair_span_joined(eng, b0, c))) return pos + 1;
        }
    }
    const uint8_t* p = pos;
    uint32_t prev = 0x80u;
    while (p < end && *p == ' ') { prev = ' '; ++p; }
    while (p < end) {
        const uint8_t c = *p;
        if (c >= 0x80u) {
            uint32_t cp = 0;
            p += decode_utf8(p, end, cp);
            prev = 0x80u;
            continue;
        }
        if (c == ' ') {
            if (p > pos) {
                const uint8_t lb = p[-1];
                if (lb != ' ' && !eng.meta_cross_left[lb] &&
                    !(p - pos >= 3 && p[-3] == 0xE2u && p[-2] == 0x96u && lb == 0x81u)) {
                    return p;
                }
            }
            while (p < end && *p == ' ') ++p;
            prev = ' ';
            continue;
        }
        if (c == '\n' && !eng.nl_cross_merge) return p;
        if (prev < 0x80u && prev != ' ' && !pair_span_joined(eng, static_cast<uint8_t>(prev), c)) return p;
        prev = c;
        ++p;
    }
    return p;
}
inline int init_metaspace_syms(const BpeEngine& eng, const uint8_t* ptr, size_t len, uint32_t* syms) {
    const uint8_t* q = ptr;
    const uint8_t* end = ptr + len;
    int n = 0;
    while (q < end) {
        uint8_t b = *q;
        if (b < 0x80u) {
            if (b == ' ') syms[n++] = eng.meta_token_id;
            else { uint32_t cid = eng.ascii_char_id[b]; syms[n++] = (cid != UINT32_MAX) ? cid : eng.byte_token_id[b]; }
            ++q;
        } else {
            uint32_t cp = 0;
            int step = decode_utf8(q, end, cp);
            uint32_t vid = eng.lookup_vocab(q, static_cast<size_t>(step));
            if (vid != UINT32_MAX) syms[n++] = vid;
            else for (int k = 0; k < step; ++k) syms[n++] = eng.byte_token_id[q[k]];
            q += step;
        }
    }
    return n;
}
inline int bpe_merge_inline(const BpeEngine& eng, uint32_t* syms, uint32_t* pr, int n) {
    if (n <= 1) return n;
    for (int i = 0; i + 1 < n; ++i) eng.prefetch_pair(syms[i], syms[i + 1]);
    for (int i = 0; i + 1 < n; ++i) if (!eng.lookup_pair(syms[i], syms[i + 1], pr[i])) pr[i] = UINT32_MAX;
    while (n > 1) {
        uint32_t best_rank = UINT32_MAX;
        int best_pos = -1;
        for (int i = 0; i + 1 < n; ++i) if (pr[i] < best_rank) { best_rank = pr[i]; best_pos = i; }
        if (best_pos < 0) break;
        uint32_t merged = eng.merged_by_rank[best_rank];
        if (best_pos > 0) eng.prefetch_pair(syms[best_pos - 1], merged);
        if (best_pos + 2 < n) eng.prefetch_pair(merged, syms[best_pos + 2]);
        syms[best_pos] = merged;
        --n;
        for (int i = best_pos + 1; i < n; ++i) syms[i] = syms[i + 1];
        for (int i = best_pos + 1; i + 1 < n; ++i) pr[i] = pr[i + 1];
        if (best_pos > 0 && !eng.lookup_pair(syms[best_pos - 1], merged, pr[best_pos - 1])) pr[best_pos - 1] = UINT32_MAX;
        if (best_pos + 1 < n && !eng.lookup_pair(merged, syms[best_pos + 1], pr[best_pos])) pr[best_pos] = UINT32_MAX;
    }
    return n;
}
// The vocabulary id when `ptr[0..len)` merges down to that one token, else UINT32_MAX. Without ignore_merges the
// walk of a vocabulary token is run once, recorded in its slot, and never again. Metaspace vocabularies skip it:
// measured 14% slower there, where merging a short piece beats probing the vocabulary.
inline uint32_t single_token(const BpeEngine& eng, const uint8_t* ptr, size_t len) {
    if (eng.ignore_merges) return eng.lookup_vocab(ptr, len);
    if (eng.is_metaspace) return UINT32_MAX;
    VocabSlot* slot = eng.find_vocab_slot(ptr, len);
    if (!slot || len > 64) return UINT32_MAX;
    uint8_t st = __atomic_load_n(&slot->vstate, __ATOMIC_RELAXED);
    if (st == 0) {
        uint32_t syms[64], pr[64];
        for (size_t i = 0; i < len; ++i) syms[i] = eng.byte_token_id[ptr[i]];
        int n = bpe_merge_inline(eng, syms, pr, static_cast<int>(len));
        st = (n == 1 && syms[0] == slot->id) ? 1 : 2;
        __atomic_store_n(&slot->vstate, st, __ATOMIC_RELAXED);
    }
    return st == 1 ? slot->id : UINT32_MAX;
}
inline int compute_short(const BpeEngine& eng, const uint8_t* ptr, size_t len, uint32_t* syms) {
    uint32_t vid = eng.ignore_merges ? eng.lookup_vocab(ptr, len) : UINT32_MAX;
    if (vid != UINT32_MAX) { syms[0] = vid; return 1; }
    uint32_t pr[16];
    int n = eng.is_metaspace ? init_metaspace_syms(eng, ptr, len, syms) : static_cast<int>(len);
    if (!eng.is_metaspace) for (int i = 0; i < n; ++i) syms[i] = eng.byte_token_id[ptr[i]];
    return bpe_merge_inline(eng, syms, pr, n);
}
__attribute__((noinline)) void bpe_encode_small_shared(
    const BpeEngine& eng, const uint8_t* ptr, size_t len, uint64_t w0, uint64_t h, int32_t*& out
) {
    SharedSmallSet& set = eng.sm_cache[h >> (64 - SM_SET_BITS)];
    for (int k = 0; k < 4; ++k) {
        const uint64_t pk = set.s[k].packed.load(std::memory_order_acquire);
        if (pk == 0) break;
        if ((pk >> 59) == len && set.s[k].w == w0) {
            out[0] = static_cast<int32_t>(pk & 0x7FFFFu);
            out[1] = static_cast<int32_t>((pk >> 19) & 0x7FFFFu);
            out[2] = static_cast<int32_t>((pk >> 38) & 0x7FFFFu);
            out += (pk >> 57) & 3u;
            return;
        }
    }
    uint32_t syms[16];
    const int n = compute_short(eng, ptr, len, syms);
    if (n <= 3 && syms[0] < SMALL_TOK_LIMIT && (n < 2 || syms[1] < SMALL_TOK_LIMIT) && (n < 3 || syms[2] < SMALL_TOK_LIMIT)) {
        const uint64_t t1 = (n >= 2) ? static_cast<uint64_t>(syms[1]) : 0ULL;
        const uint64_t t2 = (n == 3) ? static_cast<uint64_t>(syms[2]) : 0ULL;
        const uint64_t pk = static_cast<uint64_t>(syms[0]) | (t1 << 19) | (t2 << 38)
            | (static_cast<uint64_t>(n) << 57) | (static_cast<uint64_t>(len) << 59);
        for (int k = 0; k < 4; ++k) {
            uint64_t cur = set.s[k].packed.load(std::memory_order_acquire);
            if (cur == 0 && set.s[k].packed.compare_exchange_strong(cur, 1, std::memory_order_acquire)) {
                set.s[k].w = w0;
                set.s[k].packed.store(pk, std::memory_order_release);
                break;
            }
            if ((cur >> 59) == len && set.s[k].w == w0) break;
        }
    }
    for (int i = 0; i < n; ++i) *out++ = static_cast<int32_t>(syms[i]);
}
__attribute__((noinline)) void bpe_encode_long_direct(
    const BpeEngine& eng, const uint8_t* ptr, size_t len, uint64_t w0, uint64_t w1, ThreadCaches& tc, int32_t*& out
) {
    if (len <= 16) {
        SharedMed16Set& set = eng.m16_cache[m16_set_index(w0, w1, len)];
        for (size_t k = 0; k < M16_WAYS; ++k) {
            const uint64_t tg = set.s[k].tag.load(std::memory_order_acquire);
            if (tg == 0) break;
            if ((tg & 0xFFu) == len && set.s[k].w0 == w0 && set.s[k].w1 == w1) {
                const uint64_t pk = set.s[k].packed;
                out[0] = static_cast<int32_t>(pk & 0x1FFFFFu);
                out[1] = static_cast<int32_t>((pk >> 21) & 0x1FFFFFu);
                out[2] = static_cast<int32_t>((pk >> 42) & 0x1FFFFFu);
                out[3] = static_cast<int32_t>(tg >> 16);
                out += (tg >> 8) & 0xFFu;
                return;
            }
        }
        uint32_t syms[16];
        const int n = compute_short(eng, ptr, len, syms);
        if (n <= 4 && syms[0] < MED16_TOK_LIMIT && (n < 2 || syms[1] < MED16_TOK_LIMIT) && (n < 3 || syms[2] < MED16_TOK_LIMIT)) {
            const uint64_t t1 = (n >= 2) ? static_cast<uint64_t>(syms[1]) : 0ULL;
            const uint64_t t2 = (n >= 3) ? static_cast<uint64_t>(syms[2]) : 0ULL;
            const uint64_t pk = static_cast<uint64_t>(syms[0]) | (t1 << 21) | (t2 << 42);
            const uint64_t tg = (n == 4 ? (static_cast<uint64_t>(syms[3]) << 16) : 0ULL) | (static_cast<uint64_t>(n) << 8) | len;
            for (size_t k = 0; k < M16_WAYS; ++k) {
                uint64_t cur = set.s[k].tag.load(std::memory_order_acquire);
                if (cur == 0 && set.s[k].tag.compare_exchange_strong(cur, 1, std::memory_order_acquire)) {
                    set.s[k].w0 = w0; set.s[k].w1 = w1; set.s[k].packed = pk;
                    set.s[k].tag.store(tg, std::memory_order_release);
                    break;
                }
                if ((cur & 0xFFu) == len && set.s[k].w0 == w0 && set.s[k].w1 == w1) break;
            }
        }
        for (int i = 0; i < n; ++i) *out++ = static_cast<int32_t>(syms[i]);
        return;
    }
    uint64_t h = 0; MedSlot* mslot = nullptr;
    if (len <= 38) {
        h = hash_bytes(ptr, len); mslot = &tc.med[h & MED_CACHE_MASK];
        if (mslot->blen == static_cast<uint8_t>(len) && mslot->hash == h && std::memcmp(mslot->bytes, ptr, len) == 0) {
            out[0] = static_cast<int32_t>(mslot->toks[0]); out[1] = static_cast<int32_t>(mslot->toks[1]);
            out[2] = static_cast<int32_t>(mslot->toks[2]); out[3] = static_cast<int32_t>(mslot->toks[3]);
            out += mslot->ntoks; return;
        }
    }
    if (uint32_t vid = single_token(eng, ptr, len); vid != UINT32_MAX) {
        if (mslot) { mslot->hash = h; mslot->blen = static_cast<uint8_t>(len); mslot->ntoks = 1; mslot->toks[0] = vid; std::memcpy(mslot->bytes, ptr, len); }
        *out++ = static_cast<int32_t>(vid); return;
    }
    if (len <= 64) {
        uint32_t syms[64], pr[64];
        int n = eng.is_metaspace ? init_metaspace_syms(eng, ptr, len, syms) : static_cast<int>(len);
        if (!eng.is_metaspace) for (int i = 0; i < n; ++i) syms[i] = eng.byte_token_id[ptr[i]];
        n = bpe_merge_inline(eng, syms, pr, n);
        if (mslot && n >= 1 && n <= 4) {
            mslot->hash = h; mslot->blen = static_cast<uint8_t>(len); mslot->ntoks = static_cast<uint8_t>(n);
            for (int i = 0; i < n; ++i) mslot->toks[i] = syms[i];
            std::memcpy(mslot->bytes, ptr, len);
        }
        for (int i = 0; i < n; ++i) *out++ = static_cast<int32_t>(syms[i]);
        return;
    }
    auto& sym = tc.long_sym; auto& prev = tc.long_prev; auto& next = tc.long_next; auto& heap = tc.long_heap;
    sym.resize(len); size_t n = len;
    if (eng.is_metaspace) { n = static_cast<size_t>(init_metaspace_syms(eng, ptr, len, sym.data())); sym.resize(n); }
    else for (size_t i = 0; i < len; ++i) sym[i] = eng.byte_token_id[ptr[i]];
    if (n == 0) return;
    prev.resize(n); next.resize(n);
    for (size_t i = 0; i < n; ++i) { prev[i] = static_cast<int32_t>(i) - 1; next[i] = (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1; }
    heap.clear(); auto cmp = std::greater<LongHeapItem>{};
    for (size_t i = 0; i + 1 < n; ++i) { uint32_t r; if (eng.lookup_pair(sym[i], sym[i + 1], r)) heap.push_back({r, static_cast<int32_t>(i)}); }
    std::make_heap(heap.begin(), heap.end(), cmp);
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp); LongHeapItem top = heap.back(); heap.pop_back();
        int32_t p = top.pos; if (sym[p] == UINT32_MAX) continue;
        int32_t q = next[p]; if (q < 0 || sym[q] == UINT32_MAX) continue;
        uint32_t r; if (!eng.lookup_pair(sym[p], sym[q], r) || r != top.rank) continue;
        sym[p] = eng.merged_by_rank[r]; sym[q] = UINT32_MAX;
        int32_t nq = next[q]; next[p] = nq; if (nq >= 0) prev[nq] = p;
        int32_t pp = prev[p];
        if (pp >= 0 && eng.lookup_pair(sym[pp], sym[p], r)) { heap.push_back({r, pp}); std::push_heap(heap.begin(), heap.end(), cmp); }
        if (nq >= 0 && eng.lookup_pair(sym[p], sym[nq], r)) { heap.push_back({r, p}); std::push_heap(heap.begin(), heap.end(), cmp); }
    }
    for (int32_t i = 0; i >= 0; i = next[i]) *out++ = static_cast<int32_t>(sym[i]);
}
template <class NextEnd>
inline void encode_pieces(const BpeEngine& eng, const uint8_t* p, const uint8_t* end, ThreadCaches& tc, int32_t*& out, NextEnd next_end) {
    constexpr int kBatch = 48, kCap = kBatch + 18;
    const uint8_t* starts[kCap]; uint64_t ws[kCap], hs[kCap];
#ifdef __AVX2__
    const bool simd_ok = eng.plain_ascii_fast, cd_ok = eng.plain_cd_ok;
    const __m256i v_sp = _mm256_set1_epi8(' '), v_lo = _mm256_set1_epi8(31), v_up = _mm256_set1_epi8(63);
    const __m256i v_lim = _mm256_set1_epi8(-102), v_cm = _mm256_set1_epi8(','), v_dt = _mm256_set1_epi8('.');
#endif
    while (p < end) {
        int n = 0; const uint8_t* q = p;
        while (q < end && n < kBatch) {
#ifdef __AVX2__
            if (simd_ok && end - q >= 40) {
                uint8_t c0 = *q;
                if (c0 == ' ' || static_cast<uint8_t>(c0 - 'a') <= 25u || static_cast<uint8_t>(c0 - 'A') <= 25u) {
                    __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q));
                    uint32_t m_lo = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_lim, _mm256_add_epi8(x, v_lo))));
                    uint32_t m_up = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpgt_epi8(v_lim, _mm256_add_epi8(x, v_up))));
                    uint32_t m_sp = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, v_sp)));
                    uint32_t m_cd = cd_ok ? static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(x, v_cm), _mm256_cmpeq_epi8(x, v_dt)))) : 0u;
                    uint32_t m_wsp = m_sp & ((m_lo | m_up) >> 1), m_ok_up = m_up & ((m_sp << 1) | 1u) & ((m_lo | m_sp) >> 1);
                    uint32_t m_ok_cd = m_cd & (m_lo << 1) & (m_sp >> 1), m_bad = ~(m_lo | m_ok_up | m_wsp | m_ok_cd);
                    int bad = m_bad ? __builtin_ctz(m_bad) : 32;
                    uint32_t m_bnd = ((m_wsp | m_ok_cd) & ~1u) & (bad == 32 ? ~0u : ((1u << bad) - 1u));
                    if (bad > 0 && bad < 32 && ((m_sp >> bad) & 1u) && (((m_lo | m_ok_up | m_ok_cd) >> (bad - 1)) & 1u)) m_bnd |= (1u << bad);
                    if (m_bnd) {
                        int prev = 0;
                        do {
                            int cur = __builtin_ctz(m_bnd); m_bnd &= m_bnd - 1;
                            const uint8_t* sp = q + prev; const size_t len = static_cast<size_t>(cur - prev);
                            if (__builtin_expect(len <= 8, 1)) {
                                const uint64_t w0 = rd_le64(sp) & (~0ULL >> (64u - (len << 3))), h = small_hash(w0, len);
                                ws[n] = w0; hs[n] = h; __builtin_prefetch(&eng.sm_cache[h >> (64 - SM_SET_BITS)]);
                            } else if (len <= 16) {
                                const uint64_t w0 = rd_le64(sp), w1 = rd_le64(sp + len - 8);
                                ws[n] = w0; hs[n] = w1; __builtin_prefetch(&eng.m16_cache[m16_set_index(w0, w1, len)]);
                            }
                            starts[n++] = sp; prev = cur;
                        } while (m_bnd);
                        q += prev; continue;
                    }
                }
            }
#endif
            const uint8_t* pe = next_end(q); const size_t len = static_cast<size_t>(pe - q);
            if (__builtin_expect(len <= 8, 1)) {
                const uint64_t w0 = load_le_small_fast(q, len, (end - q) >= 8), h = small_hash(w0, len);
                ws[n] = w0; hs[n] = h; __builtin_prefetch(&eng.sm_cache[h >> (64 - SM_SET_BITS)]);
            } else if (len <= 16) {
                const uint64_t w0 = rd_le64(q), w1 = rd_le64(q + len - 8);
                ws[n] = w0; hs[n] = w1; __builtin_prefetch(&eng.m16_cache[m16_set_index(w0, w1, len)]);
            }
            starts[n++] = q; q = pe;
        }
        starts[n] = q;
        for (int i = 0; i < n; ++i) {
            const uint8_t* sp = starts[i]; const size_t len = static_cast<size_t>(starts[i + 1] - sp);
            if (__builtin_expect(len <= 8, 1)) {
                const uint64_t w0 = ws[i], h = hs[i];
                const SharedSmallSet& set = eng.sm_cache[h >> (64 - SM_SET_BITS)];
                const uint64_t pk0 = set.s[0].packed.load(std::memory_order_acquire);
                if (__builtin_expect((pk0 >> 59) == len && set.s[0].w == w0, 1)) {
                    out[0] = static_cast<int32_t>(pk0 & 0x7FFFFu); out[1] = static_cast<int32_t>((pk0 >> 19) & 0x7FFFFu);
                    out[2] = static_cast<int32_t>((pk0 >> 38) & 0x7FFFFu); out += (pk0 >> 57) & 3u;
                } else {
                    const uint64_t pk1 = set.s[1].packed.load(std::memory_order_acquire);
                    if (__builtin_expect((pk1 >> 59) == len && set.s[1].w == w0, 1)) {
                        out[0] = static_cast<int32_t>(pk1 & 0x7FFFFu); out[1] = static_cast<int32_t>((pk1 >> 19) & 0x7FFFFu);
                        out[2] = static_cast<int32_t>((pk1 >> 38) & 0x7FFFFu); out += (pk1 >> 57) & 3u;
                    } else if (len == 1) { *out++ = eng.single_byte_id[*sp]; }
                    else { bpe_encode_small_shared(eng, sp, len, w0, h, out); }
                }
            } else if (len <= 16) {
                const uint64_t w0 = ws[i], w1 = hs[i];
                const SharedMed16Set& set = eng.m16_cache[m16_set_index(w0, w1, len)];
                const uint64_t tg0 = set.s[0].tag.load(std::memory_order_acquire);
                if (__builtin_expect((tg0 & 0xFFu) == len && set.s[0].w0 == w0 && set.s[0].w1 == w1, 1)) {
                    const uint64_t pk = set.s[0].packed;
                    out[0] = static_cast<int32_t>(pk & 0x1FFFFFu); out[1] = static_cast<int32_t>((pk >> 21) & 0x1FFFFFu);
                    out[2] = static_cast<int32_t>((pk >> 42) & 0x1FFFFFu); out[3] = static_cast<int32_t>(tg0 >> 16); out += (tg0 >> 8) & 0xFFu;
                } else {
                    const uint64_t tg1 = set.s[1].tag.load(std::memory_order_acquire);
                    if (__builtin_expect((tg1 & 0xFFu) == len && set.s[1].w0 == w0 && set.s[1].w1 == w1, 1)) {
                        const uint64_t pk = set.s[1].packed;
                        out[0] = static_cast<int32_t>(pk & 0x1FFFFFu); out[1] = static_cast<int32_t>((pk >> 21) & 0x1FFFFFu);
                        out[2] = static_cast<int32_t>((pk >> 42) & 0x1FFFFFu); out[3] = static_cast<int32_t>(tg1 >> 16); out += (tg1 >> 8) & 0xFFu;
                    } else { bpe_encode_long_direct(eng, sp, len, w0, w1, tc, out); }
                }
            } else { bpe_encode_long_direct(eng, sp, len, ws[i], hs[i], tc, out); }
        }
        p = q;
    }
}
inline void encode_segment(const BpeEngine& eng, const uint8_t* p, const uint8_t* end, ThreadCaches& tc, int32_t*& out) {
    if (eng.is_metaspace) {
        encode_pieces(eng, p, end, tc, out, [&](const uint8_t* q) { return next_metaspace_end(eng, q, end); });
        return;
    }
    const int32_t mode = eng.regex_mode;
    encode_pieces(eng, p, end, tc, out, [&](const uint8_t* q) { return next_pretok_end(q, end, mode); });
}
inline const uint8_t* skip_ascii(const uint8_t* p, const uint8_t* end) {
#ifdef __AVX2__
    while (end - p >= 32) {
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))));
        if (m) return p + __builtin_ctz(m);
        p += 32;
    }
#elif defined(__ARM_NEON)
    while (end - p >= 16) {
        uint64x2_t l = vreinterpretq_u64_u8(vandq_u8(vld1q_u8(p), vdupq_n_u8(0x80u)));
        uint64_t lo = vgetq_lane_u64(l, 0), hi = vgetq_lane_u64(l, 1);
        if (lo | hi) return p + (lo ? (__builtin_ctzll(lo) >> 3) : (8 + (__builtin_ctzll(hi) >> 3)));
        p += 16;
    }
#endif
    while (p < end && *p < 0x80u) ++p;
    return p;
}
inline int decode_utf8_strict(const uint8_t* p, const uint8_t* end, uint32_t& cp) {
    uint8_t b0 = p[0];
    if (b0 < 0x80u) { cp = b0; return 1; }
    if (b0 >= 0xC2u && b0 <= 0xDFu && end - p >= 2 && (p[1] & 0xC0u) == 0x80u) { cp = ((b0 & 0x1Fu) << 6) | (p[1] & 0x3Fu); return 2; }
    if (b0 >= 0xE0u && b0 <= 0xEFu && end - p >= 3 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) {
        cp = ((b0 & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) return 3;
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && end - p >= 4 && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) {
        cp = ((b0 & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) return 4;
    }
    return 0;
}
inline bool nfc_pack_windows(const uint8_t* row, const uint8_t* end, std::vector<uint8_t>& out) {
    const uint8_t *from = nullptr, *to = nullptr;
    for (const uint8_t* p = skip_ascii(row, end); p < end; p = skip_ascii(p, end)) {
        uint32_t cp = 0; const int st = decode_utf8_strict(p, end, cp);
        if (st == 0) return false;
        if (uni_info(cp) & 8u) {
            const uint8_t* a = p;
            if (a > row) { --a; while (a > row && (*a & 0xC0u) == 0x80u) --a; }
            const uint8_t* b = p + st; uint32_t c2 = 0;
            if (b < end) { int s2 = decode_utf8_strict(b, end, c2); if (s2 == 0) return false; b += s2; }
            if (from && a <= to) to = b;
            else { if (from) { out.insert(out.end(), from, to); out.push_back(0); } from = a; to = b; }
        }
        p += st;
    }
    if (from) { out.insert(out.end(), from, to); out.push_back(0); }
    return true;
}
inline bool ascii_and_no_byte(const uint8_t* p, const uint8_t* end, uint8_t trig) {
#ifdef __AVX2__
    const __m256i vt = _mm256_set1_epi8(static_cast<char>(trig));
    while (end - p >= 32) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        if (_mm256_movemask_epi8(_mm256_or_si256(x, _mm256_cmpeq_epi8(x, vt)))) return false;
        p += 32;
    }
#endif
    while (p < end) { if (*p >= 0x80u || *p == trig) return false; ++p; }
    return true;
}
inline const uint8_t* find_trigger2(const uint8_t* p, const uint8_t* end, uint8_t b0, uint8_t b1) {
#ifdef __AVX2__
    __m256i v0 = _mm256_set1_epi8(static_cast<char>(b0)), v1 = _mm256_set1_epi8(static_cast<char>(b1));
    while (end - p >= 64) {
        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)), x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
        uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(x0, v0), _mm256_cmpeq_epi8(x0, v1))));
        if (m0) return p + __builtin_ctz(m0);
        uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(x1, v0), _mm256_cmpeq_epi8(x1, v1))));
        if (m1) return p + 32 + __builtin_ctz(m1);
        p += 64;
    }
    while (end - p >= 32) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpeq_epi8(x, v0), _mm256_cmpeq_epi8(x, v1))));
        if (m) return p + __builtin_ctz(m);
        p += 32;
    }
#elif defined(__ARM_NEON)
    uint8x16_t v0 = vdupq_n_u8(b0), v1 = vdupq_n_u8(b1);
    while (end - p >= 16) {
        uint64x2_t l = vreinterpretq_u64_u8(vorrq_u8(vceqq_u8(vld1q_u8(p), v0), vceqq_u8(vld1q_u8(p), v1)));
        uint64_t lo = vgetq_lane_u64(l, 0), hi = vgetq_lane_u64(l, 1);
        if (lo) return p + (__builtin_ctzll(lo) >> 3);
        if (hi) return p + 8 + (__builtin_ctzll(hi) >> 3);
        p += 16;
    }
#endif
    while (p < end && *p != b0 && *p != b1) ++p;
    return p;
}
inline void encode_document(const BpeEngine& eng, const uint8_t* doc, size_t len, ThreadCaches& tc, int32_t*& out) {
    const uint8_t *seg = doc, *end = doc + len;
    if (eng.added.empty()) { encode_segment(eng, seg, end, tc, out); return; }
    const uint8_t* scan = seg;
    while (scan < end) {
        if (eng.num_distinct_first == 1) { const void* hit = std::memchr(scan, eng.distinct_first_bytes[0], static_cast<size_t>(end - scan)); if (!hit) break; scan = static_cast<const uint8_t*>(hit); }
        else if (eng.num_distinct_first == 2) { scan = find_trigger2(scan, end, eng.distinct_first_bytes[0], eng.distinct_first_bytes[1]); if (scan >= end) break; }
        else { while (scan < end && !eng.added_first[*scan]) ++scan; if (scan >= end) break; }
        bool matched = false;
        if (scan + 1 < end) {
            uint32_t pair2 = (static_cast<uint32_t>(scan[0]) << 8) | static_cast<uint32_t>(scan[1]);
            if ((eng.added_bloom2[pair2 >> 6] >> (pair2 & 63)) & 1ULL) {
                size_t rem = static_cast<size_t>(end - scan);
                for (uint32_t ai : eng.added_by_first[scan[0]]) {
                    const auto& at = eng.added[ai];
                    if (at.content.size() <= rem && std::memcmp(scan, at.content.data(), at.content.size()) == 0) {
                        if (scan > seg) encode_segment(eng, seg, scan, tc, out);
                        *out++ = static_cast<int32_t>(at.id); scan += at.content.size(); seg = scan; matched = true; break;
                    }
                }
            }
        }
        if (!matched) ++scan;
    }
    if (seg < end) encode_segment(eng, seg, end, tc, out);
}
struct InputChunkDesc {
    const void* offsets_ptr; const uint8_t* data_ptr; const uint8_t* validity_ptr;
    int64_t array_offset, num_rows; int32_t is_large, _pad;
};
struct OutputListChunkDesc { void *offsets_ptr, *values_ptr; int64_t num_rows, num_tokens; };
struct SlabDesc { void* ptr; uint64_t bytes; int32_t is_mmap, _pad; };
struct WorkBlock { int32_t chunk_idx; int64_t row_start, row_end, global_row_base; };
struct ChunkedEncodeCtx {
    const BpeEngine* eng = nullptr; const InputChunkDesc* chunks = nullptr;
    const std::vector<WorkBlock>* blocks = nullptr; std::vector<SlabArena>* arenas = nullptr;
    OutputListChunkDesc* out_chunks = nullptr; int32_t* off_pool = nullptr;
    const std::vector<int64_t>* off_bases = nullptr; std::vector<std::vector<uint8_t>>* nfc_per_thread = nullptr;
    int32_t eos_id = -1, add_eos = 0, cap = -1; std::atomic<size_t> next_blk{0}; std::atomic<int> bad_utf8{0};
};
void encode_chunked_worker(int tid, int, void* vctx) {
    auto* ctx = static_cast<ChunkedEncodeCtx*>(vctx);
    const BpeEngine& eng = *ctx->eng; const size_t nb = ctx->blocks->size();
    SlabArena& arena = (*ctx->arenas)[tid]; auto& nfc_buf = (*ctx->nfc_per_thread)[tid];
    ThreadCaches tc;
    while (true) {
        size_t bi = ctx->next_blk.fetch_add(1, std::memory_order_relaxed);
        if (bi >= nb || ctx->bad_utf8.load(std::memory_order_relaxed)) break;
        const WorkBlock& wb = (*ctx->blocks)[bi]; const InputChunkDesc& ch = ctx->chunks[wb.chunk_idx];
        int32_t* offs = ctx->off_pool + (*ctx->off_bases)[bi];
        int64_t r0 = wb.row_start + ch.array_offset, r1 = wb.row_end + ch.array_offset;
        int64_t blk_bytes = ch.is_large
            ? (static_cast<const int64_t*>(ch.offsets_ptr)[r1] - static_cast<const int64_t*>(ch.offsets_ptr)[r0])
            : static_cast<int64_t>(static_cast<const int32_t*>(ch.offsets_ptr)[r1] - static_cast<const int32_t*>(ch.offsets_ptr)[r0]);
        size_t max_toks = static_cast<size_t>(std::max<int64_t>(0, blk_bytes) + (wb.row_end - wb.row_start) + 16);
        int32_t* blk_start = arena.ensure_space(max_toks); int32_t* out = blk_start;
        int64_t kept = 0;
        for (int64_t r = wb.row_start; r < wb.row_end; ++r) {
            int64_t ar = r + ch.array_offset;
            if (ch.validity_ptr && !((ch.validity_ptr[ar >> 3] >> (ar & 7)) & 1u)) continue;
            int64_t o0, o1;
            if (ch.is_large) { const auto* op = static_cast<const int64_t*>(ch.offsets_ptr); o0 = op[ar]; o1 = op[ar + 1]; }
            else { const auto* op = static_cast<const int32_t*>(ch.offsets_ptr); o0 = op[ar]; o1 = op[ar + 1]; }
            if (o1 <= o0) continue;
            const uint8_t* ptr = ch.data_ptr + o0; size_t slen = static_cast<size_t>(o1 - o0);
            int32_t* row_start = out;
            if (eng.needs_nfc && eng.num_distinct_first == 1 && ascii_and_no_byte(ptr, ptr + slen, eng.distinct_first_bytes[0])) {
                encode_segment(eng, ptr, ptr + slen, tc, out);
            } else {
                if (eng.needs_nfc && !nfc_pack_windows(ptr, ptr + slen, nfc_buf)) { ctx->bad_utf8.store(1, std::memory_order_relaxed); return; }
                encode_document(eng, ptr, slen, tc, out);
            }
            int64_t ntok = out - row_start;
            if (ctx->cap >= 0 && ntok > ctx->cap) { out = row_start + ctx->cap; ntok = ctx->cap; }
            if (ctx->add_eos) { *out++ = ctx->eos_id; ++ntok; } else if (ntok == 0) continue;
            offs[kept++] = static_cast<int32_t>(row_start - blk_start);
        }
        int64_t cur_tok = out - blk_start; offs[kept] = static_cast<int32_t>(cur_tok);
        arena.commit(static_cast<size_t>(cur_tok));
        ctx->out_chunks[bi] = {offs, (cur_tok > 0) ? blk_start : nullptr, kept, cur_tok};
    }
}
} // namespace
extern "C" {
int hastega_init_unicode_table(const uint16_t* s1, const uint8_t* s2, int32_t num_pages) {
    if (num_pages <= 0 || num_pages > 256) return -1;
    init_static_tables();
    std::memcpy(g_uni_s1, s1, sizeof(g_uni_s1));
    std::memcpy(g_uni_s2, s2, static_cast<size_t>(num_pages) * 128);
    g_uni_ready = true;
    g_hpool.prewarm();
    return 0;
}
void hastega_bpe_free(void* handle) { delete static_cast<BpeEngine*>(handle); }
uint32_t hastega_bpe_vocab_size(const void* handle) { return static_cast<const BpeEngine*>(handle)->vocab_size; }
uint64_t hastega_bpe_content_hash(const void* handle) { return static_cast<const BpeEngine*>(handle)->content_hash; }
int32_t hastega_bpe_token_to_id(const void* handle, const char* tok, int32_t len) {
    if (!handle || !tok || len <= 0) return -1;
    const auto* eng = static_cast<const BpeEngine*>(handle);
    const size_t n = static_cast<size_t>(len);
    for (const auto& at : eng->added) {
        if (at.content.size() == n && std::memcmp(at.content.data(), tok, n) == 0) return static_cast<int32_t>(at.id);
    }
    uint32_t vid = eng->lookup_vocab(reinterpret_cast<const uint8_t*>(tok), n);
    return (vid == UINT32_MAX) ? -1 : static_cast<int32_t>(vid);
}
static const char* kRegexQwen23 =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char* kRegexTekken =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char* kRegexO200k =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
// Auto-validating parallel tokenizer.json loader (zero Python json.loads!).
// Returns opaque BpeEngine* or nullptr if unsupported schema/regex/normalizer.
void* hastega_bpe_load_auto(const char* tokenizer_json_path, int32_t num_threads) {
    num_threads = effective_threads(num_threads);
    init_static_tables();
    if (!g_uni_ready) return nullptr;
    int fd = ::open(tokenizer_json_path, O_RDONLY);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return nullptr; }
    size_t fsize = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return nullptr;
    const uint8_t* buf = static_cast<const uint8_t*>(mapped);
    const uint8_t* end = buf + fsize;
    auto* eng = new BpeEngine();
    {
        constexpr int kH = 16; uint64_t hh[kH] = {};
        struct Hctx { const uint8_t* buf; size_t fsize; uint64_t* hh; };
        Hctx hc{buf, fsize, hh};
        run_parallel((fsize > 262144) ? std::max(1, std::min(num_threads, kH)) : 1, [](int tid, int nth, void* vc) {
            auto* c = static_cast<Hctx*>(vc);
            for (int b = tid; b < kH; b += nth) {
                size_t s = (c->fsize * static_cast<size_t>(b)) / kH, e = (c->fsize * static_cast<size_t>(b + 1)) / kH;
                c->hh[b] = hash_bytes(c->buf + s, e - s);
            }
        }, &hc);
        uint64_t ch = fsize * 0x9E3779B97F4A7C15ULL;
        for (int b = 0; b < kH; ++b) ch = hash_u64(ch ^ hh[b]);
        eng->content_hash = ch;
    }
    for (int i = 0; i < 256; ++i) eng->byte_token_id[i] = UINT32_MAX;
    for (int i = 0; i < 128; ++i) eng->ascii_char_id[i] = UINT32_MAX;
    const uint8_t* p = buf; skip_ws(p, end);
    if (p >= end || *p != '{') { delete eng; ::munmap(mapped, fsize); return nullptr; }
    ++p;
    const uint8_t *vocab_start = nullptr, *vocab_end = nullptr;
    const uint8_t *merges_start = nullptr, *merges_end = nullptr;
    bool merges_list_fmt = true, got_vocab = false, is_bpe = false;
    bool has_byte_fallback = false, has_fuse_unk = false, metaspace_pretok_ok = false;
    bool ok_meta = true;
    std::vector<uint8_t> key_buf, str_buf;
    key_buf.reserve(128); str_buf.reserve(512);
    auto match_lit = [&](const char* lit) -> bool {
        size_t ln = std::strlen(lit);
        if (static_cast<size_t>(end - p) >= ln && std::memcmp(p, lit, ln) == 0) { p += ln; return true; }
        return false;
    };
    auto read_str = [&](std::string& out) -> bool {
        if (p >= end || *p != '"') { ok_meta = false; return false; }
        ++p;
        if (!parse_json_string(p, end, str_buf, false)) { ok_meta = false; return false; }
        out.assign(reinterpret_cast<const char*>(str_buf.data()), str_buf.size());
        return true;
    };
    auto next_field = [&](std::string& out_k) -> bool {
        while (p < end && ok_meta) {
            skip_ws(p, end);
            if (p >= end) { ok_meta = false; return false; }
            if (*p == '}') { ++p; return false; }
            if (*p == ',') { ++p; continue; }
            if (*p != '"') { ok_meta = false; return false; }
            ++p;
            if (!parse_json_string(p, end, key_buf, false)) { ok_meta = false; return false; }
            skip_ws(p, end);
            if (p >= end || *p != ':') { ok_meta = false; return false; }
            ++p; skip_ws(p, end);
            out_k.assign(reinterpret_cast<const char*>(key_buf.data()), key_buf.size());
            return true;
        }
        return false;
    };
    std::string key, k2, k3, k4;
    while (next_field(key)) {
        if (key == "truncation" || key == "padding") { if (!match_lit("null")) ok_meta = false; }
        else if (key == "normalizer") {
            if (match_lit("null")) { eng->needs_nfc = false; }
            else if (p < end && *p == '{') {
                ++p; std::string ntype, npat_str, ncontent; bool has_npat = false, has_ncontent = false;
                while (next_field(k2)) {
                    if (k2 == "type") read_str(ntype);
                    else if (k2 == "content") { if (read_str(ncontent)) has_ncontent = true; }
                    else if (k2 == "pattern" && p < end && *p == '{') { ++p; while (next_field(k3)) { if (k3 == "String") { if (read_str(npat_str)) has_npat = true; } else ok_meta = false; } }
                    else ok_meta = false;
                }
                if (ntype == "NFC" && !has_npat && !has_ncontent) eng->needs_nfc = true;
                else if (ntype == "Replace" && has_npat && has_ncontent && npat_str == " " && ncontent == "\xE2\x96\x81") { eng->is_metaspace = true; eng->needs_nfc = false; }
                else ok_meta = false;
            } else ok_meta = false;
        } else if (key == "pre_tokenizer") {
            if (match_lit("null")) { metaspace_pretok_ok = true; }
            else if (p < end && *p == '{') {
                ++p; std::string top_type, top_beh, top_pat_str; bool top_inv = false, got_split = false, got_bl = false; int n_sub = 0;
                while (next_field(k2)) {
                    if (k2 == "type") read_str(top_type);
                    else if (k2 == "behavior") read_str(top_beh);
                    else if (k2 == "invert") { if (p < end && *p == 't') top_inv = true; skip_json_value(p, end); }
                    else if (k2 == "pattern" && p < end && *p == '{') { ++p; while (next_field(k3)) { if (k3 == "String") read_str(top_pat_str); else skip_json_value(p, end); } }
                    else if (k2 == "pretokenizers" && p < end && *p == '[') {
                        ++p;
                        while (p < end && ok_meta) {
                            skip_ws(p, end); if (p >= end || *p == ']') { if (p < end) ++p; break; }
                            if (*p == ',') { ++p; continue; } if (*p != '{') { ok_meta = false; break; } ++p; ++n_sub;
                            std::string stype, regex_s, behavior_s; bool invert_b = false, add_ps = false, use_rx = false;
                            while (next_field(k3)) {
                                if (k3 == "type") read_str(stype);
                                else if (k3 == "behavior") read_str(behavior_s);
                                else if (k3 == "invert") { if (p < end && *p == 't') invert_b = true; skip_json_value(p, end); }
                                else if (k3 == "add_prefix_space") { if (p < end && *p == 't') add_ps = true; skip_json_value(p, end); }
                                else if (k3 == "use_regex") { if (p < end && *p == 't') use_rx = true; skip_json_value(p, end); }
                                else if (k3 == "pattern" && p < end && *p == '{') { ++p; while (next_field(k4)) { if (k4 == "Regex") read_str(regex_s); else skip_json_value(p, end); } }
                                else skip_json_value(p, end);
                            }
                            if (n_sub == 1 && stype == "Split" && behavior_s == "Isolated" && !invert_b) {
                                if (regex_s == kRegexQwen23) { eng->regex_mode = 0; got_split = true; }
                                else if (regex_s == kRegexTekken) { eng->regex_mode = 1; got_split = true; }
                                else if (regex_s == kRegexO200k) { eng->regex_mode = 2; got_split = true; }
                                else ok_meta = false;
                            } else if (n_sub == 2 && stype == "ByteLevel" && !add_ps && !use_rx) got_bl = true;
                            else ok_meta = false;
                        }
                    } else skip_json_value(p, end);
                }
                if (top_type == "Sequence") { if (n_sub != 2 || !got_split || !got_bl) ok_meta = false; }
                else if (top_type == "Split" && top_pat_str == " " && top_beh == "MergedWithPrevious" && !top_inv) metaspace_pretok_ok = true;
                else ok_meta = false;
            } else ok_meta = false;
        } else if (key == "added_tokens") {
            if (p >= end || *p != '[') { ok_meta = false; break; } ++p;
            while (p < end && ok_meta) {
                skip_ws(p, end); if (p >= end || *p == ']') { if (p < end) ++p; break; }
                if (*p == ',') { ++p; continue; } if (*p != '{') { ok_meta = false; break; } ++p;
                uint32_t aid = UINT32_MAX; std::string content; bool unsup = false;
                while (next_field(k2)) {
                    if (k2 == "id") parse_json_uint(p, end, aid);
                    else if (k2 == "content") read_str(content);
                    else if (k2 == "lstrip" || k2 == "rstrip" || k2 == "single_word" || k2 == "normalized") { if (p < end && *p == 't') unsup = true; skip_json_value(p, end); }
                    else skip_json_value(p, end);
                }
                if (unsup || content.size() < 2) { ok_meta = false; break; }
                if (aid != UINT32_MAX) eng->added.push_back({std::move(content), aid});
            }
        } else if (key == "model") {
            if (p >= end || *p != '{') { ok_meta = false; break; } ++p;
            while (next_field(k2)) {
                if (k2 == "type") { std::string mtype; if (read_str(mtype) && mtype == "BPE") is_bpe = true; else ok_meta = false; }
                else if (k2 == "dropout") { if (!match_lit("null")) ok_meta = false; }
                else if (k2 == "byte_fallback") { if (p < end && *p == 't') has_byte_fallback = true; skip_json_value(p, end); }
                else if (k2 == "fuse_unk") { if (p < end && *p == 't') has_fuse_unk = true; skip_json_value(p, end); }
                else if (k2 == "continuing_subword_prefix" || k2 == "end_of_word_suffix") { if (!match_lit("null")) { std::string s; if (!read_str(s) || !s.empty()) ok_meta = false; } }
                else if (k2 == "ignore_merges") { if (p < end && *p == 't') eng->ignore_merges = true; skip_json_value(p, end); }
                else if (k2 == "vocab") { if (p >= end || *p != '{') { ok_meta = false; break; } vocab_start = p; if (!skip_json_value(p, end)) { ok_meta = false; break; } vocab_end = p; got_vocab = true; }
                else if (k2 == "merges") { if (p >= end || *p != '[') { ok_meta = false; break; } const uint8_t* ms = p + 1; skip_ws(ms, end); merges_start = ms; merges_list_fmt = (ms < end && *ms == '['); if (!skip_json_value(p, end)) { ok_meta = false; break; } merges_end = p - 1; }
                else skip_json_value(p, end);
            }
        } else skip_json_value(p, end);
    }
    if (eng->is_metaspace) {
        if (!metaspace_pretok_ok || eng->regex_mode >= 0 || !has_byte_fallback || eng->ignore_merges) ok_meta = false;
        else eng->regex_mode = 3;
    } else {
        if (eng->regex_mode < 0 || has_byte_fallback || has_fuse_unk) ok_meta = false;
    }
    if (!ok_meta || !is_bpe || !got_vocab || !vocab_start || !vocab_end || !merges_start || !merges_end) {
        delete eng; ::munmap(mapped, fsize); return nullptr;
    }
    {
        struct VEnt { uint64_t hash; uint32_t off; uint16_t len; uint32_t id; };
        struct VSlice { std::vector<uint8_t> arena; std::vector<VEnt> ents; uint32_t max_id = 0; };
        struct VParseCtx {
            const uint8_t* base; std::vector<size_t> cuts; std::vector<VSlice> sl;
            std::vector<uint32_t> abases; BpeEngine* eng; std::atomic<int> err{0};
        };
        const uint8_t* vbeg = vocab_start + 1;
        const size_t vlen = static_cast<size_t>((vocab_end - 1) - vbeg);
        int vnt = std::max(1, num_threads);
        VParseCtx vctx{}; vctx.base = vbeg; vctx.eng = eng; vctx.cuts.push_back(0);
        if (vnt > 1 && vlen > 65536) {
            for (int t = 1; t < vnt; ++t) {
                size_t guess = (vlen * static_cast<size_t>(t)) / static_cast<size_t>(vnt);
                if (guess <= vctx.cuts.back()) continue;
                const uint8_t* q = vbeg + guess;
                while (q < vocab_end - 1) {
                    const void* nl = std::memchr(q, '\n', static_cast<size_t>((vocab_end - 1) - q));
                    if (!nl) break;
                    const uint8_t* nxt = static_cast<const uint8_t*>(nl) + 1;
                    skip_ws(nxt, vocab_end - 1);
                    if (nxt < vocab_end - 1 && *nxt == '"') {
                        size_t off = static_cast<size_t>(nxt - vbeg);
                        if (off > vctx.cuts.back()) vctx.cuts.push_back(off);
                        break;
                    }
                    q = nxt;
                }
            }
        }
        vctx.cuts.push_back(vlen);
        int avnt = static_cast<int>(vctx.cuts.size()) - 1;
        vctx.sl.resize(static_cast<size_t>(avnt));
        run_parallel(avnt, [](int tid, int, void* vc) {
            auto* c = static_cast<VParseCtx*>(vc);
            const uint8_t* vp = c->base + c->cuts[tid], *vend = c->base + c->cuts[tid + 1];
            auto& s = c->sl[tid];
            const bool inv_bl = !c->eng->is_metaspace;
            s.arena.reserve((c->cuts[tid + 1] - c->cuts[tid]) / 2 + 64);
            s.ents.reserve((c->cuts[tid + 1] - c->cuts[tid]) / 16 + 64);
            std::vector<uint8_t> buf; buf.reserve(128);
            while (vp < vend) {
                skip_ws(vp, vend); if (vp >= vend || *vp == '}') break;
                if (*vp == ',') { ++vp; continue; }
                if (*vp != '"') { c->err = -1; return; } ++vp;
                bool vbl = true;
                if (!parse_json_string(vp, vend, buf, inv_bl, &vbl)) { c->err = -2; return; }
                skip_ws(vp, vend); if (vp >= vend || *vp != ':') { c->err = -3; return; } ++vp;
                uint32_t tid_v = 0;
                if (!parse_json_uint(vp, vend, tid_v)) { c->err = -4; return; }
                if (tid_v > s.max_id) s.max_id = tid_v;
                if (vbl && !buf.empty() && buf.size() <= 65535) {
                    if (!c->eng->is_metaspace) {
                        if (buf.size() == 1) c->eng->byte_token_id[buf[0]] = tid_v;
                    } else {
                        if (buf.size() == 1 && buf[0] < 0x80u) c->eng->ascii_char_id[buf[0]] = tid_v;
                        else if (buf.size() == 3 && buf[0] == 0xE2u && buf[1] == 0x96u && buf[2] == 0x81u) c->eng->meta_token_id = tid_v;
                        else { int bf = parse_byte_fallback_tok(buf.data(), buf.size()); if (bf >= 0) c->eng->byte_token_id[bf] = tid_v; }
                    }
                    uint32_t aoff = static_cast<uint32_t>(s.arena.size());
                    s.arena.insert(s.arena.end(), buf.begin(), buf.end());
                    s.ents.push_back({hash_bytes(buf.data(), buf.size()), aoff, static_cast<uint16_t>(buf.size()), tid_v});
                }
            }
        }, &vctx);
        if (vctx.err.load() != 0) { delete eng; ::munmap(mapped, fsize); return nullptr; }
        vctx.abases.resize(static_cast<size_t>(avnt));
        size_t total_v = 0, total_a = 0; uint32_t max_id = 0;
        for (int t = 0; t < avnt; ++t) {
            vctx.abases[t] = static_cast<uint32_t>(total_a);
            total_a += vctx.sl[t].arena.size(); total_v += vctx.sl[t].ents.size();
            if (vctx.sl[t].max_id > max_id) max_id = vctx.sl[t].max_id;
        }
        size_t vcap = 1024; while (vcap < total_v * 2 + 16) vcap <<= 1;
        eng->vocab_arena = static_cast<uint8_t*>(std::malloc(std::max<size_t>(1, total_a)));
        eng->vocab_slots = static_cast<VocabSlot*>(std::malloc(vcap * sizeof(VocabSlot)));
        eng->vocab_mask = vcap - 1;
        struct VInitCtx { VocabSlot* slots; size_t cap; }; VInitCtx vic{eng->vocab_slots, vcap};
        run_parallel(avnt, [](int tid, int nth, void* vc) {
            auto* ic = static_cast<VInitCtx*>(vc);
            size_t s = (ic->cap * tid) / nth, e = (ic->cap * (tid + 1)) / nth;
            for (size_t i = s; i < e; ++i) { ic->slots[i].id = UINT32_MAX; ic->slots[i].vstate = 0; }
        }, &vic);
        run_parallel(avnt, [](int tid, int, void* vc) {
            auto* c = static_cast<VParseCtx*>(vc);
            const auto& s = c->sl[tid];
            const uint32_t ab = c->abases[tid];
            if (!s.arena.empty()) std::memcpy(c->eng->vocab_arena + ab, s.arena.data(), s.arena.size());
            auto* slots = c->eng->vocab_slots;
            const uint64_t mask = c->eng->vocab_mask;
            for (const auto& e : s.ents) {
                uint64_t idx = e.hash & mask;
                while (true) {
                    uint32_t empty = UINT32_MAX;
                    if (__atomic_compare_exchange_n(&slots[idx].id, &empty, UINT32_MAX - 1u, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                        slots[idx].hash = e.hash; slots[idx].off = ab + e.off; slots[idx].len = e.len;
                        slots[idx].id = e.id;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }, &vctx);
        eng->vocab_size = max_id + 1;
    }
    for (int i = 0; i < 256; ++i) if (eng->byte_token_id[i] == UINT32_MAX) { delete eng; ::munmap(mapped, fsize); return nullptr; }
    if (eng->is_metaspace && eng->meta_token_id == UINT32_MAX) { delete eng; ::munmap(mapped, fsize); return nullptr; }
    for (int i = 0; i < 256; ++i) {
        eng->single_byte_id[i] = static_cast<int32_t>(
            !eng->is_metaspace ? eng->byte_token_id[i]
            : (i == ' ' ? eng->meta_token_id : ((i < 128 && eng->ascii_char_id[i] != UINT32_MAX) ? eng->ascii_char_id[i] : eng->byte_token_id[i])));
    }
    // Exact vocab_size matching len(AutoTokenizer) = max(vocab_id, added_id) + 1 (or count of distinct ids)
    uint32_t max_all_id = (eng->vocab_size > 0) ? (eng->vocab_size - 1) : 0;
    for (const auto& at : eng->added) if (at.id > max_all_id) max_all_id = at.id;
    eng->vocab_size = max_all_id + 1;
    for (uint32_t i = 0; i < static_cast<uint32_t>(eng->added.size()); ++i) {
        const auto& s = eng->added[i].content;
        if (s.size() < 2) { delete eng; ::munmap(mapped, fsize); return nullptr; }
        uint8_t b0 = static_cast<uint8_t>(s[0]), b1 = static_cast<uint8_t>(s[1]);
        if (!eng->added_first[b0]) {
            eng->added_first[b0] = 1;
            if (eng->num_distinct_first < 4) eng->distinct_first_bytes[eng->num_distinct_first] = b0;
            eng->num_distinct_first++;
        }
        uint32_t p2 = (static_cast<uint32_t>(b0) << 8) | static_cast<uint32_t>(b1);
        eng->added_bloom2[p2 >> 6] |= (1ULL << (p2 & 63));
        eng->added_by_first[b0].push_back(i);
    }
    for (int b = 0; b < 256; ++b) {
        auto& v = eng->added_by_first[b];
        if (v.size() > 1) {
            std::sort(v.begin(), v.end(), [&](uint32_t a, uint32_t c) {
                return eng->added[a].content.size() > eng->added[c].content.size();
            });
        }
    }
    size_t mlen = static_cast<size_t>(merges_end - merges_start);
    int nt = std::max(1, num_threads);
    MergeParseCtx mctx{}; mctx.base = merges_start; mctx.list_format = merges_list_fmt; mctx.eng = eng;
    mctx.slice_starts.push_back(0);
    if (nt > 1 && mlen > 65536) {
        for (int t = 1; t < nt; ++t) {
            size_t guess = (mlen * static_cast<size_t>(t)) / static_cast<size_t>(nt);
            if (guess <= mctx.slice_starts.back()) continue;
            const uint8_t* q = merges_start + guess;
            const uint8_t* found = nullptr;
            while (q < merges_end) {
                const void* nl = std::memchr(q, '\n', static_cast<size_t>(merges_end - q));
                if (!nl) break;
                const uint8_t* nxt = static_cast<const uint8_t*>(nl) + 1;
                skip_ws(nxt, merges_end);
                if (nxt < merges_end && ((merges_list_fmt && *nxt == '[') || (!merges_list_fmt && *nxt == '"'))) { found = nxt; break; }
                q = nxt;
            }
            if (found && static_cast<size_t>(found - merges_start) > mctx.slice_starts.back()) mctx.slice_starts.push_back(static_cast<size_t>(found - merges_start));
        }
    }
    mctx.slice_starts.push_back(mlen);
    int actual_nt = static_cast<int>(mctx.slice_starts.size()) - 1;
    mctx.slice_parsed.resize(static_cast<size_t>(actual_nt));
    mctx.slice_rank_bases.assign(static_cast<size_t>(actual_nt), 0);
    if (eng->is_metaspace) mctx.slice_meta_left.assign(static_cast<size_t>(actual_nt) * 256u, 0);
    run_parallel(actual_nt, merges_parse_worker, &mctx);
    ::munmap(mapped, fsize);
    if (mctx.err.load() != 0) { delete eng; return nullptr; }
    uint32_t total_merges = 0;
    for (int i = 0; i < actual_nt; ++i) { mctx.slice_rank_bases[i] = total_merges; total_merges += static_cast<uint32_t>(mctx.slice_parsed[i].size()); }
    if (total_merges >= (1u << 20) || max_all_id >= (1u << 20)) { delete eng; return nullptr; }
    size_t pcap = 1024; while (pcap < static_cast<size_t>(total_merges) * 2 + 16) pcap <<= 1;
    eng->pair_mask = pcap - 1; eng->pair_slots = new std::atomic<uint64_t>[pcap]; eng->merged_by_rank.assign(total_merges, UINT32_MAX);
    struct PairInitCtx { std::atomic<uint64_t>* slots; size_t cap; };
    PairInitCtx ictx{eng->pair_slots, pcap};
    run_parallel(actual_nt, [](int tid, int nth, void* vc) {
        auto* ic = static_cast<PairInitCtx*>(vc);
        size_t s = (ic->cap * static_cast<size_t>(tid)) / static_cast<size_t>(nth), e = (ic->cap * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nth);
        for (size_t i = s; i < e; ++i) ic->slots[i].store(UINT64_MAX, std::memory_order_relaxed);
    }, &ictx);
    run_parallel(actual_nt, merges_insert_worker, &mctx);
    if (eng->is_metaspace) {
        if (mctx.byte_merge.load() != 0) {
            eng->nl_cross_merge = true; std::memset(eng->meta_cross_left, 1, sizeof(eng->meta_cross_left)); std::memset(eng->pair_span, 0xFF, sizeof(eng->pair_span));
        } else {
            eng->nl_cross_merge = (mctx.nl_cross.load() != 0);
            for (int t = 0; t < actual_nt; ++t) for (int b = 0; b < 256; ++b) eng->meta_cross_left[b] |= mctx.slice_meta_left[static_cast<size_t>(t) * 256u + static_cast<size_t>(b)];
        }
    }
    eng->plain_ascii_fast = true;
    for (int c = 'a'; c <= 'z'; ++c) if (eng->meta_cross_left[c]) eng->plain_ascii_fast = false;
    for (int c = 'A'; c <= 'Z'; ++c) if (eng->meta_cross_left[c]) eng->plain_ascii_fast = false;
    eng->plain_cd_ok = eng->plain_ascii_fast;
    if (eng->is_metaspace && eng->plain_cd_ok) {
        if (eng->meta_cross_left[','] || eng->meta_cross_left['.']) eng->plain_cd_ok = false;
        for (int a = 'a'; a <= 'z'; ++a)
            if (pair_span_joined(*eng, static_cast<uint8_t>(a), ',') || pair_span_joined(*eng, static_cast<uint8_t>(a), '.')) eng->plain_cd_ok = false;
    }
    eng->sm_cache = static_cast<SharedSmallSet*>(alloc_huge(sizeof(SharedSmallSet) * SM_SETS, &eng->sm_mmap, &eng->sm_bytes, true));
    if (eng->sm_cache) {
        for (int b = 0; b < 256; ++b) {
            uint32_t tid = static_cast<uint32_t>(eng->single_byte_id[b]);
            if (tid < SMALL_TOK_LIMIT) {
                uint64_t w0 = static_cast<uint64_t>(b), hh = small_hash(w0, 1);
                uint64_t pk = static_cast<uint64_t>(tid) | (1ULL << 57) | (1ULL << 59);
                SharedSmallSet& set = eng->sm_cache[hh >> (64 - SM_SET_BITS)];
                for (int k = 0; k < 4; ++k) if (set.s[k].packed.load(std::memory_order_relaxed) == 0) { set.s[k].w = w0; set.s[k].packed.store(pk, std::memory_order_relaxed); break; }
            }
        }
    }
    eng->m16_cache = static_cast<SharedMed16Set*>(alloc_huge(sizeof(SharedMed16Set) * M16_SETS, &eng->m16_mmap, &eng->m16_bytes, true));
    return eng;
}
struct BpeChunkedResult {
    OutputListChunkDesc* chunks; SlabDesc* slabs; void* off_pool; int64_t* nfc_rows_ptr;
    int32_t num_chunks, num_slabs; int64_t total_rows, total_tokens, nfc_count; int32_t status;
};
int hastega_bpe_encode_arrow_chunked(
    const void* handle, const InputChunkDesc* chunks, int32_t num_chunks,
    int32_t eos_id, int32_t add_eos, int32_t cap, int32_t num_threads,
    BpeChunkedResult* res
) {
    std::memset(res, 0, sizeof(*res));
    const auto* eng = static_cast<const BpeEngine*>(handle);
    if (!eng || num_chunks < 0) { res->status = -1; return -1; }
    std::vector<WorkBlock> blocks;
    blocks.reserve(256);
    int64_t global_r = 0, off_elems = 0;
    std::vector<int64_t> off_bases;
    off_bases.reserve(256);
    // The last rows go out in small blocks: a 512-row block is ~17 ms of work, so threads idle for up to that long at the end.
    constexpr int64_t BLOCK_ROWS = 512, TAIL_BLOCK_ROWS = 32;
    int64_t total_rows_in = 0;
    for (int32_t ci = 0; ci < num_chunks; ++ci) total_rows_in += chunks[ci].num_rows;
    num_threads = effective_threads(num_threads);
    const int64_t tail_rows = static_cast<int64_t>(num_threads) * BLOCK_ROWS;
    for (int32_t ci = 0; ci < num_chunks; ++ci) {
        int64_t nr = chunks[ci].num_rows;
        for (int64_t s = 0, e; s < nr; s = e) {
            e = std::min(s + (total_rows_in - (global_r + s) <= tail_rows ? TAIL_BLOCK_ROWS : BLOCK_ROWS), nr);
            off_bases.push_back(off_elems);
            off_elems += (e - s) + 1;
            blocks.push_back({ci, s, e, global_r + s});
        }
        global_r += nr;
    }
    if (blocks.empty()) { res->status = 0; return 0; }
    int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(blocks.size())));
    auto* off_pool = static_cast<int32_t*>(std::malloc(static_cast<size_t>(off_elems) * sizeof(int32_t)));
    auto* out_chunks = static_cast<OutputListChunkDesc*>(std::calloc(blocks.size(), sizeof(OutputListChunkDesc)));
    if (!off_pool || !out_chunks) { std::free(off_pool); std::free(out_chunks); res->status = -2; return -2; }
    std::vector<SlabArena> arenas(static_cast<size_t>(nt));
    size_t est_per_thread = std::max<size_t>(1 << 20, static_cast<size_t>((global_r * 1500LL) / nt));
    for (auto& a : arenas) a.default_cap = est_per_thread;
    std::vector<std::vector<uint8_t>> nfc_per_thread(static_cast<size_t>(nt));
    ChunkedEncodeCtx ctx{};
    ctx.eng = eng; ctx.chunks = chunks; ctx.blocks = &blocks; ctx.arenas = &arenas;
    ctx.out_chunks = out_chunks; ctx.off_pool = off_pool; ctx.off_bases = &off_bases;
    ctx.nfc_per_thread = &nfc_per_thread; ctx.eos_id = eos_id; ctx.add_eos = add_eos; ctx.cap = cap;
    run_parallel(nt, encode_chunked_worker, &ctx);
    if (ctx.bad_utf8.load() != 0) {
        for (int t = 0; t < nt; ++t) for (const auto& s : arenas[t].slabs) { if (s.is_mmap) ::munmap(s.ptr, s.alloc_bytes); else std::free(s.ptr); }
        std::free(off_pool); std::free(out_chunks); res->status = -9; return -9;
    }
    int64_t tot_rows = 0, tot_toks = 0, tot_nfc = 0;
    for (size_t i = 0; i < blocks.size(); ++i) { tot_rows += out_chunks[i].num_rows; tot_toks += out_chunks[i].num_tokens; }
    size_t tot_slabs = 0;
    for (int t = 0; t < nt; ++t) { tot_slabs += arenas[t].slabs.size(); tot_nfc += static_cast<int64_t>(nfc_per_thread[t].size()); }
    auto* slabs_out = static_cast<SlabDesc*>(std::malloc(std::max<size_t>(1, tot_slabs) * sizeof(SlabDesc)));
    size_t si = 0;
    for (int t = 0; t < nt; ++t) for (const auto& s : arenas[t].slabs) slabs_out[si++] = {s.ptr, static_cast<uint64_t>(s.alloc_bytes), s.is_mmap, 0};
    void* nfc_ptr = nullptr;
    if (tot_nfc > 0) {
        auto* nb = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(tot_nfc)));
        size_t k = 0;
        for (int t = 0; t < nt; ++t) if (!nfc_per_thread[t].empty()) { std::memcpy(nb + k, nfc_per_thread[t].data(), nfc_per_thread[t].size()); k += nfc_per_thread[t].size(); }
        nfc_ptr = nb;
    }
    res->chunks = out_chunks; res->slabs = slabs_out; res->off_pool = off_pool;
    res->nfc_rows_ptr = static_cast<int64_t*>(nfc_ptr); res->num_chunks = static_cast<int32_t>(blocks.size());
    res->num_slabs = static_cast<int32_t>(tot_slabs);
    res->total_rows = tot_rows; res->total_tokens = tot_toks; res->nfc_count = tot_nfc;
    res->status = 0;
    return 0;
}
} // extern "C"
