// Time-expanded-graph relaxation kernels for minimum-energy, fixed-ETA weather routing.
//
// State (v, t): ship at graph node v at time slot t (t * dt_h hours after departure).
// Edge (u -> v, k): sail edge u->v in k slots (speed = len / (k dt)).
// E[v, t] = min_{(u->v), k} E[u, t-k] + cost(u->v, depart t-k, k)
//
// Every edge takes at least KMIN >= 1 slots, so the time layers t0 .. t0+KMIN-1 are mutually
// independent: one launch relaxes a whole "slab" of KMIN layers, one thread per (v, t).
// Pull-style relaxation + fixed loop order + strict '<' => no atomics, bitwise deterministic.
//
// Edge cost = composite trapezoid rule (weights 1/4, 1/2, 1/4) over power at the start node
// (u, ts), the edge midpoint at (ts + t) / 2 and the end node (v, t). These sample points are shared by many edges and
// durations, so build_samples first tabulates the weather once per (sample point, time index);
// relax_slab then only reads the table and evaluates the heading/speed-dependent power.
//
// Ensembles: the weather has M members. The cost of a sample is the member-weighted sum (weights W)
// of power + pen_kw per violated limit (TWS, Hs, shaft power over p_max; soft limits), so expected
// energy, the control member's energy or any mix is exact. With hard limits a sample point is
// infeasible when more than cmax members violate a limit there (a pointwise chance constraint).
//
// Limits with a fallback (lex): the state cost is a pair (violation, energy) ordered lexicographically,
// so the solve minimises energy among the routes of least violation; with a route that keeps the limits,
// that is the hard-limit optimum. Both components add along the route, and the order is preserved under
// addition of non-negative pairs, so the recursion and the pruning below stay exact. The violation of a
// sample point is, with lex = 1, member 0's largest relative excess max(TWS/tws_max, Hs/hs_max,
// P/p_max) - 1 (positive part), and with lex = 2, the share of members violating TWS or Hs above eps
// (positive part) plus member 0's relative excess over p_max (spow = 1: a member over p_max counts in the
// share instead); edges integrate it over time with the same trapezoid rule as the energy.
//
// The table entry of point p at time index tau lives at poff[p] + (tau - plo[p]) mod plen[p]. With
// plen = the point's whole window this is the full table, built once; with a shorter ring
// (plen >= the span one slab reads) the solver rebuilds only the time indices each slab adds, which
// keeps the table small enough for 51 members.
//
// The cost function uses only IEEE-exact ops (+ - * / sqrt, compares); the wave directional
// factor is a fixed polynomial (no trigonometry or exp), and the code must be compiled
// with --fmad=false. The Rust CPU baseline (baseline/src/cost.rs) mirrors this file
// operation by operation, so CPU and GPU costs agree bit for bit.

#define INF_COST 3.0e38f
// NMEM=1 compiles the single-member variant (gpu_solver.py): the member loop and its weight fold away.
#ifndef NMEM
#define NMEM 0
#endif
// RING=0 compiles the full-table variant (plen = whole window): positions need no wrap-around.
#ifndef RING
#define RING 1
#endif
#define NO_PRED 0xFFFFu

// SWOPP3 performance model coefficients (RISE-Maritime/swopp3-performance-model core/src/lib.rs)
#define K_HULL 4.134483888679617f
#define K_AERO 0.153125f
#define K_WAVE 11.139517721321859f
#define K_SAIL 0.85903125f
#define COS_ONSET 0.98480775301220806f // cos(10 deg)
#define SIN_ONSET 0.17364817766693033f // sin(10 deg)
#define SAIL_NL 0.15f

#define NF 5   // interpolated weather per sub-sample point: u10, v10, swh, cos(mwd), sin(mwd)
#define NWI 2  // wind fields per cell (wind grid, wscale x the wave grid): u10, v10
#define NWA 3  // wave fields per cell (wave grid): swh, cos(mwd), sin(mwd)

// Spatially bilinear interpolation of the NC fields of grid `g` at cell (i0, j0) + (ai, aj), frame f.
template <int NC>
__device__ __forceinline__ void sample_grid(const float* __restrict__ g, int nlat, int nlon, int f,
                                            int i0, int j0, float ai, float aj, float* out) {
    const float* base = g + ((size_t)f * nlat * nlon) * NC;
    const float* p00 = base + ((size_t)i0 * nlon + j0) * NC;
    const float* p01 = p00 + NC;
    const float* p10 = p00 + (size_t)nlon * NC;
    const float* p11 = p10 + NC;
    float bi = 1.0f - ai, bj = 1.0f - aj;
#pragma unroll
    for (int c = 0; c < NC; c++) {
        float a = p00[c] * bj + p01[c] * aj;
        float b = p10[c] * bj + p11[c] * aj;
        out[c] = a * bi + b * ai;
    }
}

// Wave directional factor exp(-WAVE_DECAY * mwa^3) as a function of cos(mwa): a degree-10
// least-squares polynomial in x = sin(mwa / 2) = sqrt((1 - cos mwa) / 2); |error| < 1e-4
// (router/fit_wave_factor.py). Replaces acos + exp in the inner loop.
__device__ __forceinline__ float wave_factor(float c) {
    c = fminf(fmaxf(c, -1.0f), 1.0f);
    float x = sqrtf((1.0f - c) * 0.5f);
    float g = 18.80246925354004f;
    g = g * x + -83.29104614257812f;
    g = g * x + 149.3550567626953f;
    g = g * x + -147.18109130859375f;
    g = g * x + 91.7695083618164f;
    g = g * x + -35.12371063232422f;
    g = g * x + 8.019221305847168f;
    g = g * x + -3.4298839569091797f;
    g = g * x + 0.08224190771579742f;
    g = g * x + -0.0025940649211406708f;
    g = g * x + 1.0000200271606445f;
    return fmaxf(g, 0.0f);
}

// Shaft power [kW] of the SWOPP3 model (before clamping at zero), written without trigonometry,
// from a tabulated weather sample a = (u10, v10, wave-from unit vector east, north),
// b = (K_WAVE * Hs^2, weather penalty or violation count), heading unit vector (hx, hy) and speed vs [m/s].
// hull = K_HULL vs^3 and v15 = vs^1.5 depend only on the speed and are passed in.
// Algebraically identical to the published model: aero = K_AERO aws^2 cos(A) v = K_AERO aws ux v.
__device__ __forceinline__ float sample_power(float4 a, float2 b, float hx, float hy, float vs,
                                              float hull, float v15, int wps) {
    // wind: (u, v) blows towards; "from" vector is (-u, -v). twa = 0 is head wind.
    float wc = -a.x * hx - a.y * hy;
    float ws = a.y * hx - a.x * hy;
    float ux = wc + vs;
    float uy = fabsf(ws);
    float aws2 = ux * ux + uy * uy;
    float aws = sqrtf(aws2);
    float aero = K_AERO * aws * ux * vs;
    float wave = b.x * wave_factor(a.z * hx + a.w * hy) * v15;
    float p = hull + aero + wave;
    if (wps && aws > 0.0f) {
        float s = (uy * COS_ONSET - ux * SIN_ONSET) / aws; // sin(A - 10 deg)
        float thrust = K_SAIL * aws2 * (s + SAIL_NL * s * s * s) * vs;
        p = p - fmaxf(thrust, 0.0f);
    }
    return p;
}

// Weather time position: hour index hi = floor(hrs) and fraction r = hrs - hi map to frame hfa[hi] and
// fraction hfr[hi] + hfs[hi] r of the way to the next frame (gpu_solver.py, Weather.hour_table).
struct FramePos { int fa; float at; };
__device__ __forceinline__ FramePos frame_pos(const int* __restrict__ hfa, const float* __restrict__ hfr,
                                              const float* __restrict__ hfs, float hrs) {
    float fh = floorf(hrs);
    int hi = (int)fh;
    FramePos r;
    r.fa = hfa[hi];
    r.at = hfr[hi] + hfs[hi] * (hrs - fh);
    return r;
}

__device__ __forceinline__ int imod(int x, int n) {
    int r = x % n;
    return r < 0 ? r + n : r;
}

// (a1, a2) >= (b1, b2) in lexicographic order (lex: violation first, then energy)
__device__ __forceinline__ bool lex_ge(float a1, float a2, float b1, float b2) {
    return a1 > b1 || (a1 == b1 && a2 >= b2);
}

struct Params {
    int V, DEG, T, R;
    int nlat, nlon, nframes, M;      // wave grid dims, resident frames, ensemble members
    int nlat_w, nlon_w;              // wind grid dims
    float wscale;                    // wind grid index = wscale * wave grid index
    float dt_h;
    int wps;
    float pen_kw;      // soft limits: penalty [kW equivalent] per violated limit (0 with hard limits)
    float tws_max, hs_max, p_max;
    int hard;          // hard limits: a sample point with more than cmax violating members is infeasible
    int cmax;
    int substep;       // hard limits, one member: also check every edge at the evaluator's sub-steps
    float fine_h;      // evaluator sub-step [h]
    int lex;           // limits with a fallback: 0 off, 1 member 0's excess, 2 member share above eps
    float eps;         // lex = 2: allowed share of violating members
    int vox;           // 1: TWS and Hs are checked along each edge's track through the voxel bound (voxel_violation),
                       // not at the sample points (which then check the power ceiling only); fallback modes only
    float vdtb;        // voxel time bin [h]
    int vnb, vni, vnj; // voxel bins, cells along lat and lon (refined wind grid cells of the box)
    int vi0, vj0, vr;  // box origin (wind grid index) and spatial refinement
    int spow;          // lex = 2: 1, a member over p_max counts in the share; 0, member 0's excess over p_max adds
    long long NT;      // sample-table entries per member
};

// Hard limits: true if TWS and Hs stay within the limits at the evaluator's sample points on the edge,
// the midpoints of n = ceil(k dt / fine_h) equal sub-steps (router/evaluate.py), with positions linear
// in grid index between the end nodes (fi0, fj0) -> (fi1, fj1) and departure at slot ts. relax_slab calls it
// only for a candidate that would become the new best, which keeps the search exact and the cost small.
// Exact shortcut: interpolated TWS and Hs never exceed the largest grid value around them (convex
// combinations), so an edge whose midpoint cell is not flagged in the dilated exceedance masks dwind /
// dwave (router/gpu_solver.py, dilated by half the longest edge and duration) keeps the limits.
__device__ bool edge_within_limits(const Params& P, const float* __restrict__ wind, const float* __restrict__ wave,
                                   const unsigned char* __restrict__ dwind, const unsigned char* __restrict__ dwave,
                                   const unsigned char* __restrict__ swind, const unsigned char* __restrict__ swave,
                                   const int* __restrict__ hfa, const float* __restrict__ hfr,
                                   const float* __restrict__ hfs,
                                   float fi0, float fj0, float fi1, float fj1, int ts, int k) {
    {
        float fim = 0.5f * (fi0 + fi1), fjm = 0.5f * (fj0 + fj1);
        int fm = hfa[(int)floorf(((float)ts + 0.5f * (float)k) * P.dt_h)];
        int ii = (int)rintf(fim), jj = (int)rintf(fjm), wi = (int)rintf(P.wscale * fim), wj = (int)rintf(P.wscale * fjm);
        if (!dwave[((size_t)fm * P.nlat + ii) * P.nlon + jj] && !dwind[((size_t)fm * P.nlat_w + wi) * P.nlon_w + wj])
            return true;
    }
    float dur = (float)k * P.dt_h;
    int n = max(1, (int)ceilf(dur / P.fine_h - 1.0e-4f));
    float tws_max2 = P.tws_max * P.tws_max;
    for (int i = 0; i < n; i++) {
        float f = ((float)i + 0.5f) / (float)n;
        float fi = fi0 + (fi1 - fi0) * f, fj = fj0 + (fj1 - fj0) * f;
        float hrs = ((float)ts + f * (float)k) * P.dt_h;
        FramePos fp = frame_pos(hfa, hfr, hfs, hrs);
        float at = fp.at;
        int fa = fp.fa;
        float wfi = P.wscale * fi, wfj = P.wscale * fj;
        // same shortcut per sub-step, with masks dilated only by the interpolation support (swind, swave)
        bool cw = swind[((size_t)fa * P.nlat_w + (int)rintf(wfi)) * P.nlon_w + (int)rintf(wfj)];
        bool ca = swave[((size_t)fa * P.nlat + (int)rintf(fi)) * P.nlon + (int)rintf(fj)];
        if (!cw && !ca) continue;
        int i0 = (int)floorf(fi), j0 = (int)floorf(fj), wi0 = (int)floorf(wfi), wj0 = (int)floorf(wfj);
        float ai = fi - (float)i0, aj = fj - (float)j0, wai = wfi - (float)wi0, waj = wfj - (float)wj0;
        float a[NWA], b[NWA];
        sample_grid<NWI>(wind, P.nlat_w, P.nlon_w, fa, wi0, wj0, wai, waj, a);
        sample_grid<NWI>(wind, P.nlat_w, P.nlon_w, fa + 1, wi0, wj0, wai, waj, b);
        float u = a[0] + (b[0] - a[0]) * at, v = a[1] + (b[1] - a[1]) * at;
        if (u * u + v * v > tws_max2) return false;
        sample_grid<NWA>(wave, P.nlat, P.nlon, fa, i0, j0, ai, aj, a);
        sample_grid<NWA>(wave, P.nlat, P.nlon, fa + 1, i0, j0, ai, aj, b);
        if (a[0] + (b[0] - a[0]) * at > P.hs_max) return false;
    }
    return true;
}

// Tabulate the weather of members mlist[0 .. nm) at sample points p in [p0, p0 + np) and time indices
// tau in [plo[p], phi[p]] clipped to [tau_lo, tau_hi] (hours = tau * ptsc[p]); one thread per
// (member, point, chunk of TCH time indices). relax_slab never reads a member left out (zero weight,
// soft limits).
#define TCH 64
extern "C" __global__ void build_samples(
    const Params P, const int* __restrict__ mlist, int nm, int p0, int np, int nch, int tau_lo, int tau_hi,
    const float* __restrict__ pfi, const float* __restrict__ pfj, const float* __restrict__ ptsc,
    const int* __restrict__ plo, const int* __restrict__ phi, const long long* __restrict__ poff,
    const int* __restrict__ plen,
    const int* __restrict__ hfa, const float* __restrict__ hfr, const float* __restrict__ hfs,
    const float* __restrict__ wind,   // [M, nframes, nlat_w, nlon_w, NWI]
    const float* __restrict__ wave,   // [M, nframes, nlat, nlon, NWA]
    float4* __restrict__ SA, float2* __restrict__ SB  // [M, NT]
) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)nm * np * nch) return;
    int m = mlist[(int)(idx / ((long long)np * nch))];
    int rem = (int)(idx % ((long long)np * nch));
    int p = p0 + rem / nch;
    int lo = max(plo[p], tau_lo) + (rem % nch) * TCH;
    int hi = min(min(phi[p], tau_hi), lo + TCH - 1);
    if (lo > hi) return;
    wind += (size_t)m * P.nframes * P.nlat_w * P.nlon_w * NWI;
    wave += (size_t)m * P.nframes * P.nlat * P.nlon * NWA;
    SA += (size_t)m * P.NT;
    SB += (size_t)m * P.NT;
    float fi = pfi[p], fj = pfj[p], wfi = P.wscale * fi, wfj = P.wscale * fj;
    int i0 = (int)floorf(fi), j0 = (int)floorf(fj), wi0 = (int)floorf(wfi), wj0 = (int)floorf(wfj);
    float ai = fi - (float)i0, aj = fj - (float)j0, wai = wfi - (float)wi0, waj = wfj - (float)wj0;
    float tsc = ptsc[p];
    float tws_max2 = P.tws_max * P.tws_max;
    int L = plen[p];
    int r = imod(lo - plo[p], L);
    int fa_cached = -0x40000000; // sentinel: no frame cached (frame indices are >= 0)
    float wa[NF], wb[NF];
    for (int tau = lo; tau <= hi; tau++, r = (r + 1 == L ? 0 : r + 1)) {
        FramePos fp = frame_pos(hfa, hfr, hfs, (float)tau * tsc);
        int fa = fp.fa;
        float at = fp.at;
        if (fa != fa_cached) {
            if (fa == fa_cached + 1) {
#pragma unroll
                for (int c = 0; c < NF; c++) wa[c] = wb[c];
            } else {
                sample_grid<NWI>(wind, P.nlat_w, P.nlon_w, fa, wi0, wj0, wai, waj, wa);
                sample_grid<NWA>(wave, P.nlat, P.nlon, fa, i0, j0, ai, aj, wa + NWI);
            }
            sample_grid<NWI>(wind, P.nlat_w, P.nlon_w, fa + 1, wi0, wj0, wai, waj, wb);
            sample_grid<NWA>(wave, P.nlat, P.nlon, fa + 1, i0, j0, ai, aj, wb + NWI);
            fa_cached = fa;
        }
        float w[NF];
#pragma unroll
        for (int c = 0; c < NF; c++) w[c] = wa[c] + (wb[c] - wa[c]) * at;
        // waves come FROM mwd: from-vector (east, north) = (sin mwd, cos mwd) = (w4, w3)
        float cn = sqrtf(w[3] * w[3] + w[4] * w[4]);
        float de = 0.0f, dn = 1.0f;
        if (cn > 0.0f) { de = w[4] / cn; dn = w[3] / cn; }
        // soft limits: penalty pen_kw per violated limit; hard limits: the number violated;
        // lex: the largest relative excess of TWS and Hs (positive part)
        float add = P.hard ? 1.0f : P.pen_kw;
        float pen = 0.0f;
        float tws2 = w[0] * w[0] + w[1] * w[1], hs = w[2];
        if (P.vox) { tws2 = 0.0f; hs = 0.0f; }  // the voxel bound checks the weather limits
        if (P.lex) {
            pen = fmaxf(fmaxf(sqrtf(tws2) / P.tws_max, hs / P.hs_max) - 1.0f, 0.0f);
        } else {
            if (tws2 > tws_max2) pen = pen + add;
            if (hs > P.hs_max) pen = pen + add;
        }
        size_t o = (size_t)(poff[p] + r);
        SA[o] = make_float4(w[0], w[1], de, dn);
        SB[o] = make_float2(K_WAVE * w[2] * w[2], pen);
    }
}

// Voxel bound (Config.voxel). Nodes of the refined space-time grid: times n vdtb hours after departure, wind
// grid positions (vi0 + a / vr, vj0 + b / vr). node_excess writes a member's largest relative excess
// max(TWS / tws_max, Hs / hs_max) - 1 at every node, interpolated as the samples are; voxel_reduce takes the
// maximum over each voxel's 8 corner nodes. The field is trilinear in a voxel (bins never straddle a frame:
// frames lie at whole hours and vdtb divides an hour), so Hs and, by the triangle inequality, TWS anywhere in
// the voxel are bounded by that maximum.
extern "C" __global__ void node_excess(const Params P, int m, const int* __restrict__ hfa,
                                       const float* __restrict__ hfr, const float* __restrict__ hfs,
                                       const float* __restrict__ wind, const float* __restrict__ wave,
                                       float* __restrict__ NX) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int na = P.vni + 1, nb = P.vnj + 1;
    if (idx >= (long long)(P.vnb + 1) * na * nb) return;
    int n = (int)(idx / ((long long)na * nb)), rem = (int)(idx % ((long long)na * nb));
    float wfi = (float)P.vi0 + (float)(rem / nb) / (float)P.vr, wfj = (float)P.vj0 + (float)(rem % nb) / (float)P.vr;
    float fi = wfi / P.wscale, fj = wfj / P.wscale;
    int wi0 = min((int)floorf(wfi), P.nlat_w - 2), wj0 = min((int)floorf(wfj), P.nlon_w - 2);
    int i0 = min((int)floorf(fi), P.nlat - 2), j0 = min((int)floorf(fj), P.nlon - 2);
    float wai = wfi - (float)wi0, waj = wfj - (float)wj0, ai = fi - (float)i0, aj = fj - (float)j0;
    wind += (size_t)m * P.nframes * P.nlat_w * P.nlon_w * NWI;
    wave += (size_t)m * P.nframes * P.nlat * P.nlon * NWA;
    FramePos fp = frame_pos(hfa, hfr, hfs, (float)n * P.vdtb);
    float x[NF], y[NF];
    sample_grid<NWI>(wind, P.nlat_w, P.nlon_w, fp.fa, wi0, wj0, wai, waj, x);
    sample_grid<NWA>(wave, P.nlat, P.nlon, fp.fa, i0, j0, ai, aj, x + NWI);
    sample_grid<NWI>(wind, P.nlat_w, P.nlon_w, fp.fa + 1, wi0, wj0, wai, waj, y);
    sample_grid<NWA>(wave, P.nlat, P.nlon, fp.fa + 1, i0, j0, ai, aj, y + NWI);
    float u = x[0] + (y[0] - x[0]) * fp.at, v = x[1] + (y[1] - x[1]) * fp.at, h = x[2] + (y[2] - x[2]) * fp.at;
    NX[idx] = fmaxf(sqrtf(u * u + v * v) / P.tws_max, h / P.hs_max) - 1.0f;
}

// accumulate = 0: VG = positive part of the voxel maximum (one member); 1: VG += 1 where it is positive (count)
extern "C" __global__ void voxel_reduce(const Params P, int accumulate, const float* __restrict__ NX,
                                        float* __restrict__ VG) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)P.vnb * P.vni * P.vnj) return;
    int n = (int)(idx / ((long long)P.vni * P.vnj)), rem = (int)(idx % ((long long)P.vni * P.vnj));
    int a = rem / P.vnj, b = rem % P.vnj, na = P.vni + 1, nb = P.vnj + 1;
    float x = -INF_COST;
    for (int dn = 0; dn < 2; dn++)
        for (int da = 0; da < 2; da++)
            for (int db = 0; db < 2; db++)
                x = fmaxf(x, NX[((size_t)(n + dn) * na + a + da) * nb + b + db]);
    if (accumulate) VG[idx] += x > 0.0f ? 1.0f : 0.0f;
    else VG[idx] = fmaxf(x, 0.0f);
}

// Violation of the weather limits along the track of edge e departing at slot ts in k slots: its pieces (cell,
// fractions [s0, s1] of the edge) in the refined grid, each timed and split at the time bins; the time spent in
// each voxel times its excess (lex = 1) or its member share above eps (lex = 2, VG counts members).
__device__ float voxel_violation(const Params& P, const int* __restrict__ eoff, const int* __restrict__ pcell,
                                 const float* __restrict__ ps0, const float* __restrict__ ps1,
                                 const float* __restrict__ VG, int e, int ts, int k) {
    float acc = 0.0f;
    size_t ncell = (size_t)P.vni * P.vnj;
    for (int p = eoff[e]; p < eoff[e + 1]; p++) {
        float t0 = ((float)ts + ps0[p] * (float)k) * P.dt_h, t1 = ((float)ts + ps1[p] * (float)k) * P.dt_h;
        int b = min((int)floorf(t0 / P.vdtb), P.vnb - 1);
        for (;; b++) {
            float bs = (float)b * P.vdtb, be = (float)(b + 1) * P.vdtb;
            float lo = fmaxf(t0, bs), hi = fminf(t1, be);
            if (hi > lo) {
                float g = VG[(size_t)b * ncell + pcell[p]];
                float x = P.lex == 2 ? fmaxf(g / (float)P.M - P.eps, 0.0f) : g;
                acc = acc + (hi - lo) * x;
            }
            if (be >= t1 || b + 1 >= P.vnb) break;
        }
    }
    return acc;
}

extern "C" __global__ void relax_slab(
    const Params P, int t0, int S,
    const int* __restrict__ src,      // [V*DEG] source node of in-edge q of v, -1 = none
    const int* __restrict__ emid,     // [V*DEG] sample point of the edge midpoint
    const float* __restrict__ elen,   // [V*DEG] edge length [m]
    const float* __restrict__ ehx,    // [V*DEG] heading unit vector (at edge midpoint), east component
    const float* __restrict__ ehy,    // [V*DEG] heading unit vector (at edge midpoint), north component
    const short* __restrict__ ekmin,  // [V*DEG]
    const short* __restrict__ ekmax,  // [V*DEG]
    const int* __restrict__ wlo,      // [V] earliest feasible slot
    const int* __restrict__ whi,      // [V] latest feasible slot
    const int* __restrict__ plo,      // [P] first time index of each sample point
    const long long* __restrict__ poff, // [P] table offset of each sample point
    const int* __restrict__ plen,     // [P] table entries of each sample point (ring length)
    const float4* __restrict__ SA,    // [M, NT] weather samples (build_samples)
    const float2* __restrict__ SB,
    const float* __restrict__ W,      // [M] member weights of the cost
    float* __restrict__ E,            // [V, R] ring buffer of costs (slot t at t % R)
    float* __restrict__ EV,           // [V, R] ring buffer of violations (lex only)
    unsigned short* __restrict__ pred, // [(T+1), V]  (q << 8) | k
    const float* __restrict__ pfi,    // [P] sample point grid indices (nodes first); sub-step check only
    const float* __restrict__ pfj,
    const int* __restrict__ hfa,      // hour -> frame tables (frame_pos); sub-step check only
    const float* __restrict__ hfr,
    const float* __restrict__ hfs,
    const float* __restrict__ wind,   // weather window (build_samples); sub-step check only
    const float* __restrict__ wave,
    const unsigned char* __restrict__ dwind, // dilated exceedance masks (sub-step check only)
    const unsigned char* __restrict__ dwave,
    const unsigned char* __restrict__ swind, // exceedance masks dilated by the interpolation support only
    const unsigned char* __restrict__ swave,
    const int* __restrict__ eoff,     // [V*DEG + 1] voxel pieces of each edge (Config.voxel)
    const int* __restrict__ pcell,
    const float* __restrict__ ps0,
    const float* __restrict__ ps1,
    const float* __restrict__ VG      // [vnb, vni, vnj] voxel bound
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.V * S) return;
    // neighbouring lanes take neighbouring slots of the same node, so their sample-table and
    // ring-buffer reads (both time-contiguous per node) coalesce
    int v = idx / S;
    int t = t0 + idx % S;
    if (t > P.T) return;

    float best = INF_COST, bestv = P.lex ? INF_COST : 0.0f;
    unsigned int bp = NO_PRED;
    if (t >= wlo[v] && t <= whi[v]) {
#if RING
        long long iv = poff[v] + imod(t - plo[v], plen[v]);
#else
        long long iv = poff[v] + (t - plo[v]);
#endif
        float4 a2v = SA[iv];  // single member: the end-node sample, loaded once
        float2 b2v = SB[iv];  // end-node sample: shared by every in-edge and duration
        // Seed: first evaluate the in-edge and duration that won for (v, t - S), which is already
        // final, so that the exact pruning below starts from a good bound. The full loop then
        // runs in its fixed order; its strict '<' keeps the seed on exact ties.
        int qs = -1, ks = -1;
        if (t - S >= 0) {
            unsigned int ps = pred[(size_t)(t - S) * P.V + v];
            if (ps != NO_PRED) { qs = ps >> 8; ks = ps & 0xFF; }
        }
        for (int pass = 0; pass < 2; pass++) {
        if (pass == 0 && qs < 0) continue;
        for (int q = (pass == 0 ? qs : 0); q < (pass == 0 ? qs + 1 : P.DEG); q++) {
            int e = v * P.DEG + q;
            int u = src[e];
            if (u < 0) continue;
            int kmin = ekmin[e], kmax = ekmax[e];
            if (pass == 0) { kmin = max(kmin, ks); kmax = min(kmax, ks); }
            int ulo = wlo[u], uhi = whi[u];
            float len = elen[e];
            float hx = ehx[e], hy = ehy[e];
            int mp = emid[e];
            // table positions of (u, ts) and (mp, ts + t), advanced with ts as k counts down
#if RING
            int Lu = plen[u], Lm = plen[mp];
            int ru = imod(t - kmax - plo[u], Lu);
            int rm = imod(2 * t - kmax - plo[mp], Lm);
            long long bu = poff[u], bm = poff[mp];
            for (int k = kmax; k >= kmin; k--, ru = (ru + 1 == Lu ? 0 : ru + 1), rm = (rm + 1 == Lm ? 0 : rm + 1)) {
                int ts = t - k;
#else
            long long bu = poff[u] - ulo, bm = poff[mp] - plo[mp] + t;  // + ts
            for (int k = kmax; k >= kmin; k--) {
                int ts = t - k;
                int ru = ts, rm = ts;
#endif
                if (ts < ulo || ts > uhi) continue;
                float eu = E[(size_t)u * P.R + (ts % P.R)];
                float evu = P.lex ? EV[(size_t)u * P.R + (ts % P.R)] : 0.0f;
                if (lex_ge(evu, eu, bestv, best)) continue; // costs are >= 0: cannot improve (exact pruning)
                float vx = 0.0f;  // weather violation along the track (voxel bound), first: it needs no member loop
                if (P.vox) {
                    vx = voxel_violation(P, eoff, pcell, ps0, ps1, VG, e, ts, k);
                    if (lex_ge(evu + vx, eu, bestv, best)) continue;
                }
                float dur_h = (float)k * P.dt_h;
                float vs = len / (dur_h * 3600.0f);
                float hull = K_HULL * vs * vs * vs;
                float v15 = vs * sqrtf(vs);
                float c = dur_h * 0.25f;
                long long i0 = bu + ru, i1 = bm + rm;
                // Sum over members; costs are >= 0, so a partial sum already >= best ends the candidate
                // (exact pruning), as does a sample point with more than cmax violating members.
                float acc = 0.0f;
                float vk = 0.0f;  // member 0's part of the edge's violation, known once member 0 is done
                int n0 = 0, n1 = 0, n2 = 0;
                bool ok = true;
                for (int m = 0; m < (NMEM ? NMEM : P.M); m++) {
                    float wm = NMEM == 1 ? 1.0f : W[m];
                    bool safety = (P.lex == 2 && (P.spow || !P.vox)) || (P.lex && m == 0);
                    if (wm == 0.0f && !P.hard && !safety) continue;
                    size_t mo = (size_t)m * P.NT;
                    float2 b0 = SB[mo + i0], b1 = SB[mo + i1], b2 = NMEM == 1 ? b2v : SB[mo + iv];
                    // soft limits: b.y is the weather penalty, and a power over p_max adds pen_kw;
                    // hard limits: b.y counts weather violations, and the member violates if any limit does
                    // lex: b.y is the relative weather excess (violation for lex = 2 if positive)
                    bool v0 = b0.y > 0.0f, v1 = b1.y > 0.0f, v2 = b2.y > 0.0f;
                    if (wm != 0.0f || (P.hard && P.p_max < INF_COST) || safety) {
                        float g0 = sample_power(SA[mo + i0], b0, hx, hy, vs, hull, v15, P.wps);
                        float g1 = sample_power(SA[mo + i1], b1, hx, hy, vs, hull, v15, P.wps);
                        float g2 = sample_power(NMEM == 1 ? a2v : SA[mo + iv], b2, hx, hy, vs, hull, v15, P.wps);
                        float p0 = fmaxf(g0, 0.0f), p1 = fmaxf(g1, 0.0f), p2 = fmaxf(g2, 0.0f);
                        if (P.hard || (P.lex == 2 && P.spow)) {
                            v0 = v0 || g0 > P.p_max; v1 = v1 || g1 > P.p_max; v2 = v2 || g2 > P.p_max;
                        } else if (P.lex == 2) {
                            if (m == 0) {
                                float x0 = fmaxf(g0 / P.p_max - 1.0f, 0.0f);
                                float x1 = fmaxf(g1 / P.p_max - 1.0f, 0.0f);
                                float x2 = fmaxf(g2 / P.p_max - 1.0f, 0.0f);
                                vk = (x0 + 2.0f * x1 + x2) * c;
                            }
                        } else if (P.lex == 1) {
                            if (m == 0) {
                                float x0 = fmaxf(fmaxf(b0.y, g0 / P.p_max - 1.0f), 0.0f);
                                float x1 = fmaxf(fmaxf(b1.y, g1 / P.p_max - 1.0f), 0.0f);
                                float x2 = fmaxf(fmaxf(b2.y, g2 / P.p_max - 1.0f), 0.0f);
                                vk = (x0 + 2.0f * x1 + x2) * c;
                            }
                        } else {
                            p0 = p0 + b0.y; p1 = p1 + b1.y; p2 = p2 + b2.y;
                            if (P.p_max < INF_COST) {
                                if (g0 > P.p_max) p0 = p0 + P.pen_kw;
                                if (g1 > P.p_max) p1 = p1 + P.pen_kw;
                                if (g2 > P.p_max) p2 = p2 + P.pen_kw;
                            }
                        }
                        acc = acc + wm * (p0 + 2.0f * p1 + p2);
                    }
                    if (P.hard || P.lex == 2) {
                        n0 += v0; n1 += v1; n2 += v2;
                        if (P.hard && (n0 > P.cmax || n1 > P.cmax || n2 > P.cmax)) { ok = false; break; }
                    }
                    if (NMEM != 1 && lex_ge(evu + vx + vk, eu + acc * c, bestv, best)) { ok = false; break; }
                }
                if (!ok) continue;
                float cand = eu + acc * c;
                float candv = evu + vx + vk;
                if (P.lex == 2) {
                    float fm = (float)P.M;
                    float x0 = fmaxf((float)n0 / fm - P.eps, 0.0f);
                    float x1 = fmaxf((float)n1 / fm - P.eps, 0.0f);
                    float x2 = fmaxf((float)n2 / fm - P.eps, 0.0f);
                    candv = evu + vx + ((x0 + 2.0f * x1 + x2) * c + vk);
                }
                if (!lex_ge(candv, cand, bestv, best)) {
                    // hard limits, one member: the candidate must also keep the limits at every sub-step
                    // (edge_within_limits; cheap away from exceedances thanks to the masks)
                    if (P.substep && !edge_within_limits(P, wind, wave, dwind, dwave, swind, swave, hfa, hfr, hfs,
                                                         pfi[u], pfj[u], pfi[v], pfj[v], ts, k)) continue;
                    best = cand; bestv = candv; bp = ((unsigned)q << 8) | (unsigned)k;
                }
            }
        }
        }
    }
    E[(size_t)v * P.R + (t % P.R)] = best;
    if (P.lex) EV[(size_t)v * P.R + (t % P.R)] = bestv;
    pred[(size_t)t * P.V + v] = (unsigned short)bp;
}

extern "C" __global__ void fill_f32(float* a, size_t n, float val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = val;
}

// Single-thread backtrack from (target, t_arr); writes node and slot per path step (reverse order).
extern "C" __global__ void backtrack(const Params P, int target, int t_arr, const int* __restrict__ src,
                                     const unsigned short* __restrict__ pred, int* path_v, int* path_t,
                                     int* n_out, int max_len) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int v = target, t = t_arr, n = 0;
    while (n < max_len) {
        path_v[n] = v; path_t[n] = t; n++;
        unsigned int bp = pred[(size_t)t * P.V + v];
        if (bp == NO_PRED) break;
        int q = bp >> 8, k = bp & 0xFF;
        v = src[v * P.DEG + q];
        t -= k;
    }
    *n_out = n;
}
