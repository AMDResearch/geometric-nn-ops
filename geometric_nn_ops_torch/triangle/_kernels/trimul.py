# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Layout-aware Triton-assisted triangle multiplication, forward only."""

import math
import os

import torch

from geometric_nn_ops_torch.triangle._direction import is_outgoing

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _welford_merge(mean_a, m2_a, count_a, mean_b, m2_b, count_b):
        count = count_a + count_b
        ratio = count_b / tl.maximum(count, 1.0)
        delta = mean_b - mean_a
        return (
            mean_a + delta * ratio,
            m2_a + m2_b + delta * delta * count_a * ratio,
            count,
        )

    @triton.jit
    def _row_norm(
        X,
        W,
        B,
        Y,
        C: tl.constexpr,
        SX: tl.constexpr,
        EPS: tl.constexpr,
        BC: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BC)
        x = tl.load(X + row * SX + col, col < C, 0).to(tl.float32)
        # Shifting preserves small variances when the input has a large offset.
        origin = tl.load(X + row * SX).to(tl.float32)
        x = tl.where(col < C, x - origin, 0.0)
        mean, m2, count = tl.reduce(
            (x, tl.full((BC,), 0.0, tl.float32), (col < C).to(tl.float32)),
            0,
            _welford_merge,
        )
        y = (x - mean) * tl.rsqrt(m2 / count + EPS)
        y = y * tl.load(W + col, col < C, 0) + tl.load(B + col, col < C, 0)
        tl.store(Y + row * C + col, y, col < C)

    @triton.jit
    def _channel_norm(
        X,
        W,
        B,
        Y,
        R: tl.constexpr,
        C: tl.constexpr,
        SX: tl.constexpr,
        EPS: tl.constexpr,
        BC: tl.constexpr,
        BR: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
        col = tl.arange(0, BC)
        valid = (col[:, None] < C) & (row[None, :] < R)
        x = tl.load(X + col[:, None].to(tl.int64) * SX + row[None, :], valid, 0).to(
            tl.float32
        )
        origin = tl.load(X + row, row < R, 0).to(tl.float32)
        x = tl.where(valid, x - origin[None, :], 0.0)
        counts = tl.broadcast_to((col[:, None] < C).to(tl.float32), (BC, BR))
        mean, m2, count = tl.reduce(
            (x, tl.full((BC, BR), 0.0, tl.float32), counts),
            0,
            _welford_merge,
        )
        y = (x - mean[None, :]) * tl.rsqrt(m2[None, :] / count[None, :] + EPS)
        y *= tl.load(W + col, col < C, 0)[:, None]
        y += tl.load(B + col, col < C, 0)[:, None]
        tl.store(Y + col[:, None].to(tl.int64) * R + row[None, :], y, valid)

    def welford_norm(x, weight, bias, eps, *, channel_major=False):
        """Normalize a validated matrix, retaining its consumer's layout."""
        rows, channels = x.shape
        if channel_major:
            y = torch.empty_strided(
                (rows, channels), (1, rows), device=x.device, dtype=x.dtype
            )
            _channel_norm[(triton.cdiv(rows, 16),)](
                x,
                weight.detach(),
                bias.detach(),
                y,
                rows,
                channels,
                x.stride(1),
                eps,
                triton.next_power_of_2(channels),
                16,
                num_warps=4,
                enable_fp_fusion=False,
            )
        elif _is_gfx12(x.device) and "ln" in _gfx12_opts():
            # gfx12: one row per program leaves wave32 CUs starved (125 GB/s);
            # pack rows per program. Same shifted-Welford math per row.
            y = torch.empty((rows, channels), device=x.device, dtype=x.dtype)
            br, warps = _GFX12_LN_CFG
            _row_norm_packed[(triton.cdiv(rows, br),)](
                x,
                weight.detach(),
                bias.detach(),
                y,
                rows,
                channels,
                x.stride(0),
                eps,
                triton.next_power_of_2(channels),
                br,
                num_warps=warps,
                enable_fp_fusion=False,
            )
        else:
            y = torch.empty((rows, channels), device=x.device, dtype=x.dtype)
            _row_norm[(rows,)](
                x,
                weight.detach(),
                bias.detach(),
                y,
                channels,
                x.stride(0),
                eps,
                triton.next_power_of_2(channels),
                num_warps=4,
                enable_fp_fusion=False,
            )
        return y

    @triton.jit
    def _input_gate(PG, MASK, M: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < K * M
        p = tl.load(PG + i, valid, 0).to(tl.float32)
        g = tl.load(PG + i + K * M, valid, 0).to(tl.float32)
        mask = tl.load(MASK + i % M, valid, 0).to(tl.float32)
        tl.store(PG + i, p * (1.0 / (1.0 + tl.exp(-g))) * mask, valid)

    @triton.jit
    def _output_gate(P, G, SIZE: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = i < SIZE
        p = tl.load(P + i, valid, 0).to(tl.float32)
        g = tl.load(G + i, valid, 0).to(tl.float32)
        tl.store(P + i, p * (1.0 / (1.0 + tl.exp(-g))), valid)

    # ---- gfx12 (RDNA4) execution variants: same math, different execution ----

    @triton.jit
    def _bmm_tn_blocked(
        A, B, O, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr
    ):
        # O[c] = A[c]^T @ B[c]; A[k, m] stored at (k//8)*8N + m*8 + k%8 (same for B).
        pid = tl.program_id(0)
        c = tl.program_id(1)
        nm = N // BM
        nn = N // BN
        width = GROUP * nn
        g = pid // width
        fm = g * GROUP
        gs = min(nm - fm, GROUP)
        pm = fm + (pid % width) % gs
        pn = (pid % width) // gs
        base = c.to(tl.int64) * N * N
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        koff = (rk // 8) * (8 * N) + rk % 8
        ap = A + base + rm[:, None] * 8 + koff[None, :]
        bp = B + base + koff[:, None] + rn[None, :] * 8
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(0, N, BK):
            acc = tl.dot(tl.load(ap), tl.load(bp), acc)
            ap += BK * N
            bp += BK * N
        tl.store(O + base + rm[:, None] * N + rn[None, :], acc.to(O.dtype.element_ty))

    @triton.jit
    def _bmm_nt_grouped(
        A, B, O, N, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr
    ):
        # O[c] = A[c] @ B[c]^T, [hc, N, N] row-major, fp32 accumulate; N % BM/BN/BK == 0.
        pid = tl.program_id(0)
        c = tl.program_id(1)
        nm = N // BM
        nn = N // BN
        width = GROUP * nn
        g = pid // width
        fm = g * GROUP
        gs = min(nm - fm, GROUP)
        pm = fm + (pid % width) % gs
        pn = (pid % width) // gs
        base = c.to(tl.int64) * N * N
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        ap = A + base + rm[:, None] * N + rk[None, :]
        bp = B + base + rn[:, None] * N + rk[None, :]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(0, N, BK):
            acc = tl.dot(tl.load(ap), tl.trans(tl.load(bp)), acc)
            ap += BK
            bp += BK
        tl.store(O + base + rm[:, None] * N + rn[None, :], acc.to(O.dtype.element_ty))

    @triton.jit
    def _row_norm_packed(
        X,
        W,
        B,
        Y,
        R,
        C: tl.constexpr,
        SX: tl.constexpr,
        EPS: tl.constexpr,
        BC: tl.constexpr,
        BR: tl.constexpr,
    ):
        # BR rows per program; per-row shifted Welford exactly as _row_norm.
        row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
        col = tl.arange(0, BC)
        rv = row < R
        valid = rv[:, None] & (col[None, :] < C)
        x = tl.load(X + row[:, None] * SX + col[None, :], valid, 0).to(tl.float32)
        origin = tl.load(X + row * SX, rv, 0).to(tl.float32)
        x = tl.where(valid, x - origin[:, None], 0.0)
        counts = tl.broadcast_to((col[None, :] < C).to(tl.float32), (BR, BC))
        mean, m2, count = tl.reduce(
            (x, tl.full((BR, BC), 0.0, tl.float32), counts),
            1,
            _welford_merge,
        )
        y = (x - mean[:, None]) * tl.rsqrt(m2[:, None] / count[:, None] + EPS)
        y = y * tl.load(W + col, col < C, 0)[None, :]
        y += tl.load(B + col, col < C, 0)[None, :]
        tl.store(Y + row[:, None] * C + col[None, :], y, valid)

    @triton.jit
    def _proj_gate_cm(
        Wg,
        ZN,
        MASK,
        OUT,
        N,
        M,
        HC: tl.constexpr,
        C: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        BLOCKED: tl.constexpr,
        BM: tl.constexpr,
        BU: tl.constexpr,
        BV: tl.constexpr,
        BK: tl.constexpr,
    ):
        # One of a / b (program_id(2)) for BM hidden channels x a BU x BV pair tile.
        # acc_p = Wp·znᵀ and acc_g = Wg·znᵀ from one read of zn; epilogue
        # p·sigmoid(g)·mask on the fp32 accumulators; channel-major store
        # OUT[which, k, u*N + v]. TRANSPOSE stores pair (v, u) at (u, v).
        pid_m = tl.program_id(0)
        pid_s = tl.program_id(1)
        which = tl.program_id(2)
        if TRANSPOSE:
            nv = tl.cdiv(N, BV)
            u = (pid_s // nv) * BU + tl.arange(0, BU)
            v = (pid_s % nv) * BV + tl.arange(0, BV)
            uu = tl.reshape(tl.broadcast_to(u[:, None], (BU, BV)), (BU * BV,))
            vv = tl.reshape(tl.broadcast_to(v[None, :], (BU, BV)), (BU * BV,))
            sval = (uu < N) & (vv < N)
            src = vv.to(tl.int64) * N + uu
            dst = uu.to(tl.int64) * N + vv
        elif BLOCKED:
            # storage order (u//8)*8N + v*8 + u%8 (u-contiguous in groups of 8; N % 8 == 0):
            # walk the destination contiguously and gather the source pairs.
            dst = pid_s.to(tl.int64) * (BU * BV) + tl.arange(0, BU * BV)
            sval = dst < M
            grp = dst // (8 * N)
            rem = dst % (8 * N)
            src = (grp * 8 + rem % 8) * N + rem // 8
        else:
            # contiguous pair block: lets the compiler vectorize loads/stores
            dst = pid_s.to(tl.int64) * (BU * BV) + tl.arange(0, BU * BV)
            sval = dst < M
            src = dst
        k = pid_m * BM + tl.arange(0, BM)
        kv = k < HC
        wp_row = which * HC + k
        wg_row = (2 + which) * HC + k
        acc_p = tl.zeros((BM, BU * BV), dtype=tl.float32)
        acc_g = tl.zeros((BM, BU * BV), dtype=tl.float32)
        for c0 in range(0, C, BK):
            c = c0 + tl.arange(0, BK)
            cv = c < C
            z = tl.load(
                ZN + src[None, :] * C + c[:, None], cv[:, None] & sval[None, :], 0
            )
            wmask = kv[:, None] & cv[None, :]
            wp = tl.load(Wg + wp_row[:, None] * C + c[None, :], wmask, 0)
            wg = tl.load(Wg + wg_row[:, None] * C + c[None, :], wmask, 0)
            acc_p = tl.dot(wp, z, acc_p)
            acc_g = tl.dot(wg, z, acc_g)
        mask = tl.load(MASK + src, sval, 0).to(tl.float32)
        res = acc_p * (1.0 / (1.0 + tl.exp(-acc_g))) * mask[None, :]
        ptr = OUT + which.to(tl.int64) * HC * M + k[:, None].to(tl.int64) * M
        tl.store(
            ptr + dst[None, :],
            res.to(OUT.dtype.element_ty),
            kv[:, None] & sval[None, :],
        )

    @triton.jit
    def _ln_proj_gate(
        X,
        LNW,
        LNB,
        Wg,
        MASK,
        OUT,
        ZN,
        N,
        M,
        EPS,
        HC: tl.constexpr,
        C: tl.constexpr,
        BC: tl.constexpr,
        BLOCKED: tl.constexpr,
        STORE_ZN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        # One program = BM pair positions: shifted-Welford LN-in once in registers, then all
        # 2*HC gated projections from that tile; channel-major (or k%8-blocked) a/b store.
        pid = tl.program_id(0)
        t = pid.to(tl.int64) * BM + tl.arange(0, BM)
        ok = t < M
        if BLOCKED:
            grp = t // (8 * N)
            rem = t % (8 * N)
            src = (grp * 8 + rem % 8) * N + rem // 8
        else:
            src = t
        col = tl.arange(0, BC)
        cv = col < C
        x = tl.load(X + src[:, None] * C + col[None, :], ok[:, None] & cv[None, :], 0).to(tl.float32)
        origin = tl.load(X + src * C, ok, 0).to(tl.float32)
        x = tl.where(cv[None, :], x - origin[:, None], 0.0)
        cnt = tl.broadcast_to(cv[None, :].to(tl.float32), (BM, BC))
        mean, m2, count = tl.reduce(
            (x, tl.full((BM, BC), 0.0, tl.float32), cnt),
            1,
            _welford_merge,
        )
        y = (x - mean[:, None]) * tl.rsqrt(m2[:, None] / count[:, None] + EPS)
        y = y * tl.load(LNW + col, cv, 0)[None, :] + tl.load(LNB + col, cv, 0)[None, :]
        y = tl.where(cv[None, :], y, 0.0)
        xn = y.to(Wg.dtype.element_ty)
        if STORE_ZN:
            tl.store(ZN + src[:, None] * C + col[None, :], xn, ok[:, None] & cv[None, :])
        xt = tl.trans(xn)
        mk = tl.load(MASK + src, ok, 0).to(tl.float32)
        for n0 in range(0, 2 * HC, BN):
            rn = n0 + tl.arange(0, BN)
            nv = rn < 2 * HC
            wmask = nv[:, None] & cv[None, :]
            wp = tl.load(Wg + rn[:, None] * C + col[None, :], wmask, 0)
            wg = tl.load(Wg + (2 * HC + rn[:, None]) * C + col[None, :], wmask, 0)
            accp = tl.dot(wp, xt)
            accg = tl.dot(wg, xt)
            o = accp * (1.0 / (1.0 + tl.exp(-accg))) * mk[None, :]
            tl.store(
                OUT + rn[:, None].to(tl.int64) * M + t[None, :],
                o.to(OUT.dtype.element_ty),
                nv[:, None] & ok[None, :],
            )

    @triton.jit
    def _ln_proj_gate_stream(
        X,
        LNW,
        LNB,
        Wg,
        MASK,
        OUT,
        ZN,
        N,
        M,
        EPS,
        HC: tl.constexpr,
        C: tl.constexpr,
        BLOCKED: tl.constexpr,
        STORE_ZN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # Streaming variant for large C: shifted-Welford statistics merged over C-chunks (no full
        # fp32 row tile in registers), then each output chunk re-reads x chunks (L0/L2 hits) and
        # normalizes them on the fly before the dot.
        pid = tl.program_id(0)
        t = pid.to(tl.int64) * BM + tl.arange(0, BM)
        ok = t < M
        if BLOCKED:
            grp = t // (8 * N)
            rem = t % (8 * N)
            src = (grp * 8 + rem % 8) * N + rem // 8
        else:
            src = t
        origin = tl.load(X + src * C, ok, 0).to(tl.float32)
        mean = tl.zeros((BM,), tl.float32)
        m2 = tl.zeros((BM,), tl.float32)
        count = tl.zeros((BM,), tl.float32)
        for k0 in range(0, C, BK):
            ck = k0 + tl.arange(0, BK)
            kv = ck < C
            xk = tl.load(X + src[:, None] * C + ck[None, :], ok[:, None] & kv[None, :], 0).to(tl.float32)
            xk = tl.where(kv[None, :], xk - origin[:, None], 0.0)
            cnt = tl.broadcast_to(kv[None, :].to(tl.float32), (BM, BK))
            mb, m2b, cb = tl.reduce((xk, tl.full((BM, BK), 0.0, tl.float32), cnt), 1, _welford_merge)
            mean, m2, count = _welford_merge(mean, m2, count, mb, m2b, cb)
        rstd = tl.rsqrt(m2 / count + EPS)
        mk = tl.load(MASK + src, ok, 0).to(tl.float32)
        for n0 in range(0, 2 * HC, BN):
            rn = n0 + tl.arange(0, BN)
            nv = rn < 2 * HC
            accp = tl.zeros((BN, BM), tl.float32)
            accg = tl.zeros((BN, BM), tl.float32)
            for k0 in range(0, C, BK):
                ck = k0 + tl.arange(0, BK)
                kv = ck < C
                xk = tl.load(X + src[:, None] * C + ck[None, :], ok[:, None] & kv[None, :], 0).to(tl.float32)
                yk = (xk - origin[:, None] - mean[:, None]) * rstd[:, None]
                yk = yk * tl.load(LNW + ck, kv, 0)[None, :] + tl.load(LNB + ck, kv, 0)[None, :]
                yk = tl.where(kv[None, :], yk, 0.0).to(Wg.dtype.element_ty)
                if STORE_ZN:
                    if n0 == 0:
                        tl.store(ZN + src[:, None] * C + ck[None, :], yk, ok[:, None] & kv[None, :])
                wmask = nv[:, None] & kv[None, :]
                wp = tl.load(Wg + rn[:, None] * C + ck[None, :], wmask, 0)
                wg = tl.load(Wg + (2 * HC + rn[:, None]) * C + ck[None, :], wmask, 0)
                ykt = tl.trans(yk)
                accp = tl.dot(wp, ykt, accp)
                accg = tl.dot(wg, ykt, accg)
            o = accp * (1.0 / (1.0 + tl.exp(-accg))) * mk[None, :]
            tl.store(
                OUT + rn[:, None].to(tl.int64) * M + t[None, :],
                o.to(OUT.dtype.element_ty),
                nv[:, None] & ok[None, :],
            )

    @triton.jit
    def _out_gate_gemm(
        NRM,
        ZN,
        WP,
        WG,
        RES,
        ROWS,
        SN,
        LNW,
        LNB,
        EPS,
        H: tl.constexpr,
        C: tl.constexpr,
        BC: tl.constexpr,
        ADD: tl.constexpr,
        RECOMP: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # RES[p, j] (+)= (LNout[p, :]·WP[j, :]) * sigmoid(ZN[p, :]·WG[j, :]).
        # LNout is channel-major: element (p, h) at NRM + h * SN + p.
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        p = pid_m * BM + tl.arange(0, BM)
        j = pid_n * BN + tl.arange(0, BN)
        pv = p < ROWS
        jv = j < C
        acc_v = tl.zeros((BM, BN), dtype=tl.float32)
        for h0 in range(0, H, BK):
            h = h0 + tl.arange(0, BK)
            hv = h < H
            a = tl.load(
                NRM + h[None, :].to(tl.int64) * SN + p[:, None],
                pv[:, None] & hv[None, :],
                0,
            )
            w = tl.load(WP + j[None, :] * H + h[:, None], hv[:, None] & jv[None, :], 0)
            acc_v = tl.dot(a, w, acc_v)
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        if RECOMP:
            # ZN points at the raw input x: recompute the shifted-Welford LN-in here.
            col = tl.arange(0, BC)
            cv = col < C
            x = tl.load(
                ZN + p[:, None].to(tl.int64) * C + col[None, :], pv[:, None] & cv[None, :], 0
            ).to(tl.float32)
            origin = tl.load(ZN + p.to(tl.int64) * C, pv, 0).to(tl.float32)
            x = tl.where(cv[None, :], x - origin[:, None], 0.0)
            cnt = tl.broadcast_to(cv[None, :].to(tl.float32), (BM, BC))
            mean, m2, count = tl.reduce(
                (x, tl.full((BM, BC), 0.0, tl.float32), cnt), 1, _welford_merge
            )
            xn = (x - mean[:, None]) * tl.rsqrt(m2[:, None] / count[:, None] + EPS)
            xn = xn * tl.load(LNW + col, cv, 0)[None, :] + tl.load(LNB + col, cv, 0)[None, :]
            xn = tl.where(cv[None, :], xn, 0.0)
            w = tl.load(WG + j[None, :] * C + col[:, None], cv[:, None] & jv[None, :], 0)
            acc_g = tl.dot(xn.to(w.dtype), w, acc_g)
        else:
            for c0 in range(0, C, BK):
                c = c0 + tl.arange(0, BK)
                cv = c < C
                z = tl.load(
                    ZN + p[:, None].to(tl.int64) * C + c[None, :],
                    pv[:, None] & cv[None, :],
                    0,
                )
                w = tl.load(
                    WG + j[None, :] * C + c[:, None], cv[:, None] & jv[None, :], 0
                )
                acc_g = tl.dot(z, w, acc_g)
        out = acc_v * (1.0 / (1.0 + tl.exp(-acc_g)))
        ptr = RES + p[:, None].to(tl.int64) * C + j[None, :]
        valid = pv[:, None] & jv[None, :]
        if ADD:
            out += tl.load(ptr, valid, 0).to(tl.float32)
        tl.store(ptr, out.to(RES.dtype.element_ty), valid)


    @triton.jit
    def _out_norm_gate_cm(
        CF,
        ZN,
        WPS,
        WB,
        WG,
        LNW,
        LNB,
        RES,
        SN,
        EPS,
        H: tl.constexpr,
        C: tl.constexpr,
        ADD: tl.constexpr,
        CENTER_ONLY: tl.constexpr,
        BP: tl.constexpr,
        NC: tl.constexpr,
        KB: tl.constexpr,
    ):
        # RES[p, j] (+)= (LNout(CF[:, p])·WP[j, :]) * sigmoid(ZN[p, :]·WG[j, :]) with the
        # channel-major contraction CF (element (h, p) at CF + h * SN + p) normalized
        # in-kernel: two-pass centered statistics over H, then the same normalized bf16
        # operand _channel_norm would have stored. Needs full BP tiles, H % KB == 0,
        # C % NC == 0, C % KB == 0. Output channels are chunked by NC to bound registers.
        pid = tl.program_id(0)
        p = pid.to(tl.int64) * BP + tl.arange(0, BP)
        k = tl.arange(0, KB)
        # one read of the contraction: per-chunk centered (mean, M2), merged (Chan) -> Welford-exact
        mean = tl.zeros((BP,), tl.float32)
        m2 = tl.zeros((BP,), tl.float32)
        for h0 in range(0, H, KB):
            x = tl.load(CF + (h0 + k)[:, None].to(tl.int64) * SN + p[None, :]).to(tl.float32)
            cm = tl.sum(x, axis=0) / KB
            d = x - cm[None, :]
            cm2 = tl.sum(d * d, axis=0)
            delta = cm - mean
            nb = h0 * 1.0
            tot = nb + KB
            mean = mean + delta * (KB / tot)
            m2 = m2 + cm2 + delta * delta * (nb * KB / tot)
        rstd = tl.rsqrt(m2 / H + EPS)
        n0 = tl.arange(0, NC)
        for j0 in range(0, C, NC):
            j = j0 + n0
            acc_v = tl.zeros((BP, NC), dtype=tl.float32)
            for h0 in range(0, H, KB):
                h = h0 + k
                x = tl.load(CF + h[:, None].to(tl.int64) * SN + p[None, :]).to(tl.float32)
                w = tl.load(WPS + j[None, :] * H + h[:, None])
                if CENTER_ONLY:
                    # centered in the prologue (exact); rstd, ln_w (in WPS) and ln_b (WB) applied around the dot
                    acc_v = tl.dot(tl.trans((x - mean[None, :]).to(w.dtype)), w, acc_v)
                else:
                    y = (x - mean[None, :]) * rstd[None, :] * tl.load(LNW + h)[:, None] + tl.load(LNB + h)[:, None]
                    acc_v = tl.dot(tl.trans(y.to(w.dtype)), w, acc_v)
            if CENTER_ONLY:
                acc_v = acc_v * rstd[:, None] + tl.load(WB + j)[None, :]
            acc_g = tl.zeros((BP, NC), dtype=tl.float32)
            for c0 in range(0, C, KB):
                c = c0 + k
                z = tl.load(ZN + p[:, None] * C + c[None, :])
                w = tl.load(WG + j[None, :] * C + c[:, None])
                acc_g = tl.dot(z, w, acc_g)
            out = acc_v * (1.0 / (1.0 + tl.exp(-acc_g)))
            ptr = RES + p[:, None] * C + j[None, :]
            if ADD:
                out += tl.load(ptr).to(tl.float32)
            tl.store(ptr, out.to(RES.dtype.element_ty))


_LN_MAX_ELEMENTS = 1 << 30
_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# gfx12 (RDNA4, wave32, no fp32 WMMA) execution choices. gfx950 is unaffected.
#   ln   : pack rows per Welford LN program            (all dtypes)
#   gate : sigmoid·proj·mask in the projection GEMM epilogue (fp16/bf16)
#   out  : output value/gate GEMMs + gate fused, stored into result (fp16/bf16)
#   tin  : incoming operands stored transposed -> NT contraction (fp16/bf16)
_GFX12_ALL_OPTS = ("ln", "gate", "out", "tbmm", "lnproj", "outnorm")
_GFX12_LNPROJ_MAX_C = 128  # row-owning fused LN spills beyond this (C=384: 264 spilled VGPRs)
_GFX12_LNPROJ_CFGS = {128: (64, 16, 4), 384: (64, 32, 8)}  # BLOCK_M, BLOCK_N, warps
_GFX12_LNSTREAM_CFGS = {128: (64, 64, 32, 4), 384: (64, 128, 32, 8)}  # BLOCK_M, BLOCK_N, BLOCK_K, warps
# per-C configs swept on gfx1201 at N=512 (tune3.py)
_GFX12_PROJ_CFGS = {
    128: dict(BM=64, BU=1, BV=128, BK=32, num_warps=4, num_stages=1),
    384: dict(BM=64, BU=1, BV=128, BK=32, num_warps=4, num_stages=1),
}
_GFX12_OUT_CFGS = {
    128: dict(BM=32, BN=128, BK=64, num_warps=4, num_stages=1),
    384: dict(BM=64, BN=128, BK=32, num_warps=4, num_stages=1),
}
_GFX12_OUT_RECOMP_CFGS = {
    128: dict(BM=64, BN=128, BK=64, num_warps=8, num_stages=1),
    384: dict(BM=32, BN=64, BK=64, num_warps=8, num_stages=1),
}
_GFX12_KERNEL_STATS = {}
# fused LN-out + output GEMMs (outnorm), per C, swept on gfx1201 at N=512 (kf384/sweep_out.jsonl)
_GFX12_OUTNORM_CFGS = {128: dict(BP=64, NC=64, KB=64, num_warps=4, num_stages=2), 384: dict(BP=32, NC=128, KB=64, num_warps=4, num_stages=1)}
_GFX12_OUTNORM_CFG = dict(BP=32, NC=128, KB=64, num_warps=4, num_stages=1)  # BLOCK_P, output chunk, K chunk
if os.environ.get("GNN_TRIMUL_OUTNORM_CFG"):  # tuning hook: "BP,NC,KB,warps,stages"
    _v = [int(t) for t in os.environ["GNN_TRIMUL_OUTNORM_CFG"].split(",")]
    _GFX12_OUTNORM_CFG = dict(BP=_v[0], NC=_v[1], KB=_v[2], num_warps=_v[3], num_stages=_v[4])


def _gfx12_lnproj_cfg(c):
    return _GFX12_LNPROJ_CFGS.get(c, (16, 64, 4))
# per-N candidate tiles (first that divides N wins); from the KernelForge KEEP, measured on gfx1201
_GFX12_TN_CFGS = {
    256: ((64, 128, 64, 4, 2), (64, 64, 32, 4, 2)),
    512: ((128, 128, 32, 4, 2), (64, 128, 32, 4, 2), (64, 64, 32, 4, 2)),
    768: ((128, 256, 32, 8, 2), (64, 128, 32, 4, 2), (64, 64, 32, 4, 2)),
    1024: ((128, 256, 32, 8, 2), (64, 128, 32, 4, 2), (64, 64, 32, 4, 2)),
}
_GFX12_BMM_CFGS = {
    256: ((64, 128, 128, 4, 2), (64, 64, 64, 4, 2)),
    512: ((64, 128, 64, 4, 3), (64, 64, 64, 4, 2)),
    768: ((64, 128, 64, 4, 2), (64, 64, 64, 4, 2)),
    1024: ((64, 128, 64, 4, 2), (64, 64, 64, 4, 2)),
}
_GFX12_LN_CFG = (8, 2)  # rows per program, warps
_GFX12_PROJ_CFG = dict(BM=64, BU=1, BV=64, BK=64, num_warps=8, num_stages=2)
_GFX12_OUT_CFG = dict(BM=64, BN=128, BK=32, num_warps=4, num_stages=2)


def _gfx12_bmm_cfg(n):
    """(BM, BN, BK, warps, stages) for the Triton NT bmm, or None -> torch.bmm."""
    for bm, bn, bk, nw, ns in _GFX12_BMM_CFGS.get(min(_GFX12_BMM_CFGS, key=lambda k: abs(k - n)), ()):
        if n % bm == 0 and n % bn == 0 and n % bk == 0:
            return bm, bn, bk, nw, ns
    return None


def _gfx12_tn_cfg(n):
    for bm, bn, bk, nw, ns in _GFX12_TN_CFGS.get(min(_GFX12_TN_CFGS, key=lambda k: abs(k - n)), ()):
        if n % bm == 0 and n % bn == 0 and n % bk == 0 and bk % 8 == 0:
            return bm, bn, bk, nw, ns
    return None


def _bmm_tn_blocked_call(a, b, out, cfg):
    n = a.shape[-1]
    bm, bn, bk, nw, ns = cfg
    _bmm_tn_blocked[((n // bm) * (n // bn), a.shape[0])](
        a, b, out, n, bm, bn, bk, 8, num_warps=nw, num_stages=ns
    )


def _bmm_nt(a, b, out):
    """out[c] = a[c] @ b[c]^T on gfx12 via Triton when the tile divides N, else torch."""
    n = a.shape[-1]
    cfg = _gfx12_bmm_cfg(n)
    if cfg is None:
        torch.bmm(a, b.transpose(1, 2), out=out)
        return
    bm, bn, bk, nw, ns = cfg
    _bmm_nt_grouped[((n // bm) * (n // bn), a.shape[0])](
        a, b, out, n, bm, bn, bk, 8, num_warps=nw, num_stages=ns
    )


def _gfx12_opts():
    """Enabled gfx12 options; GNN_TRIMUL_GFX12_OPTS='ln,gate' selects a subset."""
    env = os.environ.get("GNN_TRIMUL_GFX12_OPTS")
    if env is None:
        return _GFX12_ALL_OPTS
    return tuple(o for o in env.split(",") if o)


def _arch(device):
    return getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")


def _is_gfx12(device):
    return device.type == "cuda" and _arch(device).split(":")[0].startswith("gfx12")


def _require_inference(x):
    if torch.is_grad_enabled() or torch.is_autocast_enabled():
        raise ValueError("Optimized inference requires no_grad and no autocast")
    if x.dtype not in _SUPPORTED_DTYPES or x.requires_grad:
        raise ValueError(
            "Optimized inference requires detached FP32, FP16 or BF16 activations"
        )
    if os.environ.get("TRITON_INTERPRET") == "1" and x.device.type == "cpu":
        return
    if x.device.type != "cuda":
        raise ValueError("Optimized inference requires a GPU tensor")
    if _arch(x.device).split(":")[0] != "gfx950" and not _is_gfx12(x.device):
        raise ValueError(
            "Optimized inference is currently supported only on gfx950 and gfx12"
        )


def _tensor(value, shape, device, dtype, name, *, contiguous=True):
    if (
        value.shape != shape
        or value.dtype != dtype
        or value.device != device
        or (contiguous and not value.is_contiguous())
    ):
        raise ValueError(
            f"{name} must be {dtype} {shape} on {device}"
            + (" and contiguous" if contiguous else "")
        )


class LayoutAwareTriangleMultiplicativeUpdate:
    """Bounded, bias-free projection TriMul with true Welford normalizations.

    Parameters use the existing concatenated [a; b] p_in/g_in convention.
    Torch GEMMs and bmm perform projections/contractions. No model import,
    global hooks or training fallback is installed. Weights remain caller-owned;
    ordinary in-place weight updates invalidate cached grouped weights.
    Rebuild this object after replacing parameter tensors (e.g. model.to()).
    """

    def __init__(
        self,
        *,
        norm_in_weight,
        norm_in_bias,
        p_in_weight,
        g_in_weight,
        norm_out_weight,
        norm_out_bias,
        p_out_weight,
        g_out_weight,
        p_in_bias=None,
        g_in_bias=None,
        p_out_bias=None,
        g_out_bias=None,
        eps=1e-5,
        norm_out_eps=None,
        memory_budget_bytes=12 << 30,
        triton_input_gate=False,
        triton_output_gate=False,
    ):
        self.weights = (
            norm_in_weight,
            norm_in_bias,
            p_in_weight,
            g_in_weight,
            norm_out_weight,
            norm_out_bias,
            p_out_weight,
            g_out_weight,
        )
        self.biases = (p_in_bias, g_in_bias, p_out_bias, g_out_bias)
        self.eps = float(eps)
        self.norm_out_eps = self.eps if norm_out_eps is None else float(norm_out_eps)
        if not all(math.isfinite(e) and e > 0 for e in (self.eps, self.norm_out_eps)):
            raise ValueError("LayerNorm epsilons must be positive and finite")
        if (
            not isinstance(memory_budget_bytes, int)
            or isinstance(memory_budget_bytes, bool)
            or memory_budget_bytes < 1
        ):
            raise ValueError("memory_budget_bytes must be a positive integer")
        if not isinstance(triton_input_gate, bool) or not isinstance(
            triton_output_gate, bool
        ):
            raise ValueError("Triton gate switches must be boolean")
        self.memory_budget_bytes = memory_budget_bytes
        self.triton_input_gate = triton_input_gate
        self.triton_output_gate = triton_output_gate
        self._cached_key = None
        self._cached_weights = None

    def _outnorm_weights(self, center):
        """linear_z weight for the fused LN-out kernel: as is, or (center) scaled by the LN-out
        weight with the LN-out bias folded into an fp32 output bias (scaling only; no mean is
        subtracted after the dot)."""
        _, _, _, _, now, nob, pow_, _ = self.weights
        if not center:
            return pow_, pow_
        key = (pow_.data_ptr(), getattr(pow_, "_version", None), now.data_ptr(), nob.data_ptr())
        ent = getattr(self, "_outnorm_cache", None)
        if ent is not None and ent[0] == key:
            return ent[1]
        wf = pow_.detach().float()
        val = ((wf * now.detach().float()[None, :]).to(pow_.dtype).contiguous(), (wf @ nob.detach().float()).contiguous())
        if not pow_.is_inference():
            self._outnorm_cache = (key, val)
        return val

    def _grouped_weights(self, hc, h, c):
        pw, gw = self.weights[2:4]
        # Inference tensors have no version counter; never cache them.
        key = (
            None
            if pw.is_inference() or gw.is_inference()
            else (
                hc,
                pw.data_ptr(),
                pw._version,
                gw.data_ptr(),
                gw._version,
            )
        )
        if key is not None and key == self._cached_key:
            return self._cached_weights
        parts = (*pw.detach().split(h), *gw.detach().split(h))
        grouped = (
            torch.stack(parts)
            .view(4, h // hc, hc, c)
            .transpose(0, 1)
            .reshape(h // hc, 4 * hc, c)
            .contiguous()
        )
        self._cached_key, self._cached_weights = key, grouped
        return grouped

    def __call__(self, x, direction="outgoing", mask=None, *, out=None, add=False):
        """Update [*, N, N, C]; optional contiguous ``out`` may alias ``x``.

        ``add=True`` requires ``out`` and adds the update to its existing values.
        Masks may be broadcast bool or floating point, including fractional weights.
        """
        _require_inference(x)
        outgoing = is_outgoing(direction)
        if (
            x.ndim < 3
            or x.shape[-3] != x.shape[-2]
            or not x.is_contiguous()
            or x.numel() == 0
        ):
            raise ValueError("x must be a nonempty contiguous square pair tensor")
        n, c = x.shape[-2:]
        pw = self.weights[2]
        if pw.ndim != 2 or pw.shape[0] % 2:
            raise ValueError("p_in_weight must have 2 * hidden rows")
        h = pw.shape[0] // 2
        if not min(h, c) >= 1 or max(h, c) > 1024:
            raise ValueError("Input and hidden channels must be in [1, 1024]")
        shapes = [(c,), (c,), (2 * h, c), (2 * h, c), (h,), (h,), (c, h), (c, c)]
        for i, (weight, shape) in enumerate(zip(self.weights, shapes, strict=True)):
            _tensor(weight, shape, x.device, x.dtype, f"weight[{i}]")
        for i, (bias, shape) in enumerate(
            zip(self.biases, ((2 * h,), (2 * h,), (c,), (c,)), strict=True)
        ):
            if bias is not None:
                _tensor(bias, shape, x.device, x.dtype, f"bias[{i}]")
        if not isinstance(add, bool) or (add and out is None):
            raise ValueError("add must be boolean and requires out")
        if out is not None:
            _tensor(out, x.shape, x.device, x.dtype, "out")
            if out.requires_grad:
                raise ValueError("out must not require gradients")
            storage = out.untyped_storage().data_ptr()
            if (
                storage == x.untyped_storage().data_ptr()
                and out.data_ptr() != x.data_ptr()
            ):
                raise ValueError("out may alias x exactly, not partially")
            if any(storage == w.untyped_storage().data_ptr() for w in self.weights):
                raise ValueError("out must not alias weights")
        if mask is not None:
            if mask.device != x.device or mask.dtype not in (
                torch.bool,
                *_SUPPORTED_DTYPES,
            ):
                raise ValueError(
                    "mask must be bool, FP32, FP16 or BF16 on the input device"
                )
            if mask.requires_grad:
                raise ValueError("mask must not require gradients")
            if (
                out is not None
                and mask.untyped_storage().data_ptr()
                == out.untyped_storage().data_ptr()
            ):
                raise ValueError("out must not alias mask")
            mask = mask.broadcast_to(x.shape[:-1]).reshape(-1, n, n)
        m = n * n
        if self.memory_budget_bytes < max(4 * m * 4, 4 * (2 * h + 3 * c)):
            raise ValueError("memory_budget_bytes cannot hold one head/output row")
        cap = min(h, self.memory_budget_bytes // (4 * m * 4))
        hc = next(d for d in range(cap, 0, -1) if h % d == 0)
        grouped = self._grouped_weights(hc, h, c)
        result = torch.empty_like(x) if out is None else out
        xb, rb = x.view(-1, n, n, c), result.view(-1, n, n, c)
        for batch in range(xb.shape[0]):
            pair_mask = (
                x.new_ones(1, m)
                if mask is None
                else mask[batch].reshape(1, m).to(x.dtype).contiguous()
            )
            self._update(xb[batch], rb[batch], pair_mask, grouped, h, hc, outgoing, add)
        return result

    def _update(self, x, result, mask, grouped, h, hc, outgoing, add):
        import triton

        n, _, c = x.shape
        m = n * n
        niw, nib, _, _, now, nob, pow_, gow = self.weights
        pib, gib, pob, gob = self.biases
        xf = x.view(m, c)
        ln_rows = max(1, _LN_MAX_ELEMENTS // c)
        g12 = (
            _is_gfx12(x.device)
            and x.dtype in (torch.float16, torch.bfloat16)
            and all(bias is None for bias in self.biases)
        )
        o12 = _gfx12_opts() if g12 else ()
        lnstream = "lnproj" in o12 and "gate" in o12 and "lnstream" in o12
        lnproj = "lnproj" in o12 and "gate" in o12 and (c <= _GFX12_LNPROJ_MAX_C or lnstream or "lnforce" in o12)
        recomp = lnproj and "recomp" in o12 and "out" in o12
        if lnproj:
            zn = None if recomp else torch.empty_like(xf)
        elif m <= ln_rows:
            zn = welford_norm(xf, niw, nib, self.eps)
        else:
            zn = torch.empty_like(xf)
            for r in range(0, m, ln_rows):
                zn[r : r + ln_rows] = welford_norm(
                    xf[r : r + ln_rows], niw, nib, self.eps
                )
        # gfx12 fp16/bf16 without biases: fused execution (same math as below).
        gfx12 = (
            _is_gfx12(x.device)
            and x.dtype in (torch.float16, torch.bfloat16)
            and all(bias is None for bias in self.biases)
        )
        opts = _gfx12_opts() if gfx12 else ()
        transposed_in = "tin" in opts and "gate" in opts and not outgoing
        tn_cfg = (
            _gfx12_tn_cfg(n)
            if "tbmm" in opts and "gate" in opts and not outgoing and n % 8 == 0
            else None
        )
        if tn_cfg is not None:
            transposed_in = False  # blocked layout instead of a transposed store
        contracted = x.new_empty(h, n, n)
        for i, weight in enumerate(grouped):
            if lnproj:
                ab = x.new_empty(2, hc, m)
                blocked = tn_cfg is not None
                store_zn = zn is not None and i == 0
                common = (xf, niw, nib, weight, mask, ab, zn if zn is not None else xf, n, m, self.eps, hc, c)
                if lnstream:
                    bm, bn, bk, nw = _GFX12_LNSTREAM_CFGS.get(c, (32, 64, 64, 4))
                    k = _ln_proj_gate_stream[(triton.cdiv(m, bm),)](
                        *common, blocked, store_zn, bm, bn, bk, num_warps=nw
                    )
                else:
                    bm, bn, nw = _gfx12_lnproj_cfg(c)
                    k = _ln_proj_gate[(triton.cdiv(m, bm),)](
                        *common, triton.next_power_of_2(c), blocked, store_zn, bm, bn, num_warps=nw
                    )
                _GFX12_KERNEL_STATS["ln_proj"] = (
                    getattr(k, "n_regs", None),
                    getattr(k, "n_spills", None),
                )
                a, b = ab[0].view(hc, n, n), ab[1].view(hc, n, n)
                target = contracted[i * hc : (i + 1) * hc]
                if blocked:
                    _bmm_tn_blocked_call(a, b, target, tn_cfg)
                elif outgoing and "tbmm" in opts:
                    _bmm_nt(a, b, target)
                elif outgoing:
                    torch.bmm(a, b.transpose(1, 2), out=target)
                else:
                    torch.bmm(a.transpose(1, 2), b, out=target)
                del ab, a, b
                continue
            if "gate" in opts:
                cfg = _GFX12_PROJ_CFGS.get(c, _GFX12_PROJ_CFG)
                ab = x.new_empty(2, hc, m)
                spatial = (
                    triton.cdiv(n, cfg["BU"]) * triton.cdiv(n, cfg["BV"])
                    if transposed_in
                    else triton.cdiv(m, cfg["BU"] * cfg["BV"])
                )
                blocked = tn_cfg is not None
                grid = (triton.cdiv(hc, cfg["BM"]), spatial, 2)
                kp = _proj_gate_cm[grid](
                    weight,
                    zn,
                    mask,
                    ab,
                    n,
                    m,
                    hc,
                    c,
                    transposed_in,
                    blocked,
                    cfg["BM"],
                    cfg["BU"],
                    cfg["BV"],
                    cfg["BK"],
                    num_warps=cfg["num_warps"],
                    num_stages=cfg["num_stages"],
                )
                _GFX12_KERNEL_STATS["proj"] = (getattr(kp, "n_regs", None), getattr(kp, "n_spills", None))
                a, b = ab[0].view(hc, n, n), ab[1].view(hc, n, n)
                target = contracted[i * hc : (i + 1) * hc]
                if blocked:
                    _bmm_tn_blocked_call(a, b, target, tn_cfg)
                elif (outgoing or transposed_in) and "tbmm" in opts:
                    _bmm_nt(a, b, target)
                elif outgoing or transposed_in:
                    torch.bmm(a, b.transpose(1, 2), out=target)
                else:
                    torch.bmm(a.transpose(1, 2), b, out=target)
                del ab, a, b
                continue
            pg = torch.mm(weight, zn.t())
            if pib is not None or gib is not None:
                p_bias = pib if pib is not None else x.new_zeros(2 * h)
                g_bias = gib if gib is not None else x.new_zeros(2 * h)
                bias = torch.cat(
                    (
                        p_bias[i * hc : (i + 1) * hc],
                        p_bias[h + i * hc : h + (i + 1) * hc],
                        g_bias[i * hc : (i + 1) * hc],
                        g_bias[h + i * hc : h + (i + 1) * hc],
                    )
                )
                pg.add_(bias[:, None])
            if self.triton_input_gate:
                _input_gate[(triton.cdiv(2 * hc * m, 1024),)](
                    pg, mask, m, 2 * hc, 1024, num_warps=4, enable_fp_fusion=False
                )
                ab = pg[: 2 * hc]
            else:
                ab = pg[: 2 * hc].mul_(pg[2 * hc :].sigmoid_()).mul_(mask)
            a, b = ab[:hc].view(hc, n, n), ab[hc:].view(hc, n, n)
            target = contracted[i * hc : (i + 1) * hc]
            if outgoing:
                torch.bmm(a, b.transpose(1, 2), out=target)
            else:
                torch.bmm(a.transpose(1, 2), b, out=target)
            del pg, ab, a, b
        rows = max(
            1,
            min(
                m,
                _LN_MAX_ELEMENTS // max(h, c),
                self.memory_budget_bytes // (4 * (2 * h + 3 * c)),
            ),
        )
        chunks = triton.cdiv(m, rows)
        rows = triton.cdiv(m, chunks)
        cf = contracted.view(h, m)
        rf = result.view(m, c)
        outnorm = (
            "outnorm" in opts and "out" in opts and not recomp and zn is not None
            and h % 128 == 0 and c % 128 == 0
        )
        for r in range(0, m, rows):
            if outnorm:
                # gfx12: LN-out fused into the output GEMMs; the normalized contraction is
                # never stored. Full tiles here, leftover rows through the path below.
                cfg = _GFX12_OUTNORM_CFGS.get(c, _GFX12_OUTNORM_CFG)
                rr = min(rows, m - r)
                full = rr - rr % cfg["BP"]
                if full:
                    center = "outcenter" in opts
                    wps, wb = self._outnorm_weights(center)
                    ko = _out_norm_gate_cm[(full // cfg["BP"],)](
                        cf[:, r:], zn[r : r + full], wps, wb, gow, now, nob, rf[r : r + full],
                        m, self.norm_out_eps, h, c, add, center, cfg["BP"], cfg["NC"], cfg["KB"],
                        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
                    )
                    _GFX12_KERNEL_STATS["outnorm"] = (getattr(ko, "n_regs", None), getattr(ko, "n_spills", None))
                if full == rr:
                    continue
                r, rows_left = r + full, rr - full
                normalized = welford_norm(
                    cf[:, r : r + rows_left].t(), now, nob, self.norm_out_eps, channel_major=True
                )
                span = rows_left
                value = torch.mm(normalized, pow_.t())
                gate = torch.mm(zn[r : r + span], gow.t())
                out = value.mul_(gate.sigmoid_())
                if add:
                    rf[r : r + span] += out
                else:
                    rf[r : r + span] = out
                del normalized, value, gate, out
                continue
            normalized = welford_norm(
                cf[:, r : r + rows].t(),
                now,
                nob,
                self.norm_out_eps,
                channel_major=True,
            )
            if "out" in opts:
                cfg = (_GFX12_OUT_RECOMP_CFGS if recomp else _GFX12_OUT_CFGS).get(c, _GFX12_OUT_CFG)
                rr = normalized.shape[0]
                full = rr - rr % cfg["BM"]
                # Triton on gfx12 mis-computes partially-valid row tiles of this
                # kernel for some configs; launch full tiles only and finish the
                # < BM leftover rows with the unfused ops below (same math).
                if full:
                    ko = _out_gate_gemm[
                        (full // cfg["BM"], triton.cdiv(c, cfg["BN"]))
                    ](
                        normalized,
                        (xf if recomp else zn)[r : r + full],
                        pow_,
                        gow,
                        rf[r : r + full],
                        full,
                        normalized.stride(1),
                        niw,
                        nib,
                        self.eps,
                        h,
                        c,
                        triton.next_power_of_2(c),
                        add,
                        recomp,
                        cfg["BM"],
                        cfg["BN"],
                        cfg["BK"],
                        num_warps=cfg["num_warps"],
                        num_stages=cfg["num_stages"],
                    )
                    _GFX12_KERNEL_STATS["out"] = (getattr(ko, "n_regs", None), getattr(ko, "n_spills", None))
                if full == rr:
                    del normalized
                    continue
                normalized = normalized[full:]
                r, rows_left = r + full, rr - full
            else:
                rows_left = None
            span = rows if rows_left is None else rows_left
            value = torch.mm(normalized, pow_.t())
            zn_t = (
                zn[r : r + span]
                if zn is not None
                else welford_norm(xf[r : r + span], niw, nib, self.eps)
            )
            gate = torch.mm(zn_t, gow.t())
            if pob is not None:
                value.add_(pob)
            if gob is not None:
                gate.add_(gob)
            if self.triton_output_gate:
                _output_gate[(triton.cdiv(value.numel(), 1024),)](
                    value,
                    gate,
                    value.numel(),
                    1024,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                value.mul_(gate.sigmoid_())
            if add:
                rf[r : r + span].add_(value)
            else:
                rf[r : r + span].copy_(value)
            del normalized, gate, value


def trimul_triton(
    x,
    direction="outgoing",
    mask=None,
    *,
    eps=1e-5,
    norm_in_weight=None,
    norm_in_bias=None,
    p_in_weight=None,
    p_in_bias=None,
    g_in_weight=None,
    g_in_bias=None,
    norm_out_weight=None,
    norm_out_bias=None,
    p_out_weight=None,
    p_out_bias=None,
    g_out_weight=None,
    g_out_bias=None,
):
    """Layout-aware forward-only triangle multiplication."""
    with torch.no_grad():
        op = LayoutAwareTriangleMultiplicativeUpdate(
            norm_in_weight=norm_in_weight,
            norm_in_bias=norm_in_bias,
            p_in_weight=p_in_weight,
            p_in_bias=p_in_bias,
            g_in_weight=g_in_weight,
            g_in_bias=g_in_bias,
            norm_out_weight=norm_out_weight,
            norm_out_bias=norm_out_bias,
            p_out_weight=p_out_weight,
            p_out_bias=p_out_bias,
            g_out_weight=g_out_weight,
            g_out_bias=g_out_bias,
            eps=eps,
            triton_input_gate=True,   # enable on gfx950+; disable if Triton unavailable
            triton_output_gate=True,  # enable on gfx950+; disable if Triton unavailable
        )
        return op(x.detach().contiguous(), direction, mask)
