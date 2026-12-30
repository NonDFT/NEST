# Copyright 2014-2024 The PySCF Developers. All Rights Reserved.
# Copyright 2026 The NEST Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GPU Davidson solver for symmetric linear response problems."""

import cupy as cp
from pyscf.lib.parameters import MAX_MEMORY
from pyscf.tdscf._lr_eig import MAX_SPACE_INC
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cusolver import eigh_std
from gpu4pyscf.tdscf._lr_eig import _sort_elast_gpu


def eigh(aop, x0, precond, tol_residual=1e-5, lindep=1e-12, nroots=1,
         x0sym=None, pick=None, max_cycle=50, max_memory=MAX_MEMORY,
         verbose=logger.WARN):
    """GPU counterpart of nest._lr_eig.eigh with batched preconditioning.

    Return NumPy energies and keep convergence flags and amplitudes on the GPU.
    """
    assert callable(pick)
    assert callable(precond)

    log = logger.new_logger(verbose=verbose)
    x0 = cp.asarray(x0)
    if x0.ndim == 1:
        x0 = x0[None, :]

    x0_size = x0.shape[1]
    if MAX_SPACE_INC is None:
        space_inc = nroots
    else:
        space_inc = min(nroots, MAX_SPACE_INC, x0_size // 2)

    max_space = int(max_memory * 1e6 / 8 / x0_size / 2 - nroots - space_inc)
    if max_space < nroots * 4 < x0_size:
        log.warn('Not enough memory to store trial space in _lr_eig.eigh')
    max_space = min(max(max_space, nroots * 4), x0_size)
    log.debug('Set max_space %d, space_inc %d', max_space, space_inc)

    xs = cp.zeros((0, x0_size))
    ax = cp.zeros((0, x0_size))
    e = w = None
    conv = cp.zeros(nroots, dtype=bool)
    xt = x0

    if x0sym is not None:
        xt_ir = cp.asarray(x0sym)
        xs_ir = cp.array([], dtype=xt_ir.dtype)

    for icyc in range(max(1, max_cycle)):
        xt, xt_idx = _qr(xt, lindep)
        if icyc != 0:
            xt = xt[:space_inc]
            xt_idx = xt_idx[:space_inc]

        row0 = len(xs)
        ax = cp.vstack((ax, aop(xt)))
        xs = cp.vstack((xs, xt))
        if x0sym is not None:
            xs_ir = cp.hstack((xs_ir, xt_ir[xt_idx]))

        # The previous basis already diagonalizes the old block of heff.
        if w is None:
            heff = xs.conj().dot(ax.T)
        else:
            hsub = xt.conj().dot(ax.T)
            heff = cp.empty((len(xs), len(xs)), dtype=hsub.dtype)
            heff[:row0, :row0] = cp.diag(w)
            heff[:row0, row0:] = hsub[:, :row0].conj().T
            heff[row0:] = hsub

        if x0sym is None:
            w, v = eigh_std(heff)
        else:
            w = cp.empty(len(xs))
            v = cp.zeros_like(heff)
            for ir in cp.unique(xs_ir):
                idx = cp.where(xs_ir == ir)[0]
                w[idx], v[idx[:, None], idx] = eigh_std(heff[idx[:, None], idx])
            order = cp.argsort(w)
            w, v, xs_ir = w[order], v[:, order], xs_ir[order]

        w, v, idx = pick(w, v, nroots, locals())
        if x0sym is not None:
            xs_ir = xs_ir[idx]
        if len(w) == 0:
            raise RuntimeError('Not enough eigenvalues')

        e, elast = w[:nroots], e
        xs = v.T.dot(xs)
        ax = v.T.dot(ax)
        if len(xs) * 2 > max_space:
            row0 = max(nroots, max_space - space_inc)
            xs = xs[:row0]
            ax = ax[:row0]
            w = w[:row0]
            if x0sym is not None:
                xs_ir = xs_ir[:row0]

        t_size = max(nroots, max_space - len(xs))
        xt = -w[:t_size, None] * xs[:t_size]
        xt += ax[:t_size]
        dx_norm = cp.linalg.norm(xt, axis=1)
        conv_last = conv
        conv = dx_norm[:nroots] < tol_residual
        if log.verbose >= logger.DEBUG:
            if elast is None or elast.size != e.size:
                de = e
            else:
                elast, conv_last = _sort_elast_gpu(elast, conv_last, cp.eye(nroots), v[:nroots, :nroots], log)
                de = e - elast
            for k, ek in enumerate(e):
                if conv[k] and not conv_last[k]:
                    log.debug('root %d converged  |r|= %4.3g  e= %s  max|de|= %4.3g', k, dx_norm[k], ek, de[k])
                else:
                    log.debug1('root %d  |r|= %4.3g  e= %s  max|de|= %4.3g', k, dx_norm[k], ek, de[k])
            log.debug('davidson %d %d |r|= %4.3g  e= %s', icyc, len(xs), dx_norm[:nroots].max(), e)
        if cp.all(conv):
            break

        # Match the CPU solver's common shift for all unconverged residuals.
        active = dx_norm > tol_residual
        xt = precond(xt[active], e[0])
        for _ in range(2):
            xt -= xs.conj().dot(xt.T).T.dot(xs)
        xt_norm = cp.linalg.norm(xt, axis=1)
        remaining = cp.where(xt_norm**2 > lindep)[0]
        if len(remaining) == 0:
            log.debug('Linear dependency in trial subspace. |r| for each state %s', dx_norm)
            break

        xt = xt[remaining] / xt_norm[remaining, None]
        if x0sym is not None:
            xt_ir = xs_ir[:t_size][active][remaining]

    x0 = xs[:nroots]
    if len(x0) < min(x0_size, nroots):
        log.warn('Not enough eigenvectors (len(x0)=%d, nroots=%d)', len(x0), nroots)
    return conv, e.get(), x0


def _qr(xs, lindep=1e-12):
    """Orthogonalize in input order and keep the indices of independent vectors."""
    xs = cp.array(xs, dtype=cp.result_type(xs, cp.float64), copy=True)
    nv = 0
    idx = []
    for i in range(len(xs)):
        xi = xs[i]
        if nv > 0:
            for _ in range(2):
                prod = xs[:nv].conj().dot(xi)
                xi -= prod.dot(xs[:nv])
        norm2 = cp.vdot(xi, xi).real
        if norm2 > lindep:
            xs[nv] = xi / cp.sqrt(norm2)
            idx.append(i)
            nv += 1
    return xs[:nv], cp.asarray(idx, dtype=int)
