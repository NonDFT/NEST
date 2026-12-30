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

"""Exact cubic contractions for two-open-orbital NT-TDA AWF overlaps.

Integrate out the doubly occupied core by a Schur complement. Each AWF
determinant has at most one core hole and one virtual particle. The remaining
bordered determinant has dimension <=4. Sum its spin terms for every pair of
CO, CV, OO, OV (and triplet CV0) blocks, then contract the orbital indices
and all roots by GEMM. The spin plan is independent of the orbital counts.

NumPy is an independent CPU execution backend. The GPU backend uses CuPy dot
throughout and keeps orbitals, amplitudes and contractions on device. Only
the cross-geometry AO metric and small checks/outputs cross the host boundary.
"""

from collections import defaultdict
from functools import lru_cache
import itertools
import math

import numpy as np
from pyscf import gto
from nest.nttda.nttda import _sc_vector_slices
from nest.nttda.overlap import _configurations


class SingularCoreOverlapError(RuntimeError):
    """Core elimination is ill-conditioned; use the determinant backend."""


@lru_cache(maxsize=8)
def _compression_plan(occupations, delta_s):
    """Orbital/spin metadata only: map amplitudes to core/active/virtual sectors.

    Group (active bit pattern, hole spin or None, particle spin or None).
    Core-first determinant ordering and deleted-core cofactor signs are
    absorbed here. Cached plans contain no wavefunction values or CUDA data.
    """
    nmo = len(occupations)
    closed = [i for i, occ in enumerate(occupations) if occ == 2]
    opened = [i for i, occ in enumerate(occupations) if occ == 1]
    virtual = [i for i, occ in enumerate(occupations) if occ == 0]
    nc, nv = len(closed), len(virtual)
    core_mask = sum(1 << (i+s*nmo) for s in range(2) for i in closed)
    virtual_mask = sum(1 << (i+s*nmo) for s in range(2) for i in virtual)
    hole_index = {i+s*nmo: (s, k) for s in range(2) for k, i in enumerate(closed)}
    particle_index = {i+s*nmo: (s, k) for s in range(2) for k, i in enumerate(virtual)}
    contiguous = closed+opened+virtual == list(range(nmo))
    if not contiguous:
        core_order = [i+s*nmo for s in range(2) for i in closed]
        extra_order = [i+s*nmo for orbitals in (opened, virtual) for s in range(2) for i in orbitals]
        ranks = {orbital: index for index, orbital in enumerate(core_order+extra_order)}
        def inverted(a, b):
            return int((a < b) != (ranks[a] < ranks[b]))
        core_inversions = sum(inverted(a, b) for index, a in enumerate(core_order) for b in core_order[index+1:])
        removed_inversions = {a: sum(inverted(a, b) for b in core_order if b != a) for a in core_order}
        added_inversions = {a: sum(inverted(a, b) for b in core_order) for a in extra_order}
    groups = {}
    configurations = _configurations(occupations, delta_s)
    for origin, config in enumerate(configurations):
        for determinant, coefficient in config.items():
            holes, particles = core_mask & ~determinant, virtual_mask & determinant
            if holes.bit_count() > 1 or particles.bit_count() > 1:
                raise ValueError('AWF exceeds the supported single-hole/single-particle structure')
            hs, hi = hole_index[holes.bit_length()-1] if holes else (None, 0)
            ps, pa = particle_index[particles.bit_length()-1] if particles else (None, 0)
            active = sum(int(bool(determinant & (1 << (i+s*nmo)))) << (2*s+k)
                         for s in range(2) for k, i in enumerate(opened))
            na, nb = (active & 3).bit_count(), (active >> 2).bit_count()
            # alpha-first -> core-alpha/core-beta/active/virtual ordering.
            inversions = (nc-int(hs == 1))*(na+int(ps == 0)) + nb*int(ps == 0)
            if not contiguous:
                extras = [i+s*nmo for s in range(2) for k, i in enumerate(opened)
                          if active & (1 << (2*s+k))]
                if particles:
                    extras.append(particles.bit_length()-1)
                inversions = core_inversions+sum(added_inversions[a] for a in extras)
                inversions += sum(inverted(a, b) for index, a in enumerate(extras) for b in extras[index+1:])
                if holes:
                    hole = holes.bit_length()-1
                    inversions -= removed_inversions[hole]+sum(inverted(a, hole) for a in extras)
            if holes:
                inversions += hi+nc*hs
            phase = (-1)**inversions
            key = active, hs, ps
            target = hi*(nv if particles else 1)+pa
            groups.setdefault(key, []).append((target, origin, phase*coefficient))
    plan = {}
    for key, entries in groups.items():
        target, origin, weights = zip(*entries)
        plan[key] = (np.array(target, dtype=np.int64), np.array(origin, dtype=np.int64),
                     np.array(weights))
    return plan, nc, nv, len(configurations)


def _host(array, xp):
    return np.asarray(array) if xp is np else xp.asnumpy(array)


def _amplitude_blocks(td, xp, spin_factors):
    """Read all roots in the solver's layout, with the template spin factors."""
    occ = _host(td._scf.mo_occ, xp)
    closed = np.flatnonzero(occ == 2)
    opened = np.flatnonzero(occ == 1)
    virtual = np.flatnonzero(occ == 0)
    nc, nv = len(closed), len(virtual)
    if len(opened) != 2 or nc + 2 + nv != len(occ):
        raise NotImplementedError('AWF overlaps require an integer triplet reference (two open orbitals)')
    x = xp.stack([xp.asarray(xy[0]).ravel() for xy in td.xy])
    nroots = len(x)
    if td.deltaS == -1:
        if x.shape[1] != (nc + 2) * (nv + 2):
            raise ValueError('Amplitude length does not match NT-TDA orbital partition')
        z = x.reshape(nroots, nc + 2, nv + 2)
        co, cv = z[:, :nc, :2], z[:, :nc, 2:]
        oo, ov = z[:, nc:, :2], z[:, nc:, 2:]
        # The OO trace is a null CSF. Project the private stack before taking
        # its Gram matrix, so even a redundant stored trace drops out.
        diagonal = .5 * (oo[:, 0, 0] - oo[:, 1, 1])
        oo[:, 0, 0], oo[:, 1, 1] = diagonal, -diagonal
        # Row-major order of the one-closed/two-open/one-virtual template.
        blocks = (co[:, :, 0], co[:, :, 1], cv,
                  oo[:, 0, 0], oo[:, 0, 1], ov[:, 0],
                  oo[:, 1, 0], oo[:, 1, 1], ov[:, 1])
    else:
        slices = _sc_vector_slices(nc, 2, nv)
        if x.shape[1] != slices['CV(0)'].stop:
            raise ValueError('Amplitude length does not match NT-TDA orbital partition')
        co = x[:, slices['CO(1)']].reshape(nroots, nc, 2)
        cv = x[:, slices['CV(1)']].reshape(nroots, nc, nv)
        oo = x[:, slices['OO(1)'].start]
        ov = x[:, slices['OV(1)']].reshape(nroots, 2, nv)
        cv0 = x[:, slices['CV(0)']].reshape(nroots, nc, nv)
        blocks = (co[:, :, 0], co[:, :, 1], cv, oo, ov[:, 0], ov[:, 1], cv0)
    if np.max(abs(_host(x.conj().dot(x.T), xp) - np.eye(nroots))) > 1e-7:
        raise ValueError('AWF roots must be normalized/orthogonal; check the OO projection')

    # Ordering the reference as closed then open costs one alpha-string swap
    # for each open orbital preceding a closed one in the original MO order.
    swaps = sum(np.count_nonzero(closed > u) for u in opened)
    phase = (-1)**swaps
    amplitudes = [block * (phase * factor) for block, factor in zip(blocks, spin_factors)]
    return amplitudes, xp.asarray(closed), xp.asarray(np.concatenate((opened, virtual)))


def _active(pattern):
    return [('fixed', k//2, k % 2) for k in range(4) if pattern & (1 << k)]


@lru_cache(maxsize=1024)
def _pair_terms(left, right):
    """Compile bordered determinant permutations into two-index tensor factors."""
    al, hl, pl = left
    ar, hr, pr = right
    rows = ([('j', hr, None)] if hr is not None else []) + _active(al)
    columns = ([('i', hl, None)] if hl is not None else []) + _active(ar)
    if pl is not None:
        rows.append(('a', pl, None))
    if pr is not None:
        columns.append(('b', pr, None))
    if len(rows) != len(columns):
        raise ValueError('Electron counts differ between AWF sectors')
    terms = {}
    for permutation in itertools.permutations(range(len(rows))):
        sign = (-1)**sum(permutation[i] > permutation[j]
                         for i in range(len(rows)) for j in range(i+1, len(rows)))
        # One right core deletion alone has an extra cofactor minus sign;
        # the total closed core has even dimension 2*nc.
        if hr is not None and hl is None:
            sign = -sign
        factors = []
        for row, column_index in zip(rows, permutation):
            column = columns[column_index]
            rl, rs, ri = row
            cl, cs, ci = column
            if rs != cs:
                break  # spin-independent spatial overlap: exact structural zero
            if rl == 'j':
                matrix = 'K' if cl == 'i' else 'R'
            else:
                matrix = 'L' if cl == 'i' else 'Q'
            if matrix == 'L':
                sign = -sign
            factors.append((matrix, rl, ri, cl, ci))
        else:
            key = tuple(sorted(factors, key=repr))
            terms[key] = terms.get(key, 0)+sign
    return tuple((sign, factors) for factors, sign in terms.items() if sign)


@lru_cache(maxsize=2)
def _spin_plan(delta_s):
    """Sum every bra/ket block pair over spin using one representative i,a."""
    groups, _, _, size = _compression_plan((2, 1, 1, 0), delta_s)
    # Within a primitive CSF, spin coefficients are a common factor times
    # signed integers. Factor it out so cancellations below use integer sums.
    spin_factors = np.full(size, np.inf)
    for _, origins, weights in groups.values():
        np.minimum.at(spin_factors, origins, abs(weights))
    components = {}
    for group, (_, origins, weights) in groups.items():
        multiples = np.rint(weights / spin_factors[origins]).astype(int)
        if not np.allclose(multiples * spin_factors[origins], weights, rtol=1e-14, atol=0):
            raise ValueError('NT-TDA spin coefficients lack a common integer weight')
        components[group] = tuple(zip(origins, multiples))

    polynomials = defaultdict(lambda: defaultdict(int))
    for bra, left in components.items():
        _, hole, particle = bra
        l_axes = 's' + ('i' if hole is not None else '') + ('a' if particle is not None else '')
        for ket, right in components.items():
            _, hole, particle = ket
            r_axes = 't' + ('j' if hole is not None else '') + ('b' if particle is not None else '')
            for sign, factors in _pair_terms(bra, ket):
                # Each scalar factor is one of the four Q[open,open] entries.
                orbital, scalar = [], []
                for factor in factors:
                    _, row, u, col, v = factor
                    if row == col == 'fixed':
                        scalar.append(2*u + v)
                    else:
                        orbital.append(factor)
                orbital, monomial = tuple(orbital), tuple(sorted(scalar))
                for i, wi in left:
                    for j, wj in right:
                        polynomials[(i, l_axes), (j, r_axes), orbital][monomial] += sign * wi * wj

    terms = tuple(term for term, coeffs in polynomials.items() if any(coeffs.values()))
    monomials = sorted({m for term in terms for m, w in polynomials[term].items() if w})
    degree = max(map(len, monomials))
    # Index 4 is the constant one, used to pad products to the same length.
    indices = np.array([m + (4,) * (degree - len(m)) for m in monomials])
    weights = np.array([[polynomials[term].get(m, 0) for m in monomials] for term in terms])
    return spin_factors.tolist(), terms, indices, weights


@lru_cache(maxsize=4096)
def _gemm_plan(ll, left_shape, rl, right_shape):
    """Static reshape/GEMM metadata; never cache electronic array values."""
    shared = [label for label in ll if label in rl]
    la, ra = [label for label in ll if label not in shared], [label for label in rl if label not in shared]
    lshape = dict(zip(ll, left_shape))
    rshape = dict(zip(rl, right_shape))
    if any(lshape[label] != rshape[label] for label in shared):
        raise ValueError('Contraction index dimensions disagree')
    k = math.prod(lshape[label] for label in shared)
    m = math.prod(lshape[label] for label in la)
    n = math.prod(rshape[label] for label in ra)
    out_shape = tuple([lshape[label] for label in la]+[rshape[label] for label in ra])
    return (tuple(ll.index(label) for label in la+shared),
            tuple(rl.index(label) for label in shared+ra), m, k, n, out_shape, ''.join(la+ra))


@lru_cache(maxsize=1024)
def _network_plan(signature):
    nodes = list(signature)
    steps = []
    while len(nodes) > 1:
        choices = []
        for i, (al, ashape) in enumerate(nodes):
            for j in range(i+1, len(nodes)):
                bl, bshape = nodes[j]
                shared = set(al) & set(bl)
                if shared:
                    k = math.prod(ashape[al.index(label)] for label in shared)
                    choices.append((math.prod(ashape)*math.prod(bshape)//k, i, j))
        _, i, j = min(choices) if choices else (0, 0, 1)
        al, ashape = nodes[i]
        bl, bshape = nodes[j]
        plan = _gemm_plan(al, ashape, bl, bshape)
        steps.append((i, j, plan))
        nodes = [node for k, node in enumerate(nodes) if k not in (i, j)]+[(plan[-1], plan[-2])]
    return tuple(steps), nodes[0][0]


def _network(nodes, xp, intermediates=None):
    """Greedy connected contractions, avoiding four orbital indices at once.

    Every orbital index has degree two. The only cycle is
    X_left[i,a]--K[j,i]--X_right[j,b]--Q[a,b], handled by two GEMMs.
    Other components reduce to root vectors and their small outer product.
    """
    plan, labels = _network_plan(tuple((labels, tuple(tensor.shape)) for tensor, labels in nodes))
    arrays = [tensor for tensor, _ in nodes]
    for i, j, (at, bt, m, k, n, shape, _) in plan:
        key = (id(arrays[i]), id(arrays[j]), at, bt, m, k, n, shape)
        if intermediates is not None and key in intermediates:
            result = intermediates[key]
        else:
            a = arrays[i].transpose(at).reshape(m, k)
            b = arrays[j].transpose(bt).reshape(k, n)
            result = a.dot(b).reshape(shape)
            if intermediates is not None:
                intermediates[key] = result
        arrays = [array for index, array in enumerate(arrays) if index not in (i, j)]+[result]
    array = arrays[0]
    if set(labels) != {'s', 't'}:
        raise RuntimeError(f'Uncontracted overlap indices: {labels}')
    return array if labels == 'st' else array.T


def overlap_from_mo(previous, current, mo_overlap, xp=np):
    """Exact CPU/GPU contractions for one spin sector and a cross-MO metric.

    Roots may mix all excitation blocks of the sector. Terms include both
    orientations of each cross-block overlap with their fermionic phases.
    Virtual dimensions and occupation order may differ across the two bases;
    their closed/open electron counts must match. For a fixed number of roots, work
    is O(N^3), storage O(N^2). A singular closed-core cross overlap is rejected
    rather than inverted unstably; the determinant backend remains an oracle.
    """
    if previous.deltaS != current.deltaS:
        raise ValueError('Spin sector changed between steps')
    spin_factors, terms, indices, weights = _spin_plan(int(previous.deltaS))
    left, closed_l, extra_l = _amplitude_blocks(previous, xp, spin_factors)
    right, closed_r, extra_r = _amplitude_blocks(current, xp, spin_factors)
    if len(closed_l) != len(closed_r):
        raise ValueError('Reference electron count changed between frames')
    mo = xp.asarray(mo_overlap)
    if mo.shape != (len(closed_l) + len(extra_l), len(closed_r) + len(extra_r)):
        raise ValueError('Cross-MO metric dimensions do not match the orbital spaces')
    d = mo[xp.ix_(closed_l, closed_r)]
    if len(closed_l):
        singular = _host(xp.linalg.svd(d, compute_uv=False), xp)
        if singular.min() < 1e-8 or singular.max()/singular.min() > 1e8:
            raise SingularCoreOverlapError('Closed-core overlap is ill-conditioned; use WFoverlap')
        inverse = xp.linalg.inv(d)
        sign, logarithm = xp.linalg.slogdet(d)
        prefactor = (sign*xp.exp(logarithm))**2
    else:
        inverse, prefactor = d, 1.
    ce, ec = mo[xp.ix_(closed_l, extra_r)], mo[xp.ix_(extra_l, closed_r)]
    r = inverse.dot(ce)
    l = ec.dot(inverse)
    q = mo[xp.ix_(extra_l, extra_r)]-ec.dot(r)
    matrices = dict(K=inverse, R=r, L=l, Q=q)
    open_values = xp.concatenate((q[:2, :2].ravel(), xp.ones(1, dtype=q.dtype)))
    monomials = open_values[xp.asarray(indices)].prod(axis=1)
    scales = xp.asarray(weights, dtype=q.dtype).dot(monomials)
    views = {}
    def factor(description):
        if description not in views:
            matrix, row, ri, column, ci = description
            rows = ri if row == 'fixed' else slice(2, None) if row == 'a' else slice(None)
            columns = ci if column == 'fixed' else slice(2, None) if column == 'b' else slice(None)
            tensor = matrices[matrix][rows, columns]
            labels = ('' if row == 'fixed' else row)+('' if column == 'fixed' else column)
            views[description] = tensor, labels
        return views[description]
    # Intermediates are local to these frames. Keep the primitive arrays and
    # metric views alive for as long as _network uses their identities.
    left = [a.conj() for a in left]
    intermediates = {}
    root_matrices, active_terms = [], []
    for n, ((i, ll), (j, rl), orbital) in enumerate(terms):
        if not left[i].size or not right[j].size:
            continue  # Either frame may have an empty closed or virtual space.
        nodes = [(left[i], ll), (right[j], rl)]
        nodes.extend(factor(description) for description in orbital)
        root_matrices.append(_network(nodes, xp, intermediates))
        active_terms.append(n)
    if len(active_terms) != len(terms):
        scales = scales[xp.asarray(active_terms)]
    shape = len(previous.xy), len(current.xy)
    rows = xp.stack(root_matrices).reshape(len(active_terms), -1)
    return (prefactor * scales.dot(rows)).reshape(shape)


def gpu_overlap_matrix(previous, current, ao_overlap=None, mo_overlap=None):
    """CuPy-native cross-geometry AWF overlaps; return a device root matrix.

    PySCF/libcint evaluates the two-center cross-geometry AO overlap on CPU.
    It is transferred once; current GPU orbitals/amplitudes are never copied
    to host. Previous CPU snapshot arrays are uploaded explicitly once.
    """
    import cupy as cp
    if mo_overlap is None:
        if ao_overlap is None:
            ao_overlap = gto.intor_cross('int1e_ovlp', previous.mol, current.mol)
        c_left, c_right = cp.asarray(previous._scf.mo_coeff), cp.asarray(current._scf.mo_coeff)
        mo_overlap = c_left.conj().T.dot(cp.asarray(ao_overlap)).dot(c_right)
    return overlap_from_mo(previous, current, mo_overlap, xp=cp)
