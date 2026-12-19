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

"""Determinant oracles for scalar/rank-one NT-TDA densities and WFoverlap."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import expm
from nest.nttda import NTTDA
from nest.nttda.overlap import (build_awf, determinant_rdm, determinant_overlap,
                                state_density, wfoverlap, AuxiliaryWavefunction,
                                _combine, _one_body)
from nest.soc.nttda import SOC
from nest.soc.soc import clebsch_gordan_rank1


def synthetic(delta_s, seed=83):
    # Two closed, two open, two virtual orbitals; traceless OO for singlets.
    occ = np.array([2, 2, 1, 1, 0, 0])
    rng = np.random.default_rng(seed)
    size = 16 if delta_s == -1 else 17
    x = rng.normal(size=(size, 4))
    if delta_s == -1:
        # OO entries (2,0) and (3,1) of the 4x4 excitation matrix.
        trace = x[8]+x[13]
        x[8] -= trace/2
        x[13] -= trace/2
    x = np.linalg.qr(x)[0].T
    mol = SimpleNamespace(nao_nr=lambda: 6)
    mf = SimpleNamespace(mo_coeff=np.eye(6), mo_occ=occ, mol=mol,
                         converged=True, verbose=0, stdout=None, max_memory=4000, chkfile=None)
    td = NTTDA(mf).set(deltaS=delta_s)
    td.xy = [(a, 0) for a in x]
    td.e = np.arange(4)*.1
    td.converged = np.ones(4, dtype=bool)
    return td


def rectangular_pair(sector):
    rng = np.random.default_rng(608)
    left = synthetic(sector)
    # Different virtual counts and occupation orders, equal occupied spins.
    occupations = np.array([0, 2, 1, 0, 2, 1, 0, 0])
    nc, no, nv = 2, 2, 4
    size = (nc+no)*(no+nv) if sector == -1 else nc*no+2*nc*nv+1+no*nv
    x = rng.normal(size=(size, 3))
    if sector == -1:
        i, j = nc*(no+nv), (nc+1)*(no+nv)+1
        trace = x[i]+x[j]; x[i]-=trace/2; x[j]-=trace/2
    x = np.linalg.qr(x)[0].T
    right = SimpleNamespace(_scf=SimpleNamespace(mo_occ=occupations),
                            xy=[(a*np.exp(.2j*i), 0) for i, a in enumerate(x)], deltaS=sector)
    mo = rng.normal(size=(6, 8))*.05
    mo[np.ix_([0, 1], [1, 4])] += np.eye(2)
    return left, right, mo


def check_excitation_block_pairs(sector, xp):
    """Compare the full CSF metric and complex mixtures of its rows/columns."""
    from nest.nttda.overlap_contraction import overlap_from_mo
    rng = np.random.default_rng(5221)
    rotation = rng.normal(size=(6, 6)) + 1j*rng.normal(size=(6, 6))
    mo = expm(.17 * (rotation - rotation.conj().T))
    mf = SimpleNamespace(mo_occ=np.array([2, 2, 1, 1, 0, 0]))
    if sector == -1:
        basis = np.eye(16)
        # Retain the normalized OO diagonal difference and both off-diagonals.
        basis[8] = (basis[8] - basis[13]) / np.sqrt(2)
        basis = np.delete(basis, 13, axis=0)
        labels = np.delete((['CO']*2 + ['CV']*2)*2 + (['OO']*2 + ['OV']*2)*2, 13)
    else:
        basis = np.eye(17)
        labels = np.array(['CO']*4 + ['CV']*4 + ['OO'] + ['OV']*4 + ['CV0']*4)

    def frame(rows):
        return SimpleNamespace(_scf=mf, deltaS=sector, xy=[(xp.asarray(row), 0) for row in rows])

    # The explicit oracle always uses host arrays, including for CUDA tests.
    cpu = SimpleNamespace(_scf=mf, deltaS=sector, xy=[(row, 0) for row in basis])
    wfs = [build_awf(cpu, i) for i in range(len(basis))]
    expected = np.array([[determinant_overlap(a, b, mo) for b in wfs] for a in wfs])
    device_mo = xp.asarray(mo)
    host = np.asarray if xp is np else xp.asnumpy
    td = frame(basis)
    actual = host(overlap_from_mo(td, td, device_mo, xp=xp))
    for bra in np.unique(labels):
        for ket in np.unique(labels):
            pair = np.ix_(labels == bra, labels == ket)
            # This metric gives a nonzero signal in every ordered block pair.
            assert np.max(abs(expected[pair])) > 1e-3, (bra, ket)
            np.testing.assert_allclose(actual[pair], expected[pair], atol=1e-13, rtol=0,
                                       err_msg=f'deltaS={sector}, <{bra}|{ket}>')

    rotations = []
    for nroots in (3, 4):
        z = rng.normal(size=(len(basis), nroots)) + 1j*rng.normal(size=(len(basis), nroots))
        rotations.append(np.linalg.qr(z)[0].T)
    left, right = rotations
    x = left @ basis
    if sector == -1:
        x[:, [8, 13]] += .7 - .2j  # Adding a null OO trace leaves the root invariant.
    reference = left.conj() @ expected @ right.T
    actual = host(overlap_from_mo(frame(x), frame(right @ basis), device_mo, xp=xp))
    np.testing.assert_allclose(actual, reference, atol=1e-13, rtol=0)


class OverlapTests(unittest.TestCase):
    def test_mixed_excitation_blocks(self):
        for sector in (-1, 0):
            with self.subTest(deltaS=sector):
                check_excitation_block_pairs(sector, np)

    def test_rectangular_cross_basis_against_determinants(self):
        from nest.nttda.overlap_contraction import overlap_from_mo
        for sector in (-1, 0):
            left, right, mo = rectangular_pair(sector)
            expected = np.array([[determinant_overlap(build_awf(left, i), build_awf(right, j), mo)
                                  for j in range(3)] for i in range(4)])
            np.testing.assert_allclose(overlap_from_mo(left, right, mo), expected, atol=1e-13, rtol=0)
            np.testing.assert_allclose(overlap_from_mo(right, left, mo.conj().T), expected.conj().T,
                                       atol=1e-13, rtol=0)

    def test_spin_purity_and_ms_invariance(self):
        rng = np.random.default_rng(43)
        rotation = rng.normal(size=(6, 6))*.03
        mo = expm(rotation-rotation.T)
        for sector in (-1, 0):
            td = synthetic(sector)
            for i in range(4):
                wf = build_awf(td, i)
                raised = _combine([(1, _one_body(wf.coefficients, p, 6+p)) for p in range(6)])
                self.assertFalse(raised, 'Highest-Ms AWF contains a higher-spin component')
        a, b = build_awf(synthetic(0), 0), build_awf(synthetic(0, 94), 1)
        expected = determinant_overlap(a, b, mo)
        for _ in range(2):
            def lower(wf):
                state = _combine([(1/np.sqrt(2), _one_body(wf.coefficients, 6+p, p))
                                  for p in range(6)])
                return AuxiliaryWavefunction(6, wf.nalpha-1, wf.nbeta+1, state)
            a, b = lower(a), lower(b)
            self.assertAlmostEqual(a.norm, 1, places=13)
            np.testing.assert_allclose(determinant_overlap(a, b, mo), expected, atol=1e-13)

    def test_mo_phase_gauge(self):
        signs = np.array([-1., 1., -1., 1., 1., -1.])
        ref_phase = np.prod(signs[2:4])
        for sector in (-1, 0):
            td, changed = synthetic(sector), synthetic(sector)
            if sector == -1:
                factors = (signs[:4, None]*signs[None, 2:]).ravel()
            else:
                factors = np.concatenate([(signs[:2, None]*signs[None, 2:4]).ravel(),
                                          (signs[:2, None]*signs[None, 4:]).ravel(), [1],
                                          (signs[2:4, None]*signs[None, 4:]).ravel(),
                                          (signs[:2, None]*signs[None, 4:]).ravel()])
            changed.xy = [(x*factors*ref_phase, y) for x, y in changed.xy]
            for i in range(4):
                for j in range(4):
                    actual = determinant_overlap(build_awf(td, i), build_awf(changed, j), np.diag(signs))
                    np.testing.assert_allclose(actual, float(i == j), atol=1e-13)

    def test_scalar_densities_and_identity(self):
        for delta_s in (-1, 0):
            td = synthetic(delta_s)
            wf = [build_awf(td, i) for i in range(4)]
            for i in range(4):
                for j in range(4):
                    np.testing.assert_allclose(determinant_overlap(wf[i], wf[j], np.eye(6)),
                                               float(i == j), atol=1e-13)
                    np.testing.assert_allclose(determinant_rdm(wf[i], wf[j]),
                                               state_density(td, i, j), atol=1e-13)

    def test_cubic_contractions_against_determinants(self):
        from nest.nttda.overlap_contraction import overlap_from_mo
        rng = np.random.default_rng(584)
        mo = np.eye(6)+rng.normal(size=(6, 6))*.035
        for sector in (-1, 0):
            left, right = synthetic(sector), synthetic(sector, 143)
            # Complex phases test conjugation as well as fermionic signs.
            left.xy = [(x*np.exp(.3j*i), y) for i, (x, y) in enumerate(left.xy)]
            right.xy = [(x*np.exp(-.2j*i), y) for i, (x, y) in enumerate(right.xy)]
            a, b = [build_awf(left, i) for i in range(4)], [build_awf(right, i) for i in range(4)]
            expected = np.array([[determinant_overlap(x, y, mo) for y in b] for x in a])
            np.testing.assert_allclose(overlap_from_mo(left, right, mo), expected,
                                       atol=1e-13, rtol=0)
            np.testing.assert_allclose(overlap_from_mo(left, left, np.eye(6)), np.eye(4),
                                       atol=1e-13, rtol=0)

    def test_cubic_contractions_singular_core(self):
        from nest.nttda.overlap_contraction import overlap_from_mo, SingularCoreOverlapError
        td = synthetic(0)
        metric = np.eye(6)
        metric[0, 0] = 0
        with self.assertRaises(SingularCoreOverlapError):
            overlap_from_mo(td, td, metric)

    def test_cubic_contractions_orbital_partitions(self):
        from nest.nttda.overlap_contraction import overlap_from_mo
        rng = np.random.default_rng(337)
        for occupations in [(1, 1, 0), (2, 1, 1), (0, 1, 2, 0, 1)]:
            nc, nv, nmo = occupations.count(2), occupations.count(0), len(occupations)
            for sector in (-1, 0):
                size = (nc+2)*(nv+2) if sector == -1 else 2*nc+2*nc*nv+1+2*nv
                x = rng.normal(size=(size, min(size, 2)))
                if sector == -1:
                    i, j = nc*(nv+2), (nc+1)*(nv+2)+1
                    trace = x[i]+x[j]
                    x[i] -= trace/2
                    x[j] -= trace/2
                x = np.linalg.qr(x)[0].T
                mf = SimpleNamespace(mo_occ=np.array(occupations))
                td = SimpleNamespace(_scf=mf, xy=[(a, 0) for a in x], deltaS=sector)
                mo = np.eye(nmo)+rng.normal(size=(nmo, nmo))*.06
                wf = [build_awf(td, i) for i in range(len(x))]
                expected = np.array([[determinant_overlap(a, b, mo) for b in wf] for a in wf])
                np.testing.assert_allclose(overlap_from_mo(td, td, mo), expected, atol=1e-13, rtol=0)

    def test_soc_phase_and_spin(self):
        t, s = synthetic(0), synthetic(-1)
        driver = SOC([t, s])
        driver.states = driver._initialize_states()
        wt, ws = [build_awf(t, i) for i in range(4)], [build_awf(s, i) for i in range(4)]
        for i in range(4):
            for j in range(4):
                # All singlet rank-one matrix elements vanish.
                np.testing.assert_allclose(determinant_rdm(ws[i], ws[j], 0), 0, atol=1e-13)
                for ket, wket, projection in ((driver.states[j], wt[j], 0),
                                              (driver.states[4+j], ws[j], 1)):
                    cg = clebsch_gordan_rank1(ket.spin, ket.spin, projection, 1, 1)
                    expected = driver.reduced_transition_density(driver.states[i], ket).T*cg
                    actual = determinant_rdm(wt[i], wket, projection)
                    # NEST's SOC density expressions omit open-orbital
                    # diagonal terms. Real-orbital AO/MO SOC operators are
                    # antisymmetric and cannot contract with these terms.
                    # All off-diagonal entries (including phases) must agree.
                    np.fill_diagonal(actual, 0)
                    np.fill_diagonal(expected, 0)
                    np.testing.assert_allclose(actual, expected, atol=1e-13)

    @unittest.skipUnless(os.environ.get('NTTDA_WFOVERLAP_TEST_DIR') and
                         os.environ.get('NTTDA_WFOVERLAP_EXECUTABLE'),
                         'Set executable and generated-output directory for external WFoverlap test')
    def test_wfoverlap_displaced_orbital_metric(self):
        rng = np.random.default_rng(66)
        rotation = rng.normal(size=(6, 6))*.03
        mo = expm(rotation-rotation.T)
        for delta_s in (-1, 0):
            left, right = synthetic(delta_s), synthetic(delta_s, seed=93)
            a, b = [build_awf(left, i) for i in range(4)], [build_awf(right, i) for i in range(4)]
            expected = np.array([[determinant_overlap(x, y, mo) for y in b] for x in a])
            actual = wfoverlap(a, b, mo, Path(os.environ['NTTDA_WFOVERLAP_TEST_DIR'])/str(delta_s),
                               executable=os.environ['NTTDA_WFOVERLAP_EXECUTABLE'])
            np.testing.assert_allclose(actual, expected, atol=6e-11, rtol=0)
            # A root phase flip must flip only its overlap column.
            right.xy[1] = (-right.xy[1][0], 0)
            b[1] = build_awf(right, 1)
            flipped = wfoverlap(a, b, mo, Path(os.environ['NTTDA_WFOVERLAP_TEST_DIR'])/f'{delta_s}-flip',
                                executable=os.environ['NTTDA_WFOVERLAP_EXECUTABLE'])
            expected[:, 1] *= -1
            np.testing.assert_allclose(flipped, expected, atol=6e-11, rtol=0)


if __name__ == '__main__':
    unittest.main()
