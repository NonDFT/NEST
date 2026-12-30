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

"""Cross-geometry AWF overlaps with native NEST GPU solutions."""
import unittest

import cupy as cp
import numpy as np
from pyscf import gto

from nest.gpu.nttda import NTTDA
from nest.nttda.overlap import build_awf, determinant_overlap, overlap_matrix
from nest.nttda.overlap_contraction import gpu_overlap_matrix, overlap_from_mo
from nest.nttda.tests.test_overlap import check_excitation_block_pairs, rectangular_pair


class OverlapTests(unittest.TestCase):
    def test_mixed_excitation_blocks(self):
        for sector in (-1, 0):
            with self.subTest(deltaS=sector):
                check_excitation_block_pairs(sector, cp)

    def test_displaced_df_solutions(self):
        mol = gto.M(atom='C .02 -.03 .01; H -.02 .8 .62; H .03 -.91 .5',
                    basis='sto-3g', spin=2, verbose=0)
        coords = mol.atom_coords()
        coords[1, 0] += .04
        moved = mol.set_geom_(coords, unit='Bohr', inplace=False)
        for average_occ in (False, True):
            frames = []
            for geometry in (mol, moved):
                mf = geometry.ROKS(xc='B3LYP')
                if average_occ:
                    mf = mf.average_occ()
                mf = mf.to_gpu().density_fit(auxbasis='def2-universal-jkfit')
                mf.grids.level = 1
                mf.run(conv_tol=1e-12)
                self.assertTrue(mf.converged)
                frames.append([NTTDA(mf).set(deltaS=ds, nstates=3, conv_tol=1e-9,
                                             lindep=1e-22, max_cycle=200).run() for ds in (-1, 0)])

            for left, right in zip(*frames):
                with self.subTest(average_occ=average_occ, deltaS=left.deltaS):
                    self.assertTrue(bool(cp.all(left.converged) & cp.all(right.converged)))
                    left_cpu, right_cpu = left.to_cpu(), right.to_cpu()
                    expected = overlap_matrix(left_cpu, right_cpu, backend='python')
                    self.assertGreater(np.max(abs(expected - np.diag(expected.diagonal()))), 1e-5)
                    actual = gpu_overlap_matrix(left, right)
                    self.assertIsInstance(actual, cp.ndarray)
                    np.testing.assert_allclose(cp.asnumpy(actual), expected, atol=1e-12, rtol=0)
                    # A previous CPU snapshot and a live GPU frame are a normal caller pair.
                    np.testing.assert_allclose(overlap_matrix(left_cpu, right, backend='gpu'),
                                               expected, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(overlap_matrix(right, left, backend='gpu'),
                                               expected.T.conj(), atol=1e-12, rtol=0)
                    np.testing.assert_allclose(overlap_matrix(left, left, backend='gpu'),
                                               np.eye(3), atol=1e-12, rtol=0)

    def test_rectangular_complex_cuda_contractions(self):
        for sector in (-1, 0):
            left, right, mo = rectangular_pair(sector)
            expected = np.array([[determinant_overlap(build_awf(left, i), build_awf(right, j), mo)
                                  for j in range(3)] for i in range(4)])
            actual = overlap_from_mo(left, right, cp.asarray(mo), xp=cp)
            np.testing.assert_allclose(cp.asnumpy(actual), expected, atol=1e-13, rtol=0)
            reverse = overlap_from_mo(right, left, cp.asarray(mo.conj().T), xp=cp)
            np.testing.assert_allclose(cp.asnumpy(reverse), expected.conj().T, atol=1e-13, rtol=0)
