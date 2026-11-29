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

import unittest

import numpy as np
import cupy as cp
from pyscf import gto

from nest import nttda
from nest.gpu import nttda as gpu_nttda


class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = gto.Mole()
        mol.verbose = 0
        mol.output = '/dev/null'
        mol.atom = '''
        O                  0.64372820    0.14077399   -0.04477253
        O                 -0.64862595   -0.12779073   -0.05445498
        H                  1.16027512   -0.65947800    0.36730132
        H                 -1.12109306    0.55561188    0.42651873
        '''
        mol.basis = '631g'
        mol.spin = 2
        cls.mol = mol.build()

    @classmethod
    def tearDownClass(cls):
        cls.mol.stdout.close()

    def _check_gradient(self, xc, delta_s):
        mf = self.mol.ROKS(xc=xc)
        mf.run(conv_tol=1e-12)
        mf_gpu = mf.to_gpu()
        self.assertTrue(mf.converged)
        self.assertTrue(mf_gpu.converged)
        cpu = nttda.NTTDA(mf).set(deltaS=delta_s, nstates=2).run()
        gpu = gpu_nttda.NTTDA(mf_gpu).set(deltaS=delta_s, nstates=2).run()
        self.assertTrue(np.all(cpu.converged))
        self.assertTrue(bool(cp.all(gpu.converged)))
        actual = gpu.Gradients().kernel()
        reference = cpu.Gradients().kernel()
        np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=0)

    def test_hf_gradient(self):
        self._check_gradient('HF', -1)

    def test_svwn_gradient(self):
        self._check_gradient('SVWN', 0)

    def test_pbe_gradient(self):
        self._check_gradient('PBE', -1)

    def test_tpss_gradient(self):
        self._check_gradient('TPSS', 0)

    def test_cam_b3lyp_gradient(self):
        self._check_gradient('CAM-B3LYP', -1)

    def test_newton_average_occupation_dispersion_reset(self):
        from nest import aocscf

        mf = self.mol.ROKS(xc='B3LYP').average_occ().to_gpu().density_fit().set(disp='d3bj').newton().run()
        self.assertTrue(mf.converged)
        first = mf.scf_summary['dispersion']
        coords = self.mol.atom_coords()
        coords[0, 0] += .3
        displaced = self.mol.set_geom_(coords, unit='Bohr', inplace=False)
        dm = mf.make_rdm1()
        mf.reset(displaced)
        mf.mo_coeff = mf.mo_occ = None
        mf.kernel(dm0=dm)
        self.assertTrue(mf.converged)
        actual = mf.scf_summary['dispersion']
        expected = displaced.ROKS(xc='B3LYP').set(disp='d3bj').get_dispersion()
        self.assertGreater(abs(first-expected), 1e-7)
        self.assertAlmostEqual(actual, expected, places=12)

    def test_df_average_occupation_gradients(self):
        from nest import aocscf
        from nest.gpu.aocscf import AverageOccupationROKS

        cpu = self.mol.ROKS(xc='B3LYP').average_occ().density_fit()
        cpu.grids.level = 2
        cpu.run(conv_tol=1e-12)
        gpu = cpu.to_gpu()
        self.assertIsInstance(gpu, AverageOccupationROKS)
        self.assertIsInstance(gpu.to_cpu(), aocscf.AverageOccupationROKS)
        # Use identical quadrature for the CPU/GPU comparison.
        gpu.grids.coords = cp.asarray(cpu.grids.coords)
        gpu.grids.weights = cp.asarray(cpu.grids.weights)
        gpu.run(dm0=gpu.make_rdm1(), conv_tol=1e-12)
        self.assertAlmostEqual(cpu.e_tot, gpu.e_tot, delta=2e-7)
        self.assertAlmostEqual(cpu.e_avg_occ, gpu.e_avg_occ, delta=2e-7)
        np.testing.assert_allclose(gpu.Gradients().kernel(), cpu.Gradients().kernel(), atol=3e-6, rtol=0)
        for ds, state in ((-1, 2), (0, 1)):
            ref = nttda.NTTDA(cpu).set(deltaS=ds, nstates=3, conv_tol=1e-9, lindep=1e-20, max_cycle=200).run()
            td = gpu_nttda.NTTDA(gpu).set(deltaS=ds, nstates=3, conv_tol=1e-9, lindep=1e-20, max_cycle=200).run()
            np.testing.assert_allclose(td.Gradients().kernel(state), ref.Gradients().kernel(state),
                                       atol=3e-6, rtol=0)

    def test_df_cam_b3lyp_gradient(self):
        mf = self.mol.ROKS(xc='CAM-B3LYP').density_fit().to_gpu()
        mf.run(conv_tol=1e-12)
        self.assertTrue(mf.converged)
        references = {
            -1: [
                [-0.112061300781, -0.009418241257, -0.009777856681],
                [0.095248944289, 0.041503274494, 0.014115611593],
                [0.017868394151, -0.018988198531, 0.007250656022],
                [-0.001056453719, -0.013096867227, -0.011583815881],
            ],
            0: [
                [-0.247108985900, -0.058958044993, -0.012932963385],
                [0.255296225885, 0.068799005690, 0.004328381699],
                [-0.054100969122, 0.028627307776, 0.007742425840],
                [0.045914232221, -0.038468526377, 0.000865408831],
            ],
        }
        for delta_s, reference in references.items():
            with self.subTest(deltaS=delta_s):
                td = gpu_nttda.NTTDA(mf).set(deltaS=delta_s, nstates=2).run()
                self.assertTrue(bool(cp.all(td.converged)))
                np.testing.assert_allclose(td.Gradients().kernel(), reference, atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
