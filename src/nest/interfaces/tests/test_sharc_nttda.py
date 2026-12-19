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

"""SHARC file protocol and same-step requests, independent of CUDA."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from nest.interfaces import sharc_nttda as sharc


class SHARCFileTests(unittest.TestCase):
    def test_field_free_protocol(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        qmin = tmp_path / 'QM.in'
        config = tmp_path / 'nttda.json'
        config.write_text('{}')
        geometry = f'2\nframe\nH 0 0 0\nH 0 0 1\nunit bohr\nstates 1 0 1\nsavedir {tmp_path}/restart\n'
        qmin.write_text(geometry + 'SOC\nDM\nGRAD all\nOVERLAP\n')

        def frame(mol, counts, previous, seed, settings, overlap_dir):
            assert counts == (1, 1)
            h = np.diag([1., 2., 2., 2.]).astype(complex)
            h[0, 1], h[1, 0] = 0.1j, -0.1j
            mf = SimpleNamespace(mo_coeff=np.eye(2), mo_occ=np.ones(2), mo_energy=np.zeros(2), e_tot=0.)
            roots = [SimpleNamespace(mol=mol, _scf=mf, e=np.ones(1), xy=[(np.ones(1), 0)], deltaS=d) for d in (-1, 0)]
            overlap = np.diag([0., -0.25, -0.25, -0.25])
            return dict(h=h, grad=np.zeros((4, 2, 3)), overlap=overlap), roots, {}

        with patch.object(sharc, '_calculate_frame', side_effect=frame) as calculate:
            result = sharc.run(qmin, config)
            lines = qmin.with_suffix('.out').read_text().splitlines()
            assert lines[0] == '! 1 Hamiltonian Matrix (4x4, complex)'
            assert '! 3 Gradient Vectors (4x2x3, real)' in lines
            assert '! 6 Overlap matrix (4x4, complex)' in lines
            dm = lines.index('! 2 Dipole Moment Matrices (3x4x4, complex)') + 1
            for axis in range(3):
                start = dm + axis * 5
                assert lines[start] == '4 4'
                component = np.loadtxt(lines[start+1:start+5])
                np.testing.assert_array_equal(component, np.zeros((4, 8)))
            assert result['h'][0, 1] == 0.1j
            assert not result['dm'].any()
            savedir = tmp_path / 'restart/nttda'
            assert not (savedir / '.lock').exists()
            with np.load(savedir / 'frame-0.npz') as cached:
                assert 'phases' not in cached.files
            # Even a caller requesting scalar phases receives the full overlap.
            qmin.write_text(geometry + 'H\nPHASES\nsamestep\n')
            repeated = sharc.run(qmin, config)
            np.testing.assert_equal(result['h'], repeated['h'])
            text = qmin.with_suffix('.out').read_text()
            assert '! 7 ' not in text and '! 2 Dipole' not in text
            lines = text.splitlines()
            start = lines.index('! 6 Overlap matrix (4x4, complex)') + 2
            np.testing.assert_array_equal(np.loadtxt(lines[start:start+4])[:, ::2], result['overlap'])
            np.testing.assert_array_equal(np.loadtxt(text.splitlines()[2:6])[:, 1::2], np.zeros((4, 4)))
            assert calculate.call_count == 1
            config.write_text('{"basis": "6-31g"}')
            with self.assertRaisesRegex(ValueError, 'Saved geometry, settings or solver differ'):
                sharc.run(qmin, config)

        config.write_text(json.dumps({'reference_model': 'ensemble_roks', 'density_fit': True, 'xc': 'PBE0',
                                      'min_overlap': 0.9}))
        settings = sharc.Settings.from_file(config)
        assert settings.reference_model == 'aocscf' and settings.density_fit and settings.xc == 'PBE0'
        assert settings.reference_overlap_action == 'warn' and settings.td_conv_tol == 1e-7
        for keyword in ('NACDR SELECT', 'NACDT', 'DMDR'):
            qmin.write_text(geometry + keyword + '\n')
            with self.assertRaisesRegex(NotImplementedError, keyword.split()[0].lower()):
                sharc.read_qmin(qmin)

    def test_reference_overlap_with_reordered_orbitals(self):
        coeff = np.eye(4)
        occ = np.array([2., 1., 1., 0.])
        order = [3, 0, 1, 2]
        previous = SimpleNamespace(_scf=SimpleNamespace(mo_coeff=coeff, mo_occ=occ))
        current = SimpleNamespace(_scf=SimpleNamespace(mo_coeff=coeff[:, order], mo_occ=occ[order]))
        self.assertEqual(sharc.reference_overlap(previous, current, np.eye(4)), 1.)
