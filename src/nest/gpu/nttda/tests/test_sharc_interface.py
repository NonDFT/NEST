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

"""Two successive SHARC frames with native GPU references and gradients."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.linalg import block_diag

from nest.interfaces.sharc_nttda import _load_snapshot, run
from nest.nttda.overlap import overlap_matrix


class SHARCInterfaceTests(unittest.TestCase):
    def test_two_frames(self):
        for model, fit in [('roks', True), ('aocscf', False)]:
            with self.subTest(reference=model), TemporaryDirectory() as directory:
                work = Path(directory)
                config = work / 'nttda.json'
                config.write_text(json.dumps(dict(reference_model=model, density_fit=fit, grid_level=0,
                                                  min_reference_overlap=1.0)))
                qmin = work / 'QM.in'
                previous = None
                for step, y in enumerate((0.8, 0.8001)):
                    qmin.write_text(f'3\nCH2\nC .02 -.03 .01\nH -.02 {y} .62\nH .03 -.91 .5\n'
                                    f'states 2 0 1\nstep {step}\nsavedir {work}/restart\nSOC\nDM\nGRAD all\nOVERLAP\n')
                    if step == 0:
                        result = run(qmin, config)
                    else:
                        with self.assertWarnsRegex(RuntimeWarning, 'Reference overlap'):
                            result = run(qmin, config)
                    savedir = work / 'restart/nttda'
                    singlet, triplet = [_load_snapshot(savedir / f'wavefunction{tag}-{step}.npz')
                                        for tag in ('', '-triplet')]
                    diagonal = singlet._scf.e_tot + np.r_[singlet.e, np.tile(triplet.e, 3)]
                    np.testing.assert_allclose(result['h'].diagonal(), diagonal, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(result['h'], result['h'].conj().T, atol=1e-13, rtol=0)
                    self.assertEqual(result['grad'].shape, (5, 3, 3))
                    np.testing.assert_array_equal(result['grad'][2:4], result['grad'][3:5])
                    self.assertFalse(result['dm'].any())
                    if previous is None:
                        expected = np.eye(5)
                    else:
                        s = overlap_matrix(previous[0], singlet, backend='python')
                        t = overlap_matrix(previous[1], triplet, backend='python')
                        expected = block_diag(s, t, t, t)
                    np.testing.assert_allclose(result['overlap'], expected, atol=1e-12, rtol=0)
                    previous = singlet, triplet
