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

"""SHARC text protocol for field-free NT-TDA overlap dynamics."""

from pathlib import Path

import numpy as np


def read_qmin(path):
    lines = Path(path).read_text().splitlines()
    natom = int(lines[0])
    atoms = []
    for line in lines[2:2+natom]:
        symbol, x, y, z, *_ = line.split()
        atoms.append((symbol, (float(x), float(y), float(z))))
    if len(atoms) != natom:
        raise ValueError('Incomplete geometry in QM.in')

    supported = {'states', 'charge', 'unit', 'step', 'savedir', 'dt', 'retain',
                 'init', 'samestep', 'restart', 'h', 'soc', 'dm', 'grad', 'overlap', 'phases'}
    requests = {}
    for line in lines[2+natom:]:
        fields = line.partition('#')[0].split()
        if fields:
            key = fields[0].lower()
            if key not in supported:
                raise NotImplementedError(f'Unsupported QM.in request {key!r} for field-free overlap dynamics')
            requests[key] = fields[1:]

    states = list(map(int, requests['states']))
    if len(states) != 3 or states[1] != 0 or min(states[0], states[2]) < 1:
        raise ValueError('Expected states Nsinglets 0 Ntriplets with both root counts positive')
    charges = list(map(int, requests.get('charge', ['0'])))
    if len(charges) not in (1, 3) or charges[0] != charges[-1]:
        raise ValueError('The singlet and triplet sectors need the same charge')
    unit = requests.get('unit', ['angstrom'])[0].lower()
    if unit not in ('angstrom', 'bohr'):
        raise ValueError('Geometry unit must be angstrom or bohr')
    return atoms, requests, states[0], charges[0], unit


def _write_matrix(stream, matrix):
    rows, cols = matrix.shape
    stream.write(f'{rows} {cols}\n')
    for row in matrix:
        stream.write(' '.join(f'{z.real:.14e} {z.imag:.14e}' for z in row) + '\n')


def write_qmout(path, result, requests, elapsed):
    """Write absolute energies in Hartree and gradients in Hartree/Bohr."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        h = result['h']
        nmstates = len(h)
        # SHARC's Python reader takes the block dimensions from the title line.
        stream.write(f'! 1 Hamiltonian Matrix ({nmstates}x{nmstates}, complex)\n')
        if 'h' in requests and 'soc' not in requests:
            h = np.diag(h.diagonal())
        _write_matrix(stream, h)
        if 'dm' in requests:
            stream.write(f'! 2 Dipole Moment Matrices (3x{nmstates}x{nmstates}, complex)\n')
            for component in result['dm']:
                _write_matrix(stream, component)
        if 'grad' in requests:
            natom = result['grad'].shape[1]
            stream.write(f'! 3 Gradient Vectors ({nmstates}x{natom}x3, real)\n')
            for gradient in result['grad']:
                stream.write(f'{len(gradient)} 3\n')
                np.savetxt(stream, gradient, fmt='%.14e')
            stream.write('\n')
        # SHARC can determine phases from this matrix when the optional flag 7 is absent.
        if 'overlap' in requests or 'phases' in requests:
            stream.write(f'! 6 Overlap matrix ({nmstates}x{nmstates}, complex)\n')
            _write_matrix(stream, result['overlap'])
        stream.write(f'! 8 Runtime\n{elapsed:.8f}\n')
    tmp.replace(path)
