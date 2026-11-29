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

"""SHARC file interface for field-free dynamics with NT-TDA overlaps.

Run `python -m nest.interfaces.sharc_nttda QM.in --config nttda.json` in QM/.
Each frame has one two-open-orbital reference and two sets of spin-free roots.
Energies, gradients and overlaps use the same roots and orbital phases as SOC.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import monotonic
import warnings

import numpy as np
from pyscf import dft, gto
from pyscf.scf.addons import project_mo_nr2nr
from scipy.linalg import block_diag

from nest.interfaces._sharc_io import read_qmin, write_qmout
from nest.nttda import NTTDA
from nest.nttda.overlap import overlap_matrix
from nest.soc.nttda import SOC


@dataclass(frozen=True)
class Settings:
    reference_model: str = 'roks'
    basis: str = 'sto-3g'
    xc: str = 'PBE'
    density_fit: bool = False
    auxbasis: str = 'def2-universal-jkfit'
    grid_level: int = dft.gen_grid.Grids.level
    soctype: str = 'SOMF'
    overlap_backend: str = 'gpu'
    wfoverlap_executable: str | None = None
    overlap_memory_mb: int = 8000
    initial_reference: str | None = None
    min_reference_overlap: float = 0.9
    reference_overlap_action: str = 'warn'
    scf_conv_tol: float = 1e-10
    scf_conv_tol_grad: float = 1e-8
    scf_diis_cycles: int = 30
    scf_newton_cycles: int = 100
    td_conv_tol: float = 1e-7
    max_cycle: int = 200
    cphf_conv_tol: float = 1e-10
    cphf_max_cycle: int | None = None

    @classmethod
    def from_file(cls, path):
        options = json.loads(Path(path).read_text())
        options.pop('min_overlap', None)  # Older inputs set a cutoff for scalar phases.
        if options.pop('triplets', 'nttda') != 'nttda':
            raise ValueError('Overlap dynamics requires triplets="nttda"')
        if options.pop('triplet_gradient_backend', 'serial') != 'serial':
            raise ValueError('Use the native NEST serial gradient driver')
        if options.get('reference_model') == 'ensemble_roks':
            options['reference_model'] = 'aocscf'
        settings = cls(**options)
        if settings.reference_model not in ('roks', 'aocscf'):
            raise ValueError('reference_model must be roks or aocscf')
        if not isinstance(settings.density_fit, bool):
            raise ValueError('density_fit must be a JSON boolean')
        if settings.overlap_backend not in ('gpu', 'python', 'wfoverlap'):
            raise ValueError('overlap_backend must be gpu, python or wfoverlap')
        if settings.reference_overlap_action not in ('stop', 'warn'):
            raise ValueError('reference_overlap_action must be stop or warn')
        return settings


def _cache_settings(options):
    # Reference-overlap warnings apply to new calculations. Older signatures
    # also recorded a cutoff for phases, which SHARC now determines itself.
    return {key: value for key, value in options.items()
            if key not in ('reference_overlap_action', 'min_reference_overlap', 'min_overlap')}


def _snapshot(td):
    mf = td._scf
    return dict(mol=td.mol.dumps(), mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ,
                mo_energy=mf.mo_energy, e_tot=mf.e_tot, e=td.e,
                x=np.stack([x for x, _ in td.xy]), deltaS=td.deltaS)


def _load_snapshot(path):
    """Read a CPU orbital/amplitude snapshot, including the older SHARC format."""
    with np.load(path, allow_pickle=False) as data:
        mf = dft.ROKS(gto.loads(str(data['mol'])))
        mf.mo_coeff, mf.mo_occ, mf.mo_energy = data['mo_coeff'], data['mo_occ'], data['mo_energy']
        mf.e_tot, mf.converged = float(data['e_tot']), True
        td = NTTDA(mf)
        td.deltaS = int(data['deltaS']) if 'deltaS' in data else -1
        td.e = data['e']
        td.xy = [(x, 0) for x in data['x']]
        td.nstates = len(td.e)
        td.converged = np.ones(td.nstates, dtype=bool)
    return td


def _save_npz(path, **data):
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def project_reference(previous, mol):
    """Project the previous MOs and orthonormalize them in the current AO metric."""
    projected = project_mo_nr2nr(previous.mol, previous._scf.mo_coeff, mol)
    metric = projected.T @ mol.intor_symmetric('int1e_ovlp') @ projected
    values, vectors = np.linalg.eigh(metric)
    if values.min() < 1e-9:
        raise RuntimeError('Linearly dependent projected reference orbitals')
    return projected @ (vectors * values**-0.5) @ vectors.T


def _solve_reference(mol, seed, settings):
    import cupy as cp

    mf = mol.ROKS(xc=settings.xc)
    if settings.reference_model == 'aocscf':
        mf = mf.average_occ()
    mf = mf.to_gpu()
    if settings.density_fit:
        mf = mf.density_fit(auxbasis=settings.auxbasis)
    mf.grids.level = settings.grid_level
    mf.small_rho_cutoff = 0
    mf.conv_tol = settings.scf_conv_tol
    mf.conv_tol_grad = settings.scf_conv_tol_grad
    mf.max_cycle = settings.scf_diis_cycles

    if seed is None:
        mf.kernel()
        if mf.converged:
            return mf
        coeff, occ = mf.mo_coeff, mf.mo_occ
    else:
        if (seed.mol.nelec != mol.nelec or list(seed.mol.elements) != list(mol.elements)
                or len(seed._scf.mo_occ) != mol.nao):
            raise ValueError('Reference snapshot has incompatible atoms, electrons or orbital dimensions')
        coeff, occ = cp.asarray(project_reference(seed, mol)), cp.asarray(seed._scf.mo_occ)

    # Keep the occupation pattern while relaxing the projected orbitals.
    newton = mf.newton()
    newton.max_cycle = settings.scf_newton_cycles
    newton.ah_conv_tol = min(newton.ah_conv_tol, 0.01 * mf.conv_tol_grad**2)
    # The stock AH solver otherwise discards small updates before tight
    # fixed-occupation restarts reach the requested orbital-gradient norm.
    newton.ah_lindep = min(newton.ah_lindep, 1e-4 * newton.ah_conv_tol)
    newton.kernel(coeff, occ)
    if not newton.converged:
        raise RuntimeError(f'{settings.reference_model} reference did not converge')
    return newton.undo_soscf()


def _solve_roots(mf, delta_s, count, settings):
    from nest.gpu.nttda import NTTDA as GPUNTTDA

    td = GPUNTTDA(mf).set(deltaS=delta_s, nobeta=False, nstates=count,
                          conv_tol=settings.td_conv_tol, max_cycle=settings.max_cycle)
    # The GPU Davidson solver compares squared trial-vector norms with lindep.
    td.lindep = min(td.lindep, 0.01 * td.conv_tol**2)
    td.run()
    if len(td.e) != count or not bool(td.converged.all()):
        raise RuntimeError(f'Expected {count} converged roots for deltaS={delta_s}')
    return td


def _gradients(singlets, triplets, settings):
    """Differentiate the common high-spin energy once, then each excitation."""
    import cupy as cp

    drivers = [td.Gradients().set(cphf_conv_tol=settings.cphf_conv_tol,
                                  cphf_max_cycle=settings.cphf_max_cycle) for td in (singlets, triplets)]
    reference = drivers[0].kernel(state=0)
    sectors = []
    for driver in drivers:
        excitation = cp.stack([driver.grad_elec(xy) for xy in driver.base.xy])
        sectors.append(reference + cp.asnumpy(excitation))
    singlet_grad, triplet_grad = sectors
    return np.concatenate((singlet_grad, triplet_grad, triplet_grad, triplet_grad))


def canonical_order(soc):
    """Index a NEST SOC matrix in SHARC multiplicity, Ms, root order."""
    entries = []
    for state, block in zip(soc.states, soc.state_slices):
        for index, ms in enumerate(soc._m_values(state.spin), start=block.start):
            entries.append((state.spin, ms, index))
    return np.array([index for _, _, index in sorted(entries)], dtype=int)


def reference_overlap(previous, current, ao_overlap=None):
    if ao_overlap is None:
        ao_overlap = gto.intor_cross('int1e_ovlp', previous.mol, current.mol)
    left, right = previous._scf.mo_occ, current._scf.mo_occ
    mo = previous._scf.mo_coeff.T @ ao_overlap @ current._scf.mo_coeff
    alpha = mo[np.ix_(left > 0, right > 0)]
    beta = mo[np.ix_(left == 2, right == 2)]
    return float(np.linalg.det(alpha) * np.linalg.det(beta))


def overlaps(previous, current, previous_triplet, current_triplet, directory=None, backend='python',
             ao_overlap=None, **kwargs):
    """Assemble two spin-sector overlaps with a shared cross-geometry AO metric."""
    if ao_overlap is None:
        ao_overlap = gto.intor_cross('int1e_ovlp', previous.mol, current.mol)
    blocks = []
    for name, left, right in (('singlets', previous, current), ('triplets', previous_triplet, current_triplet)):
        if backend != 'gpu' and getattr(right, 'device', None) == 'gpu':
            right = right.to_cpu()
        workdir = Path(directory) / name if directory else None
        blocks.append(overlap_matrix(left, right, directory=workdir, backend=backend, ao_overlap=ao_overlap, **kwargs))
    singlet, triplet = blocks
    return block_diag(singlet, triplet, triplet, triplet).astype(complex, copy=False)


def _calculate_frame(mol, counts, previous, seed, settings, overlap_dir):
    start = monotonic()
    mf = _solve_reference(mol, seed, settings)
    scf_done = monotonic()
    singlets = _solve_roots(mf, -1, counts[0], settings)
    singlets_done = monotonic()
    triplets = _solve_roots(mf, 0, counts[1], settings)
    triplets_done = monotonic()
    cpu_singlets, cpu_triplets = singlets.to_cpu(), triplets.to_cpu()
    reference_energy = float(mf.e_tot)
    info = dict(reference_model=settings.reference_model, reference_energy_hartree=reference_energy,
                orbital_objective_hartree=float(getattr(mf, 'e_avg_occ', reference_energy)),
                singlet_energies_hartree=(reference_energy + cpu_singlets.e).tolist(),
                triplet_energies_hartree=(reference_energy + cpu_triplets.e).tolist())

    soc = SOC(cpu_singlets, cpu_triplets, soctype=settings.soctype)
    h = soc.build_hamiltonian()
    order = canonical_order(soc)
    h = h[np.ix_(order, order)] + reference_energy * np.eye(len(h))
    soc_done = monotonic()
    if previous is None:
        overlap = np.eye(len(h))
    else:
        ao = gto.intor_cross('int1e_ovlp', previous[0].mol, mol)
        value = reference_overlap(previous[0], cpu_singlets, ao)
        info['reference_overlap'] = value
        if abs(value) < settings.min_reference_overlap:
            message = f'Reference overlap {value:.8f} below {settings.min_reference_overlap}'
            if settings.reference_overlap_action == 'stop':
                raise RuntimeError(message)
            info['reference_overlap_warning'] = message
            warnings.warn(message, RuntimeWarning)
        current = (singlets, triplets) if settings.overlap_backend == 'gpu' else (cpu_singlets, cpu_triplets)
        overlap = overlaps(previous[0], current[0], previous[1], current[1], directory=overlap_dir,
                           backend=settings.overlap_backend, ao_overlap=ao, executable=settings.wfoverlap_executable,
                           memory_mb=settings.overlap_memory_mb)

    overlap_done = monotonic()
    grad = _gradients(singlets, triplets, settings)
    result = dict(h=h, grad=grad, overlap=overlap)
    if not all(np.isfinite(array).all() for array in result.values()):
        raise RuntimeError('Nonfinite Hamiltonian, gradient or overlap')
    info['timings_seconds'] = dict(reference=scf_done-start, singlet_energies=singlets_done-scf_done,
                                   triplet_energies=triplets_done-singlets_done, soc=soc_done-triplets_done,
                                   overlap=overlap_done-soc_done, gradients=monotonic()-overlap_done)
    return result, (cpu_singlets, cpu_triplets), info


def run(qmin, config_path='nttda.json', output=None):
    """Evaluate one SHARC frame and reuse its electronic results on repeat requests."""
    start = monotonic()
    atoms, requests, ns, charge, unit = read_qmin(qmin)
    nt = int(requests['states'][2])
    settings = Settings.from_file(config_path)
    mol = gto.M(atom=atoms, basis=settings.basis, unit=unit, charge=charge, spin=2, verbose=0)
    step = int(requests.get('step', ['0'])[0])
    savedir = Path(' '.join(requests.get('savedir', ['savedir']))) / 'nttda'
    savedir.mkdir(parents=True, exist_ok=True)
    cache = savedir / f'frame-{step}.npz'
    model = dict(solver='nest.gpu.nttda', symbols=mol.elements, nroots=ns, ntriplets=nt, charge=charge,
                 config=_cache_settings(dict(asdict(settings), triplets='nttda')))
    coordinates = mol.atom_coords().tolist()
    same_step = cache.exists()
    if same_step or step > 0:
        source = cache if same_step else savedir / f'frame-{step-1}.npz'
        with np.load(source, allow_pickle=False) as data:
            saved = json.loads(str(data['signature']))
            saved_coordinates = saved.pop('coordinates')
            saved['config'] = _cache_settings(saved['config'])
            if saved != model or (same_step and saved_coordinates != coordinates):
                raise ValueError('Saved geometry, settings or solver differ. Use a fresh savedir.')
            if same_step:
                result = {key: data[key] for key in ('h', 'grad', 'overlap', 'dm')}

    if not same_step:
        previous = seed = None
        if step > 0:
            previous = (_load_snapshot(savedir / f'wavefunction-{step-1}.npz'),
                        _load_snapshot(savedir / f'wavefunction-triplet-{step-1}.npz'))
            seed = previous[0]
        elif settings.initial_reference:
            seed = _load_snapshot(Path(config_path).resolve().parent / settings.initial_reference)

        result, cpu, info = _calculate_frame(mol, (ns, nt), previous, seed, settings, savedir / f'overlap-{step}')
        # SHARC also requests DM in field-free runs. These are protocol placeholders.
        result['dm'] = np.zeros((3, ns + 3*nt, ns + 3*nt), dtype=complex)
        _save_npz(savedir / f'wavefunction-{step}.npz', **_snapshot(cpu[0]))
        _save_npz(savedir / f'wavefunction-triplet-{step}.npz', **_snapshot(cpu[1]))
        diagnostics = savedir / f'frame-{step}.json'
        tmp = diagnostics.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(dict(step=step, **info), indent=2) + '\n')
        tmp.replace(diagnostics)
        # A frame is complete once both wavefunctions and its diagnostics are on disk.
        signature = json.dumps(dict(model, coordinates=coordinates), sort_keys=True)
        _save_npz(cache, signature=signature, has_nac=False, **result)

    write_qmout(output or Path(qmin).with_suffix('.out'), result, requests, monotonic() - start)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('qmin')
    parser.add_argument('--config', default='nttda.json')
    parser.add_argument('--output')
    args = parser.parse_args()
    run(args.qmin, args.config, args.output)


if __name__ == '__main__':
    main()
