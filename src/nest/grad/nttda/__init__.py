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

"""Analytic nuclear gradients for :mod:`nest.nttda`."""

import numpy as np
from scipy import linalg

from pyscf import dft, gto, lib
from pyscf.grad import rhf as rhf_grad
from pyscf.grad import tdrhf as tdrhf_grad
from pyscf.lib import logger
from pyscf.soscf.newton_ah import _CIAH_SOSCF
from nest.nttda import NTTDA
from nest.nttda.nttda import _orbital_indices, _unpack_amplitudes

from . import delta_s_minus_one, delta_s_zero



def _normalized_amplitude(xy):
    vector = np.asarray(xy[0]).ravel()
    return vector / np.linalg.norm(vector)


def _aligned_amplitudes(reference, displaced):
    """Express displaced amplitudes in the reference's C/O/V orbital frames."""
    overlap = gto.intor_cross("int1e_ovlp", reference.mol, displaced.mol)
    rotations = []
    for ref_idx, new_idx in zip(_orbital_indices(reference), _orbital_indices(displaced)):
        ref_mo = reference._scf.mo_coeff[:, ref_idx]
        new_mo = displaced._scf.mo_coeff[:, new_idx]
        # The polar factor aligns each occupation space, including signs,
        # permutations and rotations, without mixing distinct CSF sectors.
        # NumPy's gesdd can fail on nearly orthogonal blocks; use QR-based SVD.
        u, _, vh = linalg.svd(ref_mo.conj().T @ overlap @ new_mo,
                            full_matrices=False, lapack_driver='gesvd')
        rotations.append(u @ vh)
    c, o, v = rotations
    nc, no, nv = (rotation.shape[1] for rotation in rotations)
    amplitudes = []
    for state in range(len(displaced.xy)):
        co, cv, oo, ov, cv0 = _unpack_amplitudes(displaced, state, nc, no, nv)
        # X[i,a] carries a conjugated hole and an unconjugated particle index.
        cv = c.conj() @ cv @ v.T
        if displaced.deltaS == 1:
            x = cv
        else:
            co = c.conj() @ co @ o.T
            ov = o.conj() @ ov @ v.T
            if displaced.deltaS == 0:
                # The spin-conserving OO amplitude is a scalar, not an O×O block.
                cv0 = c.conj() @ cv0 @ v.T
                x = np.concatenate((co.ravel(), cv.ravel(), [oo], ov.ravel(), cv0.ravel()))
            else:
                oo = o.conj() @ oo @ o.T
                x = np.block([[co, cv], [oo, ov]])
        amplitudes.append(_normalized_amplitude((x, 0)))
    return np.asarray(amplitudes)


def _copy_td_settings(source, target):
    for name in (
            "deltaS", "nobeta", "nstates", "conv_tol", "lindep",
            "max_cycle", "max_memory", "frozen"):
        setattr(target, name, getattr(source, name))
    target.verbose = 0
    return target


def _displaced_reference(source, mol, fixed_grid):
    reference = source.copy()
    if isinstance(source, dft.KohnShamDFT):
        # reset() mutates grids; detach them before clearing geometry caches.
        reference.grids = source.grids.copy()
        reference.nlcgrids = source.nlcgrids.copy()
        reference._numint = source._numint.copy()
    if getattr(source, "with_df", None) is not None:
        reference.with_df = source.with_df.copy()
    if isinstance(source, _CIAH_SOSCF):
        # Newton.reset also resets its inner energy reference. Detach it first,
        # retaining the independently configured Hessian backend when present.
        reference._scf = _displaced_reference(source._scf, mol, fixed_grid)
        reference.mol = mol
        # The wrapper reads its own cached dispersion when reporting the high-spin energy.
        reference.scf_summary = {}
        if isinstance(source, dft.KohnShamDFT):
            reference.grids.reset(mol)
            reference.nlcgrids.reset(mol)
        if getattr(source, "with_df", None) is not None:
            if source.with_df is getattr(source._scf, "with_df", None):
                reference.with_df = reference._scf.with_df
            else:
                reference.with_df.reset(mol)
    else:
        reference.reset(mol)
    reference.chkfile = None
    reference.verbose = 0
    if isinstance(source, dft.KohnShamDFT):
        if fixed_grid and source.grids.coords is not None:
            reference.grids.coords = np.array(source.grids.coords, copy=True)
            reference.grids.weights = np.array(source.grids.weights, copy=True)
            reference.grids.non0tab = None
            reference.grids.verbose = 0
    return reference


class TDSCF_GradScanner(tdrhf_grad.TDSCF_GradScanner):
    def __call__(self, mol_or_geom, state=None, **kwargs):
        if state is not None:
            self.state = state
        if self.state != 0:
            return super().__call__(mol_or_geom, state=self.state, **kwargs)
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        self.reset(mol)
        mf = self.base._scf
        mf(mol)
        return mf.e_tot, self.kernel(state=0, **kwargs)

    @property
    def converged(self):
        mf_converged = self.base._scf.converged
        if self.state == 0:
            return mf_converged
        return mf_converged and self.base.converged[self.state - 1]


class Gradients(rhf_grad.GradientsBase):
    """NTTDA analytic and finite-difference gradients for ROKS and AOCSCF.

    Analytic DFT derivatives omit grid response. ``fixed_grid`` controls only
    the finite-difference grids; keep it true when checking analytic gradients.
    """

    _keys = rhf_grad.GradientsBase._keys | {
        "state", "method", "step", "fixed_grid", "root_overlap_tol",
        "cphf_conv_tol", "cphf_max_cycle",
    }

    def __init__(self, tdobj):
        super().__init__(tdobj)
        self.state = 1
        self.method = "analytic"
        self.step = 1e-3
        self.fixed_grid = isinstance(tdobj._scf, dft.KohnShamDFT)
        self.root_overlap_tol = 0.5
        self.cphf_conv_tol = 1e-12
        self.cphf_max_cycle = None
        self.nttda_details = None

    def as_scanner(self, state=None):
        """Return the selected state's total energy and nuclear gradient."""
        if isinstance(self, lib.GradScanner):
            if state is not None:
                self.state = state
            return self
        name = self.__class__.__name__ + TDSCF_GradScanner.__name_mixin__
        return lib.set_class(TDSCF_GradScanner(self, state),
                             (TDSCF_GradScanner, self.__class__), name)

    def to_gpu(self):
        from nest.gpu.grad.nttda import Gradients
        return Gradients.from_cpu(self)

    def to_cpu(self):
        return self

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("******** NTTDA nuclear gradients ********")
        log.info("state = %d", self.state)
        log.info("deltaS = %d", self.base.deltaS)
        log.info("nobeta = %s", self.base.nobeta)
        log.info("method = %s", self.method)
        log.info("fixed_grid = %s", self.fixed_grid)
        if self.method == "finite_diff":
            log.info("finite-difference step = %.6g Bohr", self.step)
        return self

    def grad_nuc(self, atmlst=None):
        """Ground-state reference gradient, including nuclear repulsion."""
        # Select after evaluation for symmetry and PySCF atom-subset consistency.
        gradient = self.base._scf.nuc_grad_method().kernel()
        return gradient if atmlst is None else gradient[list(atmlst)]

    def _analytic_components(self, xy, atmlst):
        tdobj = self.base
        options = {
            "atmlst": atmlst,
            "tolerance": self.cphf_conv_tol,
            "max_cycle": self.cphf_max_cycle,
        }
        if tdobj.deltaS == -1:
            return delta_s_minus_one.grad_elec(
                self, tdobj, xy, **options,
            )
        if tdobj.deltaS == 0:
            return delta_s_zero.grad_elec(
                self, tdobj, xy, **options,
            )
        if tdobj.deltaS == 1:
            raise NotImplementedError(
                "Analytic NTTDA gradients are not implemented for deltaS=1; "
                "use method='finite_diff'."
            )
        raise ValueError("deltaS must be -1, 0, or 1")

    def grad_elec(self, xy, atmlst=None):
        """Return the analytic excitation-energy derivative ``d omega/dR``."""
        if atmlst is None:
            atmlst = range(self.mol.natm)
        components = self._analytic_components(xy, tuple(atmlst))
        self.nttda_details = components
        return components.total

    def _energy_at(self, coords, reference_amplitude):
        mol = self.mol.copy()
        mol.set_geom_(coords, unit="Bohr")
        mf = _displaced_reference(self.base._scf, mol, self.fixed_grid)
        source = self.base._scf
        if isinstance(mf, _CIAH_SOSCF):
            # Transport the converged orbital branch. Newton takes supplied orbitals
            # literally, so restore their orthonormality in the displaced AO metric.
            from pyscf.scf.addons import project_mo_nr2nr
            projected = project_mo_nr2nr(source.mol, source.mo_coeff, mol)
            overlap = projected.T @ mf.get_ovlp() @ projected
            lower = linalg.cholesky(overlap, lower=True)
            orbitals = linalg.solve_triangular(lower, projected.T, lower=True).T
            mf.kernel(mo_coeff=orbitals, mo_occ=source.mo_occ)
        else:
            mf.kernel(dm0=source.make_rdm1())
        if not mf.converged:
            raise RuntimeError("displaced NTTDA reference did not converge")
        if self.state == 0:
            return float(mf.e_tot)
        tdobj = _copy_td_settings(self.base, NTTDA(mf))
        tdobj.kernel()
        overlaps = np.asarray([
            abs(np.vdot(reference_amplitude, amplitude))
            for amplitude in _aligned_amplitudes(self.base, tdobj)
        ])
        root = int(np.argmax(overlaps))
        if not tdobj.converged[root]:
            raise RuntimeError("displaced NTTDA state did not converge")
        if overlaps[root] < self.root_overlap_tol:
            raise RuntimeError(
                "NTTDA state tracking overlap %.6f is below %.6f" %
                (overlaps[root], self.root_overlap_tol)
            )
        return float(tdobj.e_tot[root])

    def _finite_difference(self, atmlst):
        coords0 = self.mol.atom_coords()
        reference_amplitude = None if self.state == 0 else _normalized_amplitude(self.base.xy[self.state - 1])
        result = np.zeros((len(atmlst), 3))
        for index, atom in enumerate(atmlst):
            for xyz in range(3):
                coords_plus = coords0.copy()
                coords_minus = coords0.copy()
                coords_plus[atom, xyz] += self.step
                coords_minus[atom, xyz] -= self.step
                energy_plus = self._energy_at(
                    coords_plus, reference_amplitude,
                )
                energy_minus = self._energy_at(
                    coords_minus, reference_amplitude,
                )
                result[index, xyz] = (
                    (energy_plus - energy_minus) / (2.0 * self.step)
                )
        return result

    def kernel(self, state=None, atmlst=None, method=None, step=None):
        """Return ``d(E_reference + omega_state)/dR`` in Eh/Bohr."""
        if state is not None:
            self.state = state
        if method is not None:
            self.method = method
        if step is not None:
            self.step = step
        if atmlst is None:
            atmlst = self.atmlst
        else:
            self.atmlst = atmlst
        if atmlst is None:
            atmlst = range(self.mol.natm)
        atmlst = tuple(atmlst)

        if self.state == 0:
            self.de = (self._finite_difference(atmlst) if self.method == "finite_diff"
                       else self.grad_nuc(atmlst=atmlst))
            return self.de
        if self.base.xy is None:
            self.base.run()
        if not 1 <= self.state <= len(self.base.xy):
            raise ValueError("state must be in [1, %d]" % len(self.base.xy))
        if not self.base._scf.converged or not self.base.converged[self.state - 1]:
            raise RuntimeError("converge the SCF reference and selected NTTDA state before computing a gradient")
        mf = self.base._scf
        for attribute, label in (("with_x2c", "X2C"),
                                 ("with_solvent", "Solvent-response")):
            if getattr(mf, attribute, None) is not None:
                raise NotImplementedError("%s NTTDA gradients are not implemented" % label)
        if mf.do_nlc():
            raise NotImplementedError("NLC NTTDA gradients are not implemented")
        if self.verbose >= logger.INFO:
            self.dump_flags()

        # Symmetrize the full gradient before selecting atoms.
        calculation_atoms = tuple(range(self.mol.natm)) if self.mol.symmetry else atmlst
        if self.method == "analytic":
            excitation = self.grad_elec(
                self.base.xy[self.state - 1], atmlst=calculation_atoms,
            )
            result = self.grad_nuc(atmlst=calculation_atoms) + excitation
        elif self.method == "finite_diff":
            result = self._finite_difference(calculation_atoms)
        else:
            raise ValueError("unknown NTTDA gradient method %s" % self.method)
        self.de = result
        if self.mol.symmetry:
            self.de = self.symmetrize(self.de)[list(atmlst)]
        self._finalize()
        return self.de

    grad = lib.alias(kernel, alias_name="grad")


Grad = Gradients

__all__ = ["Grad", "Gradients"]
