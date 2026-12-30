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

"""GPU ROKS with average-occupation orbitals and a reported high-spin energy."""
import cupy as cp
from pyscf import lib

from gpu4pyscf.df import df_jk
from gpu4pyscf.dft import rks, roks
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.scf import hf, soscf
from gpu4pyscf.lib.cupy_helper import tag_array
from gpu4pyscf.scf._response_functions import _gen_rhf_response


def _charge_response(mf, mo, occ, hermi, max_memory=None, with_nlc=True):
    if mf._numint._xc_type(mf.xc) == 'HF':
        # An exact-exchange-only ROKS functional has no quadrature response.
        cls = lib.make_class((df_jk._DFHF, hf.RHF)) if isinstance(mf, df_jk._DFHF) else hf.RHF
        mf = lib.view(mf, cls)
    return _gen_rhf_response(mf, mo, occ, hermi=hermi, max_memory=max_memory, with_nlc=with_nlc)


def spin_densities(mf, mo, high_spin=False):
    """Factorized spin densities in the supplied (possibly grid-sorted) AO basis."""
    occupied = mf.mo_occ > 0
    alpha = mo[:, occupied]
    if not high_spin and isinstance(mf, AverageOccupationROKS):
        alpha = alpha * cp.sqrt(0.5 * mf.mo_occ[occupied])
        density = df_jk._make_factorized_dm(alpha, alpha, symmetrize=0)
        return density, density
    beta = mo[:, mf.mo_occ == 2]
    return (df_jk._make_factorized_dm(alpha, alpha, symmetrize=0),
            df_jk._make_factorized_dm(beta, beta, symmetrize=0))


class AverageOccupationROKS(roks.ROKS):
    _keys = {'e_avg_occ'}

    def newton(self):
        if isinstance(self, soscf._CIAH_SOSCF):
            return self
        cls = SecondOrderAverageOccupationROKS
        return lib.set_class(cls(self), (cls, type(self)))

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        fitted = df_jk.density_fit(self, auxbasis, with_df, only_dfj)
        if isinstance(fitted, _AverageOccupationDF):
            return fitted
        return lib.view(fitted, lib.replace_class(type(fitted), df_jk._DFHF, _AverageOccupationDF))

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if dm is None:
            dm = self.make_rdm1()
        coeff = getattr(dm, 'mo_coeff', None)
        occ = getattr(dm, 'mo_occ', None)
        if not isinstance(dm, cp.ndarray):
            dm = cp.asarray(dm)
        if dm.ndim == 3:
            dm = cp.asarray(dm).sum(axis=0)
            if coeff is not None and occ is not None and coeff.ndim == 2 and occ.ndim == 1:
                dm = tag_array(dm, mo_coeff=coeff, mo_occ=occ)
        if isinstance(self, df_jk._DFHF):
            # The native DF get_veff dispatches on the reference's spin class.
            charge = lib.view(self, lib.make_class((df_jk._DFHF, rks.RKS)))
            v = df_jk._DFHF.get_veff(charge, mol, dm, hermi=hermi)
        else:
            v = rks.get_veff(self, mol, dm, hermi=hermi)
        return tag_array(cp.stack((v, v)), ecoul=v.ecoul, exc=v.exc)

    def high_spin_veff(self, dm=None):
        if dm is None:
            dm = self.make_rdm1()
        if isinstance(self, df_jk._DFHF):
            return df_jk._DFHF.get_veff(self, self.mol, dm)
        return roks.ROKS.get_veff(self, self.mol, dm)

    def _finalize(self):
        self.e_avg_occ = self.e_tot
        if self.mo_coeff is not None and self.mo_occ is not None:
            dm = self.make_rdm1()
            self.e_tot = self.energy_tot(dm, self.get_hcore(), self.high_spin_veff(dm))
        logger.note(self, 'average-occupation SCF energy = %.15g', self.e_avg_occ)
        return super()._finalize()

    def gen_response(self, mo_coeff=None, mo_occ=None, with_j=True, hermi=0, max_memory=None, with_nlc=True):
        mo = cp.asarray(self.mo_coeff if mo_coeff is None else mo_coeff)
        occ = cp.asarray(self.mo_occ if mo_occ is None else mo_occ)
        response = _charge_response(self, mo[0] if mo.ndim == 3 else mo,
                                     occ.sum(axis=0) if occ.ndim == 2 else occ,
                                     hermi=hermi, max_memory=max_memory, with_nlc=with_nlc)

        def vind(dm1):
            total = cp.asarray(dm1).sum(axis=0)
            if getattr(dm1, 'factor_l', None) is not None:
                total = tag_array(total, factor_l=cp.concatenate(tuple(dm1.factor_l), axis=-1),
                                  factor_r=cp.concatenate(tuple(dm1.factor_r), axis=-1),
                                  symmetrize=dm1.symmetrize)
            potential = response(total)
            if not with_j and hermi != 2:
                potential -= self.get_j(dm=total, hermi=hermi)
            return cp.stack((potential, potential))
        return vind

    def nuc_grad_method(self):
        from nest.gpu.nttda import NTTDA
        return NTTDA(self).Gradients().set(state=0)

    Gradients = nuc_grad_method

    def to_cpu(self):
        from nest.aocscf import AverageOccupationROKS as CPUAverageOccupationROKS
        return utils.to_cpu(self, CPUAverageOccupationROKS(self.mol, self.xc))


class SecondOrderAverageOccupationROKS(soscf._SecondOrderROHF):
    def reset(self, mol=None):
        # Newton resets its underlying SCF, but the reported high-spin energy
        # also reads integral and dispersion caches on the wrapper itself.
        self._scf.reset(mol)
        return super(soscf._CIAH_SOSCF, self).reset(mol)

    def gen_g_hop(self, mo_coeff, mo_occ, fock_ao=None, h1e=None):
        # Shared-orbital Hessian, including gradient transport away from stationarity.
        if getattr(fock_ao, 'focka', None) is None:
            fock_ao = self.get_fock(h1e=h1e, dm=self.make_rdm1(mo_coeff, mo_occ))
        f = mo_coeff.T @ fock_ao.focka @ mo_coeff
        gap = mo_occ[None, :] - mo_occ[:, None]
        pairs = gap > 0
        g = (gap * f)[pairs]
        gmat = cp.zeros_like(f)
        gmat[pairs] = g
        gmat -= gmat.T.copy()
        occupied = mo_occ > 0
        cocc = mo_coeff[:, occupied]
        response = _charge_response(self, mo_coeff, mo_occ, hermi=1, with_nlc=False)

        def hop(x):
            kappa = cp.zeros_like(f)
            kappa[pairs] = x
            kappa -= kappa.T.copy()
            delta = (gap * kappa)[:, occupied]
            # Store only the forward (occupation-decreasing) rotations.
            delta = cp.where(pairs[:, occupied], delta, 0.)
            dm1 = df_jk._make_factorized_dm(mo_coeff @ delta, cocc, symmetrize=1)
            df = f @ kappa - kappa @ f + mo_coeff.T @ response(dm1) @ mo_coeff
            return (gap * df + 0.5 * (kappa @ gmat - gmat @ kappa))[pairs]

        diagonal = (gap * (f.diagonal()[:, None] - f.diagonal()[None, :]))[pairs]
        return g, hop, diagonal


class _AverageOccupationDF(df_jk._DFHF):
    get_veff = AverageOccupationROKS.get_veff
    nuc_grad_method = AverageOccupationROKS.nuc_grad_method
    Gradients = nuc_grad_method
