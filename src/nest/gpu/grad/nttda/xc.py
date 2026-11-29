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

"""LDA, GGA, and meta-GGA quadrature for NTTDA gradients.

This module is channel-neutral: callers provide orbital spaces, transition
densities, block projections, and response-term coefficients.
"""

from dataclasses import dataclass

import cupy as cp

from nest.gpu.aocscf import AverageOccupationROKS, spin_densities
from gpu4pyscf.dft import numint
from gpu4pyscf.grad import rks as rks_grad
from gpu4pyscf.grad import tdrks as tdrks_grad
from gpu4pyscf.gto.mole import ATOM_OF
from gpu4pyscf.lib.cupy_helper import contract, take_last2d


# Shared result and projection helpers


@dataclass(frozen=True)
class XCGradientTerms:
    q_alpha: cp.ndarray
    q_beta: cp.ndarray
    direct: cp.ndarray


# AO feature algebra


def _block_loop(ni, mol, grids, nao, deriv, max_memory=None):
    """Yield dense AO blocks in the molecule's original AO order."""
    del max_memory
    opt = ni.gdftopt
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    sorted_mol = opt._sorted_mol
    full_mask = cp.arange(nao)
    for ao, mask, weights, coords in ni.block_loop(sorted_mol, grids, nao, deriv, max_memory=None):
        dense = cp.zeros((len(ao), nao, weights.size), dtype=ao.dtype)
        dense[:, mask] = ao
        dense = opt.unsort_orbitals(dense, axis=[1])
        yield dense.transpose(0, 2, 1), full_mask, weights, coords


def _eval_rho(ni, mol, ao, density, mask, xctype, hermi=0, with_lapl=False):
    ao = ao.T if ao.ndim == 2 else ao.transpose(0, 2, 1)
    density = cp.asarray(density)[mask[:, None], mask]
    return ni.eval_rho(
        mol,
        ao,
        density,
        None,
        xctype,
        hermi=hermi,
        with_lapl=with_lapl,
    )


def _eval_rho2(ni, mol, ao, mo_coeff, mo_occ, mask, xctype, with_lapl=False):
    ao = ao.T if ao.ndim == 2 else ao.transpose(0, 2, 1)
    mo_coeff = cp.asarray(mo_coeff)[mask]
    return ni.eval_rho2(
        mol,
        ao,
        mo_coeff,
        mo_occ,
        None,
        xctype,
        with_lapl=with_lapl,
    )


def add_gga_matrix(output, ao, weights):
    weights = cp.asarray(weights, order='C').copy()
    weights[0] *= 0.5
    ao = ao.transpose(0, 2, 1)
    scaled = numint._scale_ao(ao[:4], weights)
    matrix = contract('ig,jg->ij', ao[0], scaled)
    output += matrix + matrix.T


def add_mgga_matrix(mol, output, ao, weights, mask):
    """Accumulate one ordinary meta-GGA feature potential matrix."""
    output += mgga_eval_matrix(mol, ao, weights, mask)


def pair_matrix(mol, ao, tensor):
    output = cp.zeros((mol.nao_nr(), mol.nao_nr()))
    ao = ao.transpose(0, 2, 1)
    for left in range(4):
        scaled = contract(
            'jqg,jg->qg',
            ao[:4],
            cp.asarray(tensor[left], order='C'),
        )
        output += contract('pg,qg->pq', ao[left], scaled)
    return output


def second_derivative_index(first, second):
    if first > second:
        first, second = second, first
    return {
        (0, 0): 4,
        (0, 1): 5,
        (0, 2): 6,
        (1, 1): 7,
        (1, 2): 8,
        (2, 2): 9,
    }[(first, second)]


def _compact_ao_center_derivative(ao, p0, p1, xyz, xctype):
    """AO-center derivative restricted to one atom's AO columns."""
    if xctype == 'LDA':
        return -ao[xyz + 1][:, p0:p1]
    delta = cp.empty((4, ao.shape[-2], p1 - p0))
    delta[0] = -ao[xyz + 1][:, p0:p1]
    for feature in range(3):
        delta[feature + 1] = -ao[second_derivative_index(xyz, feature)][:, p0:p1]
    return delta


def _hermitian_density_derivative_batches(ao, densities, p0, p1, xctype):
    """Yield AO-center derivatives for a stack of real symmetric densities."""
    densities = cp.asarray(densities)
    feature_count = 1 if xctype == 'LDA' else 4
    density_rows = densities[:, p0:p1]
    packed_rows = density_rows.transpose(2, 0, 1).reshape(
        density_rows.shape[-1],
        -1,
    )
    contracted = (
        (ao[:feature_count] @ packed_rows)
        .reshape(
            feature_count,
            ao.shape[-2],
            len(densities),
            p1 - p0,
        )
        .transpose(2, 0, 1, 3)
    )

    for xyz in range(3):
        delta = _compact_ao_center_derivative(
            ao,
            p0,
            p1,
            xyz,
            xctype,
        )
        if xctype == 'LDA':
            yield (
                2.0
                * cp.einsum(
                    'ga,nga->ng',
                    delta,
                    contracted[:, 0],
                )[:, None]
            )
            continue

        derivative_count = 4 if xctype == 'GGA' else 5
        output = cp.empty(
            (
                len(densities),
                derivative_count,
                ao.shape[-2],
            )
        )
        output[:, 0] = 2.0 * cp.einsum(
            'ga,nga->ng',
            delta[0],
            contracted[:, 0],
        )
        for feature in range(1, 4):
            output[:, feature] = 2.0 * (
                cp.einsum(
                    'ga,nga->ng',
                    delta[feature],
                    contracted[:, 0],
                )
                + cp.einsum(
                    'ga,nga->ng',
                    delta[0],
                    contracted[:, feature],
                )
            )
        if xctype == 'GGA':
            yield output
            continue
        output[:, 4] = 0.0
        for feature in range(1, 4):
            output[:, 4] += cp.einsum(
                'ga,nga->ng',
                delta[feature],
                contracted[:, feature],
            )
        yield output


def pair_feature_batches(ao, densities):
    """Pair features and reusable ``AO @ D`` contractions by channel."""
    densities = cp.asarray(densities)
    grids = ao.shape[-2]
    features = cp.empty((len(densities), 4, 4, grids))
    contracted = cp.asarray([ao[index] @ densities for index in range(4)]).transpose(1, 0, 2, 3)
    for left in range(4):
        for right in range(4):
            features[:, left, right] = cp.einsum(
                'ngu,gu->ng',
                contracted[:, left],
                ao[right],
            )
    return features, contracted


def contract_pair_feature_derivatives(ao, densities, delta, contracted_ao, p0, p1, tensor_weights, grid_weights):
    """Contract pair-feature derivatives without materializing ``dPair``."""
    densities = cp.asarray(densities)
    tensor_weights = cp.asarray(tensor_weights)
    value = 0.0
    for left in range(4):
        contracted_delta = delta[left] @ densities[:, p0:p1]
        value += cp.einsum(
            'pbg,pgu,bgu,g->',
            tensor_weights[:, left],
            contracted_delta,
            ao[:4],
            grid_weights,
            optimize=True,
        )
    contracted_atom = contracted_ao[:, :, :, p0:p1]
    for right in range(4):
        value += cp.einsum(
            'pag,pagq,gq,g->',
            tensor_weights[:, :, right],
            contracted_atom,
            delta[right],
            grid_weights,
            optimize=True,
        )
    return value


def _contract_gga_pair_ao_rows(
    output, ao, densities, contracted_ao, tensor_weights, grid_weights, transpose_buf, coefficient_buf
):
    """Accumulate directed-pair AO-center derivatives by AO row."""
    derivative_indices = (
        (1, 2, 3),
        (4, 5, 6),
        (5, 7, 8),
        (6, 8, 9),
    )
    coefficient_buf[...] = cp.einsum(
        'pabg,pagi->bgi',
        tensor_weights,
        contracted_ao,
    )
    for feature, indices in enumerate(derivative_indices):
        output -= cp.einsum(
            'gi,xgi,g->ix',
            coefficient_buf[feature],
            ao[list(indices)],
            grid_weights,
        )

    coefficient_buf.fill(0.0)
    densities_t = densities.swapaxes(-1, -2)
    for right in range(4):
        transpose_buf[...] = ao[right] @ densities_t
        coefficient_buf += cp.einsum(
            'pag,pgi->agi',
            tensor_weights[:, :, right],
            transpose_buf,
        )
    for feature, indices in enumerate(derivative_indices):
        output -= cp.einsum(
            'gi,xgi,g->ix',
            coefficient_buf[feature],
            ao[list(indices)],
            grid_weights,
        )


def _reduce_sorted_ao_to_atoms(sorted_mol, ao_values, atmlst=None):
    """Reduce sorted-AO row values to their owning atoms."""
    atom_of_basis = cp.asarray(sorted_mol._bas[:, ATOM_OF])
    ao_loc = cp.asarray(sorted_mol.ao_loc_nr())
    basis_of_ao = cp.searchsorted(
        ao_loc[1:],
        cp.arange(sorted_mol.nao),
        side='right',
    )
    atom_of_ao = atom_of_basis[basis_of_ao]
    single = ao_values.ndim == 2
    if single:
        ao_values = ao_values[None]
    atom_values = cp.zeros(
        (
            len(ao_values),
            sorted_mol.natm,
            ao_values.shape[-1],
        )
    )
    for index, values in enumerate(ao_values):
        cp.add.at(atom_values[index], atom_of_ao, values)
    if atmlst is not None:
        atom_values = atom_values[:, cp.asarray(atmlst, dtype=cp.int32)]
    return atom_values[0] if single else atom_values


def gga_pair_potential(kernel, features):
    output = cp.zeros_like(features)
    output[0, 0] = cp.einsum('abg,abg->g', kernel, features)
    output[1:4, 0] = kernel[1:4, 0] * features[0, 0]
    output[1:4, 0] += cp.einsum(
        'ijg,jg->ig',
        kernel[1:4, 1:4],
        features[0, 1:4],
    )
    output[0, 1:4] = kernel[0, 1:4] * features[0, 0]
    output[0, 1:4] += cp.einsum(
        'ijg,ig->jg',
        kernel[1:4, 1:4],
        features[1:4, 0],
    )
    output[1:4, 1:4] = kernel[1:4, 1:4] * features[0, 0]
    return output


def gga_pair_kernel_cross(left, right):
    output = cp.zeros_like(left)
    output[0, 0] = left[0, 0] * right[0, 0]
    output[1:4, 0] = left[0, 0][None] * right[1:4, 0] + left[1:4, 0] * right[0, 0][None]
    output[0, 1:4] = left[0, 0][None] * right[0, 1:4] + left[0, 1:4] * right[0, 0][None]
    output[1:4, 1:4] = (
        left[0, 0][None, None] * right[1:4, 1:4]
        + left[1:4, 0][:, None] * right[0, 1:4][None]
        + left[0, 1:4][None] * right[1:4, 0][:, None]
        + left[1:4, 1:4] * right[0, 0][None, None]
    )
    return output


def mgga_pair_potential(kernel, features):
    output = cp.zeros_like(features)
    output[0, 0] = cp.einsum(
        'abg,abg->g',
        kernel[:4, :4],
        features,
    )
    output[1:4, 0] = kernel[1:4, 0] * features[0, 0]
    output[1:4, 0] += cp.einsum(
        'ijg,jg->ig',
        kernel[1:4, 1:4],
        features[0, 1:4],
    )
    output[1:4, 0] += 0.5 * kernel[4, 0][None] * features[1:4, 0]
    output[1:4, 0] += 0.5 * cp.einsum(
        'jg,ijg->ig',
        kernel[4, 1:4],
        features[1:4, 1:4],
    )
    output[0, 1:4] = kernel[0, 1:4] * features[0, 0]
    output[0, 1:4] += cp.einsum(
        'ijg,ig->jg',
        kernel[1:4, 1:4],
        features[1:4, 0],
    )
    output[0, 1:4] += 0.5 * kernel[0, 4][None] * features[0, 1:4]
    output[0, 1:4] += 0.5 * cp.einsum(
        'ig,ijg->jg',
        kernel[1:4, 4],
        features[1:4, 1:4],
    )
    output[1:4, 1:4] = kernel[1:4, 1:4] * features[0, 0]
    output[1:4, 1:4] += 0.5 * cp.einsum(
        'ig,jg->ijg',
        kernel[1:4, 4],
        features[0, 1:4],
    )
    output[1:4, 1:4] += 0.5 * cp.einsum(
        'jg,ig->ijg',
        kernel[4, 1:4],
        features[1:4, 0],
    )
    output[1:4, 1:4] += 0.25 * kernel[4, 4][None, None] * features[1:4, 1:4]
    return output


def mgga_pair_kernel_cross(left, right):
    grids = left.shape[-1]
    output = cp.zeros((5, 5, grids))
    output[:4, :4] = gga_pair_kernel_cross(left, right)
    output[4, 0] = 0.5 * cp.einsum(
        'ig,ig->g',
        left[1:4, 0],
        right[1:4, 0],
    )
    output[0, 4] = 0.5 * cp.einsum(
        'jg,jg->g',
        left[0, 1:4],
        right[0, 1:4],
    )
    output[4, 1:4] = 0.5 * cp.einsum(
        'ig,ijg->jg',
        left[1:4, 0],
        right[1:4, 1:4],
    )
    output[4, 1:4] += 0.5 * cp.einsum(
        'ijg,ig->jg',
        left[1:4, 1:4],
        right[1:4, 0],
    )
    output[1:4, 4] = 0.5 * cp.einsum(
        'jg,ijg->ig',
        left[0, 1:4],
        right[1:4, 1:4],
    )
    output[1:4, 4] += 0.5 * cp.einsum(
        'ijg,jg->ig',
        left[1:4, 1:4],
        right[0, 1:4],
    )
    output[4, 4] = 0.25 * cp.einsum(
        'ijg,ijg->g',
        left[1:4, 1:4],
        right[1:4, 1:4],
    )
    return output


def gga_eval_matrix(mol, ao, weights, mask):
    output = cp.zeros((4, mol.nao_nr(), mol.nao_nr()))
    tdrks_grad._gga_eval_mat_(
        mol,
        output,
        ao.transpose(0, 2, 1),
        cp.array(weights, copy=True),
        mask,
        (0, mol.nbas),
        mol.ao_loc_nr(),
    )
    return output[0]


def mgga_eval_matrix(mol, ao, weights, mask):
    output = cp.zeros((4, mol.nao_nr(), mol.nao_nr()))
    tdrks_grad._mgga_eval_mat_(
        mol,
        output,
        ao.transpose(0, 2, 1),
        cp.array(weights, copy=True),
        mask,
        (0, mol.nbas),
        mol.ao_loc_nr(),
    )
    return output[0]


# LDA quadrature


def _lda_fref_kref(mf, ao0, mask):
    ni = mf._numint
    rho0 = (
        _eval_rho2(
            ni,
            mf.mol,
            ao0,
            mf.mo_coeff,
            mf.mo_occ,
            mask,
            'LDA',
            with_lapl=False,
        )
        * 0.5
    )
    fxc, kxc = ni.eval_xc_eff(
        mf.xc,
        cp.stack((rho0, rho0)),
        deriv=3,
        xctype='LDA',
        spin=1,
    )[2:4]
    fref = 0.5 * (fxc[0, 0, 0, 0] - fxc[0, 0, 1, 0] - fxc[1, 0, 0, 0] + fxc[1, 0, 1, 0])
    kref_alpha = 0.5 * (kxc[0, 0, 0, 0, 0, 0] - kxc[0, 0, 1, 0, 0, 0] - kxc[1, 0, 0, 0, 0, 0] + kxc[1, 0, 1, 0, 0, 0])
    kref_beta = 0.5 * (kxc[0, 0, 0, 0, 1, 0] - kxc[0, 0, 1, 0, 1, 0] - kxc[1, 0, 0, 0, 1, 0] + kxc[1, 0, 1, 0, 1, 0])
    return fref, kref_alpha, kref_beta


def _lda_matrix(ao0, weights):
    return ao0.T @ (ao0 * cp.asarray(weights)[:, None])


def _project_channel_potentials(tdobj, potentials, blocks, target_spin='beta'):
    """Project transition-factor potentials for any NTTDA spin channel."""
    mo = cp.asarray(tdobj._scf.mo_coeff)
    q_alpha = cp.zeros((mo.shape[1], mo.shape[1]))
    q_beta = cp.zeros_like(q_alpha)
    for label, (target, source, coefficient) in blocks.items():
        potential = mo.conj().T @ potentials[label] @ mo
        if target_spin == 'beta':
            q_beta[:, target] += potential[:, source] @ coefficient.T
            q_alpha[:, source] += potential[target, :].T @ coefficient
        elif target_spin == 'alpha':
            q_alpha[:, target] += potential[:, source] @ coefficient.T
            q_beta[:, source] += potential[target, :].T @ coefficient
        else:
            raise ValueError("target_spin must be 'alpha' or 'beta'")
    return q_alpha, q_beta


def _add_reference_q(tdobj, q_alpha, q_beta, matrix_alpha, matrix_beta, mo=None):
    mf = tdobj._scf
    if mo is None:
        mo = cp.asarray(mf.mo_coeff)
    if isinstance(mf, AverageOccupationROKS):
        occ = cp.flatnonzero(mf.mo_occ > 0)
        weighted = mo[:, occ] * (0.5 * mf.mo_occ[occ])
        q_alpha[:, occ] += mo.conj().T @ (matrix_alpha + matrix_alpha.T) @ weighted
        q_beta[:, occ] += mo.conj().T @ (matrix_beta + matrix_beta.T) @ weighted
        return
    occupied_alpha = cp.flatnonzero(mf.mo_occ > 0)
    occupied_beta = cp.flatnonzero(mf.mo_occ == 2)
    q_alpha[:, occupied_alpha] += mo.conj().T @ (matrix_alpha + matrix_alpha.T) @ mo[:, occupied_alpha]
    q_beta[:, occupied_beta] += mo.conj().T @ (matrix_beta + matrix_beta.T) @ mo[:, occupied_beta]


def _spin_probe_stacks(probe_alpha, probe_beta):
    probe_alpha = cp.asarray(probe_alpha)
    probe_beta = cp.asarray(probe_beta)
    single_probe = probe_alpha.ndim == 2
    if single_probe:
        probe_alpha = probe_alpha[None]
        probe_beta = probe_beta[None]
    probe_alpha = 0.5 * (probe_alpha + probe_alpha.swapaxes(-1, -2))
    probe_beta = 0.5 * (probe_beta + probe_beta.swapaxes(-1, -2))
    return probe_alpha, probe_beta, single_probe


def _xc_density(ni, mol, ao, density, mask, xctype):
    ao_values = ao[0] if xctype == 'LDA' else ao
    rho = _eval_rho(
        ni,
        mol,
        ao_values,
        density,
        mask,
        xctype,
        hermi=1,
        with_lapl=False,
    )
    return rho[None] if rho.ndim == 1 else rho


def _xc_ao_center_derivative(ao, p0, p1, xyz, xctype):
    return _compact_ao_center_derivative(
        ao,
        p0,
        p1,
        xyz,
        xctype,
    )


def _xc_density_derivatives(ao, densities, p0, p1, xctype, ao_center_derivative):
    """AO-center derivatives for a stack of probe/reference densities."""
    densities = cp.asarray(densities)
    if xctype == 'LDA':
        delta0 = ao_center_derivative
        output = cp.einsum(
            'ga,nau,gu->ng',
            delta0,
            densities[:, p0:p1],
            ao[0],
        )
        output += cp.einsum(
            'gu,nua,ga->ng',
            ao[0],
            densities[:, :, p0:p1],
            delta0,
        )
        return output[:, None]

    delta = ao_center_derivative
    feature_count = 4 if xctype == 'GGA' else 5
    output = cp.empty(
        (len(densities), feature_count, ao.shape[-2]),
    )
    output[:, 0] = cp.einsum(
        'ga,nau,gu->ng',
        delta[0],
        densities[:, p0:p1],
        ao[0],
    )
    output[:, 0] += cp.einsum(
        'gu,nua,ga->ng',
        ao[0],
        densities[:, :, p0:p1],
        delta[0],
    )
    for feature in range(1, 4):
        output[:, feature] = cp.einsum(
            'ga,nau,gu->ng',
            delta[feature],
            densities[:, p0:p1],
            ao[0],
        )
        output[:, feature] += cp.einsum(
            'gu,nua,ga->ng',
            ao[feature],
            densities[:, :, p0:p1],
            delta[0],
        )
        output[:, feature] += cp.einsum(
            'ga,nau,gu->ng',
            delta[0],
            densities[:, p0:p1],
            ao[feature],
        )
        output[:, feature] += cp.einsum(
            'gu,nua,ga->ng',
            ao[0],
            densities[:, :, p0:p1],
            delta[feature],
        )
    if xctype == 'GGA':
        return output[:, :4]

    output[:, 4] = 0.0
    for feature in range(1, 4):
        output[:, 4] += 0.5 * cp.einsum(
            'ga,nau,gu->ng',
            delta[feature],
            densities[:, p0:p1],
            ao[feature],
        )
        output[:, 4] += 0.5 * cp.einsum(
            'gu,nua,ga->ng',
            ao[feature],
            densities[:, :, p0:p1],
            delta[feature],
        )
    return output


def _response_density_stack(densities, density_alpha, density_beta):
    labels = tuple(densities)
    stack = cp.stack([densities[label] for label in labels] + [density_alpha, density_beta])
    return labels, stack


def _response_density_derivatives(ao, density_stack, labels, p0, p1, xyz, xctype):
    """Generate every channel/reference density derivative from one AO delta."""
    ao_center_derivative = _xc_ao_center_derivative(
        ao,
        p0,
        p1,
        xyz,
        xctype,
    )
    derivatives = _xc_density_derivatives(
        ao,
        density_stack,
        p0,
        p1,
        xctype,
        ao_center_derivative,
    )
    if xctype == 'LDA':
        derivatives = derivatives[:, 0]
    channel_count = len(labels)
    channel_derivatives = dict(
        zip(
            labels,
            derivatives[:channel_count],
        )
    )
    return (
        channel_derivatives,
        derivatives[channel_count],
        derivatives[channel_count + 1],
        ao_center_derivative,
    )


def _contract_vxc_derivative(mf, density_alpha, density_beta, probe_alpha, probe_beta, atmlst, xctype, max_memory):
    """Contract all fixed-grid XC potential derivatives in one grid pass."""
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)
    probe_alpha, probe_beta, single_probe = _spin_probe_stacks(
        probe_alpha,
        probe_beta,
    )
    output = cp.zeros((len(probe_alpha), len(atmlst), 3))
    if not atmlst:
        return output[0] if single_probe else output

    density_alpha = 0.5 * (cp.asarray(density_alpha) + cp.asarray(density_alpha).T)
    density_beta = 0.5 * (cp.asarray(density_beta) + cp.asarray(density_beta).T)
    probe_densities = cp.stack(
        (probe_alpha, probe_beta),
        axis=1,
    ).reshape(-1, *probe_alpha.shape[1:])
    density_stack = cp.concatenate(
        (
            cp.stack((density_alpha, density_beta)),
            probe_densities,
        )
    )
    if xctype in ('GGA', 'MGGA'):
        opt = ni.gdftopt
        if opt is None:
            ni.build(mol, mf.grids.coords)
            opt = ni.gdftopt
        sorted_mol = opt._sorted_mol
        density_stack = opt.sort_orbitals(
            density_stack,
            axis=[1, 2],
        )
        nao = sorted_mol.nao
        ao_output = cp.zeros((len(probe_alpha), nao, 3))
        gradient_buf = cp.empty(3 * nao * numint.MIN_BLK_SIZE)
        matrix_buf = cp.empty(3 * nao * nao)
        density_buf = cp.empty(nao * nao)

        for ao, mask, weights, _coords in ni.block_loop(sorted_mol, mf.grids, nao, 2, max_memory=None):
            rho = []
            for density in density_stack:
                density_mask = take_last2d(
                    density,
                    mask,
                    out=density_buf,
                )
                rho.append(
                    ni.eval_rho(
                        sorted_mol,
                        ao,
                        density_mask,
                        None,
                        xctype,
                        hermi=1,
                        with_lapl=False,
                    )
                )
            rho = cp.asarray(rho)
            reference_rho = rho[:2]
            probe_rho = rho[2:].reshape(
                len(probe_alpha),
                2,
                *rho.shape[1:],
            )
            vxc, fxc = ni.eval_xc_eff(
                mf.xc,
                reference_rho,
                deriv=2,
                xctype=xctype,
                spin=1,
            )[1:3]
            reference_weights = cp.einsum(
                'axbyg,nbyg->naxg',
                fxc,
                probe_rho,
            )

            for probe in range(len(probe_alpha)):
                for spin in range(2):
                    terms = (
                        (
                            density_stack[spin],
                            reference_weights[probe, spin],
                        ),
                        (
                            density_stack[2 + 2 * probe + spin],
                            vxc[spin],
                        ),
                    )
                    for density, feature_weights in terms:
                        feature_weights = cp.ascontiguousarray(
                            feature_weights * weights,
                        )
                        feature_weights[0] *= 0.5
                        if xctype == 'MGGA':
                            feature_weights[4] *= 0.5
                        derivative = rks_grad._gga_grad_sum_(
                            ao,
                            feature_weights[:4],
                            buf=gradient_buf,
                            out=matrix_buf,
                        )
                        if xctype == 'MGGA':
                            derivative = rks_grad._tau_grad_dot_(
                                ao,
                                feature_weights[4],
                                accumulate=True,
                                buf=gradient_buf,
                                out=derivative,
                            )
                        density_mask = take_last2d(
                            density,
                            mask,
                            out=density_buf,
                        )
                        ao_output[probe, mask] -= 2.0 * cp.einsum(
                            'xij,ij->ix',
                            derivative,
                            density_mask,
                        )

        atom_output = _reduce_sorted_ao_to_atoms(
            sorted_mol,
            ao_output,
            atmlst,
        )
        return atom_output[0] if single_probe else atom_output

    offsets = mol.offset_nr_by_atom()
    ao_deriv = 1 if xctype == 'LDA' else 2
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, mol.nao_nr(), ao_deriv, max_memory=max_memory):
        rho = cp.asarray([_xc_density(ni, mol, ao, density, mask, xctype) for density in density_stack])
        reference_rho = rho[:2]
        probe_rho = rho[2:].reshape(
            len(probe_alpha),
            2,
            *rho.shape[1:],
        )
        vxc, fxc = ni.eval_xc_eff(
            mf.xc,
            reference_rho,
            deriv=2,
            xctype=xctype,
            spin=1,
        )[1:3]

        for k, atom in enumerate(atmlst):
            p0, p1 = offsets[atom][2:]
            for xyz in range(3):
                ao_center_derivative = _xc_ao_center_derivative(
                    ao,
                    p0,
                    p1,
                    xyz,
                    xctype,
                )
                density_derivative = _xc_density_derivatives(
                    ao,
                    density_stack,
                    p0,
                    p1,
                    xctype,
                    ao_center_derivative,
                )
                reference_derivative = density_derivative[:2]
                probe_derivative = density_derivative[2:].reshape(
                    len(probe_alpha),
                    2,
                    *density_derivative.shape[1:],
                )
                output[:, k, xyz] += cp.einsum(
                    'nsxg,sxg,g->n',
                    probe_derivative,
                    vxc,
                    weights,
                )
                response_weights = cp.einsum(
                    'axg,axbyg,g->byg',
                    reference_derivative,
                    fxc,
                    weights,
                )
                output[:, k, xyz] += cp.einsum(
                    'nbyg,byg->n',
                    probe_rho,
                    response_weights,
                )
    return output[0] if single_probe else output


def contract_lda_vxc_derivative(mf, density_alpha, density_beta, probe_alpha, probe_beta, atmlst=None, max_memory=2000):
    """Contract all requested LDA XC potential nuclear derivatives."""
    return _contract_vxc_derivative(
        mf,
        density_alpha,
        density_beta,
        probe_alpha,
        probe_beta,
        atmlst,
        'LDA',
        max_memory,
    )


def contract_gga_vxc_derivative(mf, density_alpha, density_beta, probe_alpha, probe_beta, atmlst=None, max_memory=2000):
    """Contract all requested GGA XC potential nuclear derivatives."""
    return _contract_vxc_derivative(
        mf,
        density_alpha,
        density_beta,
        probe_alpha,
        probe_beta,
        atmlst,
        'GGA',
        max_memory,
    )


def contract_mgga_vxc_derivative(
    mf, density_alpha, density_beta, probe_alpha, probe_beta, atmlst=None, max_memory=2000
):
    """Contract all requested MGGA XC potential nuclear derivatives."""
    return _contract_vxc_derivative(
        mf,
        density_alpha,
        density_beta,
        probe_alpha,
        probe_beta,
        atmlst,
        'MGGA',
        max_memory,
    )


def lda_response_terms(gradient_driver, tdobj, channel_data, atmlst=None):
    """Analytic LDA M/direct terms for the ``vref0/vref1`` scalar."""
    mf = tdobj._scf
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)
    (
        _spaces,
        _amplitudes,
        densities,
        blocks,
        response_terms,
        target_spin,
    ) = channel_data
    coefficients = tuple(
        (term.target, term.source, term.vref0 + term.vref1) for term in response_terms if term.vref0 + term.vref1
    )
    nao = mol.nao_nr()
    potentials = {label: cp.zeros((nao, nao)) for label in densities}
    reference_alpha = cp.zeros((nao, nao))
    reference_beta = cp.zeros_like(reference_alpha)
    direct = cp.zeros((len(atmlst), 3))
    mo = cp.asarray(mf.mo_coeff)
    density_alpha, density_beta = spin_densities(mf, mo)
    density_labels, density_stack = _response_density_stack(
        densities,
        density_alpha,
        density_beta,
    )
    offsets = mol.offset_nr_by_atom()

    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, nao, 1, max_memory=gradient_driver.max_memory):
        ao0 = ao[0]
        fref, kref_alpha, kref_beta = _lda_fref_kref(mf, ao0, mask)
        rho = {
            label: _eval_rho(
                ni,
                mol,
                ao0,
                density,
                mask,
                'LDA',
                hermi=0,
                with_lapl=False,
            )
            for label, density in densities.items()
        }
        potential_weights = {label: cp.zeros_like(weights) for label in densities}
        pair_alpha = cp.zeros_like(weights)
        pair_beta = cp.zeros_like(weights)
        for target, source, coefficient in coefficients:
            potential_weights[target] += coefficient * fref * rho[source]
            potential_weights[source] += coefficient * fref * rho[target]
            pair = coefficient * rho[target] * rho[source]
            pair_alpha += kref_alpha * pair
            pair_beta += kref_beta * pair
        potential_weight_stack = cp.asarray([potential_weights[label] for label in density_labels])
        for label in potentials:
            potentials[label] += _lda_matrix(
                ao0,
                weights * potential_weights[label],
            )
        reference_alpha += _lda_matrix(ao0, weights * pair_alpha)
        reference_beta += _lda_matrix(ao0, weights * pair_beta)

        for k, atom in enumerate(atmlst):
            p0, p1 = offsets[atom][2:]
            for xyz in range(3):
                drho, drho_alpha, drho_beta, _ao_delta = _response_density_derivatives(
                    ao,
                    density_stack,
                    density_labels,
                    p0,
                    p1,
                    xyz,
                    'LDA',
                )
                drho_stack = cp.asarray([drho[label] for label in density_labels])
                value = cp.einsum(
                    'ng,ng,g->',
                    potential_weight_stack,
                    drho_stack,
                    weights,
                )
                value += cp.einsum(
                    'g,g,g->',
                    pair_alpha,
                    drho_alpha,
                    weights,
                )
                value += cp.einsum(
                    'g,g,g->',
                    pair_beta,
                    drho_beta,
                    weights,
                )
                direct[k, xyz] += value

    q_alpha, q_beta = _project_channel_potentials(
        tdobj,
        potentials,
        blocks,
        target_spin=target_spin,
    )
    _add_reference_q(
        tdobj,
        q_alpha,
        q_beta,
        reference_alpha,
        reference_beta,
    )
    return XCGradientTerms(q_alpha, q_beta, direct)


def lda_fockz_terms(gradient_driver, tdobj, spaces, pz, atmlst=None):
    """LDA response/direct derivative of ``Pz:Fz`` excluding Pz projection."""
    mf = tdobj._scf
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)
    density_open = spaces.c_open @ spaces.c_open.T
    pz = cp.asarray(pz)
    pz_symmetric = 0.5 * (pz + pz.T)
    nao = mol.nao_nr()
    open_potential = cp.zeros((nao, nao))
    reference_alpha = cp.zeros((nao, nao))
    reference_beta = cp.zeros_like(reference_alpha)
    direct = cp.zeros((len(atmlst), 3))
    mo = cp.asarray(mf.mo_coeff)
    density_alpha, density_beta = spin_densities(mf, mo)
    density_stack = cp.stack(
        (
            pz_symmetric,
            density_open,
            density_alpha,
            density_beta,
        )
    )
    offsets = mol.offset_nr_by_atom()

    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, nao, 1, max_memory=gradient_driver.max_memory):
        ao0 = ao[0]
        fref, kref_alpha, kref_beta = _lda_fref_kref(mf, ao0, mask)
        rho_pz = _eval_rho(
            ni,
            mol,
            ao0,
            pz_symmetric,
            mask,
            'LDA',
            hermi=1,
            with_lapl=False,
        )
        rho_open = _eval_rho(
            ni,
            mol,
            ao0,
            density_open,
            mask,
            'LDA',
            hermi=1,
            with_lapl=False,
        )
        open_potential += _lda_matrix(
            ao0,
            0.5 * weights * fref * rho_pz,
        )
        pair = 0.5 * rho_pz * rho_open
        reference_alpha += _lda_matrix(
            ao0,
            weights * kref_alpha * pair,
        )
        reference_beta += _lda_matrix(
            ao0,
            weights * kref_beta * pair,
        )
        for k, atom in enumerate(atmlst):
            p0, p1 = offsets[atom][2:]
            derivative_batches = _hermitian_density_derivative_batches(
                ao,
                density_stack,
                p0,
                p1,
                'LDA',
            )
            for xyz, derivatives in enumerate(derivative_batches):
                drho_pz, drho_open, drho_alpha, drho_beta = derivatives[:, 0]
                direct[k, xyz] += 0.5 * cp.dot(
                    weights,
                    fref * (drho_pz * rho_open + rho_pz * drho_open)
                    + rho_pz * rho_open * (kref_alpha * drho_alpha + kref_beta * drho_beta),
                )

    q_alpha = cp.zeros((mo.shape[1], mo.shape[1]))
    q_beta = cp.zeros_like(q_alpha)
    q_alpha[:, spaces.open] += mo.conj().T @ (open_potential + open_potential.T) @ spaces.c_open
    _add_reference_q(
        tdobj,
        q_alpha,
        q_beta,
        reference_alpha,
        reference_beta,
    )
    return XCGradientTerms(q_alpha, q_beta, direct)


def lda_nobeta_reference_q(tdobj, p0, max_memory=None):
    """Reference-density correction for the equal-spin ``nobeta`` Fock."""
    mf = tdobj._scf
    mo = cp.asarray(mf.mo_coeff)
    nmo = mo.shape[1]
    q_alpha = cp.zeros((nmo, nmo))
    q_beta = cp.zeros_like(q_alpha)
    if not tdobj.nobeta or isinstance(tdobj._scf, AverageOccupationROKS):
        return q_alpha, q_beta
    if max_memory is None:
        max_memory = tdobj.max_memory
    ni = mf._numint
    mol = mf.mol
    nao = mol.nao_nr()
    density_alpha, density_beta = spin_densities(mf, mo)
    density0 = 0.5 * (density_alpha + density_beta)
    p0 = 0.5 * (cp.asarray(p0) + cp.asarray(p0).T)
    matrix_alpha = cp.zeros((nao, nao))
    matrix_beta = cp.zeros_like(matrix_alpha)
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, nao, 1, max_memory=max_memory):
        ao0 = ao[0]
        rho_p = _eval_rho(
            ni,
            mol,
            ao0,
            p0,
            mask,
            'LDA',
            hermi=1,
            with_lapl=False,
        )
        rho_alpha = _eval_rho(
            ni,
            mol,
            ao0,
            density_alpha,
            mask,
            'LDA',
            hermi=1,
            with_lapl=False,
        )
        rho_beta = _eval_rho(
            ni,
            mol,
            ao0,
            density_beta,
            mask,
            'LDA',
            hermi=1,
            with_lapl=False,
        )
        rho0 = _eval_rho(
            ni,
            mol,
            ao0,
            density0,
            mask,
            'LDA',
            hermi=1,
            with_lapl=False,
        )
        fxc_actual = ni.eval_xc_eff(
            mf.xc,
            cp.stack((rho_alpha, rho_beta)),
            deriv=2,
            xctype='LDA',
            spin=1,
        )[2]
        fxc_equal = ni.eval_xc_eff(
            mf.xc,
            cp.stack((rho0, rho0)),
            deriv=2,
            xctype='LDA',
            spin=1,
        )[2]
        equal_derivative = 0.25 * (
            fxc_equal[0, 0, 0, 0] + fxc_equal[0, 0, 1, 0] + fxc_equal[1, 0, 0, 0] + fxc_equal[1, 0, 1, 0]
        )
        actual_alpha = 0.5 * (fxc_actual[0, 0, 0, 0] + fxc_actual[1, 0, 0, 0])
        actual_beta = 0.5 * (fxc_actual[0, 0, 1, 0] + fxc_actual[1, 0, 1, 0])
        matrix_alpha += _lda_matrix(
            ao0,
            weights * rho_p * (equal_derivative - actual_alpha),
        )
        matrix_beta += _lda_matrix(
            ao0,
            weights * rho_p * (equal_derivative - actual_beta),
        )
    _add_reference_q(
        tdobj,
        q_alpha,
        q_beta,
        matrix_alpha,
        matrix_beta,
    )
    return q_alpha, q_beta


# GGA quadrature


def _gga_fref_kref(mf, rho0):
    fxc, kxc = mf._numint.eval_xc_eff(
        mf.xc,
        cp.stack((rho0, rho0)),
        deriv=3,
        xctype='GGA',
        spin=1,
    )[2:4]
    fref = 0.5 * (fxc[0, :, 0] - fxc[0, :, 1] - fxc[1, :, 0] + fxc[1, :, 1])
    kref_alpha = 0.5 * (kxc[0, :, 0, :, 0] - kxc[0, :, 1, :, 0] - kxc[1, :, 0, :, 0] + kxc[1, :, 1, :, 0])
    kref_beta = 0.5 * (kxc[0, :, 0, :, 1] - kxc[0, :, 1, :, 1] - kxc[1, :, 0, :, 1] + kxc[1, :, 1, :, 1])
    return fref, kref_alpha, kref_beta


def gga_response_terms(gradient_driver, tdobj, channel_data, atmlst=None):
    """GGA ``vref0/vref1`` M matrix and fixed-grid skeleton derivative."""
    mf = tdobj._scf
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)
    (
        _spaces,
        _amplitudes,
        densities,
        blocks,
        terms,
        target_spin,
    ) = channel_data
    pair_labels = tuple(
        label for label in densities if any(term.vref1 and label in (term.target, term.source) for term in terms)
    )
    pair_density_stack = cp.stack([densities[label] for label in pair_labels]) if pair_labels else None
    nao = mol.nao_nr()
    potentials = {label: cp.zeros((nao, nao)) for label in densities}
    reference_alpha = cp.zeros((nao, nao))
    reference_beta = cp.zeros_like(reference_alpha)
    direct = cp.zeros((len(atmlst), 3))
    mo = cp.asarray(mf.mo_coeff)
    density_alpha, density_beta = spin_densities(mf, mo)
    density_labels, density_stack = _response_density_stack(
        densities,
        density_alpha,
        density_beta,
    )
    offsets = mol.offset_nr_by_atom()
    ao_direct = cp.zeros((nao, 3))
    gradient_buf = cp.empty(3 * nao * numint.MIN_BLK_SIZE)
    matrix_buf = cp.empty(3 * nao * nao)
    transpose_buf = cp.empty(
        (
            len(pair_labels),
            numint.MIN_BLK_SIZE,
            nao,
        )
    )
    coefficient_buf = cp.empty(
        (
            4,
            numint.MIN_BLK_SIZE,
            nao,
        )
    )
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, nao, 2, max_memory=gradient_driver.max_memory):
        rho0 = (
            _eval_rho2(
                ni,
                mol,
                ao,
                mo,
                mf.mo_occ,
                mask,
                'GGA',
                with_lapl=False,
            )
            * 0.5
        )
        fref, kref_alpha, kref_beta = _gga_fref_kref(mf, rho0)
        rho = {
            label: _eval_rho(
                ni,
                mol,
                ao,
                density,
                mask,
                'GGA',
                hermi=0,
                with_lapl=False,
            )
            for label, density in densities.items()
        }
        if pair_labels:
            pair_values, contracted_pair_ao = pair_feature_batches(
                ao,
                pair_density_stack,
            )
        else:
            pair_values = ()
            contracted_pair_ao = None
        pairs = dict(zip(pair_labels, pair_values))
        pair_potentials = {label: gga_pair_potential(fref, pairs[label]) for label in pair_labels}
        ordinary_weights = {label: cp.zeros((4, weights.size)) for label in densities}
        special_weights = {label: cp.zeros((4, 4, weights.size)) for label in pair_labels}
        reference_weights_alpha = cp.zeros((4, weights.size))
        reference_weights_beta = cp.zeros_like(reference_weights_alpha)

        for term in terms:
            if term.vref0:
                ordinary_weights[term.target] += term.vref0 * cp.einsum(
                    'xyg,yg->xg',
                    fref,
                    rho[term.source],
                )
                ordinary_weights[term.source] += term.vref0 * cp.einsum(
                    'xyg,xg->yg',
                    fref,
                    rho[term.target],
                )
                pair = term.vref0 * cp.einsum(
                    'xg,yg->xyg',
                    rho[term.target],
                    rho[term.source],
                )
                reference_weights_alpha += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_alpha,
                )
                reference_weights_beta += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_beta,
                )
            if term.vref1:
                special_weights[term.target] += term.vref1 * pair_potentials[term.source]
                special_weights[term.source] += term.vref1 * pair_potentials[term.target]
                pair = term.vref1 * gga_pair_kernel_cross(
                    pairs[term.target],
                    pairs[term.source],
                )
                reference_weights_alpha += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_alpha,
                )
                reference_weights_beta += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_beta,
                )
        for label in potentials:
            add_gga_matrix(
                potentials[label],
                ao,
                ordinary_weights[label] * weights,
            )
        for label in pair_labels:
            potentials[label] += pair_matrix(
                mol,
                ao,
                special_weights[label] * weights,
            )
        reference_alpha += gga_eval_matrix(
            mol,
            ao,
            reference_weights_alpha * weights,
            mask,
        )
        reference_beta += gga_eval_matrix(
            mol,
            ao,
            reference_weights_beta * weights,
            mask,
        )

        feature_buf = cp.empty((4, weights.size))
        direct_weight_stack = cp.asarray(
            [ordinary_weights[label] for label in density_labels] + [reference_weights_alpha, reference_weights_beta]
        )
        ao_upstream = ao.transpose(0, 2, 1)
        for density, feature_weight in zip(density_stack, direct_weight_stack):
            feature_buf[...] = feature_weight * weights
            feature_buf[0] *= 0.5
            derivative = rks_grad._gga_grad_sum_(
                ao_upstream,
                feature_buf,
                buf=gradient_buf,
                out=matrix_buf,
            )
            ao_direct -= cp.einsum(
                'xij,ij->ix',
                derivative,
                density,
            )
            ao_direct -= cp.einsum(
                'xij,ji->ix',
                derivative,
                density,
            )

        if pair_labels:
            special_weight_stack = cp.asarray([special_weights[label] for label in pair_labels])
            coefficient = coefficient_buf[:, : weights.size]
            transpose = transpose_buf[:, : weights.size]
            _contract_gga_pair_ao_rows(
                ao_direct,
                ao,
                pair_density_stack,
                contracted_pair_ao,
                special_weight_stack,
                weights,
                transpose,
                coefficient,
            )

    if atmlst:
        direct = cp.asarray([ao_direct[offsets[atom][2] : offsets[atom][3]].sum(axis=0) for atom in atmlst])

    q_alpha, q_beta = _project_channel_potentials(
        tdobj,
        potentials,
        blocks,
        target_spin=target_spin,
    )
    _add_reference_q(
        tdobj,
        q_alpha,
        q_beta,
        reference_alpha,
        reference_beta,
    )
    return XCGradientTerms(q_alpha, q_beta, direct)


def gga_fockz_terms(gradient_driver, tdobj, spaces, pz, atmlst=None):
    """GGA derivative of ``Pz:Fz`` excluding its explicit Pz projection."""
    mf = tdobj._scf
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)

    opt = ni.gdftopt
    if opt is None:
        ni.build(mol, mf.grids.coords)
        opt = ni.gdftopt
    sorted_mol = opt._sorted_mol
    nao = sorted_mol.nao
    mo = cp.asarray(mf.mo_coeff)
    mo = opt.sort_orbitals(mo, axis=[0])
    c_open = opt.sort_orbitals(spaces.c_open, axis=[0])
    density_open = c_open @ c_open.T
    pz = 0.5 * (cp.asarray(pz) + cp.asarray(pz).T)
    pz = opt.sort_orbitals(pz, axis=[0, 1])
    density_buf = cp.empty(nao * nao)
    shls_slice = (0, sorted_mol.nbas)
    ao_loc = sorted_mol.ao_loc_nr()
    density_alpha, density_beta = spin_densities(mf, mo)
    direct_densities = (density_open, density_alpha, density_beta)
    vmats = cp.zeros((3, 4, nao, nao))
    potentials = vmats[:, 0]
    ao_direct = cp.zeros((nao, 3))
    gradient_buf = cp.empty(3 * nao * numint.MIN_BLK_SIZE)
    matrix_buf = cp.empty(3 * nao * nao)
    ao_deriv = 2

    for ao, mask, weights, _coords in ni.block_loop(
        sorted_mol, mf.grids, nao, ao_deriv, max_memory=gradient_driver.max_memory
    ):
        rho0 = (
            ni.eval_rho2(
                sorted_mol,
                ao,
                mo[mask],
                mf.mo_occ,
                mask,
                'GGA',
                with_lapl=False,
            )
            * 0.5
        )
        fref, kref_alpha, kref_beta = _gga_fref_kref(mf, rho0)
        pz_mask = take_last2d(pz, mask, out=density_buf)
        rho_pz = ni.eval_rho(
            sorted_mol,
            ao,
            pz_mask,
            mask,
            'GGA',
            hermi=1,
            with_lapl=False,
        )
        open_mask = take_last2d(density_open, mask, out=density_buf)
        rho_open = ni.eval_rho(
            sorted_mol,
            ao,
            open_mask,
            mask,
            'GGA',
            hermi=1,
            with_lapl=False,
        )
        pair = 0.5 * cp.einsum('xg,yg->xyg', rho_pz, rho_open)
        feature_weights = (
            0.5 * cp.einsum('xyg,yg->xg', fref, rho_pz),
            cp.einsum('xyg,xyzg->zg', pair, kref_alpha),
            cp.einsum('xyg,xyzg->zg', pair, kref_beta),
        )
        for vmat, feature_weight in zip(vmats, feature_weights):
            weighted = cp.ascontiguousarray(feature_weight * weights)
            tdrks_grad._gga_eval_mat_(
                sorted_mol,
                vmat,
                ao,
                weighted,
                mask,
                shls_slice,
                ao_loc,
            )

        pz_weights = cp.ascontiguousarray(
            0.5
            * cp.einsum(
                'xyg,yg->xg',
                fref,
                rho_open,
            )
            * weights
        )
        pz_weights[0] *= 0.5
        derivative = rks_grad._gga_grad_sum_(
            ao,
            pz_weights,
            buf=gradient_buf,
            out=matrix_buf,
        )
        pz_mask = take_last2d(pz, mask, out=density_buf)
        ao_direct[mask] -= 2.0 * cp.einsum(
            'xij,ij->ix',
            derivative,
            pz_mask,
        )

    for vmat, density in zip(vmats, direct_densities):
        ao_direct -= 2.0 * cp.einsum(
            'xij,ij->ix',
            vmat[1:],
            density,
        )
    direct = _reduce_sorted_ao_to_atoms(
        sorted_mol,
        ao_direct,
        atmlst,
    )

    q_alpha = cp.zeros((mo.shape[1], mo.shape[1]))
    q_beta = cp.zeros_like(q_alpha)
    q_alpha[:, spaces.open] += mo.conj().T @ (potentials[0] + potentials[0].T) @ c_open
    _add_reference_q(tdobj, q_alpha, q_beta, potentials[1], potentials[2], mo=mo)
    return XCGradientTerms(q_alpha, q_beta, direct)


def gga_nobeta_reference_q(tdobj, p0, max_memory=None):
    """Reference-density response of the GGA equal-spin common Fock."""
    mf = tdobj._scf
    mo = cp.asarray(mf.mo_coeff)
    q_alpha = cp.zeros((mo.shape[1], mo.shape[1]))
    q_beta = cp.zeros_like(q_alpha)
    if not tdobj.nobeta or isinstance(tdobj._scf, AverageOccupationROKS):
        return q_alpha, q_beta
    if max_memory is None:
        max_memory = tdobj.max_memory
    ni = mf._numint
    mol = mf.mol
    density_alpha, density_beta = spin_densities(mf, mo)
    density0 = 0.5 * (density_alpha + density_beta)
    p0 = 0.5 * (cp.asarray(p0) + cp.asarray(p0).T)
    matrix_alpha = cp.zeros((mol.nao_nr(), mol.nao_nr()))
    matrix_beta = cp.zeros_like(matrix_alpha)
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, mol.nao_nr(), 2, max_memory=max_memory):
        rho_p = _eval_rho(
            ni,
            mol,
            ao,
            p0,
            mask,
            'GGA',
            hermi=1,
            with_lapl=False,
        )
        rho_alpha = _eval_rho(
            ni,
            mol,
            ao,
            density_alpha,
            mask,
            'GGA',
            hermi=1,
            with_lapl=False,
        )
        rho_beta = _eval_rho(
            ni,
            mol,
            ao,
            density_beta,
            mask,
            'GGA',
            hermi=1,
            with_lapl=False,
        )
        rho_equal = _eval_rho(
            ni,
            mol,
            ao,
            density0,
            mask,
            'GGA',
            hermi=1,
            with_lapl=False,
        )
        fxc_actual = ni.eval_xc_eff(
            mf.xc,
            cp.stack((rho_alpha, rho_beta)),
            deriv=2,
            xctype='GGA',
            spin=1,
        )[2]
        fxc_equal = ni.eval_xc_eff(
            mf.xc,
            cp.stack((rho_equal, rho_equal)),
            deriv=2,
            xctype='GGA',
            spin=1,
        )[2]
        equal = 0.25 * (fxc_equal[0, :, 0] + fxc_equal[0, :, 1] + fxc_equal[1, :, 0] + fxc_equal[1, :, 1])
        actual_alpha = 0.5 * (fxc_actual[0, :, 0] + fxc_actual[1, :, 0])
        actual_beta = 0.5 * (fxc_actual[0, :, 1] + fxc_actual[1, :, 1])
        matrix_alpha += gga_eval_matrix(
            mol,
            ao,
            cp.einsum('xg,xzg->zg', rho_p, equal - actual_alpha) * weights,
            mask,
        )
        matrix_beta += gga_eval_matrix(
            mol,
            ao,
            cp.einsum('xg,xzg->zg', rho_p, equal - actual_beta) * weights,
            mask,
        )
    _add_reference_q(tdobj, q_alpha, q_beta, matrix_alpha, matrix_beta)
    return q_alpha, q_beta


# meta-GGA quadrature


def _mgga_fref_kref(mf, rho0):
    fxc, kxc = mf._numint.eval_xc_eff(
        mf.xc,
        cp.stack((rho0, rho0)),
        deriv=3,
        xctype='MGGA',
        spin=1,
    )[2:4]
    fref = 0.5 * (fxc[0, :, 0] - fxc[0, :, 1] - fxc[1, :, 0] + fxc[1, :, 1])
    kref_alpha = 0.5 * (kxc[0, :, 0, :, 0] - kxc[0, :, 1, :, 0] - kxc[1, :, 0, :, 0] + kxc[1, :, 1, :, 0])
    kref_beta = 0.5 * (kxc[0, :, 0, :, 1] - kxc[0, :, 1, :, 1] - kxc[1, :, 0, :, 1] + kxc[1, :, 1, :, 1])
    return fref, kref_alpha, kref_beta


def mgga_response_terms(gradient_driver, tdobj, channel_data, atmlst=None):
    """MGGA ``vref0/vref1`` M matrix and fixed-grid skeleton derivative."""
    mf = tdobj._scf
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)
    (
        _spaces,
        _amplitudes,
        densities,
        blocks,
        terms,
        target_spin,
    ) = channel_data
    pair_labels = tuple(
        label for label in densities if any(term.vref1 and label in (term.target, term.source) for term in terms)
    )
    pair_density_stack = cp.stack([densities[label] for label in pair_labels]) if pair_labels else None
    nao = mol.nao_nr()
    potentials = {label: cp.zeros((nao, nao)) for label in densities}
    reference_alpha = cp.zeros((nao, nao))
    reference_beta = cp.zeros_like(reference_alpha)
    direct = cp.zeros((len(atmlst), 3))
    mo = cp.asarray(mf.mo_coeff)
    density_alpha, density_beta = spin_densities(mf, mo)
    density_labels, density_stack = _response_density_stack(
        densities,
        density_alpha,
        density_beta,
    )
    offsets = mol.offset_nr_by_atom()
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, nao, 2, max_memory=gradient_driver.max_memory):
        rho0 = (
            _eval_rho2(
                ni,
                mol,
                ao,
                mo,
                mf.mo_occ,
                mask,
                'MGGA',
                with_lapl=False,
            )
            * 0.5
        )
        fref, kref_alpha, kref_beta = _mgga_fref_kref(mf, rho0)
        rho = {
            label: _eval_rho(
                ni,
                mol,
                ao,
                density,
                mask,
                'MGGA',
                hermi=0,
                with_lapl=False,
            )
            for label, density in densities.items()
        }
        if pair_labels:
            pair_values, contracted_pair_ao = pair_feature_batches(
                ao,
                pair_density_stack,
            )
        else:
            pair_values = ()
            contracted_pair_ao = None
        pairs = dict(zip(pair_labels, pair_values))
        pair_potentials = {label: mgga_pair_potential(fref, pairs[label]) for label in pair_labels}
        ordinary_weights = {label: cp.zeros((5, weights.size)) for label in densities}
        special_weights = {label: cp.zeros((4, 4, weights.size)) for label in pair_labels}
        reference_weights_alpha = cp.zeros((5, weights.size))
        reference_weights_beta = cp.zeros_like(reference_weights_alpha)

        for term in terms:
            if term.vref0:
                ordinary_weights[term.target] += term.vref0 * cp.einsum(
                    'xyg,yg->xg',
                    fref,
                    rho[term.source],
                )
                ordinary_weights[term.source] += term.vref0 * cp.einsum(
                    'xyg,xg->yg',
                    fref,
                    rho[term.target],
                )
                pair = term.vref0 * cp.einsum(
                    'xg,yg->xyg',
                    rho[term.target],
                    rho[term.source],
                )
                reference_weights_alpha += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_alpha,
                )
                reference_weights_beta += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_beta,
                )
            if term.vref1:
                special_weights[term.target] += term.vref1 * pair_potentials[term.source]
                special_weights[term.source] += term.vref1 * pair_potentials[term.target]
                pair = term.vref1 * mgga_pair_kernel_cross(
                    pairs[term.target],
                    pairs[term.source],
                )
                reference_weights_alpha += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_alpha,
                )
                reference_weights_beta += cp.einsum(
                    'xyg,xyzg->zg',
                    pair,
                    kref_beta,
                )
        ordinary_weight_stack = cp.asarray([ordinary_weights[label] for label in density_labels])
        special_weight_stack = cp.asarray([special_weights[label] for label in pair_labels])

        for label in potentials:
            add_mgga_matrix(
                mol,
                potentials[label],
                ao,
                ordinary_weights[label] * weights,
                mask,
            )
        for label in pair_labels:
            potentials[label] += pair_matrix(
                mol,
                ao,
                special_weights[label] * weights,
            )
        reference_alpha += mgga_eval_matrix(
            mol,
            ao,
            reference_weights_alpha * weights,
            mask,
        )
        reference_beta += mgga_eval_matrix(
            mol,
            ao,
            reference_weights_beta * weights,
            mask,
        )

        for k, atom in enumerate(atmlst):
            p0, p1 = offsets[atom][2:]
            for xyz in range(3):
                drho, drho_alpha, drho_beta, ao_delta = _response_density_derivatives(
                    ao,
                    density_stack,
                    density_labels,
                    p0,
                    p1,
                    xyz,
                    'MGGA',
                )
                drho_stack = cp.asarray([drho[label] for label in density_labels])
                value = cp.einsum(
                    'nfg,nfg,g->',
                    ordinary_weight_stack,
                    drho_stack,
                    weights,
                )
                value += cp.einsum(
                    'fg,fg,g->',
                    reference_weights_alpha,
                    drho_alpha,
                    weights,
                )
                value += cp.einsum(
                    'fg,fg,g->',
                    reference_weights_beta,
                    drho_beta,
                    weights,
                )
                if pair_labels:
                    value += contract_pair_feature_derivatives(
                        ao,
                        pair_density_stack,
                        ao_delta,
                        contracted_pair_ao,
                        p0,
                        p1,
                        special_weight_stack,
                        weights,
                    )
                direct[k, xyz] += value

    q_alpha, q_beta = _project_channel_potentials(
        tdobj,
        potentials,
        blocks,
        target_spin=target_spin,
    )
    _add_reference_q(
        tdobj,
        q_alpha,
        q_beta,
        reference_alpha,
        reference_beta,
    )
    return XCGradientTerms(q_alpha, q_beta, direct)


def mgga_fockz_terms(gradient_driver, tdobj, spaces, pz, atmlst=None):
    """MGGA derivative of ``Pz:Fz`` excluding its explicit Pz projection."""
    mf = tdobj._scf
    mol = mf.mol
    ni = mf._numint
    if atmlst is None:
        atmlst = range(mol.natm)
    atmlst = tuple(atmlst)
    density_open = spaces.c_open @ spaces.c_open.T
    pz = 0.5 * (cp.asarray(pz) + cp.asarray(pz).T)
    nao = mol.nao_nr()
    open_potential = cp.zeros((nao, nao))
    reference_alpha = cp.zeros((nao, nao))
    reference_beta = cp.zeros_like(reference_alpha)
    direct = cp.zeros((len(atmlst), 3))
    mo = cp.asarray(mf.mo_coeff)
    density_alpha, density_beta = spin_densities(mf, mo)
    density_stack = cp.stack(
        (
            pz,
            density_open,
            density_alpha,
            density_beta,
        )
    )
    offsets = mol.offset_nr_by_atom()
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, nao, 2, max_memory=gradient_driver.max_memory):
        rho0 = (
            _eval_rho2(
                ni,
                mol,
                ao,
                mo,
                mf.mo_occ,
                mask,
                'MGGA',
                with_lapl=False,
            )
            * 0.5
        )
        fref, kref_alpha, kref_beta = _mgga_fref_kref(mf, rho0)
        rho_pz = _eval_rho(
            ni,
            mol,
            ao,
            pz,
            mask,
            'MGGA',
            hermi=1,
            with_lapl=False,
        )
        rho_open = _eval_rho(
            ni,
            mol,
            ao,
            density_open,
            mask,
            'MGGA',
            hermi=1,
            with_lapl=False,
        )
        add_mgga_matrix(
            mol,
            open_potential,
            ao,
            0.5 * cp.einsum('xyg,yg->xg', fref, rho_pz) * weights,
            mask,
        )
        pair = 0.5 * cp.einsum('xg,yg->xyg', rho_pz, rho_open)
        reference_alpha += mgga_eval_matrix(
            mol,
            ao,
            cp.einsum('xyg,xyzg->zg', pair, kref_alpha) * weights,
            mask,
        )
        reference_beta += mgga_eval_matrix(
            mol,
            ao,
            cp.einsum('xyg,xyzg->zg', pair, kref_beta) * weights,
            mask,
        )
        for k, atom in enumerate(atmlst):
            p0, p1 = offsets[atom][2:]
            derivative_batches = _hermitian_density_derivative_batches(
                ao,
                density_stack,
                p0,
                p1,
                'MGGA',
            )
            for xyz, derivatives in enumerate(derivative_batches):
                drho_pz, drho_open, drho_alpha, drho_beta = derivatives
                direct[k, xyz] += 0.5 * cp.einsum(
                    'xg,xyg,yg,g->',
                    drho_pz,
                    fref,
                    rho_open,
                    weights,
                )
                direct[k, xyz] += 0.5 * cp.einsum(
                    'xg,xyg,yg,g->',
                    rho_pz,
                    fref,
                    drho_open,
                    weights,
                )
                direct[k, xyz] += cp.einsum(
                    'xyg,xyzg,zg,g->',
                    pair,
                    kref_alpha,
                    drho_alpha,
                    weights,
                )
                direct[k, xyz] += cp.einsum(
                    'xyg,xyzg,zg,g->',
                    pair,
                    kref_beta,
                    drho_beta,
                    weights,
                )

    q_alpha = cp.zeros((mo.shape[1], mo.shape[1]))
    q_beta = cp.zeros_like(q_alpha)
    q_alpha[:, spaces.open] += mo.conj().T @ (open_potential + open_potential.T) @ spaces.c_open
    _add_reference_q(
        tdobj,
        q_alpha,
        q_beta,
        reference_alpha,
        reference_beta,
    )
    return XCGradientTerms(q_alpha, q_beta, direct)


def mgga_nobeta_reference_q(tdobj, p0, max_memory=None):
    """Reference-density response of the MGGA equal-spin common Fock."""
    mf = tdobj._scf
    mo = cp.asarray(mf.mo_coeff)
    q_alpha = cp.zeros((mo.shape[1], mo.shape[1]))
    q_beta = cp.zeros_like(q_alpha)
    if not tdobj.nobeta or isinstance(tdobj._scf, AverageOccupationROKS):
        return q_alpha, q_beta
    if max_memory is None:
        max_memory = tdobj.max_memory
    ni = mf._numint
    mol = mf.mol
    density_alpha, density_beta = spin_densities(mf, mo)
    density0 = 0.5 * (density_alpha + density_beta)
    p0 = 0.5 * (cp.asarray(p0) + cp.asarray(p0).T)
    matrix_alpha = cp.zeros((mol.nao_nr(), mol.nao_nr()))
    matrix_beta = cp.zeros_like(matrix_alpha)
    for ao, mask, weights, _coords in _block_loop(ni, mol, mf.grids, mol.nao_nr(), 2, max_memory=max_memory):
        rho_p = _eval_rho(
            ni,
            mol,
            ao,
            p0,
            mask,
            'MGGA',
            hermi=1,
            with_lapl=False,
        )
        rho_alpha = _eval_rho(
            ni,
            mol,
            ao,
            density_alpha,
            mask,
            'MGGA',
            hermi=1,
            with_lapl=False,
        )
        rho_beta = _eval_rho(
            ni,
            mol,
            ao,
            density_beta,
            mask,
            'MGGA',
            hermi=1,
            with_lapl=False,
        )
        rho_equal = _eval_rho(
            ni,
            mol,
            ao,
            density0,
            mask,
            'MGGA',
            hermi=1,
            with_lapl=False,
        )
        fxc_actual = ni.eval_xc_eff(
            mf.xc,
            cp.stack((rho_alpha, rho_beta)),
            deriv=2,
            xctype='MGGA',
            spin=1,
        )[2]
        fxc_equal = ni.eval_xc_eff(
            mf.xc,
            cp.stack((rho_equal, rho_equal)),
            deriv=2,
            xctype='MGGA',
            spin=1,
        )[2]
        equal = 0.25 * (fxc_equal[0, :, 0] + fxc_equal[0, :, 1] + fxc_equal[1, :, 0] + fxc_equal[1, :, 1])
        actual_alpha = 0.5 * (fxc_actual[0, :, 0] + fxc_actual[1, :, 0])
        actual_beta = 0.5 * (fxc_actual[0, :, 1] + fxc_actual[1, :, 1])
        matrix_alpha += mgga_eval_matrix(
            mol,
            ao,
            cp.einsum('xg,xzg->zg', rho_p, equal - actual_alpha) * weights,
            mask,
        )
        matrix_beta += mgga_eval_matrix(
            mol,
            ao,
            cp.einsum('xg,xzg->zg', rho_p, equal - actual_beta) * weights,
            mask,
        )
    _add_reference_q(tdobj, q_alpha, q_beta, matrix_alpha, matrix_beta)
    return q_alpha, q_beta
