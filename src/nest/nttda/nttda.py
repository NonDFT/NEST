#!/usr/bin/env python
# Copyright 2014-2024 The PySCF Developers. All Rights Reserved.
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
#
# Noncollinear-Tensor TDA
#
# Author: Tai Wang <wtpeter@pku.edu.cn>
#

import numpy as np
from pyscf import lib
from pyscf import dft
from pyscf.lib import logger
from pyscf.scf import hf_symm
from pyscf.tdscf.uhf import TDBase
from pyscf.dft.gen_grid import NBINS
from pyscf import __config__
from pyscf.dft.numint import _scale_ao_sparse, _dot_ao_ao_sparse, _dot_ao_dm_sparse, _contract_rho_sparse
from nest._lr_eig import eigh as lr_eigh
from pyscf import symm
from pyscf.data import nist

MO_BASE = getattr(__config__, 'MO_BASE', 1)
MO_GRID_FXC1 = True


def _fxc1_gga_mo_wv(fxc, t, i):
    nvec = t.shape[0]
    ngrids = t.shape[-1]
    wv = np.empty((nvec, 4, ngrids))
    t00 = t[:, 0, 0]
    if i == 0:
        wv[:, 0] = lib.einsum('ijg,xijg->xg', fxc[:4, :4], t)
        wv[:, 1:4] = fxc[0, 1:4][None] * t00[:, None]
        wv[:, 1:4] += lib.einsum('ijg,xig->xjg', fxc[1:4, 1:4], t[:, 1:4, 0])
    else:
        wv[:, 0] = fxc[i, 0][None] * t00
        wv[:, 0] += lib.einsum('jg,xjg->xg', fxc[i, 1:4], t[:, 0, 1:4])
        wv[:, 1:4] = fxc[i, 1:4][None] * t00[:, None]
    return wv

def _fxc1_mgga_mo_wv(fxc, t, i):
    nvec = t.shape[0]
    ngrids = t.shape[-1]
    wv = np.empty((nvec, 4, ngrids))
    t00 = t[:, 0, 0]
    if i == 0:
        wv[:, 0] = lib.einsum('ijg,xijg->xg', fxc[:4, :4], t)
        wv[:, 1:4] = fxc[0, 1:4][None] * t00[:, None]
        wv[:, 1:4] += lib.einsum('ijg,xig->xjg', fxc[1:4, 1:4], t[:, 1:4, 0])
        wv[:, 1:4] += 0.5 * fxc[0, 4][None, None] * t[:, 0, 1:4]
        wv[:, 1:4] += 0.5 * lib.einsum('ig,xijg->xjg', fxc[1:4, 4], t[:, 1:4, 1:4])
    else:
        wv[:, 0] = fxc[i, 0][None] * t00
        wv[:, 0] += lib.einsum('jg,xjg->xg', fxc[i, 1:4], t[:, 0, 1:4])
        wv[:, 0] += 0.5 * fxc[4, 0][None] * t[:, i, 0]
        wv[:, 0] += 0.5 * lib.einsum('jg,xjg->xg', fxc[4, 1:4], t[:, i, 1:4])
        wv[:, 1:4] = fxc[i, 1:4][None] * t00[:, None]
        wv[:, 1:4] += 0.5 * fxc[i, 4][None, None] * t[:, 0, 1:4]
        wv[:, 1:4] += 0.5 * fxc[4, 1:4][None] * t[:, i, 0][:, None]
        wv[:, 1:4] += 0.25 * fxc[4, 4][None, None] * t[:, i, 1:4]
    return wv

def _fxc1_mo_make_t(x, left_mo, right_mo):
    '''Build T[x,i,j,g] = L[j,g,a] X[x,a,b] R[i,g,b].

    ``left_mo`` and ``right_mo`` contain AO values and first derivatives
    projected to the two MO spaces.  The transpose of X lets the inner dot use
    BLAS over the right-index dimension.
    '''
    nvec = x.shape[0]
    ngrids = left_mo.shape[1]
    t = np.empty((nvec, 4, 4, ngrids))
    for num in range(nvec):
        xt = np.asarray(x[num].T, order='C')
        for i in range(4):
            tmp = lib.dot(right_mo[i], xt)
            for j in range(4):
                t[num, i, j] = lib.einsum('go,go->g', tmp, left_mo[j])
    return t

def _fxc1_mo_accumulate(out, left_mo, right_mo, wv, coef):
    '''Accumulate coef * L[j].T @ diag(wv[x,i,j]) @ R[i] to a MO block.'''
    if coef == 0:
        return
    nvec = out.shape[0]
    for num in range(nvec):
        for i in range(4):
            ri = right_mo[i]
            for j in range(4):
                weighted_left = left_mo[j] * wv[num, i, j, :, None]
                out[num] += coef * lib.dot(weighted_left.T, ri)

def _nr_rks_fxc1_mo(ni, mol, grids, mo_blocks, in_blocks, out_blocks,
                    terms, fxc, xctype, max_memory=2000):
    '''Contract the fxc1 kernel directly in selected MO spaces.

    ``in_blocks`` maps an input name to (X, left_mo_key, right_mo_key).
    ``out_blocks`` maps an output name to its projection MO spaces.
    ``terms`` is the existing NTTDA linear combination as
    (input_name, output_name, coefficient).  The function returns MO-basis
    contributions only; the AO vref0 and hybrid JK paths stay outside.
    '''
    if xctype == 'GGA':
        fill_wv = _fxc1_gga_mo_wv
    elif xctype == 'MGGA':
        fill_wv = _fxc1_mgga_mo_wv
    else:
        raise ValueError(f'MO-grid fxc1 only supports GGA/MGGA, got {xctype}')

    nao = mol.nao_nr()
    nvec = next(iter(in_blocks.values()))[0].shape[0]
    out = {
        name: np.zeros((nvec, mo_blocks[left_key].shape[1],
                        mo_blocks[right_key].shape[1]))
        for name, (left_key, right_key) in out_blocks.items()
    }
    needed_mos = set()
    for x, left_key, right_key in in_blocks.values():
        needed_mos.add(left_key)
        needed_mos.add(right_key)
    for left_key, right_key in out_blocks.values():
        needed_mos.add(left_key)
        needed_mos.add(right_key)

    terms_by_input = {}
    for in_name, out_name, coef in terms:
        terms_by_input.setdefault(in_name, []).append((out_name, coef))

    p1 = 0
    for ao, mask, weight, coords in ni.block_loop(mol, grids, nao, 1, max_memory=max_memory):
        p0, p1 = p1, p1 + weight.size
        ngrids = weight.size
        _fxc = fxc[:, :, p0:p1] * weight

        mo_cache = {}
        for key in needed_mos:
            coeff = mo_blocks[key]
            mo = np.empty((4, ngrids, coeff.shape[1]))
            for i in range(4):
                mo[i] = lib.dot(ao[i], coeff)
            mo_cache[key] = mo

        for in_name, (x, left_key, right_key) in in_blocks.items():
            input_terms = terms_by_input.get(in_name)
            if not input_terms:
                continue
            t = _fxc1_mo_make_t(x, mo_cache[left_key], mo_cache[right_key])
            wv = np.empty((nvec, 4, 4, ngrids))
            for i in range(4):
                wv[:, i] = fill_wv(_fxc, t, i)
            for out_name, coef in input_terms:
                out_left_key, out_right_key = out_blocks[out_name]
                _fxc1_mo_accumulate(out[out_name], mo_cache[out_left_key],
                                    mo_cache[out_right_key], wv, coef)
    return out

def nr_rks_fxc1_gga(ni, mol, grids, xc_code, dms, fxc, max_memory=2000):
    nset = dms.shape[0]
    vmat = np.zeros_like(dms)

    nao = mol.nao_nr()
    ao_loc = mol.ao_loc_nr()
    cutoff = grids.cutoff * 1e2
    nbins = NBINS * 2 - int(NBINS * np.log(cutoff) / np.log(grids.cutoff))
    pair_mask = mol.get_overlap_cond() < -np.log(ni.cutoff)

    aow = None
    p1 = 0
    for ao, mask, weight, coords in ni.block_loop(mol, grids, nao, 1, max_memory=max_memory):
        p0, p1 = p1, p1 + weight.size
        _fxc = fxc[:, :, p0:p1] * weight
        for num in range(nset):
            dm = dms[num]
            dm = np.asarray(dms[num], order='C')
            ngrids = ao.shape[1]

            c0 = _dot_ao_dm_sparse(ao[0], dm, nbins, mask, pair_mask, ao_loc)
            rho0 = _contract_rho_sparse(ao[0], c0, mask, ao_loc)
            R_grad = np.empty((3, ngrids))
            for j in range(1, 4):
                R_grad[j - 1] = _contract_rho_sparse(ao[j], c0, mask, ao_loc)
            c_grad = []
            for i in range(1, 4):
                c_grad.append(_dot_ao_dm_sparse(ao[i], dm, nbins, mask, pair_mask, ao_loc))
            L_grad = np.empty((3, ngrids))
            for i in range(1, 4):
                L_grad[i - 1] = _contract_rho_sparse(ao[0], c_grad[i - 1], mask, ao_loc)
            tau = np.empty((3, 3, ngrids))
            for i in range(1, 4):
                for j in range(1, 4):
                    tau[i - 1, j - 1] = _contract_rho_sparse(ao[j], c_grad[i - 1], mask, ao_loc)

            U = np.zeros((4, 4, weight.size))
            U[0, 0] = _fxc[0, 0] * rho0
            U[0, 0] += lib.einsum('ig,ig->g', _fxc[1:4, 0], L_grad)  # sum_i f_{i0} L_i
            U[0, 0] += lib.einsum('jg,jg->g', _fxc[0, 1:4], R_grad)  # sum_j f_{0j} R_j
            U[0, 0] += lib.einsum('ijg,ijg->g', _fxc[1:4, 1:4], tau)
            U[1:4, 0] += _fxc[1:4, 0] * rho0
            U[1:4, 0] += lib.einsum('ijg,jg->ig', _fxc[1:4, 1:4], R_grad)
            U[0, 1:4] += _fxc[0, 1:4] * rho0
            U[0, 1:4] += lib.einsum('ijg,ig->jg', _fxc[1:4, 1:4], L_grad)
            U[1:4, 1:4] += _fxc[1:4, 1:4] * rho0

            for i in range(4):
                wv_i = np.asarray(U[i, :, :], order='C')
                aow = _scale_ao_sparse(ao, wv_i, mask, ao_loc)
                v_chunk = _dot_ao_ao_sparse(ao[i], aow, None, nbins, mask, pair_mask, ao_loc, hermi=0, out=None)
                vmat[num] += v_chunk
    return vmat


def nr_rks_fxc1_mgga(ni, mol, grids, xc_code, dms, fxc, max_memory=2000):
    nset = dms.shape[0]
    vmat = np.zeros_like(dms)

    nao = mol.nao_nr()
    ao_loc = mol.ao_loc_nr()
    cutoff = grids.cutoff * 1e2

    nbins = NBINS * 2 - int(NBINS * np.log(cutoff) / np.log(grids.cutoff))
    pair_mask = mol.get_overlap_cond() < -np.log(ni.cutoff)

    aow = None
    p1 = 0
    for ao, mask, weight, coords in ni.block_loop(mol, grids, nao, 1, max_memory=max_memory):
        p0, p1 = p1, p1 + weight.size
        _fxc = fxc[:, :, p0:p1] * weight
        for num in range(nset):
            dm = np.asarray(dms[num], order='C')
            ngrids = ao.shape[1]
            c0 = _dot_ao_dm_sparse(ao[0], dm, nbins, mask, pair_mask, ao_loc)
            rho0 = _contract_rho_sparse(ao[0], c0, mask, ao_loc)
            R_grad = np.empty((3, ngrids))
            for j in range(1, 4):
                R_grad[j - 1] = _contract_rho_sparse(ao[j], c0, mask, ao_loc)
            c_grad = []
            for i in range(1, 4):
                c_grad.append(_dot_ao_dm_sparse(ao[i], dm, nbins, mask, pair_mask, ao_loc))
            L_grad = np.empty((3, ngrids))
            for i in range(1, 4):
                L_grad[i - 1] = _contract_rho_sparse(ao[0], c_grad[i - 1], mask, ao_loc)
            tau = np.empty((3, 3, ngrids))
            for i in range(1, 4):
                for j in range(1, 4):
                    tau[i - 1, j - 1] = _contract_rho_sparse(ao[j], c_grad[i - 1], mask, ao_loc)

            U = np.zeros((4, 4, weight.size))
            U[0, 0] = _fxc[0, 0] * rho0
            U[0, 0] += lib.einsum('ig,ig->g', _fxc[1:4, 0], L_grad)
            U[0, 0] += lib.einsum('jg,jg->g', _fxc[0, 1:4], R_grad)
            U[0, 0] += lib.einsum('ijg,ijg->g', _fxc[1:4, 1:4], tau)
            U[1:4, 0] = _fxc[1:4, 0] * rho0
            U[1:4, 0] += lib.einsum('ijg,jg->ig', _fxc[1:4, 1:4], R_grad)
            U[1:4, 0] += 0.5 * _fxc[4, 0].reshape(1, -1) * L_grad
            U[1:4, 0] += 0.5 * lib.einsum('jg,ijg->ig', _fxc[4, 1:4], tau)
            U[0, 1:4] = _fxc[0, 1:4] * rho0
            U[0, 1:4] += lib.einsum('ijg,ig->jg', _fxc[1:4, 1:4], L_grad)
            U[0, 1:4] += 0.5 * _fxc[0, 4].reshape(1, -1) * R_grad
            U[0, 1:4] += 0.5 * lib.einsum('ig,ijg->jg', _fxc[1:4, 4], tau)
            U[1:4, 1:4] = _fxc[1:4, 1:4] * rho0
            U[1:4, 1:4] += 0.5 * lib.einsum('ig,jg->ijg', _fxc[1:4, 4], R_grad)
            U[1:4, 1:4] += 0.5 * lib.einsum('jg,ig->ijg', _fxc[4, 1:4], L_grad)
            U[1:4, 1:4] += 0.25 * _fxc[4, 4].reshape(1, 1, -1) * tau

            for i in range(4):
                wv_i = np.asarray(U[i, :, :], order='C')
                aow = _scale_ao_sparse(ao, wv_i, mask, ao_loc)
                v_chunk = _dot_ao_ao_sparse(ao[i], aow, None, nbins, mask, pair_mask, ao_loc, hermi=0, out=None)
                vmat[num] += v_chunk

    return vmat


def gen_rohf_response_sfu(mf, mo_coeff=None, mo_occ=None, hermi=0, max_memory=None, log=None):
    '''
    response function for Sf=Si+1 with K^SF_0 = kernel
    '''
    if mo_coeff is None:
        mo_coeff = mf.mo_coeff
    if mo_occ is None:
        mo_occ = mf.mo_occ

    mol = mf.mol
    if log is None:
        log = logger.new_logger(mf)

    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    xctype = ni._xc_type(mf.xc)
    if xctype != 'HF':
        fxc_d0 = ni.cache_xc_kernel(mol, mf.grids, mf.xc, mo_coeff, mo_occ, 1)[2]
        fxc_ref = 0.5 * (fxc_d0[0, :, 0] - fxc_d0[0, :, 1] - fxc_d0[1, :, 0] + fxc_d0[1, :, 1])

    if max_memory is None:
        mem_now = lib.current_memory()[0]
        max_memory = max(2000, mf.max_memory*.8-mem_now)

    if mf.do_nlc():
        logger.warn(mf, "NLC contribution in gen_response is NOT included")

    def vind(dms_cv):
        if xctype != 'HF':
            time_xc = (logger.process_clock(), logger.perf_counter())
            v1ao_cv = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dms_cv, 0, hermi,
                                    None, None, fxc_ref, max_memory=max_memory)
            time_xc = log.timer('NTTDA response_sfu kernel xc response_cv', *time_xc)
        else:
            v1ao_cv = np.zeros_like(dms_cv)

        if hybrid:
            time_jk = (logger.process_clock(), logger.perf_counter())
            vk = mf.get_k(mol, dms_cv, hermi) * hyb
            if omega != 0:
                vk += mf.get_k(mol, dms_cv, hermi, omega=omega) * (alpha - hyb)
            v1ao_cv -= vk
            log.timer('NTTDA response_sfu kernel get_k total', *time_jk)
        return v1ao_cv

    orbos = mo_coeff[:, np.where(mo_occ == 1)[0]]
    dmoo = orbos @ orbos.T
    if xctype != 'HF':
        delta = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dmoo, 0, 1, None, None, fxc_ref, max_memory=max_memory)
    else:
        delta = np.zeros_like(dmoo)
    if hybrid:
        delta -= mf.get_k(mol, dmoo, 1) * hyb
        if omega != 0:
            delta -= mf.get_k(mol, dmoo, 1, omega=omega) * (alpha - hyb)
    return vind, 0.5 * delta

def gen_rohf_response_sc(mf, mo_coeff=None, mo_occ=None, hermi=0, max_memory=None,
                         log=None, fxc_ref=None, skip_xc_vref1=False):
    '''
    response function for Sf=Si
    '''
    if mo_coeff is None:
        mo_coeff = mf.mo_coeff
    if mo_occ is None:
        mo_occ = mf.mo_occ

    mol = mf.mol
    if log is None:
        log = logger.new_logger(mf)

    s = (mol.nelec[0] - mol.nelec[1]) * 0.5

    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    xctype = ni._xc_type(mf.xc)
    if xctype != 'HF' and fxc_ref is None:
        fxc_d0 = ni.cache_xc_kernel(mol, mf.grids, mf.xc, mo_coeff, mo_occ, 1)[2]
        fxc_ref = 0.5 * (fxc_d0[0, :, 0] - fxc_d0[0, :, 1] - fxc_d0[1, :, 0] + fxc_d0[1, :, 1])

    if max_memory is None:
        mem_now = lib.current_memory()[0]
        max_memory = max(2000, mf.max_memory*.8-mem_now)

    if mf.do_nlc():
        logger.warn(mf, "NLC contribution in gen_response is NOT included")

    def vind(dms_co, dms_cv, dms_ov, dms_cv0):
        n_co = len(dms_co)
        n_cv = len(dms_cv)
        n_ov = len(dms_ov)
        idx1 = n_co
        idx2 = idx1 + n_cv
        idx3 = idx2 + n_ov

        v1ao_co = np.zeros_like(dms_co)
        v1ao_cv = np.zeros_like(dms_cv)
        v1ao_ov = np.zeros_like(dms_ov)
        v1ao_cv0 = np.zeros_like(dms_cv0)

        dms0 = np.concatenate((dms_co, dms_cv, dms_ov, dms_cv0), axis=0)
        dms1 = np.concatenate((dms_co, dms_ov, dms_cv0), axis=0)

        # kernel part
        if xctype != 'HF':
            time_xc = (logger.process_clock(), logger.perf_counter())
            vref0 = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dms0, 0, hermi,
                                  None, None, fxc_ref, max_memory=max_memory)
            time_xc = log.timer('NTTDA response_sc kernel vref0', *time_xc)
            if skip_xc_vref1 and xctype in ('GGA', 'MGGA'):
                vref1 = np.zeros_like(dms1)
            elif xctype == 'LDA':
                vref1 = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dms1, 0, hermi,
                                      None, None, fxc_ref, max_memory=max_memory)
            elif xctype =='GGA':
                vref1 = nr_rks_fxc1_gga(ni, mol, mf.grids, mf.xc, dms1, fxc_ref, max_memory=max_memory)
            elif xctype == 'MGGA':
                vref1 = nr_rks_fxc1_mgga(ni, mol, mf.grids, mf.xc, dms1, fxc_ref, max_memory=max_memory)
            log.timer('NTTDA response_sc kernel vref1', *time_xc)
        else:
            vref0 = np.zeros_like(dms0)
            vref1 = np.zeros_like(dms1)

        if hybrid:
            time_jk = (logger.process_clock(), logger.perf_counter())
            vk = mf.get_k(mol, dms0, hermi) * hyb
            vj = mf.get_j(mol, dms1, hermi) * hyb
            if omega != 0:
                vk += mf.get_k(mol, dms0, hermi, omega=omega) * (alpha - hyb)
                vj += mf.get_j(mol, dms1, hermi, omega=omega) * (alpha - hyb)
            vref0 -= vk
            vref1 -= vj
            log.timer('NTTDA response_sc kernel get_j/get_k total', *time_jk)

        vref0_co = vref0[:idx1]
        vref0_cv = vref0[idx1:idx2]
        vref0_ov = vref0[idx2:idx3]
        vref0_cv0 = vref0[idx3:]
        vref1_co = vref1[:idx1]
        vref1_ov = vref1[idx1:idx1+n_ov]
        vref1_cv0 = vref1[idx1+n_ov:]

        v1ao_co += vref0_co - vref1_co + np.sqrt((s + 1) / 2 / s) * vref0_cv + vref1_ov
        v1ao_cv += np.sqrt((s + 1) / 2 / s) * vref0_co + vref0_cv + np.sqrt((s + 1) / 2 / s) * vref0_ov
        v1ao_ov += vref1_co + np.sqrt((s + 1) / 2 / s) * vref0_cv - vref1_ov + vref0_ov
        v1ao_co += np.sqrt(0.5) * vref0_cv0 - np.sqrt(2.0) * vref1_cv0
        v1ao_ov += -np.sqrt(0.5) * vref0_cv0 + np.sqrt(2.0) * vref1_cv0
        v1ao_cv0 += np.sqrt(0.5) * vref0_co - np.sqrt(2.0) * vref1_co
        v1ao_cv0 += -np.sqrt(0.5) * vref0_ov + np.sqrt(2.0) * vref1_ov
        v1ao_cv0 += vref0_cv0 - 2.0 * vref1_cv0
        return v1ao_co, v1ao_cv, v1ao_ov, v1ao_cv0

    orbos = mo_coeff[:, np.where(mo_occ == 1)[0]]
    dmoo = orbos @ orbos.T
    if xctype != 'HF':
        delta = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dmoo, 0, 1, None, None, fxc_ref, max_memory=max_memory)
    else:
        delta = np.zeros_like(dmoo)
    if hybrid:
        delta -= mf.get_k(mol, dmoo, 1) * hyb
        if omega != 0:
            delta -= mf.get_k(mol, dmoo, 1, omega=omega) * (alpha - hyb)
    return vind, 0.5 * delta

def gen_rohf_response_sfd(mf, mo_coeff=None, mo_occ=None, hermi=0, max_memory=None,
                          log=None, fxc_ref=None, skip_xc_vref1=False):
    '''
    response function for Sf=Si-1
    '''
    if mo_coeff is None:
        mo_coeff = mf.mo_coeff
    if mo_occ is None:
        mo_occ = mf.mo_occ

    mol = mf.mol
    if log is None:
        log = logger.new_logger(mf)

    s = (mol.nelec[0] - mol.nelec[1]) * 0.5

    ni = mf._numint
    ni.libxc.test_deriv_order(mf.xc, 2, raise_error=True)
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    hybrid = ni.libxc.is_hybrid_xc(mf.xc)
    xctype = ni._xc_type(mf.xc)

    if xctype != 'HF' and fxc_ref is None:
        fxc_d0 = ni.cache_xc_kernel(mol, mf.grids, mf.xc, mo_coeff, mo_occ, 1)[2]
        fxc_ref = 0.5 * (fxc_d0[0, :, 0] - fxc_d0[0, :, 1] - fxc_d0[1, :, 0] + fxc_d0[1, :, 1])

    if max_memory is None:
        mem_now = lib.current_memory()[0]
        max_memory = max(2000, mf.max_memory*.8-mem_now)

    if mf.do_nlc():
        logger.warn(mf, "NLC contribution in gen_response is NOT included")

    def vind(dms_co, dms_cv, dms_oo, dms_ov):
        n_co = len(dms_co)
        n_cv = len(dms_cv)
        n_oo = len(dms_oo)
        idx1 = n_co
        idx2 = n_co + n_cv
        idx3 = n_co + n_cv + n_oo

        v1ao_co = np.zeros_like(dms_co)
        v1ao_cv = np.zeros_like(dms_cv)
        v1ao_oo = np.zeros_like(dms_oo)
        v1ao_ov = np.zeros_like(dms_ov)

        dms0 = np.concatenate((dms_co, dms_cv, dms_oo, dms_ov), axis=0)
        dms1 = np.concatenate((dms_co, dms_ov), axis=0)

        if xctype != 'HF':
            time_xc = (logger.process_clock(), logger.perf_counter())
            vref0 = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dms0, 0, hermi,
                                  None, None, fxc_ref, max_memory=max_memory)
            time_xc = log.timer('NTTDA response_sf vref0', *time_xc)
            if skip_xc_vref1 and xctype in ('GGA', 'MGGA'):
                vref1 = np.zeros_like(dms1)
            elif xctype == 'LDA':
                vref1 = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dms1, 0, hermi,
                                      None, None, fxc_ref, max_memory=max_memory)
            elif xctype =='GGA':
                vref1 = nr_rks_fxc1_gga(ni, mol, mf.grids, mf.xc, dms1, fxc_ref, max_memory=max_memory)
            elif xctype == 'MGGA':
                vref1 = nr_rks_fxc1_mgga(ni, mol, mf.grids, mf.xc, dms1, fxc_ref, max_memory=max_memory)
            log.timer('NTTDA response_sf vref1', *time_xc)
        else:
            vref0 = np.zeros_like(dms0)
            vref1 = np.zeros_like(dms1)

        # HF part
        if hybrid:
            time_jk = (logger.process_clock(), logger.perf_counter())
            vk = mf.get_k(mol, dms0, hermi) * hyb
            vj = mf.get_j(mol, dms1, hermi) * hyb
            if omega != 0:
                vk += mf.get_k(mol, dms0, hermi, omega=omega) * (alpha - hyb)
                vj += mf.get_j(mol, dms1, hermi, omega=omega) * (alpha - hyb)
            vref0 -= vk
            vref1 -= vj
            log.timer('NTTDA response_sf get_j/get_k total', *time_jk)
        vref0_co = vref0[:idx1]
        vref0_cv = vref0[idx1:idx2]
        vref0_oo = vref0[idx2:idx3]
        vref0_ov = vref0[idx3:]
        vref1_co = vref1[:idx1]
        vref1_ov = vref1[idx1:]

        v1ao_co += vref0_co + vref1_co / (2 * s - 1) + np.sqrt((2 * s + 1) / 2 / s) * vref0_cv
        v1ao_co += np.sqrt(2 * s / (2 * s - 1)) * vref0_oo + 2 * s / (2 * s - 1) * vref0_ov - vref1_ov / (2 * s - 1)
        v1ao_cv += vref0_co * np.sqrt((2 * s + 1) / 2 / s) + vref0_cv + np.sqrt((2 * s + 1) / (2 * s - 1)) * vref0_oo
        v1ao_cv += np.sqrt((2 * s + 1) / 2 / s) * vref0_ov
        v1ao_oo += np.sqrt(2 * s / (2 * s - 1)) * vref0_co + np.sqrt((2 * s + 1) / (2 * s - 1)) * vref0_cv
        v1ao_oo += vref0_oo + np.sqrt(2 * s / (2 * s - 1)) * vref0_ov
        v1ao_ov += 2 * s / (2 * s - 1) * vref0_co - vref1_co / (2 * s - 1) + np.sqrt((2 * s + 1) / 2 / s) * vref0_cv
        v1ao_ov += np.sqrt(2 * s / (2 * s - 1)) * vref0_oo + vref0_ov + vref1_ov / (2 * s - 1)

        return v1ao_co, v1ao_cv, v1ao_oo, v1ao_ov

    orbos = mo_coeff[:, np.where(mo_occ == 1)[0]]
    dmoo = orbos @ orbos.T
    if xctype != 'HF':
        delta = ni.nr_rks_fxc(mol, mf.grids, mf.xc, None, dmoo, 0, 1, None, None, fxc_ref, max_memory=max_memory)
    else:
        delta = np.zeros_like(dmoo)
    if hybrid:
        delta -= mf.get_k(mol, dmoo, 1) * hyb
        if omega != 0:
            delta -= mf.get_k(mol, dmoo, 1, omega=omega) * (alpha - hyb)
    return vind, 0.5 * delta


def gen_vind_sfu(td):
    mf = td._scf
    mo_coeff = mf.mo_coeff
    assert mo_coeff[0].dtype == np.double
    mo_occ = mf.mo_occ

    csidx, _, vsidx = _orbital_indices(td)
    orbcs = mo_coeff[:, csidx]
    orbvs = mo_coeff[:, vsidx]
    ncs = orbcs.shape[1]
    nvs = orbvs.shape[1]

    log = logger.new_logger(td)
    vresp, fockz = gen_rohf_response_sfu(mf, mo_coeff=mo_coeff, mo_occ=mo_occ, hermi=0,
                                         max_memory=td.max_memory, log=log)

    if td.nobeta:
        dma, dmb = mf.make_rdm1()
        dm0 = 0.5 * (dma + dmb)
        fock = mf.get_fock(dm=np.array([dm0, dm0]))
    else:
        fock = mf.get_fock()
    fock0 = 0.5 * (fock.focka + fock.fockb)
    focka = fock0 + fockz
    fockb = fock0 - fockz

    fock_v = orbvs.T @ focka @ orbvs
    fock_c = orbcs.T @ fockb @ orbcs
    hdiag = (fock_v.diagonal()[None, :] - fock_c.diagonal()[:, None]).ravel()

    def vind(zs):
        time0 = time1 = (logger.process_clock(), logger.perf_counter())
        zs = np.asarray(zs).reshape(-1, ncs, nvs)
        dms_cv = lib.einsum('xia,pa,qi->xpq', zs, orbvs, orbcs.conj())
        time1 = log.timer('NTTDA gen_vind_sfu make density matrices', *time1)

        v1ao_cv = vresp(dms_cv)
        time1 = log.timer('NTTDA gen_vind_sfu response vind total', *time1)
        v1mo_cv = lib.einsum('xpq,qi,pa->xia', v1ao_cv, orbcs, orbvs.conj())
        time1 = log.timer('NTTDA gen_vind_sfu AO->MO transform', *time1)

        v1mo_cv += lib.einsum('ab,xib->xia', fock_v, zs)
        v1mo_cv -= lib.einsum('ji,xja->xia', fock_c, zs)
        time1 = log.timer('NTTDA gen_vind_sfu Fock part', *time1)

        v1mo = v1mo_cv.reshape(len(zs), -1)
        time1 = log.timer('NTTDA gen_vind_sfu pack result', *time1)
        log.timer('NTTDA gen_vind_sfu total', *time0)
        return v1mo
    return vind, hdiag

def gen_vind_sc(td):
    mf = td._scf
    mo_coeff = mf.mo_coeff
    assert mo_coeff[0].dtype == np.double
    mo_occ = mf.mo_occ

    csidx, osidx, vsidx = _orbital_indices(td)
    orbcs = mo_coeff[:, csidx]
    orbos = mo_coeff[:, osidx]
    orbvs = mo_coeff[:, vsidx]
    mo_blocks = {'c': orbcs, 'o': orbos, 'v': orbvs}
    ncs = orbcs.shape[1]
    nos = orbos.shape[1]
    nvs = orbvs.shape[1]
    slices = _sc_vector_slices(ncs, nos, nvs)

    s = nos * 0.5
    assert s >= 0.5, 'NTTDA only supports case that Sf=Si>=1/2.'
    assert s == (mf.mol.nelec[0] - mf.mol.nelec[1]) * 0.5

    log = logger.new_logger(td)
    xctype = mf._numint._xc_type(mf.xc)
    use_mo_grid_fxc1 = MO_GRID_FXC1 and xctype in ('GGA', 'MGGA')
    fxc_ref = None
    if use_mo_grid_fxc1:
        fxc_d0 = mf._numint.cache_xc_kernel(mf.mol, mf.grids, mf.xc,
                                            mo_coeff, mo_occ, 1)[2]
        fxc_ref = 0.5 * (fxc_d0[0, :, 0] - fxc_d0[0, :, 1] -
                         fxc_d0[1, :, 0] + fxc_d0[1, :, 1])
    vresp, fockz = gen_rohf_response_sc(mf, mo_coeff=mo_coeff, mo_occ=mo_occ, hermi=0,
                                        max_memory=td.max_memory, log=log,
                                        fxc_ref=fxc_ref,
                                        skip_xc_vref1=use_mo_grid_fxc1)

    if td.nobeta:
        dma, dmb = mf.make_rdm1()
        dm0 = 0.5 * (dma + dmb)
        fock = mf.get_fock(dm=np.array([dm0, dm0]))
    else:
        fock = mf.get_fock()
    fock0 = 0.5 * (fock.focka + fock.fockb)
    focka = fock0 + fockz
    fockb = fock0 - fockz

    fock_coco1 = orbos.T @ (fock0 - fockz) @ orbos
    fock_coco2 = orbcs.T @ (fock0 - fockz) @ orbcs
    fock_cocv = orbos.T @ (fock0 - fockz) @ orbvs
    fock_cvcv1 = orbvs.T @ (fock0 - fockz / s) @ orbvs
    fock_cvcv2 = orbcs.T @ (fock0 + fockz / s) @ orbcs
    fock_cocv0 = orbos.T @ fockb @ orbvs
    fock_cvov = orbos.T @ (fock0 + fockz) @ orbcs
    fock_cvcv01 = 0.5 * orbvs.T @ (focka - fockb) @ orbvs
    fock_cvcv02 = 0.5 * orbcs.T @ (focka - fockb) @ orbcs
    fock_ovov1 = orbvs.T @ (fock0 + fockz) @ orbvs
    fock_ovov2 = orbos.T @ (fock0 + fockz) @ orbos
    fock_ovcv0 = orbcs.T @ focka @ orbos
    fock_cv0cv01 = 0.5 * orbvs.T @ (focka + fockb) @ orbvs
    fock_cv0cv02 = 0.5 * orbcs.T @ (focka + fockb) @ orbcs
    fock_cooo = orbos.T @ (fock0 - fockz) @ orbcs
    fock_cvoo = orbvs.T @ fockz @ orbcs
    fock_ovoo = orbvs.T @ (fock0 + fockz) @ orbos
    fock_cv0oo = 0.5 * orbvs.T @ (focka + fockb) @ orbcs

    # diagonal part for preconditioning
    hdiag_co = (fock_coco1.diagonal()[None, :] - fock_coco2.diagonal()[:, None]).ravel()
    hdiag_cv = (fock_cvcv1.diagonal()[None, :] - fock_cvcv2.diagonal()[:, None]).ravel()
    hdiag_oo = np.array([0.0])
    hdiag_ov = (fock_ovov1.diagonal()[None, :] - fock_ovov2.diagonal()[:, None]).ravel()
    hdiag_cv0 = (fock_cv0cv01.diagonal()[None, :] - fock_cv0cv02.diagonal()[:, None]).ravel()
    hdiag = np.concatenate((hdiag_co, hdiag_cv, hdiag_oo, hdiag_ov, hdiag_cv0))

    def vind(zs):
        time0 = time1 = (logger.process_clock(), logger.perf_counter())
        zs = np.asarray(zs)  # (nstates, ndim)
        zs_co = zs[:, slices['CO(1)']].reshape(len(zs), ncs, nos)
        zs_cv = zs[:, slices['CV(1)']].reshape(len(zs), ncs, nvs)
        zs_oo = zs[:, slices['OO(1)']].reshape(len(zs), 1)
        zs_ov = zs[:, slices['OV(1)']].reshape(len(zs), nos, nvs)
        zs_cv0 = zs[:, slices['CV(0)']].reshape(len(zs), ncs, nvs)
        dms_co = lib.einsum('xov,pv,qo->xpq', zs_co, orbos, orbcs.conj())
        dms_cv = lib.einsum('xov,pv,qo->xpq', zs_cv, orbvs, orbcs.conj())
        dms_ov = lib.einsum('xov,pv,qo->xpq', zs_ov, orbvs, orbos.conj())
        dms_cv0 = lib.einsum('xov,pv,qo->xpq', zs_cv0, orbvs, orbcs.conj())
        time1 = log.timer('NTTDA gen_vind_sc make density matrices', *time1)
        v1ao_co, v1ao_cv, v1ao_ov, v1ao_cv0 = vresp(dms_co, dms_cv, dms_ov, dms_cv0)
        time1 = log.timer('NTTDA gen_vind_sc response vind total', *time1)
        v1mo_co = lib.einsum('xpq,qo,pv->xov', v1ao_co, orbcs, orbos.conj())
        v1mo_cv = lib.einsum('xpq,qo,pv->xov', v1ao_cv, orbcs, orbvs.conj())
        v1mo_ov = lib.einsum('xpq,qo,pv->xov', v1ao_ov, orbos, orbvs.conj())
        v1mo_cv0 = lib.einsum('xpq,qo,pv->xov', v1ao_cv0, orbcs, orbvs.conj())
        time1 = log.timer('NTTDA gen_vind_sc AO->MO transform', *time1)

        if use_mo_grid_fxc1:
            time_mo = (logger.process_clock(), logger.perf_counter())
            in_blocks = {
                'co': (zs_co, 'c', 'o'),
                'ov': (zs_ov, 'o', 'v'),
                'cv0': (zs_cv0, 'c', 'v'),
            }
            out_blocks = {
                'co': ('c', 'o'),
                'ov': ('o', 'v'),
                'cv0': ('c', 'v'),
            }
            terms = (
                ('co', 'co', -1.0),
                ('ov', 'co', 1.0),
                ('cv0', 'co', -np.sqrt(2.0)),
                ('co', 'ov', 1.0),
                ('ov', 'ov', -1.0),
                ('cv0', 'ov', np.sqrt(2.0)),
                ('co', 'cv0', -np.sqrt(2.0)),
                ('ov', 'cv0', np.sqrt(2.0)),
                ('cv0', 'cv0', -2.0),
            )
            vref1_mo = _nr_rks_fxc1_mo(
                mf._numint, mf.mol, mf.grids, mo_blocks, in_blocks,
                out_blocks, terms, fxc_ref, xctype, max_memory=td.max_memory)
            v1mo_co += vref1_mo['co']
            v1mo_ov += vref1_mo['ov']
            v1mo_cv0 += vref1_mo['cv0']
            time1 = log.timer('NTTDA gen_vind_sc MO-grid vref1', *time_mo)

        v1mo_co += lib.einsum('uv,xiv->xiu', fock_coco1, zs_co)
        v1mo_co -= lib.einsum('ji,xju->xiu', fock_coco2, zs_co)
        v1mo_co += lib.einsum('ub,xib->xiu', fock_cocv, zs_cv) * np.sqrt((s + 1) / 2 / s)
        v1mo_co -= np.einsum('ui,xv->xiu', fock_cooo, zs_oo)
        v1mo_co += lib.einsum('ub,xib->xiu', fock_cocv0, zs_cv0) * np.sqrt(0.5)

        v1mo_cv += lib.einsum('av,xiv->xia', fock_cocv.T, zs_co) * np.sqrt((s + 1) / 2 / s)
        v1mo_cv += lib.einsum('ab,xib->xia', fock_cvcv1, zs_cv)
        v1mo_cv -= lib.einsum('ji,xja->xia', fock_cvcv2, zs_cv)
        v1mo_cv += np.einsum('ai,xv->xia', fock_cvoo, zs_oo) * np.sqrt(2 * (s + 1) / s)
        v1mo_cv -= lib.einsum('vi,xva->xia', fock_cvov, zs_ov) * np.sqrt((s + 1) / 2 / s)
        v1mo_cv -= lib.einsum('ab,xib->xia', fock_cvcv01, zs_cv0) * np.sqrt((s + 1) / s)
        v1mo_cv += lib.einsum('ji,xja->xia', fock_cvcv02, zs_cv0) * np.sqrt((s + 1) / s)

        v1mo_ov -= lib.einsum('ju,xja->xua', fock_cvov.T, zs_cv) * np.sqrt((s + 1) / 2 / s)
        v1mo_ov += np.einsum('au,xv->xua', fock_ovoo, zs_oo)
        v1mo_ov += lib.einsum('ab,xub->xua', fock_ovov1, zs_ov)
        v1mo_ov -= lib.einsum('vu,xva->xua', fock_ovov2, zs_ov)
        v1mo_ov += lib.einsum('ju,xja->xua', fock_ovcv0, zs_cv0) * np.sqrt(0.5)

        v1mo_cv0 += lib.einsum('av,xiv->xia', fock_cocv0.T, zs_co) * np.sqrt(0.5)
        v1mo_cv0 -= lib.einsum('ab,xib->xia', fock_cvcv01, zs_cv) * np.sqrt((s + 1) / s)
        v1mo_cv0 += lib.einsum('ji,xja->xia', fock_cvcv02, zs_cv) * np.sqrt((s + 1) / s)
        v1mo_cv0 -= np.einsum('ai,xv->xia', fock_cv0oo, zs_oo) * np.sqrt(2)
        v1mo_cv0 += lib.einsum('vi,xva->xia', fock_ovcv0.T, zs_ov) * np.sqrt(0.5)
        v1mo_cv0 += lib.einsum('ab,xib->xia', fock_cv0cv01, zs_cv0)
        v1mo_cv0 -= lib.einsum('ji,xja->xia', fock_cv0cv02, zs_cv0)

        v1mo_oo = np.zeros((len(zs), ))
        v1mo_oo -= lib.einsum('jv,xjv->x', fock_cooo.T, zs_co)
        v1mo_oo += lib.einsum('jb,xjb->x', fock_cvoo.T, zs_cv) * np.sqrt(2 * (s + 1) / s)
        v1mo_oo += lib.einsum('vb,xvb->x', fock_ovoo.T, zs_ov)
        v1mo_oo -= lib.einsum('jb,xjb->x', fock_cv0oo.T, zs_cv0) * np.sqrt(2)
        time1 = log.timer('NTTDA gen_vind_sc Fock part', *time1)

        v1mo = np.concatenate((v1mo_co.reshape(len(zs), -1),
                                v1mo_cv.reshape(len(zs), -1),
                                v1mo_oo.reshape(len(zs), -1),
                                v1mo_ov.reshape(len(zs), -1),
                                v1mo_cv0.reshape(len(zs), -1)), axis=1)
        assert v1mo.shape == zs.shape
        time1 = log.timer('NTTDA gen_vind_sc pack result', *time1)
        log.timer('NTTDA gen_vind_sc total', *time0)
        return v1mo
    return vind, hdiag

def gen_vind_sfd(td):
    mf = td._scf
    mo_coeff = mf.mo_coeff
    assert mo_coeff[0].dtype == np.double
    mo_occ = mf.mo_occ

    csidx, osidx, vsidx = _orbital_indices(td)
    orbcs = mo_coeff[:, csidx]
    orbos = mo_coeff[:, osidx]
    orbvs = mo_coeff[:, vsidx]
    mo_blocks = {'c': orbcs, 'o': orbos, 'v': orbvs}
    ncs = orbcs.shape[1]
    nos = orbos.shape[1]
    nvs = orbvs.shape[1]
    nocc = ncs + nos
    nvir = nos + nvs
    core_rows = slice(None, ncs)
    open_rows = slice(ncs, None)
    open_cols = slice(None, nos)
    virt_cols = slice(nos, None)

    s = nos * 0.5
    assert s >= 1, 'NTTDA for Sf=Si-1 only supports case that Si>=1.'
    assert s == (mf.mol.nelec[0] - mf.mol.nelec[1]) * 0.5

    log = logger.new_logger(td)
    xctype = mf._numint._xc_type(mf.xc)
    use_mo_grid_fxc1 = MO_GRID_FXC1 and xctype in ('GGA', 'MGGA')
    fxc_ref = None
    if use_mo_grid_fxc1:
        fxc_d0 = mf._numint.cache_xc_kernel(mf.mol, mf.grids, mf.xc,
                                            mo_coeff, mo_occ, 1)[2]
        fxc_ref = 0.5 * (fxc_d0[0, :, 0] - fxc_d0[0, :, 1] -
                         fxc_d0[1, :, 0] + fxc_d0[1, :, 1])
    vresp, fockz = gen_rohf_response_sfd(mf, mo_coeff=mo_coeff, mo_occ=mo_occ, hermi=0,
                                         max_memory=td.max_memory, log=log,
                                         fxc_ref=fxc_ref,
                                         skip_xc_vref1=use_mo_grid_fxc1)

    if td.nobeta:
        dma, dmb = mf.make_rdm1()
        dm0 = 0.5 * (dma + dmb)
        fock = mf.get_fock(dm=np.array([dm0, dm0]))
    else:
        fock = mf.get_fock()
    fock0 = 0.5 * (fock.focka + fock.fockb)

    fock_coco0 = orbos.T @ (fock0 - fockz) @ orbos
    fock_coco1 = orbcs.T @ (fock0 + fockz) @ orbcs
    fock_coco2 = orbcs.T @ fockz @ orbcs
    fock_cocv = orbos.T @ (fock0 - fockz) @ orbvs
    fock_cooo0 = orbos.T @ (fock0 + fockz) @ orbcs
    fock_cooo1 = orbos.T @ (fock0 - fockz) @ orbcs
    fock_cvcv0 = orbvs.T @ (fock0 - fockz) @ orbvs
    fock_cvcv1 = fock_coco1
    fock_cvcv2 = orbvs.T @ fockz @ orbvs
    fock_cvcv3 = fock_coco2
    fock_cvoo = orbvs.T @ fockz @ orbcs
    fock_cvov = fock_cooo0
    fock_oooo0 = fock_coco0
    fock_oooo1 = orbos.T @ (fock0 + fockz) @ orbos
    fock_ooov0 = fock_cocv
    fock_ooov1 = orbos.T @ (fock0 + fockz) @ orbvs
    fock_ovov0 = fock_cvcv0
    fock_ovov1 = fock_oooo1
    fock_ovov2 = fock_cvcv2

    # diagonal part for preconditioning
    hdiag_co = fock_coco0.diagonal()[None, :] - fock_coco1.diagonal()[:, None]
    hdiag_co -= fock_coco2.diagonal()[:, None] * 2 / (2 * s - 1)
    hdiag_cv = fock_cvcv0.diagonal()[None, :] - fock_cvcv1.diagonal()[:, None]
    hdiag_cv -= fock_cvcv2.diagonal()[None, :] / s + fock_cvcv3.diagonal()[:, None] / s
    hdiag_oo = fock_oooo0.diagonal()[None, :] - fock_oooo1.diagonal()[:, None]
    hdiag_ov = fock_ovov0.diagonal()[None, :] - fock_ovov1.diagonal()[:, None]
    hdiag_ov -= fock_ovov2.diagonal()[None, :] * 2 / (2 * s - 1)
    hdiag = np.block([[hdiag_co, hdiag_cv], [hdiag_oo, hdiag_ov]]).ravel()
    open_diag = np.diag_indices(nos)

    def vind(zs):
        time0 = time1 = (logger.process_clock(), logger.perf_counter())
        zs = np.asarray(zs).reshape(-1, nocc, nvir)
        zs_co = zs[:, core_rows, open_cols]
        zs_cv = zs[:, core_rows, virt_cols]
        zs_oo = zs[:, open_rows, open_cols]
        zs_ov = zs[:, open_rows, virt_cols]
        dms_co = lib.einsum('xov,pv,qo->xpq', zs_co, orbos, orbcs.conj())
        dms_cv = lib.einsum('xov,pv,qo->xpq', zs_cv, orbvs, orbcs.conj())
        dms_oo = lib.einsum('xov,pv,qo->xpq', zs_oo, orbos, orbos.conj())
        dms_ov = lib.einsum('xov,pv,qo->xpq', zs_ov, orbvs, orbos.conj())
        time1 = log.timer('NTTDA gen_vind_sfd make density matrices', *time1)
        v1ao_co, v1ao_cv, v1ao_oo, v1ao_ov = vresp(dms_co, dms_cv, dms_oo, dms_ov)
        time1 = log.timer('NTTDA gen_vind_sfd response vind total', *time1)
        v1mo_co = lib.einsum('xpq,qo,pv->xov', v1ao_co, orbcs, orbos.conj())
        v1mo_cv = lib.einsum('xpq,qo,pv->xov', v1ao_cv, orbcs, orbvs.conj())
        v1mo_oo = lib.einsum('xpq,qo,pv->xov', v1ao_oo, orbos, orbos.conj())
        v1mo_ov = lib.einsum('xpq,qo,pv->xov', v1ao_ov, orbos, orbvs.conj())
        time1 = log.timer('NTTDA gen_vind_sfd AO->MO transform', *time1)

        if use_mo_grid_fxc1:
            time_mo = (logger.process_clock(), logger.perf_counter())
            denom = 2 * s - 1
            in_blocks = {
                'co': (zs_co, 'c', 'o'),
                'ov': (zs_ov, 'o', 'v'),
            }
            out_blocks = {
                'co': ('c', 'o'),
                'ov': ('o', 'v'),
            }
            terms = (
                ('co', 'co', 1.0 / denom),
                ('ov', 'co', -1.0 / denom),
                ('co', 'ov', -1.0 / denom),
                ('ov', 'ov', 1.0 / denom),
            )
            vref1_mo = _nr_rks_fxc1_mo(
                mf._numint, mf.mol, mf.grids, mo_blocks, in_blocks,
                out_blocks, terms, fxc_ref, xctype, max_memory=td.max_memory)
            v1mo_co += vref1_mo['co']
            v1mo_ov += vref1_mo['ov']
            time1 = log.timer('NTTDA gen_vind_sfd MO-grid vref1', *time_mo)

        v1mo_co += lib.einsum('uv,xiv->xiu', fock_coco0, zs_co)
        v1mo_co -= lib.einsum('ji,xju->xiu', fock_coco1, zs_co)
        v1mo_co -= lib.einsum('ji,xju->xiu', fock_coco2, zs_co) * 2 / (2 * s - 1)
        v1mo_co += lib.einsum('ub,xib->xiu', fock_cocv, zs_cv) * np.sqrt((2 * s + 1) / 2 / s)
        v1mo_co -= lib.einsum('wi,xwu->xiu', fock_cooo0, zs_oo) * np.sqrt(2 * s / (2 * s - 1))
        v1mo_co += lib.einsum('ui,xvv->xiu', fock_cooo1, zs_oo) / np.sqrt(2 * s * (2 * s - 1))

        v1mo_cv += lib.einsum('av,xiv->xia', fock_cocv.T, zs_co) * np.sqrt((2 * s + 1) / 2 / s)
        v1mo_cv += lib.einsum('ab,xib->xia', fock_cvcv0, zs_cv)
        v1mo_cv -= lib.einsum('ji,xja->xia', fock_cvcv1, zs_cv)
        v1mo_cv -= lib.einsum('ab,xib->xia', fock_cvcv2, zs_cv) / s
        v1mo_cv -= lib.einsum('ji,xja->xia', fock_cvcv3, zs_cv) / s
        v1mo_cv -= lib.einsum('ai,xvv->xia', fock_cvoo, zs_oo) / s * np.sqrt((2 * s + 1) / (2 * s - 1))
        v1mo_cv -= lib.einsum('vi,xva->xia', fock_cvov, zs_ov) * np.sqrt((2 * s + 1) / 2 / s)

        v1mo_oo -= lib.einsum('ju,xjt->xut', fock_cooo0.T, zs_co) * np.sqrt(2 * s / (2 * s - 1))
        v1mo_oo[:, open_diag[0], open_diag[1]] += (
            lib.einsum('jv,xjv->x', fock_cooo1.T, zs_co) /
            np.sqrt(2 * s * (2 * s - 1))
        )[:, None]
        v1mo_oo[:, open_diag[0], open_diag[1]] -= (
            lib.einsum('jb,xjb->x', fock_cvoo.T, zs_cv) /
            s * np.sqrt((2 * s + 1) / (2 * s - 1))
        )[:, None]
        v1mo_oo += lib.einsum('tv,xuv->xut', fock_oooo0, zs_oo)
        v1mo_oo -= lib.einsum('wu,xwt->xut', fock_oooo1, zs_oo)
        v1mo_oo += lib.einsum('tb,xub->xut', fock_ooov0, zs_ov) * np.sqrt(2 * s / (2 * s - 1))
        v1mo_oo[:, open_diag[0], open_diag[1]] -= (
            lib.einsum('vb,xvb->x', fock_ooov1, zs_ov) /
            np.sqrt(2 * s * (2 * s - 1))
        )[:, None]

        v1mo_ov -= lib.einsum('ju,xja->xua', fock_cvov.T, zs_cv) * np.sqrt((2 * s + 1) / 2 / s)
        v1mo_ov += lib.einsum('av,xuv->xua', fock_ooov0.T, zs_oo) * np.sqrt(2 * s / (2 * s - 1))
        v1mo_ov -= lib.einsum('au,xvv->xua', fock_ooov1.T, zs_oo) / np.sqrt(2 * s * (2 * s - 1))
        v1mo_ov += lib.einsum('ab,xub->xua', fock_ovov0, zs_ov)
        v1mo_ov -= lib.einsum('vu,xva->xua', fock_ovov1, zs_ov)
        v1mo_ov -= lib.einsum('ab,xub->xua', fock_ovov2, zs_ov) * 2 / (2 * s - 1)
        time1 = log.timer('NTTDA gen_vind_sfd Fock part', *time1)

        v1mo = np.zeros_like(zs)
        v1mo[:, core_rows, open_cols] = v1mo_co
        v1mo[:, core_rows, virt_cols] = v1mo_cv
        v1mo[:, open_rows, open_cols] = v1mo_oo
        v1mo[:, open_rows, virt_cols] = v1mo_ov
        assert v1mo.shape == zs.shape
        time1 = log.timer('NTTDA gen_vind_sfd pack result', *time1)
        log.timer('NTTDA gen_vind_sfd total', *time0)
        return v1mo.reshape(len(v1mo), -1)
    return vind, hdiag


class NTTDA(TDBase):
    '''
    Noncollinear-Tensor TDA
    deltaS: -1 for Sf=Si-1, 0 for Sf=Si, 1 for Sf=Si+1
    nobeta: True for problemstic cases where there is no local beta electrons
    frozen: number of lowest orbitals or a sequence of zero-based orbital
        indices excluded from excitations. Open-shell orbitals must stay active.
    xy: (X, 0) pairs in the active excitation space. Frozen closed/virtual
        orbitals are omitted from X; the SCF orbitals remain complete.
    '''

    deltaS = getattr(__config__, 'NTTDA_delta_S', -1)
    nobeta = getattr(__config__, 'NTTDA_nobeta', False)
    singlet = None

    _keys = {'deltaS', 'nobeta'}

    def nuc_grad_method(self):
        """Return the independent NTTDA nuclear-gradient driver."""
        from nest.grad.nttda import Gradients
        return Gradients(self)

    Gradients = nuc_grad_method

    def to_gpu(self):
        from nest.aocscf import SymAdaptedAverageOccupationROKS
        if isinstance(self._scf, SymAdaptedAverageOccupationROKS):
            raise NotImplementedError('GPU NTTDA does not support symmetry-adapted AOCSCF references')
        if self.frozen is not None:
            raise NotImplementedError('GPU NTTDA requires frozen=None')
        import cupy as cp
        from nest.gpu.nttda import NTTDA as GPUNTTDA

        out = lib.to_gpu(self, out=GPUNTTDA(self._scf.to_gpu()))
        if out.xy is not None:
            out.xy = [(cp.asarray(x), y) for x, y in out.xy]
        return out

    def dump_flags(self, verbose=None):
        TDBase.dump_flags(self, verbose)
        log = logger.new_logger(self, verbose)
        s = self.mol.spin * 0.5
        log.info('deltaS = %s (Si = %g -> Sf = %g)', self.deltaS, s, s + self.deltaS)
        if self.nobeta:
            log.info('Numerical stabilization enabled to avoid potential divergence '
                     'at low local beta-electron density')
        if self.deltaS == -1:
            log.info('Redundant zero-energy state excluded from the excitation calculation')
        return self

    def check_sanity(self):
        if self.deltaS not in (-1, 0, 1):
            raise ValueError('deltaS must be -1, 0, or 1')
        TDBase.check_sanity(self)
        return self

    def get_frozen_mask(self):
        """Spatial-orbital mask; reference densities always use all orbitals."""
        mo_occ = self._scf.mo_occ
        mask = np.ones(mo_occ.size, dtype=bool)
        if isinstance(self.frozen, (int, np.integer)):
            # Slicing silently accepts negative counts and clips oversized ones.
            if not 0 <= self.frozen <= mo_occ.size:
                raise ValueError('frozen orbital count must be between 0 and the number of MOs')
            mask[:self.frozen] = False
        elif self.frozen is not None:
            mask[list(self.frozen)] = False
        if np.any((mo_occ == 1) & ~mask):
            raise ValueError('NTTDA open-shell orbitals cannot be frozen')
        return mask

    def init_guess(self, hdiag, nstates=None):
        if nstates is None:
            nstates = self.nstates
        n_init = min(nstates + 3, hdiag.size)
        idx = np.argsort(hdiag)[:n_init]
        x0 = np.zeros((n_init, hdiag.size))
        x0[np.arange(n_init), idx] = 1.0
        return x0

    def kernel(self, x0=None, nstates=None):
        cpu0 = (logger.process_clock(), logger.perf_counter())

        if nstates is None:
            nstates = self.nstates
        else:
            self.nstates = nstates

        self.check_sanity()
        if self.verbose >= logger.INFO:
            self.dump_flags()

        log = logger.new_logger(self)

        def all_eigs(w, v, nroots, envs):
            return w, v, np.arange(w.size)

        if self.deltaS == 0:
            vind, hdiag = self.gen_vind_sc()
            precond = self.get_precond(hdiag)
        elif self.deltaS == -1:
            base_vind, hdiag = self.gen_vind_sfd()
            base_precond = self.get_precond(hdiag)
            csidx, osidx, vsidx = _orbital_indices(self)
            ncs, nos = len(csidx), len(osidx)
            nocc = ncs + nos
            nvir = nos + len(vsidx)
            open_diag = np.arange(nos)

            def project(zs):
                # Remove only the OO identity direction; keep the stored layout.
                projected = np.array(zs, copy=True)
                oo = projected.reshape(-1, nocc, nvir)[:, ncs:, :nos]
                trace = np.trace(oo, axis1=1, axis2=2) / nos
                oo[:, open_diag, open_diag] -= trace[:, None]
                return projected

            def vind(zs):
                return project(base_vind(project(zs)))

            def precond(residual, energy):
                # Unequal diagonal denominators can reintroduce the OO trace.
                return project(base_precond(residual, energy))
        elif self.deltaS == 1:
            vind, hdiag = self.gen_vind_sfu()
            precond = self.get_precond(hdiag)
            csidx, _, vsidx = _orbital_indices(self)
            ncs = len(csidx)
            nvs = len(vsidx)

        nstates = min(nstates, hdiag.size - (self.deltaS == -1))
        if nstates < 1:
            raise ValueError('No active NTTDA excitations remain for the requested spin channel')
        self.nstates = nstates

        x0sym = None
        if x0 is None:
            x0 = self.init_guess(hdiag)
        if self.deltaS == -1:
            # Davidson's initial QR removes dependencies introduced by projection.
            x0 = project(x0)

        self.converged, self.e, x1 = lr_eigh(
            vind,
            x0,
            precond,
            tol_residual=self.conv_tol,
            lindep=self.lindep,
            nroots=nstates,
            x0sym=x0sym,
            pick=all_eigs,
            max_cycle=self.max_cycle,
            max_memory=self.max_memory,
            verbose=log,
        )

        if self.deltaS == 0:
            self.xy = [(xi, 0) for xi in x1]
        elif self.deltaS == -1:
            self.xy = [(xi.reshape(nocc, nvir), 0) for xi in x1]
            self.nstates = len(self.e)
        elif self.deltaS == 1:
            self.xy = [(xi.reshape(ncs, nvs), 0) for xi in x1]

        if self.chkfile:
            lib.chkfile.save(self.chkfile, 'tddft/e', self.e)
            lib.chkfile.save(self.chkfile, 'tddft/xy', self.xy)

        log.timer('NTTDA', *cpu0)
        self._finalize()
        return self.e, self.xy

    def get_ab(self):
        from nest.nttda.get_ab import get_ab
        return get_ab(self._scf, deltaS=self.deltaS, nobeta=self.nobeta, frozen=self.frozen)

    def SOC(self, *others, soctype='SOMF', include_reference=False):
        """Couple converged NTTDA states through state-interaction SOC."""
        from nest.soc.nttda import SOC
        return SOC(self, *others, soctype=soctype, include_reference=include_reference)

    gen_vind_sfu = gen_vind_sfu
    gen_vind_sc = gen_vind_sc
    gen_vind_sfd = gen_vind_sfd


def _unpack_amplitudes(tdobj, state, nc, no, nv):
    """Return CO[i,u], CV[i,a], OO[u,t], OV[u,a], CV0[i,a].

    nc and nv count active closed/virtual orbitals; no includes all open orbitals.
    Formula labels are CO(ui), CV(ai), OO(tu), OV(au), CV0(ai).
    For deltaS=0 OO is a scalar; for deltaS=+1 only CV is present.
    """
    x, _ = tdobj.xy[state]
    x = np.asarray(x)
    if tdobj.deltaS == 1:
        return None, x.reshape(nc, nv), None, None, None
    if tdobj.deltaS == 0:
        slices = _sc_vector_slices(nc, no, nv)
        x = x.reshape(slices['CV(0)'].stop)
        return (x[slices['CO(1)']].reshape(nc, no),
                x[slices['CV(1)']].reshape(nc, nv),
                x[slices['OO(1)']][0],
                x[slices['OV(1)']].reshape(no, nv),
                x[slices['CV(0)']].reshape(nc, nv))
    if tdobj.deltaS == -1:
        x = x.reshape(nc + no, no + nv)
        return x[:nc, :no], x[:nc, no:], x[nc:, :no], x[nc:, no:], None
    raise ValueError('deltaS should be -1, 0, or 1')


def transition_dm(tdobj, bra, ket):
    """MO matrix gamma[p,q] = <bra|E_pq|ket>, for distinct orthogonal roots.

    Indices here are zero-based. The reference-occupation term vanishes by
    orthogonality; this is not a diagonal state density matrix.
    """
    cs, os, vs = _orbital_indices(tdobj)
    nc, no, nv = len(cs), len(os), len(vs)
    s = no * 0.5
    m = _unpack_amplitudes(tdobj, bra, nc, no, nv)
    m_co, m_cv, m_oo, m_ov, m_cv0 = (None if b is None else b.conj() for b in m)
    n_co, n_cv, n_oo, n_ov, n_cv0 = _unpack_amplitudes(tdobj, ket, nc, no, nv)
    nmo = len(tdobj._scf.mo_occ)
    gamma = np.zeros((nmo, nmo), dtype=np.result_type(tdobj.xy[bra][0], tdobj.xy[ket][0]))
    cc, oo, vv = np.ix_(cs, cs), np.ix_(os, os), np.ix_(vs, vs)
    co, oc = np.ix_(cs, os), np.ix_(os, cs)
    ov, vo = np.ix_(os, vs), np.ix_(vs, os)
    cv, vc = np.ix_(cs, vs), np.ix_(vs, cs)

    if tdobj.deltaS == 1:
        # S+1,S+1: CV(ai)-CV(bj), stored [i,a], [j,b]
        gamma[cc] -= lib.einsum('ia,ja->ji', m_cv, n_cv)
        gamma[vv] += lib.einsum('ia,ib->ab', m_cv, n_cv)

    elif tdobj.deltaS == 0:
        # S,S sector. OO is a scalar; CO[i,u], CV[i,a], OV[u,a], CV0[i,a]
        f = np.sqrt((s + 1) / (2 * s))

        # OO-CO, OO-OV, OO-CV0 and conjugate
        gamma[co] -= m_oo * n_co
        gamma[oc] -= m_co.T * n_oo
        gamma[ov] += m_oo * n_ov
        gamma[vo] += m_ov.T * n_oo
        gamma[cv] -= np.sqrt(2) * m_oo * n_cv0
        gamma[vc] -= np.sqrt(2) * m_cv0.T * n_oo

        # CO(ui)-CO(vj)
        gamma[oo] += lib.einsum('iu,iv->uv', m_co, n_co)
        gamma[cc] -= lib.einsum('iu,ju->ji', m_co, n_co)
        # CV(ai)-CV(bj)
        gamma[cc] -= lib.einsum('ia,ja->ji', m_cv, n_cv)
        gamma[vv] += lib.einsum('ia,ib->ab', m_cv, n_cv)
        # OV(au)-OV(bv)
        gamma[oo] -= lib.einsum('ua,va->vu', m_ov, n_ov)
        gamma[vv] += lib.einsum('ua,ub->ab', m_ov, n_ov)
        # CV0(ai)-CV0(bj)
        gamma[cc] -= lib.einsum('ia,ja->ji', m_cv0, n_cv0)
        gamma[vv] += lib.einsum('ia,ib->ab', m_cv0, n_cv0)

        # CO-CV, OV-CV and conjugate matrix elements
        gamma[ov] += f * lib.einsum('iu,ib->ub', m_co, n_cv)
        gamma[vo] += f * lib.einsum('ia,iv->av', m_cv, n_co)
        gamma[co] -= f * lib.einsum('ua,ja->ju', m_ov, n_cv)
        gamma[oc] -= f * lib.einsum('ia,va->vi', m_cv, n_ov)
        # CO-CV0 and OV-CV0
        gamma[ov] += lib.einsum('iu,ib->ub', m_co, n_cv0) / np.sqrt(2)
        gamma[vo] += lib.einsum('ia,iv->av', m_cv0, n_co) / np.sqrt(2)
        gamma[co] += lib.einsum('ua,ja->ju', m_ov, n_cv0) / np.sqrt(2)
        gamma[oc] += lib.einsum('ia,va->vi', m_cv0, n_ov) / np.sqrt(2)

    elif tdobj.deltaS == -1:
        # S-1,S-1 sector. OO(tu) is stored [u,t], not formula order
        a = np.sqrt(2 * s / (2 * s - 1))
        b = 1 / np.sqrt(2 * s * (2 * s - 1))
        f = np.sqrt((2 * s + 1) / (2 * s))

        # OO(tu)-OO(vw): stored [u,t], [w,v]
        gamma[oo] += lib.einsum('ut,uv->tv', m_oo, n_oo)
        gamma[oo] -= lib.einsum('ut,wt->wu', m_oo, n_oo)
        # CO(ui)-CO(vj): stored [i,u], [j,v]
        gamma[oo] += lib.einsum('iu,iv->uv', m_co, n_co)
        gamma[cc] -= lib.einsum('iu,ju->ji', m_co, n_co)
        # CV(ai)-CV(bj): stored [i,a], [j,b]
        gamma[cc] -= lib.einsum('ia,ja->ji', m_cv, n_cv)
        gamma[vv] += lib.einsum('ia,ib->ab', m_cv, n_cv)
        # OV(au)-OV(bv): stored [u,a], [v,b]
        gamma[oo] -= lib.einsum('ua,va->vu', m_ov, n_ov)
        gamma[vv] += lib.einsum('ua,ub->ab', m_ov, n_ov)

        # OO-CO / OO-OV and conjugate; trace terms use stored OO diagonals
        gamma[co] += -a * lib.einsum('ut,jt->ju', m_oo, n_co) + b * np.trace(m_oo) * n_co
        gamma[oc] += -a * lib.einsum('iu,wu->wi', m_co, n_oo) + b * m_co.T * np.trace(n_oo)
        gamma[ov] += a * lib.einsum('ut,ub->tb', m_oo, n_ov) - b * np.trace(m_oo) * n_ov
        gamma[vo] += a * lib.einsum('ua,uv->av', m_ov, n_oo) - b * m_ov.T * np.trace(n_oo)
        # CO-CV and OV-CV, including conjugate matrix elements
        gamma[ov] += f * lib.einsum('iu,ib->ub', m_co, n_cv)
        gamma[vo] += f * lib.einsum('ia,iv->av', m_cv, n_co)
        gamma[co] -= f * lib.einsum('ua,ja->ju', m_ov, n_cv)
        gamma[oc] -= f * lib.einsum('ia,va->vi', m_cv, n_ov)
    return gamma


def _dipole_integrals(mf, gauge, picture_change=True):
    """AO r or i*v; sfX2C1e uses picture-changed r and Dirac c*alpha."""
    mol = mf.mol
    x2c = getattr(mf, 'with_x2c', None) or None  # PySCF also uses False to disable X2C.
    if x2c is not None:
        from pyscf.x2c.sfx2c1e import SpinFreeX2CHelper
        if not isinstance(x2c, SpinFreeX2CHelper):
            raise NotImplementedError('Only spin-free X2C1e transition operators are supported')
        if x2c.basis is not None:
            raise NotImplementedError('An auxiliary X2C basis is not supported for transition operators')
    if gauge == 'length':
        if x2c is not None and picture_change:
            # Same spin-free r picture change as PySCF's dip_moment:
            # LL=r; SS=(sigma.p) r (sigma.p)/(4c^2), spin trace only.
            xmol = x2c.get_xmol()[0]
            prp = xmol.intor_symmetric('int1e_sprsp').reshape(3, 4, xmol.nao, xmol.nao)[:, 3]
            return x2c.picture_change(('int1e_r', prp / (4 * lib.param.LIGHT_SPEED**2)))
        return mol.intor_symmetric('int1e_r', comp=3)
    if gauge != 'velocity':
        raise ValueError("gauge must be 'length' or 'velocity'")
    if mol.ecp or mol.pseudo:
        raise NotImplementedError('Velocity-gauge ECP/pseudopotential commutator corrections are not implemented')
    if x2c is not None and picture_change:
        # Velocity is c*alpha, NOT canonical p. In a restricted-kinetic-
        # balance basis its spin-free LS/SL blocks are both p/2. Pass the
        # physical Hermitian (pure imaginary) block: picture_change supplies
        # its conjugate transpose in SL. A real antisymmetric block here
        # would have the wrong sign and an incorrect nonrelativistic limit.
        # Dirac operator: https://www.diracprogram.org/doc/release-14/tutorials/dft/tddft.html
        xmol = x2c.get_xmol()[0]
        ls = 0.5j * xmol.intor('int1e_ipovlp', comp=3, hermi=0)
        velocity = x2c.picture_change(odd_operator=ls)
        return (1j * velocity).real
    # int1e_ipovlp differentiates the BRA: <nabla mu|nu> = -<mu|nabla nu>.
    # Return <mu|nabla|nu> = i<mu|p|nu>, matching PySCF's velocity-dipole
    # sign. The physical momentum is -i times this real antisymmetric matrix.
    return -mol.intor('int1e_ipovlp', comp=3, hermi=0)


def transition_dipole(tdobj, ref=1, state=None, picture_change=True):
    """Return <ref|r|state> in length gauge, shape (n_targets, 3).

    Targets exclude ref. With state=None, n_targets = len(tdobj.xy) - 1;
    a single target returns shape (1, 3). Scalar state must differ from ref.

    Args:
        tdobj: NTTDA object with computed roots.
        ref: 1-based index of reference root.
        state: 1-based index or sequence of indices of target roots. None for all roots except ref.
        picture_change: Apply sfX2C1e operator picture change when present.
            False uses bare nonrelativistic integrals for comparison only.
    """
    return _transition_moment(tdobj, ref, state, 'length', picture_change)


def transition_velocity_dipole(tdobj, ref=1, state=None, picture_change=True):
    """Return i<ref|sum v|state>, shape (n_targets, 3), in atomic units.

    The omitted factor -i recovers the velocity matrix element. This is
    PySCF's velocity-dipole sign convention; for real states the result is
    real and changes sign under bra/ket exchange. Divide by the transition
    energy to compare its magnitude with the length dipole. Uses the same
    1-based indices as transition_dipole. No nuclear term is included for
    fixed nuclei. For all-electron nonrelativistic models v=p; sfX2C1e
    instead picture-changes Dirac c*alpha. picture_change=False uses bare
    nonrelativistic p integrals for comparison, not the X2C velocity.
    """
    return _transition_moment(tdobj, ref, state, 'velocity', picture_change)


def _transition_moment(tdobj, ref, state, gauge, picture_change):
    if not 1 <= ref <= len(tdobj.xy):
        raise ValueError('ref must index a computed root (1-based)')
    if np.isscalar(state) and state == ref:
        raise ValueError('state must be different from ref')
    if state is None:
        states = np.arange(1, len(tdobj.xy) + 1)
    else:
        states = np.atleast_1d(state).astype(int)
    states = states[states != ref] - 1
    mf = tdobj._scf
    coeff = np.asarray(mf.mo_coeff)
    dip_ao = _dipole_integrals(mf, gauge, picture_change=picture_change)
    dip_mo = lib.einsum('up,xuv,vq->xpq', coeff.conj(), dip_ao, coeff)
    dtype = np.result_type(dip_mo, tdobj.xy[ref - 1][0], *[tdobj.xy[i][0] for i in states])
    pol = np.empty((len(states), 3), dtype=dtype)
    for row, ket in enumerate(states):
        gamma = transition_dm(tdobj, ref - 1, ket)
        pol[row] = lib.einsum('pq,xpq->x', gamma, dip_mo)
    return pol


def oscillator_strength(tdobj, ref=1, state=None, gauge='length', picture_change=True):
    """Length- or velocity-gauge strengths between computed NTTDA roots.

    Uses the same 1-based indices as transition_dipole. Downward transitions
    retain negative energy differences. A scalar state returns a scalar;
    a sequence or None returns an array. Length (the default) uses
    (2/3)*dE*|r|^2; velocity uses (2/3)*|v|^2/dE and requires nonzero dE.
    sfX2C1e operators include picture change by default; False uses bare
    nonrelativistic operators for a diagnostic comparison.
    Gauge agreement is not guaranteed for the approximate NTTDA states.
    """
    if not 1 <= ref <= len(tdobj.xy):
        raise ValueError('ref must index a computed root (1-based)')
    if np.isscalar(state) and state == ref:
        raise ValueError('state must be different from ref')
    if state is None:
        states = np.arange(1, len(tdobj.xy) + 1)
    else:
        states = np.atleast_1d(state).astype(int)
    states = states[states != ref] - 1
    de = np.asarray(tdobj.e)[states] - tdobj.e[ref - 1]
    if gauge == 'length':
        dip = transition_dipole(tdobj, ref, states + 1, picture_change=picture_change)
        factor = de
    elif gauge == 'velocity':
        if np.any(de == 0):
            raise ValueError('Velocity-gauge oscillator strengths require nonzero transition energies')
        dip = transition_velocity_dipole(tdobj, ref, states + 1, picture_change=picture_change)
        factor = 1 / de
    else:
        raise ValueError("gauge must be 'length' or 'velocity'")
    strength = (2. / 3.) * factor * np.einsum('nx,nx->n', dip.conj(), dip).real
    if np.isscalar(state):
        return strength[0]
    else:
        return strength


NTTDA.transition_dipole = transition_dipole
NTTDA.transition_velocity_dipole = transition_velocity_dipole
NTTDA.oscillator_strength = oscillator_strength


def _guess_wfnsym_id(tdobj, x_sym, x):
    possible_sym = np.asarray(x_sym)[np.abs(np.asarray(x)) > 1e-7]
    wfnsym = symm.MULTI_IRREPS
    ids = possible_sym[possible_sym != symm.MULTI_IRREPS]
    if len(ids) > 0 and np.all(ids == ids[0]):
        wfnsym = int(ids[0])
    return wfnsym


def _analyze_wfnsym(tdobj, x_sym, x):
    wfnsym = _guess_wfnsym_id(tdobj, x_sym, x)
    if wfnsym == symm.MULTI_IRREPS:
        return wfnsym, '???'
    return wfnsym, symm.irrep_id2name(tdobj.mol.groupname, wfnsym)


def _sc_vector_slices(nc, no, nv):
    co = nc * no
    cv = nc * nv
    oo = 1
    ov = no * nv
    p_co = 0
    p_cv = p_co + co
    p_oo = p_cv + cv
    p_ov = p_oo + oo
    p_cv0 = p_ov + ov
    blocks = {
        'CO(1)': slice(p_co, p_cv),
        'CV(1)': slice(p_cv, p_oo),
        'OO(1)': slice(p_oo, p_ov),
        'OV(1)': slice(p_ov, p_cv0),
    }
    blocks['CV(0)'] = slice(p_cv0, p_cv0 + cv)
    return blocks


def _orbital_indices(tdobj):
    mo_occ = np.asarray(tdobj._scf.mo_occ)
    mask = tdobj.get_frozen_mask()
    csidx = np.where((mo_occ == 2) & mask)[0]
    osidx = np.where(mo_occ == 1)[0]
    vsidx = np.where((mo_occ == 0) & mask)[0]
    return csidx, osidx, vsidx


def _log_state(log, tdobj, istate, e_ev, wfnsymid=None):
    mol = tdobj.mol
    mf = tdobj._scf
    if wfnsymid is None:
        log.note('Excited State %3d: %12.5f eV', istate + 1, e_ev)
        return
    orbsym = hf_symm.get_orbsym(mol, mf.mo_coeff)
    refsym = hf_symm.get_wfnsym(mf, mf.mo_coeff, mf.mo_occ, orbsym)
    refsym = int(np.asarray(refsym).ravel()[0])
    if refsym == symm.MULTI_IRREPS or wfnsymid == symm.MULTI_IRREPS:
        statesymlabel = '???'
    else:
        statesymid = symm.direct_prod(
            np.array([int(wfnsymid)]), np.array([refsym]), mol.groupname,
        ).ravel()[0]
        if statesymid == symm.MULTI_IRREPS:
            statesymlabel = '???'
        else:
            statesymlabel = symm.irrep_id2name(mol.groupname, int(statesymid))
    log.note(
        'Excited State %3d: %4s %12.5f eV',
        istate + 1, statesymlabel, e_ev,
    )


def _analyze_sc(tdobj, verbose=None):
    log = logger.new_logger(tdobj, verbose)
    mol = tdobj.mol
    mf = tdobj._scf
    csidx, osidx, vsidx = _orbital_indices(tdobj)
    nc = len(csidx)
    no = len(osidx)
    nv = len(vsidx)
    slices = _sc_vector_slices(nc, no, nv)

    if mol.symmetry:
        orbsym = hf_symm.get_orbsym(mol, mf.mo_coeff)
        x_sym = np.empty(slices['CV(0)'].stop, dtype=orbsym.dtype)
        x_sym[slices['CO(1)']] = symm.direct_prod(
            orbsym[csidx], orbsym[osidx], mol.groupname).ravel()
        x_sym[slices['CV(1)']] = symm.direct_prod(
            orbsym[csidx], orbsym[vsidx], mol.groupname).ravel()
        x_sym[slices['OO(1)']] = 0
        x_sym[slices['OV(1)']] = symm.direct_prod(
            orbsym[osidx], orbsym[vsidx], mol.groupname).ravel()
        x_sym[slices['CV(0)']] = symm.direct_prod(
            orbsym[csidx], orbsym[vsidx], mol.groupname).ravel()
    else:
        x_sym = None

    for i in range(tdobj.nstates):
        x, y = tdobj.xy[i]
        x = np.asarray(x).reshape(-1)
        e_ev = np.asarray(tdobj.e[i]) * nist.HARTREE2EV

        if x_sym is None:
            _log_state(log, tdobj, i, e_ev)
        else:
            wfnsymid, _ = _analyze_wfnsym(tdobj, x_sym, x)
            _log_state(log, tdobj, i, e_ev, wfnsymid)

        if log.verbose >= logger.INFO:
            x_co1 = x[slices['CO(1)']].reshape(nc, no)
            x_cv1 = x[slices['CV(1)']].reshape(nc, nv)
            x_oo1 = x[slices['OO(1)']]
            x_ov1 = x[slices['OV(1)']].reshape(no, nv)
            x_cv0 = x[slices['CV(0)']].reshape(nc, nv)
            for c, o in zip(*np.where(np.abs(x_co1) > 0.1)):
                log.info('    CO(1) %4d -> %4d %12.5f', csidx[c] + MO_BASE, osidx[o] + MO_BASE, x_co1[c, o])
            for c, v in zip(*np.where(np.abs(x_cv1) > 0.1)):
                log.info('    CV(1) %4d -> %4d %12.5f', csidx[c] + MO_BASE, vsidx[v] + MO_BASE, x_cv1[c, v])
            if abs(x_oo1[0]) > 0.1:
                log.info('    OO(1) %12.5f', x_oo1[0])
            for o, v in zip(*np.where(np.abs(x_ov1) > 0.1)):
                log.info('    OV(1) %4d -> %4d %12.5f', osidx[o] + MO_BASE, vsidx[v] + MO_BASE, x_ov1[o, v])
            for c, v in zip(*np.where(np.abs(x_cv0) > 0.1)):
                log.info('    CV(0) %4d -> %4d %12.5f', csidx[c] + MO_BASE, vsidx[v] + MO_BASE, x_cv0[c, v])
    return tdobj


def _analyze_sfd(tdobj, verbose=None):
    log = logger.new_logger(tdobj, verbose)
    mol = tdobj.mol
    mf = tdobj._scf
    csidx, osidx, vsidx = _orbital_indices(tdobj)
    nc = len(csidx)
    no = len(osidx)
    nv = len(vsidx)
    nocc = nc + no
    nvir = no + nv

    if mol.symmetry:
        orbsym = hf_symm.get_orbsym(mol, mf.mo_coeff)
        x_sym = np.empty((nocc, nvir), dtype=orbsym.dtype)
        x_sym[:nc, :no] = symm.direct_prod(
            orbsym[csidx], orbsym[osidx], mol.groupname)
        x_sym[:nc, no:] = symm.direct_prod(
            orbsym[csidx], orbsym[vsidx], mol.groupname)
        x_sym[nc:, :no] = symm.direct_prod(
            orbsym[osidx], orbsym[osidx], mol.groupname)
        x_sym[nc:, no:] = symm.direct_prod(
            orbsym[osidx], orbsym[vsidx], mol.groupname)
    else:
        x_sym = None

    for i in range(tdobj.nstates):
        x, y = tdobj.xy[i]
        x = np.asarray(x).reshape(nocc, nvir)
        e_ev = np.asarray(tdobj.e[i]) * nist.HARTREE2EV

        x_co1 = x[:nc, :no]
        x_cv1 = x[:nc, no:]
        x_oo1 = x[nc:, :no]
        x_ov1 = x[nc:, no:]

        if x_sym is None:
            _log_state(log, tdobj, i, e_ev)
        else:
            wfnsymid, _ = _analyze_wfnsym(tdobj, x_sym, x)
            _log_state(log, tdobj, i, e_ev, wfnsymid)

        if log.verbose >= logger.INFO:
            for c, o in zip(*np.where(np.abs(x_co1) > 0.1)):
                log.info('    CO(1) %4d -> %4d %12.5f', csidx[c] + MO_BASE, osidx[o] + MO_BASE, x_co1[c, o])
            for c, v in zip(*np.where(np.abs(x_cv1) > 0.1)):
                log.info('    CV(1) %4d -> %4d %12.5f', csidx[c] + MO_BASE, vsidx[v] + MO_BASE, x_cv1[c, v])
            for o1, o2 in zip(*np.where(np.abs(x_oo1) > 0.1)):
                log.info('    OO(1) %4d -> %4d %12.5f', osidx[o1] + MO_BASE, osidx[o2] + MO_BASE, x_oo1[o1, o2])
            for o, v in zip(*np.where(np.abs(x_ov1) > 0.1)):
                log.info('    OV(1) %4d -> %4d %12.5f', osidx[o] + MO_BASE, vsidx[v] + MO_BASE, x_ov1[o, v])
    return tdobj


def _analyze_sfu(tdobj, verbose=None):
    log = logger.new_logger(tdobj, verbose)
    mol = tdobj.mol
    mf = tdobj._scf
    csidx, osidx, vsidx = _orbital_indices(tdobj)
    nc = len(csidx)
    nv = len(vsidx)

    if mol.symmetry:
        orbsym = hf_symm.get_orbsym(mol, mf.mo_coeff)
        x_sym = symm.direct_prod(orbsym[csidx], orbsym[vsidx],
                                 mol.groupname)
    else:
        x_sym = None

    nstates = min(tdobj.nstates, len(tdobj.xy))
    for i in range(nstates):
        x, y = tdobj.xy[i]
        x_cv = np.asarray(x).reshape(nc, nv)
        e_ev = np.asarray(tdobj.e[i]) * nist.HARTREE2EV

        if x_sym is None:
            _log_state(log, tdobj, i, e_ev)
        else:
            wfnsymid, _ = _analyze_wfnsym(tdobj, x_sym, x_cv)
            _log_state(log, tdobj, i, e_ev, wfnsymid)

        if log.verbose >= logger.INFO:
            for c, v in zip(*np.where(np.abs(x_cv) > 0.1)):
                log.info('    CV(1) %4d -> %4d %12.5f',
                         csidx[c] + MO_BASE, vsidx[v] + MO_BASE, x_cv[c, v])
    return tdobj


def analyze(tdobj, verbose=None):
    if tdobj.deltaS == 0:
        return _analyze_sc(tdobj, verbose)
    if tdobj.deltaS == -1:
        return _analyze_sfd(tdobj, verbose)
    if tdobj.deltaS == 1:
        return _analyze_sfu(tdobj, verbose)
    raise ValueError('deltaS should be -1, 0, or 1')


NTTDA.analyze = analyze


dft.roks.ROKS.NTTDA = lib.class_as_method(NTTDA)
dft.rks_symm.SymAdaptedROKS.NTTDA = lib.class_as_method(NTTDA)
