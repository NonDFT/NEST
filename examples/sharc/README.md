# Field-free SHARC dynamics with NT-TDA

Run the CH₂ example on a CUDA worker with SHARC 4, NEST and GPU4PySCF available.
In a fresh trajectory directory, put `input`, `geom` and `veloc` at the top level
and `runQM.sh` and `nttda.json` under `QM/`. Run `"$SHARC/sharc.x" input` from
the trajectory directory. To evaluate an individual frame, run the following
command from `QM/`.

```sh
python -m nest.interfaces.sharc_nttda QM.in --config nttda.json
```

## Electronic calculation

| Setting | Location | Meaning |
| --- | --- | --- |
| `nstates Ns 0 Nt` | SHARC `input` | Request positive numbers of singlet and triplet roots. SHARC writes `states Ns 0 Nt` to `QM.in`. |
| `reference_model` | `nttda.json` | `roks` (default) or `aocscf`. Both use two singly occupied orbitals, `nobeta=False`, and the same reference for both spin sectors. Older configurations can use `ensemble_roks` for AOCSCF. |
| `xc`, `basis` | `nttda.json` | PySCF functional and orbital basis. The quadrature uses the PySCF default grid level. Set `grid_level` to override it. |
| `density_fit`, `auxbasis` | `nttda.json` | Enable full DF-JK with `true`, or use conventional J/K with `false`. The auxiliary basis applies to DF. |
| `soctype` | `nttda.json` | CPU spin-orbit Hamiltonian with SOMF (default) or Zeff. |
| `overlap_backend` | `nttda.json` | Exact GPU overlap by default. `python` and `wfoverlap` are determinant references. The latter needs the SHARC WFoverlap executable. |

The example propagates three singlet and three triplet roots with `coupling overlap`,
`nogradcorrect`, `ekincorrect parallel_vel` and `nophases_from_interface`. SHARC
receives 12 spin components in multiplicity, spin projection, root order.
Overlap rows are the previous roots and columns are the current roots. SHARC
determines phases from this matrix. SHARC 4.1.1 reads `phase_correction_algo`
before `coupling overlap` sets its overlap flag. The Intel example run recorded
0 (Akimov) immediately before `! hopping_procedure` in `restart.ctrl`. A value
of 1 selects Zhou.
Gradients use the absolute high-spin reference energy, including the reference
orbital response on AOCSCF orbitals. Energies are in Hartree and gradients in
Hartree/Bohr. The Davidson residual tolerance `td_conv_tol` defaults to
`1e-7`. The small basis and two time steps serve as an integration check.

## Dipoles and restart files

This interface supports field-free overlap propagation. SHARC 4.1.1 can
request `DM` on these steps. The interface writes three zero matrices for
that request. Both permanent and transition dipoles are placeholders. Laser
coupling, oscillator strengths and dipole-based initial-state selection require
physical dipoles from a separate calculation. Explicit NAC requests are unsupported.

The first overlap is the identity. At subsequent steps the interface projects
the previous MOs onto the new geometry, relaxes them with fixed occupations,
and computes the overlap with the saved roots. A reference determinant overlap
below `min_reference_overlap` (0.9 by default) emits a warning and propagation
continues. Set `reference_overlap_action` to `"stop"` to stop at that point.
A repeated call for the same step uses the cached electronic result. Each
trajectory uses its own `savedir/nttda` and calls the interface sequentially.
Start a new savedir when switching solver or electronic settings. An older
`wavefunction-*.npz` can seed the first SCF through `initial_reference`;
relative seed paths are resolved against `nttda.json`.

SHARC 4.1.1 sends `retain 3` by default for overlap coupling. This interface
keeps both wavefunction snapshots, the result archive and the diagnostic JSON
for every completed step. Propagation reads the preceding step. Older frames
remain available for analysis.
