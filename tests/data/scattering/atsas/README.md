# ATSAS `.dat` files

1D SAXS profiles in the ATSAS `.dat` format, as written by the P12 pipeline (SASFLOW), for the reader and writer tests in `xtl.scattering`.

| File | Sample | Frames |
|---|---|---|
| `BSA_HEPES_0007_sample.dat` | BSA, 1.82 mg/mL in HEPES buffer | run 7: 34 frames averaged |
| `BSA_HEPES_0007_buffer.dat` | 50 mM HEPES (pH 7.5) buffer | runs 6, 8: 74 frames averaged |

## Source

- **Beamline:** P12, PETRA III (EMBL Hamburg / DESY), 2025-04-08
- **Setup:** 10.0 keV, Pilatus 6M at 3.0 m, sample at 20 °C
- **Processing:** frames radially averaged and put on an absolute scale (water and empty-cell references), then the frames of a run that passed the similarity test averaged by SASFLOW's `dataver` (v0.4); 2598 points, q = 0.0225–7.28 nm⁻¹
- BSA is a standard sample: the files hold no results of a study.

## Changes from the originals

- `working-directory:` the user folder of the beamline's file system replaced with `p3l-account`.

Nothing else: the files are stored byte for byte.
