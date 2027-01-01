# Scattering of amorphous materials

Radially averaged structure factors of materials that add background to diffraction images. nanoBragg calculates the
background from them (`xtl.nanobragg simulate`).

## Files

| File | Material | Points | Source |
|---|---|---|---|
| `air.txt` | air | 100 | [`air.stol`](https://bl831.als.lbl.gov/~jamesh/nanoBragg/air.stol) |
| `helium.txt` | gaseous helium | 50 | [`He.stol`](https://bl831.als.lbl.gov/~jamesh/nanoBragg/He.stol) |
| `ice.txt` | ice | 288 | [`ice.stol`](https://bl831.als.lbl.gov/~jamesh/nanoBragg/ice.stol) |
| `nanoice.txt` | nanocrystalline ice | 1000 | [`nanoice.stol`](https://bl831.als.lbl.gov/~jamesh/nanoBragg/nanoice.stol) |
| `paratone-n.txt` | Paratone-N | 10000 | [`Paratone-N.stol`](https://bl831.als.lbl.gov/~jamesh/nanoBragg/Paratone-N.stol) |
| `water.txt` | liquid water | 10000 | [`water.stol`](https://bl831.als.lbl.gov/~jamesh/nanoBragg/water.stol) |

They are from James Holton's [nanoBragg website](https://bl831.als.lbl.gov/~jamesh/nanoBragg/). The values are the
same, except for the first column of `nanoice.txt`, which was originally in 4 sin(θ)/λ.

## Format

Text with two columns, separated by spaces. Lines that start with `#` are comments.

1. **stol**, sin(θ)/λ = 1/(2d), in Å⁻¹. All files start at 0 and end at about 0.5, which is a resolution of 1 Å.
2. **F**, the structure factor of one molecule, in electrons: its scattered amplitude relative to that of a single
   electron. nanoBragg calculates the number of molecules from the density and the molecular weight, so the weight has to be
   that of the same molecule.

## Adding a material

Add a file `<name>.txt` in this format, with its source in the comments at the top and in the table above. nanoBragg's
script then finds it by its name. Its density and molecular weight go in `AmorphousMaterials` in `xtl.nanobragg.config`.
