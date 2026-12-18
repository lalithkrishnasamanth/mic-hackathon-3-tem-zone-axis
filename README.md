# Autonomous nanoparticle search and zone-axis alignment on a TEM digital twin

**ML in Microscopy Hackathon 2026, Challenge 3.11** (EDMORE TEM twin)
Author: Lalith Krishna Samanth Bonagiri

> Created with the help of Claude (Anthropic). This is the version submitted to the hackathon; the repository will be
> improved later.

## Overview

The challenge runs on EDMORE's digital twin of a transmission electron microscope. Each specimen starts with a hidden,
random misalignment of the column, the specimen away from the eucentric height, and the stage tilted by a few degrees.
Using only vendor AutoScript calls, the program must do four things:

- find a crystalline nanoparticle;
- set the eucentric height;
- tilt the particle to the nearest low-index zone axis;
- save an HRTEM image at Scherzer focus with the particle centred.

It must never put a damaging dose rate on the camera.

```
score = found × image × max(0, 1 − misorientation / 10 mrad) × focus × camera / (1 + wall time / 1800 s)
```

[`my_solution.py`](my_solution.py) is a single self-contained file with the required entry point
`run(microscope, sample, out_dir)`.

## Approach

![pipeline](docs/figures/pipeline.png)

1. **Column alignment.**
   - The gun tilt is corrected first. With it far off, there is no beam for any other step.
   - Then EDMORE's `AutoAligner` client-side steps: beam, gun shift, condenser stigmator, pivot points.
   - If gun shift or pivot points fail: our own condenser-astigmatism correction on the fluorescent screen, then a
     retry, then a coarse pass at lower magnification.
2. **Eucentric height.** A focus-based estimate first, then the particle's walk under small alpha tilts at 14 kx and
   94 kx.
3. **Particle search and centring.**
   - Particles are detected with a band-pass blob filter on BM-Ceta frames.
   - The stage response is calibrated for each magnification by image correlation, or by tracking particles on sparse
     supports.
4. **Rotation centre.** Beam tilt is adjusted until the image no longer walks between two defoci.
5. **Nano-beam diffraction.**
   - The beam is condensed onto the particle.
   - The pattern is centred with the diffraction shift.
   - The beam stopper's position is verified on the fluorescent screen.
   - The camera length is chosen so that the stopper tip covers the central disc.
   - The dose rate of every frame is checked.
6. **Beam on the particle from the diffraction signal.** A 3×3 raster of beam positions is weighted by the
   halo-subtracted Bragg signal, with steps halving from 8 to 4 to 2 nm. This puts a ~9 nm beam onto a ~13 nm particle
   to ~1 nm, with no training data.
7. **Zone axis.** A tilt search guided by the symmetry of the diffraction pattern.
8. **HRTEM.**
   - Objective astigmatism and true focus are measured from Thon rings at 300 kx.
   - One 660 kx image is taken at Scherzer focus.
   - The run ends at 94 kx, so the particle is reliably inside the scored field.

![beam on particle](docs/figures/beam_on_particle.png)

## Results

| Run | Outcome |
|---|---|
| MgO cubes, official seed 2026, column alignment restored from an earlier run of this solution | **score 0.611**: particle found and centred (2 % of the field off), [001] zone axis to 0.85 mrad, focus 0.92, 0 camera-risk frames, 683 s |
| MgO cubes, development seed 2028, column pre-aligned | **score 0.860**: [001] to 0.56 mrad, focus 0.997, 169 s |
| MgO cubes, seed 2026, full run including alignment (before the last fixes) | The column aligned in about 12 min. The failures found since are fixed: hidden condenser astigmatism, a too-strict dose guard, end centring |
| Earlier version, all 8 specimens | score 0. This led to the current pipeline |

![HRTEM](docs/figures/hrtem_mgo_001.png)

*HRTEM image of an MgO cube at the [001] zone axis, written autonomously on the official seed 2026.*

### What works

- Column alignment on a randomly misaligned twin.
- Eucentric height to about 0.01 µm.
- Camera-safe nano-beam diffraction: 0 damage-risk frames in all runs.
- Beam positioning guided by the diffraction pattern.
- Scherzer focus from Thon rings: focus factor 0.92 to 0.997.

### Current limitations

- Validated mainly on MgO cubes and two seeds. An earlier version scored 0 on the full 8-specimen set.
- The zone-axis search covers only ±3° around the start.
- Particle detection is classical (band-pass), with 8 to 15 nm centre errors at 94 kx.
- Wall time is 10 to 25 min per specimen.

### Next steps

- Orientation from the diffraction patterns: index a short tilt series against the known lattice (a kinematic matcher
  prototype exists) and tilt straight to the nearest zone axis.
- An ML particle detector: a pre-trained SAM/ViT-type model, or a small model trained on twin renders.
- Faster alignment, and validation on all 8 specimens and several seeds.

## Running it

Requirements:

- Python 3.11, with the packages in [`requirements.txt`](requirements.txt).
- The AutoScript TEM client wheel shipped with EDMORE.
- The EDMORE TEM twin running, with AutoScript on port 7524.
- The challenge repository `MLM3_Challenges`.

```sh
pip install -r requirements.txt
pip install ../EDMORE/vendor/talos-twin/wheels/*.whl     # AutoScript client for the TEM twin
# from the MLM3_Challenges repository:
python -m mlm3.zone_axis path/to/my_solution.py --samples MgO_small_cubes --seed 2026
python -m mlm3.zone_axis path/to/my_solution.py --seed 2026        # all 8 specimens
```

The solution uses EDMORE's `tem_twin3.autoalign.AutoAligner` and `tem_twin3.autofunctions` (Thon-ring fits). The
challenge allows both.

## Contents

| File | |
|---|---|
| `my_solution.py` | the solution (entry point `run(microscope, sample, out_dir)`) |
| `DESCRIPTION.md` | brief description (under 500 characters) |
| `docs/writeup.pdf` | write-up |
| `docs/slides.pdf` | slides of the video pitch |
| `docs/pitch_video.mp4` | video pitch (slideshow with synthesised voice-over, ~3 min) |
| `docs/narration.txt` | voice-over script |
| `docs/figures/` | figures |
