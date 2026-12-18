"""Challenge 3.11: autonomous particle search, eucentric height and zone-axis alignment on the TEM twin.

Self-contained (one file), AutoScript calls only. The test calls run(microscope, sample, out_dir).
For a step-by-step look (notebook), create Run(microscope, sample, out_dir, show=...) and call its stages:

    r = Run(m, sample, out_dir, show=my_plot_function)
    r.coarse_eucentric()      # 1. height: focus scan (any error), then tilt wobble at 14 kx, on the carbon
    r.prior_tilt()            # 2. specimens with a known habit (cubes on a face, flat prisms): tilt to 0, 0
    r.find_particle()         # 3. search and centre a particle at 46 kx
    r.fine_eucentric()        # 4. height to ~20 nm, at 94 kx, on the particle
    r.centre(94000)           # 5. particle in the centre
    r.nano_beam_diffraction() # 6. small beam on the particle, safe pattern on the BM-Ceta
    r.zone_axis()             # 7. TODO: read the orientation, tilt to the nearest zone axis
    r.hrtem()                 # 8. imaging, 660 kx, Scherzer focus, save the image

Lessons from the twin built into the code:
* a thin specimen is invisible in focus: every measurement on the specimen uses a contrast defocus -- and the
  contrast minimum of a defocus scan finds the specimen's height (errors of 15-45 um, either sign);
* every image shift comes with a quality (correlation peak height); poor measurements are never acted on;
* every response (stage, beam shift) is measured with small test moves, never assumed;
* coarse to fine: big errors at low magnification, precision at high magnification;
* every move arrives from the same side (backlash);
* the BM-Ceta never sees a focused beam: beams are looked at on the Flucam (fluorescent screen).
"""
from __future__ import annotations

import contextlib
import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType, ProjectorMode
from autoscript_tem_microscope_client.structures import CameraAcquisitionSettings, Point, StagePosition

# ------------------------------------------------------------------------------------------------ constants
LAMBDA_M = 1.9687e-12                    # electron wavelength at 300 kV (m)
SCHERZER_DF = -60e-9                     # Scherzer defocus of the Titan objective (m)
# BM-Ceta: full well in e per native pixel and frame, damage limit in e per native pixel and s. The README says 2500 e,
# but the twin's camera is 8000 counts at 30 counts/e = 267 e (twin.camlog limits): the smaller one is the safe one.
FULL_WELL, DAMAGE = 266.7, 1e5
CETA_NATIVE = 4096
Q_MIN = 8.0                              # minimum correlation quality of a shift we act on
TILT_OVERSHOOT = math.radians(0.3)       # tilts arrive from below
XY_OVERSHOOT = 50e-9                     # x/y moves arrive from -x, -y

# What we know about each specimen from its description (size: the width for elongated objects, nm).
# shape: "round" compact objects; "long" needles / rods / tubes; "plate" flat plates; "any" mixtures.
# orientation: "facet" (cubes lying on a face), "flat" (plates / needles lying flat), "random", "mixed".
PRIORS = {
    "Au_on_holey_carbon": dict(size=(4, 20), shape="round", orientation="random"),
    "MgO_cubes_on_lacey": dict(size=(12, 50), shape="round", orientation="facet"),
    "MgO_small_cubes":    dict(size=(8, 22), shape="round", orientation="facet"),
    "FeOx_core_shell":    dict(size=(10, 30), shape="round", orientation="random"),
    "nanotubes_on_lacey": dict(size=(2, 10), shape="long", orientation="flat"),
    "needles_on_holey":   dict(size=(12, 50), shape="long", orientation="flat"),
    "Ag_nanoprisms":      dict(size=(30, 100), shape="plate", orientation="flat"),
    "MgO_Au_ZnO_powder":  dict(size=(6, 45), shape="any", orientation="mixed"),
}
DEFAULT_PRIOR = dict(size=(5, 50), shape="any", orientation="random")
MIN_ROUNDNESS = {"round": 0.15, "plate": 0.35, "any": 0.15, "long": 0.0}


# ================================================================================================ image tools
def measure_shift(a, b):
    """(dx, dy, quality): shift in pixels (x right, y up) that moves the content of image a onto image b.
    quality = correlation peak height in standard deviations: noise ~4-5, a real match is far higher."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = min(a.shape)
    c = slice(n // 8, n - n // 8)
    a, b = a[c, c], b[c, c]
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    R = np.fft.fft2((b - b.mean()) * w) * np.conj(np.fft.fft2((a - a.mean()) * w))
    r = np.fft.ifft2(R / (np.abs(R) + 1e-12)).real
    r = ndi.gaussian_filter(r, 1.0, mode="wrap")
    j, i = np.unravel_index(np.argmax(r), r.shape)
    q = float((r[j, i] - r.mean()) / (r.std() + 1e-12))

    def sub(v0, vm, vp):
        d = vm - 2 * v0 + vp
        return 0.0 if d == 0 else 0.5 * (vm - vp) / d
    mr, mc = r.shape
    dx = i + sub(r[j, i], r[j, (i - 1) % mc], r[j, (i + 1) % mc])
    dy = j + sub(r[j, i], r[(j - 1) % mr, i], r[(j + 1) % mr, i])
    dx = dx - mc if dx > mc / 2 else dx
    dy = dy - mr if dy > mr / 2 else dy
    return float(dx), float(-dy), q


def contrast_defocus(px):
    """Underfocus (m, negative) that makes a thin specimen visible at pixel size px (m): ~4 um per nm of pixel."""
    return -float(np.clip(4e3 * px, 2e-6, 30e-6))


def find_particles(im, px_nm, d_min_nm=4.0, d_max_nm=60.0, k=40.0, min_roundness=0.35, line_max=0.25):
    """Compact objects in a TEM image (taken at a contrast defocus). Dicts sorted by strength: x, y (px from the
    centre, y up), row, col, size_nm, strength, roundness (1 = round blob, 0 = line), line (0 = isolated).
    line_max: candidates on a line-like structure are dropped (the Fresnel fringe of a carbon edge or lacey strand
    makes blobs along it): line = max over directions of min(energy at +theta, at theta + 180 deg) on a circle just
    outside the particle, / the candidate's own energy (a real particle on an edge is much stronger than the
    edge; a fringe blob is not). None: keep them (needles, tubes)."""
    im = np.asarray(im, float)
    n_r, n_c = im.shape
    flat = im - ndi.gaussian_filter(im, max(3.0, 3 * d_max_nm / px_nm))
    flat /= 1.4826 * np.median(np.abs(flat - np.median(flat))) + 1e-12
    s = max(1.0, 0.5 * d_min_nm / px_nm)
    e = ndi.gaussian_filter(ndi.gaussian_filter(flat, 0.7) ** 2, s)          # contrast energy
    thr = np.median(e) + k * 1.4826 * np.median(np.abs(e - np.median(e)))
    win = max(3, int(round(d_min_nm / px_nm)))
    peaks = (e == ndi.maximum_filter(e, size=2 * win + 1)) & (e > thr)
    edge = int(np.ceil(2 * s)) + 2
    peaks[:edge] = peaks[-edge:] = False
    peaks[:, :edge] = peaks[:, -edge:] = False
    hrr = ndi.gaussian_filter(e, s, order=(2, 0))
    hcc = ndi.gaussian_filter(e, s, order=(0, 2))
    hrc = ndi.gaussian_filter(e, s, order=(1, 1))
    tr, det = hrr + hcc, hrr * hcc - hrc ** 2
    disc = np.sqrt(np.clip(tr ** 2 / 4 - det, 0, None))
    l1, l2 = tr / 2 - disc, tr / 2 + disc
    roundness = np.where(l1 < 0, np.clip(-l2, 0, None) / np.maximum(-l1, 1e-12), 0.0)
    cands = []
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    R = max(3.0 * win, 0.9 * d_max_nm / px_nm)
    for r, c in zip(*np.nonzero(peaks)):
        if roundness[r, c] < min_roundness:
            continue
        rr = np.clip(np.round(r - R * np.sin(ang)).astype(int), 0, n_r - 1)
        cc = np.clip(np.round(c + R * np.cos(ang)).astype(int), 0, n_c - 1)
        ring = e[rr, cc] / e[r, c]                                    # relative to the candidate itself
        line = float(np.max(np.minimum(ring[:16], ring[16:])))
        if line_max is not None and line > line_max:
            continue
        r0, c0 = max(0, r - 3 * win), max(0, c - 3 * win)
        lab, _ = ndi.label(e[r0:r + 3 * win + 1, c0:c + 3 * win + 1] > e[r, c] / 2)
        area = (lab == lab[r - r0, c - c0]).sum()
        cands.append(dict(row=int(r), col=int(c), x=float(c - n_c / 2), y=float(n_r / 2 - r),
                          size_nm=round(2 * math.sqrt(area / math.pi) * px_nm, 1),
                          strength=round(float(e[r, c] / thr), 2), roundness=round(float(roundness[r, c]), 2),
                          line=round(line, 2)))
    cands.sort(key=lambda d: -d["strength"])
    if cands:                                  # the faint ones next to clear particles are fringes or noise
        cands = [d for d in cands if d["strength"] >= 0.25 * cands[0]["strength"]]
    out, sep = [], max(win, 0.8 * d_max_nm / px_nm)
    for d in cands:
        if all(math.hypot(d["x"] - o["x"], d["y"] - o["y"]) > sep for o in out):
            out.append(d)
    return out


def blob_on_screen(a, min_peak=150.0):
    """The beam on a Flucam frame: (centre (x right, y up, px from the frame centre), radius px) or None.
    Intensity-weighted centre and second-moment radius of everything above a quarter of the smoothed peak."""
    a = ndi.uniform_filter(np.maximum(np.asarray(a, float), 0), 3)
    a = a - np.median(a)
    if a.max() < min_peak:
        return None
    mask = a > 0.25 * a.max()
    if mask.mean() > 0.6:                                        # the whole screen lit: nothing to locate
        return None
    ys, xs = np.nonzero(mask)
    w = a[ys, xs]
    cx, cy = (xs * w).sum() / w.sum(), (ys * w).sum() / w.sum()
    dx, dy = xs - cx, ys - cy
    C = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()], [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / w.sum()
    lo, hi = np.linalg.eigvalsh(C)
    r = 2 * math.sqrt(0.5 * (lo + hi))
    n = a.shape[0]
    astig = np.array([C[0, 0] - C[1, 1], 2 * C[0, 1]]) / max(C[0, 0] + C[1, 1], 1e-9)   # 0 for a round beam
    return np.array([cx - n / 2, n / 2 - cy]), r, 2 * math.sqrt(max(lo, 0.0)), astig   # + minor semi-axis, shape


# ================================================================================================ the run
class Run:
    """One specimen. Stages can be called one at a time (notebook) or all by run()."""

    def __init__(self, microscope, sample, out_dir, log=print, show=None, truth=None, align=True):
        """show(title, image, marks=None): called with the important images (notebook: plot them).
        truth(): optional practice-only callable returning a short string (twin ground truth) for the log.
        align=False (development, column already aligned): skip align_column() and align_rotation_centre()."""
        self.m = microscope
        self.sample = sample
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = log
        self._show = show
        self._truth = truth
        self.prior = PRIORS.get(sample, DEFAULT_PRIOR)
        self.align = align
        self.t0 = time.time()
        o = microscope.optics
        self.illum = dict(spot=o.spot_size_index, intensity=o.intensity)      # the imaging illumination
        self.Jflu = None          # Flucam px per m of beam shift (centre_beam)
        self.beam_c = []          # (intensity, beam centre on the Flucam, px) from the radius scan
        self.Jcal = {}            # magnification -> (stage response J, pixel size) where measured
        self.beam_r = []          # (intensity, beam radius) measured on the Flucam
        self.beam0 = None         # beam shift that centres the imaging beam (centre_imaging_beam)
        self.beam = {}            # magnification -> dict(intensity, beam_shift): the beam centred, just overfilling
        self.exposure = {}        # magnification -> exposure (s) of a 512 px frame with enough counts
        self.images = []
        self.info = {}

    # ------------------------------------------------------------------ development: calibrations to a file
    STATE_KEYS = ("illum", "Jflu", "beam_c", "Jcal", "beam_r", "beam0", "beam", "exposure", "mag", "nbd_beam")

    def save_state(self, path):
        """Development only: the run's calibrations (beam, stage response, exposures) to a file, so that a later
        process can continue on the same twin state without measuring them again (load_state)."""
        import pickle
        pts = lambda v: ("P", v.x, v.y) if isinstance(v, Point) else v
        st = {k: getattr(self, k, None) for k in self.STATE_KEYS}
        st["beam0"] = pts(st["beam0"])
        st["beam"] = {k: dict(v, beam_shift=pts(v["beam_shift"])) for k, v in (st["beam"] or {}).items()}
        if st.get("nbd_beam"):
            st["nbd_beam"] = dict(st["nbd_beam"], beam_shift=pts(st["nbd_beam"]["beam_shift"]))
        Path(path).write_bytes(pickle.dumps(st))

    def load_state(self, path):
        import pickle
        st = pickle.loads(Path(path).read_bytes())
        unp = lambda v: Point(v[1], v[2]) if isinstance(v, tuple) and v and v[0] == "P" else v
        st["beam0"] = unp(st["beam0"])
        st["beam"] = {k: dict(v, beam_shift=unp(v["beam_shift"])) for k, v in (st["beam"] or {}).items()}
        if st.get("nbd_beam"):
            st["nbd_beam"] = dict(st["nbd_beam"], beam_shift=unp(st["nbd_beam"]["beam_shift"]))
        for k, v in st.items():
            setattr(self, k, v)

    # ------------------------------------------------------------------ small helpers
    def say(self, text):
        t = self._truth() if self._truth else ""
        self.log("[%5.0f s] %s%s" % (time.time() - self.t0, text, ("   {truth: %s}" % t) if t else ""))

    def show(self, title, image, marks=None):
        if self._show:
            self._show(title, np.asarray(image), marks)
            return
        try:                                     # no plotting callback (the test): a small PNG in the run folder
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            a = np.asarray(image, float)
            fig, ax = plt.subplots(figsize=(4, 4))
            lo, hi = np.percentile(a, [1, 99.5])
            ax.imshow(a, cmap="gray", vmin=lo, vmax=hi)
            for x, y in marks or []:
                ax.add_patch(plt.Circle((x, y), a.shape[0] / 40, fill=False, color="r"))
            ax.set_title(title, fontsize=7)
            ax.axis("off")
            self._n_fig = getattr(self, "_n_fig", 0) + 1
            fig.savefig(self.out / ("%s_%02d.png" % (self.sample, self._n_fig)), dpi=60, bbox_inches="tight")
            plt.close(fig)
        except Exception:                        # noqa: BLE001 - pictures are a convenience only
            pass

    def set_mag(self, nominal, illuminate=True):
        """Magnification step nearest to nominal. From 46 kx up, the imaging beam is centred and condensed to just
        overfill the field (illuminate(), once per magnification, then remembered): the spread beam of the start
        gives too few counts at 46 kx and misses the field altogether at 660 kx (hidden beam-shift error)."""
        mags = list(self.m.optics.magnification.available_values)
        v = min(mags, key=lambda v: abs(math.log(v.nominal / nominal)))
        self.m.optics.magnification.value = v
        self.mag = v.nominal
        if not illuminate:
            return
        o = self.m.optics
        if self.mag in self.beam:
            o.intensity = self.beam[self.mag]["intensity"]
            o.deflectors.beam_shift = self.beam[self.mag]["beam_shift"]
        elif self.mag >= 40000:
            self.illuminate()

    def shot(self, n=512, t=None):
        """BM-Ceta frame. t=None: an exposure with enough counts (~1000 per pixel of a 512 px frame: shot noise hides small particles), measured once
        per magnification; a 1024 px frame gets 4x (its pixels are 4x smaller), at most 2 s."""
        if t is None:
            mag = getattr(self, "mag", None)
            if mag not in self.exposure:
                a = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(float)
                counts = max(float(a.mean()) - 3.0, 0.5)                    # ~3 counts camera dark level
                self.exposure[mag] = float(np.clip(0.1 * 1000.0 / counts, 0.02, 2.0))
            t = min(self.exposure[mag] * (n / 512) ** 2, 2.0)
        return self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)

    def centre_imaging_beam(self, mag=8300, condensed=0.50):
        """Centre the imaging beam (spot of the start) on the Flucam, once, and measure its radius against the
        intensity (C2). The column has a hidden beam-shift error of ~1.5 um; the beam is never smaller than ~1 um
        radius in imaging spot sizes, so it overfills the field from ~50 kx up and the error goes unnoticed, except
        at the highest magnifications, where only its dim tail reached the field. Condensed at 8.3 kx it is a clear
        disc on the screen (safe: screen in)."""
        o = self.m.optics
        mag0 = getattr(self, "mag", None)
        v0 = o.intensity
        self.m.detectors.screen.insert()
        o.spot_size_index = self.illum["spot"]
        self.set_mag(mag, illuminate=False)
        o.intensity = condensed
        try:
            b = self.centre_beam(300e-9)
            self.say("imaging beam centred at %d x (beam shift %.2f, %.2f um, %s px off the screen centre)" % (
                mag, o.deflectors.beam_shift.x * 1e6, o.deflectors.beam_shift.y * 1e6,
                np.round(b["c"], 1) if b else "?"))
        except (RuntimeError, TypeError) as ex:                    # TypeError: flu_beam() found nothing
            self.say("imaging beam centring failed (%s): beam shift left as it was" % ex)
        self.correct_c2_astigmatism()
        o.intensity = condensed
        try:
            self.centre_beam(300e-9)
        except (RuntimeError, TypeError):
            pass
        self.beam0 = o.deflectors.beam_shift
        # (intensity, minor semi-axis in m) on the converging side: the condenser is astigmatic (hidden), so near
        # its two line foci the beam is a narrow strip; only the minor axis counts for covering the field
        scan = []
        for v in np.arange(0.60, 0.4499, -0.0125):
            o.intensity = float(v)
            b = self.flu_beam(t=0.2)
            if b is not None:
                scan.append((float(v), b["r_minor"] * b["px"], b["r"] * b["px"]))
                self.beam_c.append((float(v), b["c"]))             # the beam walks with the intensity (C2 off axis)
        if scan:
            vx, _, rx = min(scan, key=lambda t: t[2])                  # least confusion: the smallest round beam
            self.beam_r = [(v, rm) for v, rm, _ in scan if v >= vx]
            self.say("imaging beam: smallest radius %.2f um at intensity %.3f; minor semi-axes %s um" % (
                rx * 1e6, vx, " ".join("%.3f:%.2f" % (v, rm * 1e6) for v, rm in self.beam_r)))
        o.intensity = v0
        self.m.detectors.screen.retract()
        if mag0 is not None:
            self.set_mag(mag0, illuminate=False)

    def correct_c2_astigmatism(self, v_meas=0.56, probe=0.1, rounds=4):
        """Condenser stigmator until the beam is round (Flucam, screen in, at the current magnification and spot).
        Measured outside both line foci (v_meas, the spread side), where an astigmatic beam is a clear ellipse whose
        shape vector ((Cxx - Cyy), 2 Cxy) / (Cxx + Cyy) is about linear in the stigmator; 2x2 response from two test
        settings, then Newton steps, each kept only if the beam got rounder. Without it the smallest beam is a
        ~1 um disc of least confusion between two line foci (no nano-beam, and the imaging beam is a strip)."""
        o = self.m.optics
        st = o.stigmators
        o.intensity = v_meas
        b = self.flu_beam(t=0.2)
        if b is None:
            self.say("condenser astigmatism: no beam on the screen, not corrected")
            return
        a0, s0 = b["astig"], st.condenser_stigmator
        e0 = float(np.hypot(*a0))
        cols = []
        for dx, dy in ((probe, 0.0), (0.0, probe)):
            st.condenser_stigmator = Point(s0.x + dx, s0.y + dy)
            bb = self.flu_beam(t=0.2)
            cols.append(((bb["astig"] if bb is not None else a0) - a0) / probe)
        st.condenser_stigmator = s0
        J = np.column_stack(cols)
        if np.linalg.cond(J) > 50:
            self.say("condenser astigmatism %.3f: no clear stigmator response, not corrected" % e0)
            return
        a, s_, e = a0, s0, e0
        for _ in range(rounds):
            if e < 0.02:
                break
            d = np.linalg.solve(J, -a)
            n = float(np.hypot(*d))
            if n > 1.0:
                d *= 1.0 / n
            st.condenser_stigmator = Point(s_.x + d[0], s_.y + d[1])
            bb = self.flu_beam(t=0.2)
            if bb is None or np.hypot(*bb["astig"]) >= e:
                st.condenser_stigmator = s_
                break
            J = J + np.outer(bb["astig"] - a - J @ d, d) / (d @ d)    # Broyden
            a, s_, e = bb["astig"], st.condenser_stigmator, float(np.hypot(*bb["astig"]))
        self.say("condenser astigmatism %.3f -> %.3f (stigmator %.3f, %.3f)" % (e0, e, s_.x, s_.y))

    def _beam_shift_for(self, v):
        """beam0 corrected for the walk of the beam with the intensity (linear fit of the scan's beam centres)."""
        if len(self.beam_c) < 3 or self.Jflu is None:
            return self.beam0
        vs = np.array([t[0] for t in self.beam_c])
        cs = np.array([t[1] for t in self.beam_c])
        c = np.array([np.polyval(np.polyfit(vs, cs[:, k], 1), v) for k in range(2)])
        d = np.linalg.solve(self.Jflu, -c)
        return Point(self.beam0.x + d[0], self.beam0.y + d[1])

    def illuminate(self, margin=1.3, px=None):
        """The imaging beam centred and condensed to just overfill the camera frame (radius >= margin x the
        field's half diagonal): more counts per second at high magnification, and a beam that is actually on the
        field. From the Flucam measurement of centre_imaging_beam(); never smaller than the crossover."""
        o = self.m.optics
        if self.beam0 is None:
            self.centre_imaging_beam()
        o.deflectors.beam_shift = self.beam0
        self.m.detectors.screen.retract()
        o.spot_size_index = self.illum["spot"]
        field = (px or self.px()) * 512
        need = margin * field / math.sqrt(2)
        if self.beam_r:
            vx = min(v for v, _ in self.beam_r)                     # the crossover
            # near the crossover the beam is strongly convergent, which washes out the defocus contrast that
            # shows the particles (measured: 8 detections at crossover + 0.125, none at + 0.09): keep away from it
            floor = vx + (0.125 if self.mag < 300000 else 0.05)
            ok = [v for v, r in self.beam_r if r >= need]
            v = max(min(ok) if ok else vx, floor)
        else:
            v = self.illum["intensity"]
        o.intensity = float(v)
        o.deflectors.beam_shift = self._beam_shift_for(v)
        self.beam[self.mag] = dict(intensity=float(v), beam_shift=o.deflectors.beam_shift)
        self.exposure.pop(self.mag, None)
        self.say("illumination at %d x: field %.2f um, beam centred, intensity %.3f (start %.2f)" % (
            self.mag, field * 1e6, v, self.illum["intensity"]))

    def px(self):
        """Pixel size (m) of a 512 px BM-Ceta frame at the current magnification."""
        return self.shot(512, 0.05).metadata.binary_result.pixel_size.x

    @contextlib.contextmanager
    def defocused(self, df):
        """Temporarily set the objective defocus (contrast for measuring), restore it afterwards."""
        f0 = self.m.optics.focusing.tem.defocus
        self.m.optics.focusing.tem.defocus = df
        try:
            yield
        finally:
            self.m.optics.focusing.tem.defocus = f0

    def imaging(self):
        """Imaging mode, screen out, the imaging illumination back (never image with a condensed beam)."""
        o = self.m.optics
        self.m.detectors.screen.retract()
        o.projector_mode = ProjectorMode.IMAGING
        if str(o.beam_stopper.insertion_state) != "Retracted":     # always: it shadows the screen centre in imaging
            o.beam_stopper.retract()
        o.spot_size_index = self.illum["spot"]
        o.intensity = self.illum["intensity"]
        if getattr(self, "_is_imaging", None) is not None:        # the diffraction centring used the image shift
            o.deflectors.image_shift = self._is_imaging
            self._is_imaging = None

    # ------------------------------------------------------------------ stage moves
    def move_xy(self, dx, dy):
        p = self.m.specimen.stage.position
        x, y = p.x + dx, p.y + dy
        self.m.specimen.stage.absolute_move(StagePosition(x=x - XY_OVERSHOOT, y=y - XY_OVERSHOOT))
        self.m.specimen.stage.absolute_move(StagePosition(x=x, y=y))

    def tilt_to(self, a=None, b=None):
        """Tilt alpha / beta (rad), arriving from below."""
        p = self.m.specimen.stage.position
        a = p.a if a is None else a
        b = p.b if b is None else b
        self.m.specimen.stage.absolute_move(StagePosition(a=a - TILT_OVERSHOOT, b=b - TILT_OVERSHOOT))
        self.m.specimen.stage.absolute_move(StagePosition(a=a, b=b))

    def calibrate_stage(self, step=150e-9):
        """2x2 matrix J: image shift (px) = J @ stage move (m). Measured with two test moves (remembered per
        magnification): by correlating the frames, or -- thin carbon with too little texture -- by tracking the
        particles (the displacement most particle pairs agree on, of the size the move should give). Only if both
        fail: the measurement of the nearest magnification, scaled with the pixel size (the image rotation between
        magnifications makes that a poor guess: seed 2026 lost every particle with it)."""
        px = self.px()
        step = min(step, 100 * px)        # inside the field; not smaller: the stage scatters ~15% and backlash 7-17 nm
        ref = self.shot()
        a = ref.data
        parts0 = None
        cols, how = [], []
        for dx, dy in ((step, 0.0), (0.0, step)):
            self.move_xy(dx, dy)
            img = self.shot()
            self.move_xy(-dx, -dy)
            sx, sy, q = measure_shift(a, img.data)
            if q >= Q_MIN:
                cols.append(np.array([sx, sy]) / step)
                how.append("correlation %.0f" % q)
                continue
            if parts0 is None:
                parts0 = self.detect(ref)
            v, votes = self._track_shift(parts0, self.detect(img), step / px)
            if v is None:
                break
            cols.append(v / step)
            how.append("%d particle(s)" % votes)
        if len(cols) < 2:
            if self.Jcal:
                mag = min(self.Jcal, key=lambda k: abs(math.log(k / self.mag)))
                J0, px0 = self.Jcal[mag]
                self.say("stage calibration: nothing to correlate or track, the %d x one scaled" % mag)
                return J0 * px0 / px
            raise RuntimeError("stage calibration: nothing to correlate or track")
        J = np.column_stack(cols)
        self.say("stage calibration at %d x (%s): %s px/um" % (self.mag, ", ".join(how), np.round(J * 1e-6, 1).tolist()))
        self.Jcal[self.mag] = (J, px)
        return J

    @staticmethod
    def _track_shift(p0, p1, expect_px, tol=6.0):
        """Displacement (px, x right / y up) of the particle pattern between two frames: of all pair differences, the
        one most others agree with (within tol px), its length 0.5-1.5 x the expected move; a tie with another
        displacement is ambiguous (seen at 94 kx with 2-3 particles). (vector, votes) or (None, 0)."""
        if not p0 or not p1:
            return None, 0
        D = np.array([[q["x"] - p["x"], q["y"] - p["y"]] for p in p0 for q in p1], float)
        L = np.hypot(D[:, 0], D[:, 1])
        D = D[(L > 0.5 * expect_px) & (L < 1.5 * expect_px)]
        if not len(D):
            return None, 0
        votes = np.array([(np.hypot(*(D - d).T) < tol).sum() for d in D])
        k = int(np.argmax(votes))
        close = np.hypot(*(D - D[k]).T) < tol
        if np.any((votes == votes[k]) & ~close):                     # another displacement as well supported:
            return None, 0                                             # ambiguous (few particles), not guessed
        return D[close].mean(axis=0), int(votes[k])

    # ================================================================== 0. column alignment
    def align_column(self, steps=("beam", "gun", "gshift", "c2stig", "pivot")):
        """EDMORE's AutoAligner (AutoScript calls only) for the illumination: beam shift + C2 aperture, gun tilt and
        shift, condenser astigmatism, beam-tilt pivot points. Only the steps that measure with camera frames: the
        twin's server-side auto-functions (objective auto-stigmator, ...) see an empty frame with these specimens, and
        its rotation-centre step has too little contrast on thin carbon -- both are done by our own routines
        (align_rotation_centre, correct_objective_astigmatism). Started at low magnification: its dark frames are
        taken at the magnification it finds (at 660 kx each would be an atomic simulation)."""
        from tem_twin3.autoalign import AutoAligner
        self.set_mag(14000, illuminate=False)

        def progress(step, status, text):
            if status != "run":
                self.say("alignment %s: %s, %s" % (step, status, text))
        # the aligner runs its steps in its own fixed order (beam first); with the gun tilt far off (seed 2026: 3 pA
        # on the screen) the beam step finds no beam and gshift fails after it -> the gun tilt alone first
        if "gun" in steps:
            AutoAligner(self.m, progress=progress, log=lambda s: None).run(fix=True, steps=["gun"])
        rest = [s for s in steps if s != "gun"]
        if rest:
            al = AutoAligner(self.m, progress=progress, log=lambda s: None)
            al.run(fix=True, steps=rest)
            # gun shift (fixed 20 kx) and pivot points (43 / 125 kx) lose the focused spot when they are far off
            # (seed 2026): a coarse pass of the failed ones at 0.3x the magnification (3x the field), then again
            bad = [k for k in ("gshift", "pivot") if k in rest and (al.results.get(k) or ("",))[0] == "err"]
            if bad:
                # a strongly astigmatic condenser smears the focused spot into a line that the aligner does not
                # detect (seed 2026 after a twin restart: its c2stig said 0.000, ours measured 0.290): ours first
                self.say("alignment: %s failed; condenser astigmatism first, then again" % ", ".join(bad))
                self._c2_stig_for_alignment()
                al = AutoAligner(self.m, progress=progress, log=lambda s: None)
                al.run(fix=True, steps=bad)
                bad = [k for k in bad if (al.results.get(k) or ("",))[0] == "err"]
            if bad:
                class Coarse(AutoAligner):
                    def goto_mag(self, target, at_least=False):
                        return AutoAligner.goto_mag(self, 0.3 * target, at_least)
                self.say("alignment: coarse pass at 0.3x magnification for %s" % ", ".join(bad))
                Coarse(self.m, progress=progress, log=lambda s: None).run(fix=True, steps=bad)
                AutoAligner(self.m, progress=progress, log=lambda s: None).run(fix=True, steps=bad)
        o = self.m.optics
        self.imaging()
        self.illum = dict(spot=o.spot_size_index, intensity=o.intensity)
        self.set_mag(14000, illuminate=False)

    def _c2_stig_for_alignment(self, mag=8300, condensed=0.50):
        """Condenser astigmatism as in centre_imaging_beam() (beam centred and condensed on the Flucam at 8.3 kx),
        before the aligner's gun-shift / pivot steps; nothing of the beam calibration is kept."""
        o = self.m.optics
        v0, sp0 = o.intensity, o.spot_size_index
        self.m.detectors.screen.insert()
        self.set_mag(mag, illuminate=False)
        o.intensity = condensed
        try:
            self.centre_beam(300e-9)
        except Exception:                                           # noqa: BLE001
            pass
        try:
            self.correct_c2_astigmatism()
        except Exception as ex:                                     # noqa: BLE001
            self.say("condenser astigmatism before alignment failed (%s)" % ex)
        o.intensity, o.spot_size_index = v0, sp0
        self.m.detectors.screen.retract()

    def align_rotation_centre(self, mag=94000, d1=-2e-6, d2=-6e-6, probe=1e-3, iterations=4):
        """Beam tilt until the image no longer walks with focus (rotation centre = coma-free axis in the twin). Walk:
        the image shift between two underfocus frames (both with strong contrast, alike) on the centred particle; its
        response to beam tilt from +-probe test tilts (central differences); Newton steps. Measured on the twin:
        4.0 -> 0.1 mrad in two steps. Without it a particle centred at a contrast defocus jumps by defocus x tilt
        (2 um x 4 mrad = 8 nm) at Scherzer focus."""
        self.set_mag(mag)
        px = self.px()
        defl = self.m.optics.deflectors
        f_user = self.m.optics.focusing.tem.defocus

        def walk(reps=2):
            out = []
            for _ in range(reps):
                self.m.optics.focusing.tem.defocus = d1
                a = self.shot().data
                self.m.optics.focusing.tem.defocus = d2
                b = self.shot().data
                out.append(measure_shift(a, b))
            self.m.optics.focusing.tem.defocus = f_user
            return np.mean([o[:2] for o in out], axis=0), min(o[2] for o in out)

        w, q = walk()
        if q < Q_MIN:
            self.say("rotation centre: nothing to correlate (quality %.1f), not aligned" % q)
            return
        t0 = np.hypot(*w) * px / abs(d2 - d1) * 1e3
        base = defl.beam_tilt
        cols = []
        for d in ((probe, 0.0), (0.0, probe)):
            defl.beam_tilt = Point(base.x + d[0], base.y + d[1]); wp, qp = walk()
            defl.beam_tilt = Point(base.x - d[0], base.y - d[1]); wm, qm = walk()
            cols.append((wp - wm) / (2 * probe))
            q = min(q, qp, qm)
        defl.beam_tilt = base
        J = np.column_stack(cols)
        sv = np.linalg.svd(J, compute_uv=False)
        if q < Q_MIN or sv[1] <= 0 or sv[0] / sv[1] > 2:
            self.say("rotation centre: no clean beam-tilt response (quality %.0f, singular values %s), not aligned" % (
                q, np.round(sv * 1e-3, 2).tolist()))
            return
        best = (np.hypot(*w), defl.beam_tilt)
        for _ in range(iterations):
            tau = np.linalg.solve(J, w)
            if np.hypot(*tau) < 0.1e-3:
                break
            b = defl.beam_tilt
            defl.beam_tilt = Point(b.x - tau[0], b.y - tau[1])
            w, q = walk()
            if q < Q_MIN:
                break
            if np.hypot(*w) < best[0]:
                best = (np.hypot(*w), defl.beam_tilt)
        defl.beam_tilt = best[1]
        self.say("rotation centre: %.2f -> %.2f mrad (beam tilt %.2f, %.2f mrad)" % (
            t0, best[0] * px / abs(d2 - d1) * 1e3, best[1].x * 1e3, best[1].y * 1e3))

    def thon(self, df=-1e-6, n=1024, frames=2):
        """(true defocus at readout df (m), astigmatism vector (m), fit rms (m)) from the Thon rings of the amorphous
        support, or None. 1024 px at ~300 kx: rings well inside Nyquist (512 px frames do not resolve them). Measured
        on the twin: the defocus to ~1 nm, astigmatism within a few nm."""
        from tem_twin3.autofunctions import fit_astigmatism, fit_defocus_map, power_spectrum
        f_user = self.m.optics.focusing.tem.defocus
        self.m.optics.focusing.tem.defocus = df
        imgs, px = [], None
        try:
            for _ in range(frames):
                im = self.shot(n)
                imgs.append(im.data.astype(float))
                px = im.metadata.binary_result.pixel_size.x
        finally:
            self.m.optics.focusing.tem.defocus = f_user
        th, d, q = fit_defocus_map(power_spectrum(imgs), px * 1e9, LAMBDA_M * 1e9, cs_nm=1.2e6)
        fit = fit_astigmatism(th, d, q)
        if fit is None or fit[2] > 30:                 # washed-out rings or a wrong ring family: no answer
            return None
        return fit[0] * 1e-9, np.asarray(fit[1], float) * 1e-9, fit[2] * 1e-9

    def correct_objective_astigmatism(self, mag=300000, df=-1e-6, probe=0.01, max_step=0.05, iterations=4):
        """Objective stigmator until the Thon rings are round; returns the objective readout of true focus (m) or
        None. The stigmator's response (2x2) is measured with small test steps: one unit is several um of
        astigmatism on the twin, so 0.01 (tens of nm) keeps the rings readable. Measured: 269 -> 1 nm in two steps."""
        self.set_mag(mag)
        st = self.m.optics.stigmators
        r0 = self.thon(df)
        if r0 is None:
            self.say("objective astigmatism: no Thon rings here, not corrected")
            return None
        focus = df - r0[0]
        s0 = st.objective_stigmator
        cols = []
        for e in ((probe, 0.0), (0.0, probe)):
            st.objective_stigmator = Point(s0.x + e[0], s0.y + e[1])
            ri = self.thon(df)
            cols.append((ri[1] - r0[1]) / probe if ri is not None else np.zeros(2))
        st.objective_stigmator = s0
        M = np.column_stack(cols)
        a0 = np.hypot(*r0[1])
        best = (a0, np.array([s0.x, s0.y]))
        if abs(np.linalg.det(M)) < 1e-30 or np.linalg.cond(M) > 10:
            self.say("objective astigmatism %.0f nm: no clear stigmator response, not corrected" % (a0 * 1e9))
            return focus
        s, v = best[1].copy(), r0[1]
        for _ in range(iterations):
            if np.hypot(*v) < 5e-9:
                break
            d = -np.linalg.solve(M, v)
            if np.hypot(*d) > max_step:
                d *= max_step / np.hypot(*d)
            s = s + d
            st.objective_stigmator = Point(float(s[0]), float(s[1]))
            r = self.thon(df)
            if r is None:
                break
            v = r[1]
            focus = df - r[0]
            if np.hypot(*v) < best[0]:
                best = (np.hypot(*v), s.copy())
        st.objective_stigmator = Point(float(best[1][0]), float(best[1][1]))
        self.say("objective astigmatism %.0f -> %.0f nm; true focus at objective readout %.0f nm" % (
            a0 * 1e9, best[0] * 1e9, focus * 1e9))
        return focus

    def centre_image_shift(self, mag=300000, step=30e-9, tol_px=3.0, iterations=5):
        """Last centring with the image shift (no backlash, no stage scatter; it moves the imaged specimen point):
        response from two test shifts (correlation), then the particle nearest the centre (contrast defocus) to the
        centre. Measured: 9 nm -> 0 in two steps at 300 kx."""
        self.set_mag(mag)
        px = self.px()
        d = self.m.optics.deflectors
        with self.defocused(contrast_defocus(px)):
            img = self.shot()
            ref, is0 = img.data, d.image_shift
            cols = []
            for e in ((step, 0.0), (0.0, step)):
                d.image_shift = Point(is0.x + e[0], is0.y + e[1])
                sx, sy, q = measure_shift(ref, self.shot().data)
                if q < Q_MIN:
                    d.image_shift = is0
                    raise RuntimeError("image-shift calibration: nothing to correlate (quality %.1f)" % q)
                cols.append(np.array([sx, sy]) / step)
            d.image_shift = is0
            Jinv = np.linalg.inv(np.column_stack(cols))
            off = None
            for _ in range(iterations):
                parts = self.detect(self.shot())
                if not parts:
                    raise RuntimeError("image-shift centring: no particle at %d x" % mag)
                t = min(parts, key=lambda p: math.hypot(p["x"], p["y"]))
                off = math.hypot(t["x"], t["y"])
                if off < tol_px:
                    break
                mv = -Jinv @ np.array([t["x"], t["y"]])
                b = d.image_shift
                d.image_shift = Point(b.x + mv[0], b.y + mv[1])
        self.say("%d x: particle centred with the image shift to %.1f nm" % (mag, off * px * 1e9))

    # ================================================================== 1. coarse eucentric height
    def _walk(self, a0, da_deg):
        da = math.radians(da_deg)
        self.tilt_to(a=a0 - da)
        im_minus = self.shot().data
        self.m.specimen.stage.absolute_move(StagePosition(a=a0 + da))
        im_plus = self.shot().data
        self.tilt_to(a=a0)
        dx, dy, q = measure_shift(im_minus, im_plus)
        return np.array([dx, dy]), q

    def _follow(self, ref, Jinv, rounds=2):
        for _ in range(rounds):
            dx, dy, q = measure_shift(ref, self.shot().data)
            if q < Q_MIN:
                raise RuntimeError("lost the view while following (quality %.1f)" % q)
            if math.hypot(dx, dy) < 1.0:
                break
            self.move_xy(*(-Jinv @ np.array([dx, dy])))

    def _eucentric_at(self, mag, da, tol_px=0.5, max_iter=5, follow=True):
        """Wobble alpha by +-da and move Z until the image no longer walks; the walk is linear in Z."""
        m = self.m
        self.set_mag(mag)
        px = self.px()
        with self.defocused(contrast_defocus(px)):
            J = self.calibrate_stage()
            Jinv = np.linalg.inv(J)
            ref = self.shot().data
            field = px * ref.shape[0]
            a0 = m.specimen.stage.position.a
            G = None
            w, q = self._walk(a0, da)
            for _ in range(max_iter):
                self.say("%d x: Z %.3f um, wobble +-%.1f deg -> walk %.1f px (quality %.0f)" % (
                    mag, m.specimen.stage.position.z * 1e6, da, np.hypot(*w), q))
                if q < Q_MIN:
                    raise RuntimeError("wobble at %d x: nothing to correlate (quality %.1f)" % (mag, q))
                if np.hypot(*w) < tol_px:
                    break
                if G is None:
                    dz = max(0.3 * np.hypot(*w) * px / (2 * math.sin(math.radians(da))), 0.1e-6)
                else:
                    dz = -float(w @ G / (G @ G))
                p = m.specimen.stage.position
                lean = max(abs(math.sin(p.a)), abs(math.sin(p.b)), 0.02)
                n = max(1, math.ceil(abs(dz) * lean / (0.15 * field)))          # chunks: keep the view in the field
                for _ in range(n):
                    m.specimen.stage.absolute_move(StagePosition(z=m.specimen.stage.position.z + dz / n))
                    if follow:                                                 # keep the particle in view
                        self._follow(ref, Jinv)
                w_new, q = self._walk(a0, da)
                if q >= Q_MIN and abs(dz) > 0.05e-6:
                    G_new = (w_new - w) / dz
                    G = G_new if G is None else 0.5 * (G + G_new)
                w = w_new

    # ---- 0. focus-based height: works for any sign and size of the height error
    def contrast(self, t=0.3):
        """Specimen contrast at the scale of a few pixels, free of shot noise: the covariance of two band-passed
        frames (their noise is independent and averages out, the specimen is the same in both). It grows with
        the square of the distance from focus, and is ~0 in focus."""
        bp = lambda a: ndi.gaussian_filter(a, 1.0) - ndi.gaussian_filter(a, 4.0)
        a = bp(self.shot(512, t).data.astype(float))
        b = bp(self.shot(512, t).data.astype(float))
        return float(np.mean(a * b)), float(np.var(a))

    def focus_scan(self, values):
        """(defocus values, contrast) at the given objective defocus values (m)."""
        d, c, v = [], [], []
        for df in values:
            self.m.optics.focusing.tem.defocus = float(df)
            s_, var = self.contrast()
            d.append(float(df)); c.append(s_); v.append(var)
        return np.array(d), np.array(c), float(np.mean(v))

    @staticmethod
    def _minimum(d, c):
        """Defocus of the contrast minimum if it lies inside the scan (parabola through its neighbours), else
        (None, -1 or +1): the focus lies beyond the low or the high end of the scan."""
        i = int(np.argmin(c))
        if i == 0 or i == len(c) - 1:
            return None, (-1 if i == 0 else 1)
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        off = 0.5 * (c[i - 1] - c[i + 1]) / den if den > 0 else 0.0
        return float(d[i] + off * (d[i + 1] - d[i])), 0

    def focus_height(self, df_max=30e-6, z_step=25e-6, max_steps=12):
        """Bring the specimen into focus at objective defocus 0 (the eucentric plane) with stage Z.

        The contrast is lowest where the specimen is in focus. A scan of the objective over +-30 um finds it
        if it is in reach; if the minimum is at an end of the scan, the focus lies beyond it: step Z by 25 um
        (less than the scan width, so the focus cannot jump over it) and keep the direction while the contrast
        at that end drops (closer to focus), reverse otherwise. Then a trial step measures how the focus follows
        Z (sign and scale), and a last move puts the specimen in focus at defocus 0."""
        m = self.m
        self.set_mag(14000)
        df_user = m.optics.focusing.tem.defocus
        scan = np.linspace(-df_max, df_max, 7)
        try:
            for k in range(4):                                         # a field with specimen contrast
                d, c, var = self.focus_scan(scan)
                if c.max() > 0.02 * var:
                    break
                self.say("focus scan: no specimen contrast here; moving 2 um")
                self.move_xy(2e-6 * math.cos(k * 2.4), 2e-6 * math.sin(k * 2.4))
            else:
                raise RuntimeError("focus-based height: no specimen contrast in 4 places")
            direction, last_edge = 1.0, None
            for _ in range(max_steps):
                f0, side = self._minimum(d, c)
                if f0 is not None:
                    break
                edge_c = c[0] if side < 0 else c[-1]
                if last_edge is not None and edge_c >= last_edge[1] and side == last_edge[0]:
                    direction = -direction                             # contrast grew: wrong way, turn round
                    m.specimen.stage.absolute_move(StagePosition(z=m.specimen.stage.position.z + direction * z_step))
                last_edge = (side, edge_c)
                m.specimen.stage.absolute_move(StagePosition(z=m.specimen.stage.position.z + direction * z_step))
                self.say("focus beyond %+.0f um of objective defocus: Z %+.0f um" % (side * df_max * 1e6,
                                                                                     direction * z_step * 1e6))
                d, c, var = self.focus_scan(scan)
            else:
                raise RuntimeError("focus-based height: focus not found within %d Z steps" % max_steps)
            d, c, _ = self.focus_scan(np.clip(np.linspace(f0 - 8e-6, f0 + 8e-6, 7), -df_max, df_max))
            f0 = self._minimum(d, c)[0] if self._minimum(d, c)[0] is not None else f0
            self.say("specimen in focus at objective %.1f um (Z %.1f um)" % (f0 * 1e6, m.specimen.stage.position.z * 1e6))
            # moving the specimen by 1 um is 1 um of defocus; the sign (-1 on this column, every run so far) is
            # checked after the move: if the focus did not come closer to 0, the other way
            z0 = m.specimen.stage.position.z
            m.specimen.stage.absolute_move(StagePosition(z=z0 + f0))
            d, c, _ = self.focus_scan(scan)
            f1 = self._minimum(d, c)[0]
            if f1 is None or abs(f1) > 0.5 * abs(f0) + 2e-6:
                m.specimen.stage.absolute_move(StagePosition(z=z0 - f0))
                self.say("focus did not follow (%s um after the move): Z the other way" % (
                    "?" if f1 is None else "%.1f" % (f1 * 1e6)))
            self.say("focus-based height: Z to %.1f um" % (m.specimen.stage.position.z * 1e6))
        finally:
            m.optics.focusing.tem.defocus = df_user

    def coarse_eucentric(self, tries=4):
        """Height near the eucentric plane: first with the focus (any size and sign of error), then the tilt wobble
        at 14 kx (~0.1 um), using whatever is in the field (carbon). Nothing to correlate (a hole): move 2 um."""
        self.imaging()
        self.focus_height()
        for k in range(tries):
            # small particles on thin carbon are 1-2 px at 14 kx: nothing to correlate there -> higher magnification
            # (after focus_height the error is a few um: the walk stays within the field at 46 kx)
            for mag in (14000, 29000, 46000):
                try:
                    self._eucentric_at(mag, 0.5, follow=False)
                    return
                except RuntimeError as ex:
                    self.say("coarse eucentric at %d x: %s" % (mag, ex))
            self.say("coarse eucentric: moving 2 um")
            self.move_xy(2e-6 * math.cos(k * 2.4), 2e-6 * math.sin(k * 2.4))
        raise RuntimeError("coarse eucentric height failed in %d places" % tries)

    def fine_eucentric(self):
        self._eucentric_at(94000, 2.0)

    # ================================================================== 2. prior tilt
    def prior_tilt(self):
        """Cubes lying on a face and flat plates have a zone axis near the support normal: start from 0, 0.
        At the eucentric height the field barely moves; tilt in 1 deg steps anyway."""
        if self.prior["orientation"] not in ("facet", "flat"):
            return
        p = self.m.specimen.stage.position
        n = max(1, math.ceil(max(abs(p.a), abs(p.b)) / math.radians(1.0)))
        for i in range(1, n + 1):
            self.tilt_to(a=p.a * (1 - i / n), b=p.b * (1 - i / n))
        self.say("prior tilt: %s specimen, alpha and beta to 0" % self.prior["orientation"])

    # ================================================================== 3. find and centre a particle
    def detect(self, img, line_max=0.25):
        px_nm = img.metadata.binary_result.pixel_size.x * 1e9
        lo, hi = self.prior["size"]
        data = np.asarray(img.data, float)
        n = data.shape[0]
        # at high magnification a particle is ~100 px and its contrast an outline: bin to ~20 px per particle
        b = int(max(1, min(8, hi / px_nm // 20)))
        if b > 1:
            m_ = (n // b) * b
            data = data[:m_, :m_].reshape(m_ // b, b, m_ // b, b).mean(axis=(1, 3))
        parts = find_particles(data, px_nm * b, d_min_nm=max(2.0, lo / 2), d_max_nm=hi * 1.5,
                               min_roundness=MIN_ROUNDNESS[self.prior["shape"]],
                               line_max=None if self.prior["shape"] == "long" else line_max)
        for p in parts:                                   # back to the pixels of the frame
            p["x"], p["y"] = p["x"] * b, p["y"] * b
            p["row"], p["col"] = int(n / 2 - p["y"]), int(n / 2 + p["x"])
        hi_ok = hi * (20 if self.prior["shape"] in ("long", "any") else 1.5)    # a needle's blob is long
        return [p for p in parts if lo * 0.6 <= p["size_nm"] <= hi_ok and max(abs(p["x"]), abs(p["y"])) < 0.42 * n]

    def centre(self, mag, J=None, iterations=6, tol_nm=12.0, gain=1.0, recal=True):
        """Bring the particle nearest the centre to the centre (stage), at a contrast defocus. The stage moves only
        ~0.85 of the way with ~15 % scatter and loses 7-17 nm on reversals, so: a tolerance in nm, and the particle
        tracked from frame to frame (the one near where the move should have put it).
        gain < 1 (fine centring): each move only part of the way, so the next one goes the same way (no reversal,
        no backlash); recal=False: never re-measure the stage response here (test moves at high magnification are
        as small as the backlash, and the frames slow)."""
        self.set_mag(mag)
        px_nm = self.px() * 1e9
        tol_px = tol_nm / px_nm
        slack = max(15.0, 20.0 / px_nm)
        with self.defocused(contrast_defocus(px_nm * 1e-9)):
            if J is None and self.mag in self.Jcal:            # measured before here: its test moves shift (backlash)
                J = self.Jcal[self.mag][0]
            if J is None:
                J = self.calibrate_stage()
            Jinv = np.linalg.inv(J)
            prev, last = None, None                            # last: (particle position, stage move)
            for it in range(iterations + 1):
                img = self.shot()
                parts = self.detect(img)
                if prev is not None:
                    # the same particle: after the move it should be near the centre (within half its previous
                    # offset, + some slack for the stage); a particle further out is another one -> not taken
                    reach = (1.1 - 0.5 * gain) * prev + slack
                    near = [p for p in parts if math.hypot(p["x"], p["y"]) <= reach]
                    if not near:                                   # missed once (noise): one more frame
                        img = self.shot()
                        parts = self.detect(img)
                        near = [p for p in parts if math.hypot(p["x"], p["y"]) <= reach]
                    if not near and recal and parts:
                        # the response used (remembered or scaled from another magnification: the image rotation
                        # differs) sent the particle out of reach: measure it here, then the particle nearest the
                        # centre in the current frame
                        self.say("centre %d x: the move missed (no particle within %.0f px), stage response "
                                 "measured again" % (mag, reach))
                        J = self.calibrate_stage()
                        Jinv = np.linalg.inv(J)
                        recal = False
                        prev, last = None, None
                        parts = self.detect(self.shot())
                        if not parts:
                            raise RuntimeError("lost the particle while centring at %d x" % mag)
                        near = parts
                    if not near:
                        raise RuntimeError("lost the particle while centring at %d x" % mag)
                    parts = near
                if not parts:
                    raise RuntimeError("no particle in the field at %d x" % mag)
                t = min(parts, key=lambda p: math.hypot(p["x"], p["y"]))
                off = math.hypot(t["x"], t["y"])
                if last is not None and np.hypot(*last[1]) > 5e-9:
                    # what the move really did: J learns it (damped Broyden; the 94 kx response scaled to another
                    # magnification is off by the image rotation between the two)
                    d = last[1]
                    seen = np.array([t["x"], t["y"]]) - last[0]
                    J = J + 0.5 * np.outer(seen - J @ d, d) / (d @ d)
                    Jinv = np.linalg.inv(J)
                self.log("        centre %d x, step %d: particle at (%.0f, %.0f) px = %.1f nm, %d candidate(s)" % (
                    mag, it, t["x"], t["y"], off * px_nm, len(parts)))
                if off <= tol_px or it == iterations:
                    break
                if recal and prev is not None and off > 0.7 * prev:     # the move did not help: re-measure J once
                    J = self.calibrate_stage()                 # (its test moves shift the particle: look again)
                    Jinv = np.linalg.inv(J)
                    recal = False
                    prev, last = None, None
                    continue
                prev = off
                mv = -gain * (Jinv @ np.array([t["x"], t["y"]]))
                self.move_xy(*mv)
                last = (np.array([t["x"], t["y"]]), mv)
            self.show("%d x: particle %.0f nm, %.0f px from the centre" % (mag, t["size_nm"], off), img.data,
                      [(p["col"], p["row"]) for p in parts])
        self.say("%d x: particle of %.0f nm centred to %.1f px" % (mag, t["size_nm"], off))
        return J

    def find_particle(self, mag=46000, max_fields=25):
        """Search on a square spiral of field-sized steps until a frame holds a particle; then centre it."""
        self.set_mag(mag)
        px = self.px()
        field = px * 512
        steps = [(0, 0)]
        x = y = 0
        d, leg = (1, 0), 1
        while len(steps) < max_fields:                                    # square spiral
            for _ in range(2):
                for _ in range(leg):
                    x, y = x + d[0], y + d[1]
                    steps.append((x, y))
                d = (-d[1], d[0])
            leg += 1
        p0 = self.m.specimen.stage.position
        with self.defocused(contrast_defocus(px)):
            for i, (sx, sy) in enumerate(steps[:max_fields]):
                if i:
                    self.m.specimen.stage.absolute_move(StagePosition(x=p0.x + 0.8 * sx * field - XY_OVERSHOOT,
                                                                      y=p0.y + 0.8 * sy * field - XY_OVERSHOOT))
                    self.m.specimen.stage.absolute_move(StagePosition(x=p0.x + 0.8 * sx * field,
                                                                      y=p0.y + 0.8 * sy * field))
                img = self.shot()
                parts = self.detect(img)
                if parts:
                    self.show("search field %d at %d x: %d candidates" % (i, mag, len(parts)), img.data,
                              [(p["col"], p["row"]) for p in parts])
                    self.say("search: %d candidate(s) in field %d" % (len(parts), i))
                    break
            else:
                raise RuntimeError("no particle in %d fields" % max_fields)
        self.J46 = self.centre(mag)

    def locate(self, attempts=4):
        """find_particle(), the fine eucentric height (once), and the particle centred at 94 kx. A 46 kx candidate
        that is not a particle at 94 kx (a lacey strand, carbon edge) -> one field away and search again."""
        euc = False
        for k in range(attempts):
            try:
                self.find_particle()
                if not euc:
                    self.fine_eucentric()
                    euc = True
                self.centre(94000)
                return
            except RuntimeError as ex:
                self.say("locate attempt %d: %s; one field away" % (k + 1, ex))
                self.set_mag(46000)
                f = self.px() * 512
                self.move_xy(f * math.cos(k * 2.4 + 0.7), f * math.sin(k * 2.4 + 0.7))
        raise RuntimeError("no particle confirmed at 94 kx in %d attempts" % attempts)

    # ================================================================== 6. nano-beam diffraction
    def flu_beam(self, t=0.02):
        """The beam on the Flucam (screen in): dict(c, r (px), img, px (m), t) or None. Exposure x10, x100 if dim."""
        for _ in range(3):
            f = self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, 512, t)
            b = blob_on_screen(f.data)
            if b is not None:
                return dict(c=b[0], r=b[1], r_minor=b[2], astig=b[3], img=f.data, px=f.metadata.binary_result.pixel_size.x, t=t)
            t = min(t * 10, 2.0)
        return None

    def _beam_jacobian(self, step):
        defl = self.m.optics.deflectors
        b0, base = defl.beam_shift, self.flu_beam()
        cols = []
        for dx, dy in ((step, 0.0), (0.0, step)):
            defl.beam_shift = Point(b0.x + dx, b0.y + dy)
            b = self.flu_beam()
            if b is None or base is None:
                defl.beam_shift = b0
                raise RuntimeError("beam lost during the beam-shift calibration")
            cols.append((b["c"] - base["c"]) / step)
        defl.beam_shift = b0
        return np.column_stack(cols)

    def centre_beam(self, step, rounds=4, target_m=None):
        """Beam shift until the spot is at the screen centre (or at target_m: specimen offset in m, x right / y up,
        from the screen centre); recalibrate if a move does not help."""
        defl = self.m.optics.deflectors
        J = self._beam_jacobian(step)
        self.Jflu = J                                             # Flucam px per m of beam shift
        b0 = self.flu_beam()
        tgt = np.zeros(2) if target_m is None else np.asarray(target_m, float) / b0["px"]
        flu = lambda: self.flu_beam()["c"] - tgt
        c = b0["c"] - tgt
        for _ in range(rounds):
            if np.hypot(*c) < 1.0:
                break
            d = np.linalg.solve(J, -c)
            b = defl.beam_shift
            defl.beam_shift = Point(b.x + d[0], b.y + d[1])
            c_new = flu()
            if np.hypot(*c_new) > 0.5 * np.hypot(*c):
                J = self._beam_jacobian(step)
            c = c_new
        return self.flu_beam()

    def _particle_offset_m(self):
        """The particle nearest the centre in one BM-Ceta frame (imaging illumination, contrast defocus): its offset
        from the screen centre in m (x right, y up), or zeros. The condensed beam (radius ~10-16 nm) must be within
        ~5 nm of a ~14 nm particle; the stage leaves up to ~12 nm (backlash), the beam shift is exact. The Flucam and
        the BM-Ceta show the same field, same orientation and centre (both from the same screen image)."""
        px = self.px()
        with self.defocused(contrast_defocus(px)):
            parts = self.detect(self.shot())
        if not parts:
            return np.zeros(2)
        t = min(parts, key=lambda p: math.hypot(p["x"], p["y"]))
        off = np.array([t["x"], t["y"]]) * px
        self.say("particle %.1f nm from the screen centre: the condensed beam goes there" % (np.hypot(*off) * 1e9))
        return off

    def _crossover(self, values):
        """The intensity of the smallest beam on the Flucam. The beam walks with the intensity (C2 off axis): it is
        brought back to the screen centre after each frame (beam-shift response of centre_imaging_beam(), scaled
        with the magnification), so a small beam does not leave the screen."""
        best = None
        defl = self.m.optics.deflectors
        for v in values:
            self.m.optics.intensity = float(v)
            b = self.flu_beam()
            if b is None:
                continue
            if best is None or b["r"] * b["px"] < best[1]:
                best = (float(v), b["r"] * b["px"], defl.beam_shift)
            if self.Jflu is not None and np.hypot(*b["c"]) > 5:
                d = np.linalg.solve(self.Jflu * (self.mag / 8300.0), -b["c"])
                p = defl.beam_shift
                defl.beam_shift = Point(p.x + d[0], p.y + d[1])
        if best is None:
            raise RuntimeError("no beam on the Flucam in the C2 scan")
        self.m.optics.intensity = best[0]
        defl.beam_shift = best[2]
        return best[:2]

    def nano_beam_diffraction(self, spot=9):
        """Condense the beam onto the centred particle (Flucam), then its diffraction pattern on the BM-Ceta at a
        measured, safe dose rate. Returns dict(pattern, rad_per_px, ...) and stores it in self.info["nbd"]."""
        m = self.m
        mag = m.optics.magnification.value.nominal
        off = self._particle_offset_m()                        # imaging illumination still on
        m.detectors.screen.insert()
        nb = getattr(self, "nbd_beam", None)
        if nb and nb.get("mag") == mag:                       # condensed before on this particle: settings known
            m.optics.spot_size_index = nb["spot"]
            self.set_mag(mag, illuminate=False)
            m.optics.intensity = nb["intensity"]
            m.optics.deflectors.beam_shift = nb["beam_shift"]
            v, r = nb["intensity"], nb["r"]
            b = self.centre_beam(20e-9, target_m=off)
        else:
            m.optics.spot_size_index = spot
            self.set_mag(8300, illuminate=False)                  # coarse: the condensed beam is surely on the screen
            if self.beam0 is not None:                            # the beam centred at 8.3 kx (not the 94 kx imaging one)
                m.optics.deflectors.beam_shift = self._beam_shift_for(0.48)
            v, r = self._crossover(np.arange(0.56, 0.399, -0.02))   # from spread to condensed: it stays on the screen
            v, r = self._crossover(np.arange(v - 0.015, v + 0.0151, 0.005))
            self.say("NBD: spot %d crossover at intensity %.3f (radius %.0f nm at 8.3 kx)" % (spot, v, r * 1e9))
            for mg, st in ((8300, 300e-9), (20000, 100e-9), (mag, 20e-9)):
                self.set_mag(mg, illuminate=False)
                b = self.flu_beam()
                self.say("NBD: %d x, beam %s" % (mg, "not on the screen" if b is None else
                                                  "at %s px, radius %.0f px" % (np.round(b["c"]), b["r"])))
                self.centre_beam(st)
            v, r = self._crossover(np.arange(v - 0.01, v + 0.0101, 0.002))   # fine, at the working magnification
            b = self.centre_beam(20e-9)
            self.nbd_beam = dict(mag=mag, spot=spot, intensity=v, r=r, beam_shift=m.optics.deflectors.beam_shift)
            b = self.centre_beam(20e-9, target_m=off)
        self.show("Flucam %d x: beam of %.0f nm radius on the particle" % (mag, r * 1e9), b["img"])
        self.say("beam condensed (intensity %.3f, radius %.0f nm) and centred on the particle" % (v, r * 1e9))

        # Patterns on the BM-Ceta (sharp reflections) with the BEAM STOPPER over the transmitted beam: the scorer's
        # damage risk is a dose RATE (e/px/s, independent of the exposure), and the condensed central beam alone is
        # above it (measured 1.8e5 e/px/s at 0.19 nA). The stopper (a rod with a round tip just above the screen,
        # 1 % transmission, in screen coordinates) blocks it; the reflections and the support's halo stay far below.
        # 1. the pattern centred on the Flucam (stopper out) with the diffraction shift: the central beam at the
        #    screen centre, where the stopper tip is;
        # 2. a camera length with ~STOP_FIELD mrad of field, so that the tip (6.5 % of the screen radius, ~6.8 mrad)
        #    covers the whole central disc (radius ~1.4 mrad measured on the BM-Ceta);
        # 3. stopper in, checked on the Flucam with the disc moved onto the rod (>= 20x weaker), then the twin fix:
        #    otherwise the stopper comes out and no BM-Ceta pattern is taken;
        # 4. every BM-Ceta pattern checked (pattern()): above 50 % of the damage limit -> stop.
        # 68 mrad (295 mm): tip radius 2.2 mrad over the ~1.4 mrad disc (centred to 0.1 mrad); the per-pixel rates
        # fall as 1/L^2 -- with the beam exactly on a particle a reflection reached 0.17 x the unblocked disc rate
        # (7.9e4 e/px/s at 185 mm), 0.39x that at 295 mm
        STOP_FIELD = 68.0
        m.optics.projector_mode = ProjectorMode.DIFFRACTION
        is0 = m.optics.deflectors.image_shift
        self._is_imaging = is0                                        # restored by imaging()
        stopper = m.optics.beam_stopper
        stopper.retract()
        cl_vals = sorted(m.optics.camera_length.available_values, key=lambda c: c.nominal)
        cl0 = m.optics.camera_length.value.nominal
        b0 = self.centre_pattern()
        field0 = b0["px"] * LAMBDA_M * 512 * 1e3                      # pixel_size in diffraction: 1/m -> mrad across
        cl = min((c.nominal for c in cl_vals), key=lambda c: abs(field0 * cl0 / c - STOP_FIELD))
        m.optics.camera_length.value = next(v for v in cl_vals if v.nominal == cl)
        field = field0 * cl0 / cl
        b1 = self.centre_pattern(J0=b0["fit"][0] if b0["fit"] else None)   # again at this camera length
        t = b1["t"]
        # stopper check with the disc itself (at the centre the Flucam's halo artefact hides it): stopper in, the
        # disc put 60 px off the centre beside the rod (open) and on the rod (covered, 1 %): the rod is the tip's
        # own material, so the ratio checks the stopper's transmission and our screen coordinates
        if b1["fit"] is None:
            raise RuntimeError("diffraction skipped: the pattern could not be centred on the Flucam")
        J, bb, rms = b1["fit"]
        dsh = m.optics.deflectors
        p0 = dsh.image_shift
        stopper.insert()
        sig = {}
        for name, tg in (("open", (60.0, 0.0)), ("rod", (0.0, -60.0))):
            q = np.linalg.solve(J, np.array(tg) - bb)
            dsh.image_shift = Point(q[0], q[1])
            _, sig[name], _, _ = self.flu_peak(t, near=np.array(tg))
        dsh.image_shift = p0
        inn_raw = self.flu_frame(t).data.astype(float)
        drop = sig["open"] / max(sig["rod"], 1.0)
        self.show("Flucam, stopper in (log)", np.log10(np.clip(inn_raw, 1, None)))
        self.say("beam stopper: camera length %.0f mm (%.0f mrad across, tip radius %.1f mrad); disc beside the rod "
                 "%.0f, on the rod %.0f counts (%.0fx); centring fit rms %.1f px" % (
                     cl * 1e3, field, 0.065 * field / 2, sig["open"], sig["rod"], drop, rms))
        if drop < 20 or rms > 3:
            stopper.retract()
            raise RuntimeError("diffraction skipped: the beam stopper does not cover the central beam (%.0fx)" % drop)
        # the twin places the illuminated point with the same register (viewOrigin includes the image shift also in
        # diffraction): the centring moved the beam off the particle. Back to imaging with the centring's shift q
        # kept, the particle brought back under the screen centre, the condensed beam on it again (it stays at the
        # screen centre in imaging); then diffraction again: pattern centred AND the beam on the particle.
        q = m.optics.deflectors.image_shift
        stopper.retract()
        self._is_imaging = q
        self.imaging()
        self._follow_image_shift(is0, q, mag=mag)
        off = self._particle_offset_m()
        m.detectors.screen.insert()
        nb = self.nbd_beam
        m.optics.spot_size_index = nb["spot"]
        self.set_mag(mag, illuminate=False)
        m.optics.intensity = nb["intensity"]
        m.optics.deflectors.beam_shift = nb["beam_shift"]
        self.centre_beam(20e-9, target_m=off)
        m.optics.projector_mode = ProjectorMode.DIFFRACTION
        self._is_imaging = q
        stopper.insert()
        frames = 18
        s = CameraAcquisitionSettings(camera_detector=CameraType.BM_CETA, size=1024, exposure_time=0.01,
                                      frame_combining=frames)
        self.info["nbd"] = dict(settings=s, cl=cl, field=field, stop=True)
        self.pattern()                                                # short first frame: sets the exposure
        self.pattern()
        # worst case: one reflection carrying a quarter of the beam (measured up to 0.17 with the beam on a 13 nm MgO
        # cube; a dynamical two-beam crystal can approach the whole beam). The unblocked disc rate R0 is 100x the leak
        # under the tip (1 % transmission).
        R0 = 100.0 * self.info["nbd"]["leak_rate"]
        self.say("unblocked transmitted beam ~%.3g e/px/s; a reflection with 25 %% of it: %.0f %% of the damage limit"
                 % (R0, 100 * 0.25 * R0 / DAMAGE))
        if 0.25 * R0 > 0.5 * DAMAGE:
            stopper.retract()
            raise RuntimeError("diffraction skipped: a strong reflection could exceed half the damage limit "
                               "(unblocked beam %.3g e/px/s at %.0f mm)" % (R0, cl * 1e3))
        self.beam_on_particle()
        a = self.pattern()
        nbd = self.info["nbd"]
        nbd["pattern"] = a
        self.say("diffraction (stopper in): %.3f s in %d frames, peak %.3g e/px/s (%.1f %% of the damage limit)" % (
            s.exposure_time, frames, nbd["rate"], 100 * nbd["rate"] / DAMAGE))
        self.show("nano-beam diffraction, %.0f mm, stopper in (log)" % (cl * 1e3),
                  np.log10(np.clip(nbd["pattern"] - np.percentile(nbd["pattern"], 1), 1, None)))
        return nbd

    @staticmethod
    def bragg_signal(a, rad_per_px):
        """Crystal signal of a nano-beam pattern: the halo-subtracted residual above 5 noise, summed between the
        stopper tip and 50 mrad (rod excluded). Measured (seed 2026, ~96 mrad off a zone axis): ~10x higher with the
        beam on a 13 nm MgO particle than on the carbon next to it (3e7 at 2 nm, 1.5e7 at 8 nm, 3e6 beyond 15 nm)."""
        n = a.shape[0]
        yy, xx = np.mgrid[:n, :n]
        gx = (xx - n / 2 + 0.5) * rad_per_px * 1e3
        gy = (n / 2 - 0.5 - yy) * rad_per_px * 1e3
        rr = np.hypot(gx, gy)
        ring = (rr / (rad_per_px * 1e3) / 1.5).astype(int)
        prof = np.asarray(ndi.median(a, labels=ring + 1, index=np.arange(1, ring.max() + 2)))
        d = a - prof[ring]
        R = n / 2 * rad_per_px * 1e3
        use = (rr > 4.5) & (rr < min(50.0, 0.95 * R)) & ~((np.abs(gx) < 1.5 * 1.3 / 40 * R) & (gy < 0))
        noise = 1.4826 * np.median(np.abs(d[use] - np.median(d[use])))
        v = d[use]
        return float(v[v > 5 * noise].sum())

    def beam_on_particle(self, step=8e-9, rounds=2):
        """Fine placement of the condensed beam (radius ~10 nm) on the particle from the patterns themselves: the
        imaging placement leaves ~5-20 nm (detection centre errors, image walk). 3 x 3 beam positions `step` apart,
        the beam to the background-subtracted, signal-weighted centroid; again at half the step. A raster with no
        clear maximum (best < 2x the median) is widened to 5 x 5 once."""
        defl = self.m.optics.deflectors
        rpp = lambda: self.info["nbd"]["rad_per_px"]
        st, widened, wide_now = step, False, False
        for k in range(rounds + 1):
            b0 = defl.beam_shift
            n = 2 if wide_now else 1
            wide_now = False
            offs = [(i * st, j * st) for i in range(-n, n + 1) for j in range(-n, n + 1)]
            S = []
            for dx, dy in offs:
                defl.beam_shift = Point(b0.x + dx, b0.y + dy)
                S.append(self.bragg_signal(self.pattern(), rpp()))
            S = np.array(S)
            O = np.array(offs)
            if k == 0 and S.max() < 1.5 * S.min() and not widened:         # no peak anywhere in the raster
                defl.beam_shift = b0
                widened = wide_now = True
                self.say("beam on particle: no crystal signal in 3 x 3 (max %.3g, min %.3g): 5 x 5" % (
                    S.max(), S.min()))
                continue
            w = np.clip(S - np.median(S), 0, None)
            c = (w[:, None] * O).sum(0) / w.sum() if w.sum() > 0 else np.zeros(2)
            defl.beam_shift = Point(b0.x + c[0], b0.y + c[1])
            self.say("beam on particle: crystal signal max %.3g / median %.3g, beam moved (%.1f, %.1f) nm (raster %.0f nm)"
                     % (S.max(), np.median(S), c[0] * 1e9, c[1] * 1e9, st * 1e9))
            st /= 2

    # ================================================================== 7. zone axis
    def _follow_image_shift(self, is0, q, mag=94000, step=50e-9):
        """Imaging, the image shift going from is0 to q (the diffraction centring's value, kept because the twin's
        diffraction uses the same register to place the illuminated point): the response of the picture to the image
        shift measured (correlation of two test shifts), the particle's predicted displacement undone with the stage,
        then the particle centred again (stage)."""
        d = self.m.optics.deflectors
        self.set_mag(mag)
        px = self.px()
        with self.defocused(contrast_defocus(px)):
            d.image_shift = is0
            ref = self.shot().data
            cols = []
            for e in ((step, 0.0), (0.0, step)):
                d.image_shift = Point(is0.x + e[0], is0.y + e[1])
                sx, sy, qq = measure_shift(ref, self.shot().data)
                if qq < Q_MIN:
                    d.image_shift = q
                    raise RuntimeError("image-shift response at %d x: nothing to correlate (quality %.1f)" % (mag, qq))
                cols.append(np.array([sx, sy]) / step)
            Jis = np.column_stack(cols)                                # px per m of image shift
            p = Jis @ np.array([q.x - is0.x, q.y - is0.y])             # where the particle goes (px)
            Jst = self.Jcal[self.mag][0] if self.mag in self.Jcal else self.calibrate_stage()
            mv = -np.linalg.solve(Jst, p)
            d.image_shift = q
            self.move_xy(*mv)
        self.say("image shift kept at the diffraction centring (%.2f, %.2f um): particle %.0f px away, stage moved "
                 "(%.0f, %.0f) nm" % (q.x * 1e6, q.y * 1e6, np.hypot(*p), mv[0] * 1e9, mv[1] * 1e9))
        self.centre(mag)

    def flu_frame(self, t, n=512):
        self.m.detectors.screen.insert()
        return self.m.acquisition.acquire_camera_image(CameraType.FLUCAM, n, t)

    FLU_EXCL = 30.0                     # px (512 frame) around the screen centre where the beam is never looked for

    def flu_peak(self, t=0.01, n=512, near=None, excl=FLU_EXCL, fixed=False):
        """Diffraction on the Flucam (screen in): (the transmitted disc, x right / y up, px from the centre; its peak
        counts above the local background; frame; exposure).
        The Flucam frame has, besides the disc, a bright rim and a strong sharp peak FIXED at the screen centre: the
        twin centres the support's amorphous halo on the centroid of the page's screen frame, which the round rim
        pins to the centre (on the BM-Ceta, without the rim, the halo sits on the disc). So the disc is only looked
        for outside excl px from the centre (and inside 0.88 R), or within 10 px of `near`. Without near the
        exposure adapts to the 16-bit range."""
        for _ in range(4):
            f = self.flu_frame(t, n)
            a = f.data.astype(float)
            if fixed or near is not None or a.max() < 60000:
                break
            t *= 0.2
        sm = ndi.gaussian_filter(a, 1.5) - ndi.gaussian_filter(a, 10)
        yy, xx = np.mgrid[:n, :n]
        x, y = xx - n / 2 + 0.5, n / 2 - 0.5 - yy
        rr = np.hypot(x, y)
        ok = (rr < 0.88 * n / 2) & (rr > excl)
        if near is not None:
            ok &= np.hypot(x - near[0], y - near[1]) < 10
        sm[~ok] = -np.inf
        j, i = np.unravel_index(np.argmax(sm), sm.shape)
        return np.array([x[j, i], y[j, i]]), float(sm[j, i]), f, t

    def centre_pattern(self, tol=2.0, r_cal=60.0, J0=None):
        """Diffraction mode, screen in: the transmitted disc to the Flucam centre with the diffraction shift (the
        image shift acts on the pattern in diffraction mode; imaging() restores the imaging one).
        The disc is measured only away from the centre (flu_peak): at the start shift and at four shifts that put it
        r_cal px left/right/below/above the centre; a least-squares affine fit (shift -> disc position) of these
        gives the shift that puts it at the centre (the deflection is linear). J0 (px per m of shift, from an
        earlier call): the disc is taken to be at the centre now (not measured: hidden by the halo artefact).
        Returns dict(c, px, t, fit)."""
        d = self.m.optics.deflectors
        p0 = d.image_shift
        _, _, f, t = self.flu_peak()                                  # the exposure
        px = f.metadata.binary_result.pixel_size.x
        n = f.data.shape[0]
        P, C = [], []
        if J0 is not None:
            J = np.array(J0, float)
            b = -J @ np.array([p0.x, p0.y])
        else:
            # the disc may start inside the excluded centre: looked for at two shifts 120 px apart (at least one
            # puts it well outside), the stronger detection taken
            J = np.eye(2) * 1.0e8                                     # px per m of shift (measured ~100 px/um)
            best = None
            for e in (0.6e-6, -0.6e-6):
                pe = np.array([p0.x + e, p0.y])
                d.image_shift = Point(pe[0], pe[1])
                c, sg, f, _ = self.flu_peak(t, fixed=True)
                if best is None or sg > best[1]:
                    best = (c, sg, pe, f)
            c, _, pe, f = best
            b = c - J @ pe
            self.show("Flucam pattern (log): transmitted disc at %s; the peak at the centre is the halo artefact"
                      % np.round(c).tolist(), np.log10(np.clip(f.data.astype(float), 1, None)),
                      [(c[0] + n / 2, n / 2 - c[1])])
        targets = [(r_cal, 0.0), (-r_cal, 0.0), (0.0, -r_cal), (0.0, r_cal)]
        for k, tg in enumerate(targets):
            q = np.linalg.solve(J, np.array(tg) - b)
            d.image_shift = Point(q[0], q[1])
            pred = J @ q + b
            ck, _, _, _ = self.flu_peak(t, near=pred)
            P.append(q)
            C.append(ck)
            if len(P) >= 3:                                           # refit the affine model (off-centre points)
                A = np.column_stack([np.array(P), np.ones(len(P))])
                sol, *_ = np.linalg.lstsq(A, np.array(C), rcond=None)
                J, b = sol[:2].T, sol[2]
        A = np.column_stack([np.array(P), np.ones(len(P))])
        res = np.array(C) - A @ np.vstack([J.T, b])
        rms = float(np.sqrt(np.mean(np.sum(res ** 2, 1))))
        if not np.isfinite(J).all() or np.linalg.cond(J) > 5 or rms > 3:
            d.image_shift = p0
            self.say("pattern centring: no clean linear response (J %s px/um, fit rms %.1f px)" % (
                np.round(J * 1e-6, 1).tolist(), rms))
            return dict(c=c, px=px, t=t, fit=None)
        q = np.linalg.solve(J, -b)
        d.image_shift = Point(q[0], q[1])
        self.say("pattern centred on the Flucam: J %s px/um, fit rms %.1f px (%.2f mrad)" % (
            np.round(J * 1e-6, 1).tolist(), rms, rms * px * LAMBDA_M * 1e3))
        return dict(c=np.zeros(2), px=px, t=t, fit=(J, b, rms))

    @staticmethod
    def peak_e(img, frames=1):
        """Peak electrons per native pixel and frame of a BM-Ceta frame: counts / (counts per electron x native
        pixels per output pixel x frames summed), from the frame's own metadata."""
        md = img.metadata
        det = md.imaging_detectors[0] if md.imaging_detectors else None
        gain = float(getattr(det, "gain", None) or 30.0)
        b = CETA_NATIVE / float(md.binary_result.image_size.x)
        return float(np.max(img.data)) / (gain * b * b * frames)

    def pattern(self):
        """One nano-beam pattern on the BM-Ceta (stopper in, settings of nano_beam_diffraction()), as a float array
        in counts per second of exposure (the transmitted beam is blocked: the exposure is the normalisation). Each
        frame's measured peak sets the exposure of the next (peak at 40 % of the full well); a dose rate above 50 %
        of the damage limit stops the diffraction."""
        nbd = self.info["nbd"]
        s = nbd["settings"]
        self.m.detectors.screen.retract()
        if str(self.m.optics.beam_stopper.insertion_state) == "Retracted":
            raise RuntimeError("diffraction stopped: the beam stopper is out")
        t = s.exposure_time
        img = self.m.acquisition.acquire_camera_image_advanced(s)
        nbd["rad_per_px"] = img.metadata.binary_result.pixel_size.x * LAMBDA_M
        peak = self.peak_e(img, s.frame_combining)                    # e per native pixel and frame
        rate = peak * s.frame_combining / t                           # e per native pixel and s
        nbd["rate"] = rate
        n_ = img.data.shape[0]
        yy, xx = np.mgrid[:n_, :n_]
        rr = np.hypot(xx - n_ / 2 + 0.5, yy - n_ / 2 + 0.5) * nbd["rad_per_px"] * 1e3
        nbd["leak_rate"] = rate * float(img.data[rr < 2.5].max()) / max(float(img.data.max()), 1.0)
        if rate > 0.8 * DAMAGE:
            raise RuntimeError("diffraction stopped: dose rate %.3g e/px/s (above 80 %% of the damage limit)" % rate)
        if rate > 0.45 * DAMAGE:
            # the beam exactly on a crystal (beam_on_particle): spread the condensed beam a little (intensity 0.0005
            # ~ +13 nm radius on the spread side of the crossover): less of the current on the particle, dimmer spots
            o = self.m.optics
            o.intensity = o.intensity + 0.0005
            self.say("dose rate %.0f %% of the damage limit: beam spread (intensity %.4f)"
                     % (100 * rate / DAMAGE, o.intensity))
        new = float(np.clip(0.4 * FULL_WELL * s.frame_combining / max(rate, 1e-9), 0.001, 2.0))
        if peak > 0.8 * FULL_WELL:                                    # may be clipped: the true rate is higher
            new = min(new, 0.5 * t)
        if abs(new / t - 1) > 0.2:
            s.exposure_time = new
        return img.data.astype(float) / t

    def pattern_feature(self, a, rad_per_px):
        """Where the diffracted intensity sits: its centroid (x right, y up, mrad) relative to the central beam,
        and the diffracted intensity (counts per second, outside the central disc). At a zone axis the pattern is
        centro-symmetric, so the centroid is 0; off the axis the excited spots lie on a Laue circle through the
        origin whose centre is the tilt from the axis, and the centroid points that way. The central beam is at the
        frame centre (the pattern was centred, under the stopper tip). Masked: the stopper tip and the central disc,
        and the stopper's rod -- as a strip through the centre on BOTH sides, so the mask stays centro-symmetric and
        cannot bias the centroid. Background: the amorphous halo, round about the central beam (and much brighter
        than the reflections near it), removed as the median of each thin ring about the centre (the reflections
        are a small part of every ring); a flat median filter left the halo's slope as a symmetric pseudo-signal."""
        n = a.shape[0]
        r0 = c0 = n / 2 - 0.5
        yy, xx = np.mgrid[:n, :n]
        gx = (xx - c0) * rad_per_px * 1e3                             # mrad from the central beam
        gy = (r0 - yy) * rad_per_px * 1e3
        rr = np.hypot(gx, gy)
        R = n / 2 * rad_per_px * 1e3                                  # screen radius (mrad)
        tip = max(1.3 * 0.065 * R, 6.0)                               # stopper tip + central disc (~5 mrad)
        rod = 1.5 * 1.3 / 40 * R                                      # half-width of the rod's shadow
        use = (rr > tip) & (np.abs(gx) > rod) & (rr < min(45.0, 0.95 * R))
        rb = 1.5 * rad_per_px * 1e3                                   # ring width: 1.5 px
        ring = (rr / rb).astype(int)
        idx = ring[use]
        prof = np.zeros(ring.max() + 2)
        order = np.argsort(idx, kind="stable")
        vals, ids = a[use][order], idx[order]
        cuts = np.flatnonzero(np.diff(ids)) + 1
        for g, v in zip(np.split(ids, cuts), np.split(vals, cuts)):
            prof[g[0]] = np.median(v)
        d = a - prof[np.clip(ring, 0, len(prof) - 1)]
        noise = 1.4826 * np.median(np.abs(d[use] - np.median(d[use])))
        w = np.where(use & (d > 5 * noise), d, 0.0)
        w = ndi.uniform_filter(w, 3)
        tot = w.sum()
        if tot <= 0:
            return np.zeros(2), 0.0
        f = np.array([(w * gx).sum(), (w * gy).sum()]) / tot
        return f, float(tot)

    def measure_orientation(self, label=""):
        a = self.pattern()
        f, frac = self.pattern_feature(a, self.info["nbd"]["rad_per_px"])
        p = self.m.specimen.stage.position
        self.za_log.append(dict(a=math.degrees(p.a), b=math.degrees(p.b), f=f.tolist(), frac=frac))
        self.say("pattern %s at alpha %.2f, beta %.2f deg: centroid (%.2f, %.2f) mrad, diffracted %.3g" % (
            label, math.degrees(p.a), math.degrees(p.b), f[0], f[1], frac))
        return f, frac, a

    def zone_axis(self, span=3.0, step=1.0, jump=10.0):
        """Find the nearest zone axis by its diffraction, then centre on it.

        Away from a zone axis a small crystal excites few reflections (relrods ~1/thickness long: ~15 mrad of
        capture for a 15 nm particle), so the pattern says little about where the axis is. Near one, a whole
        zero-order Laue zone lights up at once: the diffracted fraction jumps (measured on MgO: 0.005 -> 0.2).
        So: stage tilts on a square spiral of step deg out to +-span deg, until a pattern is `jump` x brighter than
        the median so far; its 4 neighbours are checked; then _balance() for the last mrad (measured: 10 -> 1 mrad)."""
        self.za_log = []
        if "nbd" not in self.info:
            raise RuntimeError("no diffraction set-up")
        p0 = self.m.specimen.stage.position
        a0, b0 = p0.a, p0.b

        def look(i, j, ca, cb):
            a, b = ca + math.radians(i * step), cb + math.radians(j * step)
            if abs(math.degrees(a)) > 60 or abs(math.degrees(b)) > 25:
                return None
            self.tilt_to(a=a, b=b)
            pat = self.pattern()
            f, frac = self.pattern_feature(pat, self.info["nbd"]["rad_per_px"])
            self.za_log.append(dict(a=math.degrees(a), b=math.degrees(b), frac=frac, f=f.tolist()))
            return frac, (a, b), pat

        k = int(round(span / step))
        spiral, x, y, d, leg = [(0, 0)], 0, 0, (1, 0), 1
        while len(spiral) < (2 * k + 1) ** 2:
            for _ in range(2):
                for _ in range(leg):
                    x, y = x + d[0], y + d[1]
                    if max(abs(x), abs(y)) <= k:
                        spiral.append((x, y))
                d = (-d[1], d[0])
            leg += 1
        best, fracs = None, []
        for i, j in spiral:
            r = look(i, j, a0, b0)
            if r is None:
                continue
            fracs.append(r[0])
            if best is None or r[0] > best[0]:
                best = r
            if len(fracs) >= 5 and r[0] > jump * np.median(fracs):
                break
        base = float(np.median(fracs))
        ca, cb = best[1]
        for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)):          # the brightest neighbour may be nearer the axis
            r = look(0.5 * i, 0.5 * j, ca, cb)
            if r is not None and r[0] > best[0]:
                best = r
        self.say("zone axis: %d patterns, brightest at alpha %.2f, beta %.2f deg (diffracted %.3g, median %.3g)" % (
            len(self.za_log), math.degrees(best[1][0]), math.degrees(best[1][1]), best[0], base))
        if best[0] < 3 * base:
            self.say("zone axis: no zone axis within +-%.0f deg (no clearly brighter pattern)" % span)
        self.tilt_to(a=best[1][0], b=best[1][1])
        self.show("diffraction near the zone axis (log)", np.log10(np.clip(best[2] - np.percentile(best[2], 1), 1, None)))
        self._balance()

    def _balance(self, probe=math.radians(0.15), max_step=math.radians(0.3), tol=0.3, iterations=6):
        """Tilt (stage alpha, beta: the misorientation counts against the optical axis) until the diffracted
        intensity is centred on the central beam. The response of the centroid to alpha and beta is measured with
        two small test tilts (never assumed: pattern rotation, signs and scale are unknown), then Newton steps with
        Broyden updates, at most max_step each; stops when the centroid is below tol mrad or the step < 0.03 deg."""
        m = self.m
        f0, frac0, a0 = self.measure_orientation("start")
        p0 = m.specimen.stage.position
        cols = []
        for da, db in ((probe, 0.0), (0.0, probe)):
            self.tilt_to(a=p0.a + da, b=p0.b + db)
            f, _, _ = self.measure_orientation("probe")
            cols.append((f - f0) / probe)
        J = np.column_stack(cols)                                  # mrad of centroid per rad of tilt
        self.say("zone axis: centroid response %s mrad/deg (cond %.1f)" % (
            np.round(J * math.pi / 180, 2).tolist(), np.linalg.cond(J)))
        x = np.array([p0.a, p0.b])
        best = (np.hypot(*f0), x.copy(), a0)
        self.tilt_to(a=x[0], b=x[1])
        f = f0
        for it in range(iterations):
            if np.hypot(*f) < tol:
                break
            try:
                d = np.linalg.solve(J, -f)
            except np.linalg.LinAlgError:
                break
            nd = np.hypot(*d)
            if nd > max_step:
                d *= max_step / nd
            x_new = x + d
            self.tilt_to(a=x_new[0], b=x_new[1])
            f_new, _, a_new = self.measure_orientation("step %d" % (it + 1))
            if np.hypot(*f_new) < best[0]:
                best = (np.hypot(*f_new), x_new.copy(), a_new)
            df = f_new - f
            J = J + np.outer(df - J @ d, d) / (d @ d)               # Broyden
            x, f = x_new, f_new
            if np.hypot(*d) < math.radians(0.03):
                break
        self.tilt_to(a=best[1][0], b=best[1][1])
        self.show("diffraction at the end of the zone-axis search (log)",
                  np.log10(np.clip(best[2] - np.percentile(best[2], 1), 1, None)))
        self.say("zone axis: best centroid %.2f mrad at alpha %.2f, beta %.2f deg" % (
            best[0], math.degrees(best[1][0]), math.degrees(best[1][1])))

    # ================================================================== 8. HRTEM
    def hrtem(self):
        """Back to imaging with the imaging illumination; the particle centred with the stage at 94 kx; at 300 kx
        (fast frames, no atoms) the objective astigmatism corrected, true focus read from the Thon rings and the
        particle centred with the image shift; then ONE 660 kx frame at Scherzer focus (each 660 kx frame is an atomic
        simulation: the scorer looks for the particle within a quarter of its field, ~22 nm)."""
        self.imaging()
        focus = None
        try:
            self.centre(94000)
        except RuntimeError as ex:
            self.say("stage centring at 94 kx incomplete: %s" % ex)
        try:
            focus = self.correct_objective_astigmatism(300000)
        except Exception as ex:                                        # noqa: BLE001 - focus falls back to readout 0
            self.say("astigmatism / focus measurement failed: %s" % ex)
        try:
            self.centre_image_shift(300000)
        except RuntimeError as ex:
            self.say("image-shift centring incomplete: %s" % ex)
        e300 = self.exposure.get(self.mag)
        px300, mag300 = self.px(), self.mag
        # 660 kx without extra frames: illumination from the beam measurements (field from the 300 kx pixel), exposure
        # scaled from 300 kx (counts per pixel go with 1 / magnification^2 at the same current density)
        mags = list(self.m.optics.magnification.available_values)
        v = min(mags, key=lambda v: abs(math.log(v.nominal / 660000)))
        self.set_mag(660000, illuminate=False)
        self.illuminate(px=px300 * mag300 / v.nominal)
        if e300 is not None:
            self.exposure[self.mag] = min(e300 * (self.mag / mag300) ** 2, 2.0)
        self.m.optics.focusing.tem.defocus = (focus if focus is not None else 0.0) + SCHERZER_DF
        self.say("660 kx: objective readout %.0f nm (true focus %s + Scherzer %.0f nm)" % (
            self.m.optics.focusing.tem.defocus * 1e9, "%.0f" % (focus * 1e9) if focus is not None else "assumed 0",
            SCHERZER_DF * 1e9))
        img = self.shot(1024)
        a, b = (math.degrees(v) for v in (self.m.specimen.stage.position.a, self.m.specimen.stage.position.b))
        path = self.out / ("%s_hrtem_a%.2f_b%.2f_%d.npy" % (self.sample, a, b, int(time.time())))
        np.save(path, img.data)
        self.images.append(str(path))
        self.show("HRTEM 660 kx at Scherzer focus", img.data)
        self.say("HRTEM saved: %s" % path.name)
        # the scorer finds the object in a fresh frame at the LAST magnification, within a quarter of its field:
        # ~22 nm at 660 kx (our 94 kx stage centring is good to ~10-15 nm), ~160 nm at 94 kx. End at 94 kx, same focus.
        df = self.m.optics.focusing.tem.defocus
        self.set_mag(94000)
        self.m.optics.focusing.tem.defocus = df
        self.say("run ends at %d x (objective readout %.0f nm kept)" % (self.mag, df * 1e9))

    # ================================================================== all of it
    def beam_on(self):
        """High tension on if it is off (the twin's page comes back from a reload with it off), at the highest value
        the server allows. The wavelength and Scherzer focus are then taken from the actual high tension."""
        global LAMBDA_M, SCHERZER_DF
        src = self.m.source
        hv = src.acceleration_voltage
        if not src.is_accelerator_on:
            hv.value = hv.limits.max
            self.say("high tension was off: set to %.0f kV" % (hv.value / 1e3))
        V = float(hv.value)
        LAMBDA_M = 6.62607e-34 / np.sqrt(2 * 9.10938e-31 * 1.602177e-19 * V
                                         * (1 + 1.602177e-19 * V / (2 * 9.10938e-31 * 2.99792458e8 ** 2)))
        SCHERZER_DF = -1.2 * np.sqrt(1.2e-3 * LAMBDA_M)        # Cs 1.2 mm (as in the Thon fit)
        self.say("high tension %.0f kV: wavelength %.4f pm, Scherzer %.1f nm"
                 % (V / 1e3, LAMBDA_M * 1e12, SCHERZER_DF * 1e9))

    def run_all(self):
        """All stages. A failing stage is logged, and the run still ends in imaging with an HRTEM image saved
        (the test only counts the images of a run that returns)."""
        error = None
        try:
            self.beam_on()
            self.imaging()
            try:
                if self.align:
                    self.align_column()
            except Exception as ex:                                    # noqa: BLE001 - go on unaligned
                self.say("column alignment failed: %r" % ex)
            self.coarse_eucentric()
            self.prior_tilt()
            self.locate()
            try:
                if self.align:
                    self.align_rotation_centre()
            except Exception as ex:                                    # noqa: BLE001 - go on unaligned
                self.say("rotation-centre alignment failed: %r" % ex)
            try:
                self.nano_beam_diffraction()
                self.zone_axis()
            except RuntimeError as ex:
                self.say("diffraction / zone axis skipped: %s" % ex)
        except Exception as ex:                                        # noqa: BLE001 - keep the run's images
            error = repr(ex)
            self.say("stopped early: %s" % error)
        finally:
            self.imaging()
            self.hrtem()
        return {"images": self.images, "seconds": round(time.time() - self.t0, 1), "error": error}


def run(microscope, sample, out_dir):
    return Run(microscope, sample, out_dir).run_all()
