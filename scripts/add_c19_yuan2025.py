"""Add a C-19 track that covers the southern extension found by Yuan et al. 2025 (A&A 698, A82, arXiv:2502.09710).

The existing C-19 tracks (C-19-I21 = martin2022, C-19-I24 = ibata2024) cover only the main body at Dec +6..+36.
Yuan+25 confirm spectroscopic members from Dec +75 down to Dec -49 (about 130 deg along the orbit).

Track: an orbit in gala's MilkyWayPotential2022 (no LMC), fitted by least squares to
  * the main body: phi2, distance, pm along the martin2022 track (phi1 -11..+17), and
  * the 16 new Yuan+25 members: position (phi2), Gaia DR3 PM, and Yuan+25 RV (Table 1).
The 10 earlier members of Yuan+2022 are represented by the martin2022 main-body track.
Frame: the Ibata+2023 C-19 frame that Yuan+25 use (pole (81.45, -6.346), ra0 354.356).
The track is sampled every 0.2 deg in phi1 over the members' extent plus 2 deg at each end.
Weights: phi2 0.6 deg (Yuan+25 sigma_phi2), RV 10 km/s (their sigma_v = 10.9 km/s),
PM 3x the Gaia error + 0.05 mas/yr; main body phi2 0.3 deg, distance 1 kpc, PM 0.1 mas/yr.

Written: galstreams/tracks/track.st.C-19.yuan2025{,.summary}.ecsv and a C-19-Y25 master-log row (On),
with C-19-I21 switched Off. Re-running replaces the row instead of adding another.

Usage: python scripts/add_c19_yuan2025.py [--npts-step DEG]
"""
import os, argparse, warnings
import numpy as np
import astropy.units as u, astropy.coordinates as ac
from astropy.table import QTable, Table
import gala.coordinates as gc, gala.dynamics as gd, gala.potential as gp
from scipy.optimize import least_squares
warnings.filterwarnings("ignore", module="gala")

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR, LDIR = os.path.join(HERE, "..", "galstreams", "tracks"), os.path.join(HERE, "..", "galstreams", "lib")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--step", type=float, default=0.2, help="phi1 sampling of the track (deg)")
args = ap.parse_args()
MASYR, KMS = u.mas/u.yr, u.km/u.s

# Yuan+25 Table 1 (source_id, vr, err) with Gaia DR3 ra, dec, pmra, pmdec, pmra_error, pmdec_error
#           source_id            ra          dec        pmra     pmdec   e_pmra  e_pmdec    vr
MEMBERS = np.array([
    (2820866973064504448, 353.392874,  17.753675,  1.08100, -3.33540, 0.0175, 0.0127, -190.08),
    (2758373652717936640, 354.573125,   9.035392,  0.93505, -3.61243, 0.0318, 0.0215, -156.88),
    (2288313499629002624, 298.745450,  74.656419,  2.04545,  1.45890, 0.0182, 0.0169, -134.29),
    (2606388641446500864, 347.067778,  -9.212629,  0.33880, -4.67663, 0.0914, 0.1003, -150.44),
    (2606242131522123520, 347.048035,  -9.428179,  0.23483, -4.82405, 0.0790, 0.0842, -135.14),
    (6600784780223506944, 339.902453, -32.793670, -0.36067, -5.27680, 0.0179, 0.0152,  -41.15),
    (6559328209695612544, 327.686417, -49.380005, -1.48242, -5.17416, 0.0127, 0.0127,   32.42),
    (6594796290142997376, 335.472867, -38.353075, -0.70310, -5.41454, 0.0233, 0.0204,  -22.09),
    (6567859904530795904, 331.532376, -44.041667, -1.06031, -5.25584, 0.0421, 0.0458,    7.45),
    (2641204161744171392, 353.470322,  -0.970005,  0.80709, -4.05973, 0.0361, 0.0226, -134.49),
    (2852330082409525760, 355.831049,  24.776435,  1.12149, -3.02187, 0.0287, 0.0209, -191.79),
    (2760807387346283648, 351.310219,   7.963394,  0.75675, -3.95395, 0.0728, 0.0460, -178.60),
    (2871048855556252160, 354.484202,  30.223925,  1.36626, -2.82312, 0.0657, 0.0475, -207.64),
    (2658115921889849472, 350.142964,   2.583815,  1.05895, -4.00115, 0.1087, 0.0701, -172.47),
    (2644950674600720512, 350.571522,  -0.228547,  0.66891, -4.05133, 0.0862, 0.0811, -150.23),
    (2640793013114783872, 352.993718,  -1.346624,  0.46247, -4.19382, 0.1053, 0.1100, -140.23),
], dtype=[("id", "i8"), ("ra", "f8"), ("dec", "f8"), ("pmra", "f8"), ("pmdec", "f8"),
          ("e_pmra", "f8"), ("e_pmdec", "f8"), ("vr", "f8")])

fr = gc.GreatCircleICRSFrame.from_pole_ra0(ac.SkyCoord(81.45*u.deg, -6.346*u.deg), 354.356*u.deg)
wrap = lambda a: a.wrap_at(180*u.deg).deg
m = ac.SkyCoord(ra=MEMBERS["ra"]*u.deg, dec=MEMBERS["dec"]*u.deg,
                pm_ra_cosdec=MEMBERS["pmra"]*MASYR, pm_dec=MEMBERS["pmdec"]*MASYR).transform_to(fr)
mp1, mp2 = wrap(m.phi1), m.phi2.deg
mpm1, mpm2 = m.pm_phi1_cosphi2.to_value(MASYR), m.pm_phi2.to_value(MASYR)
epm = 3*np.hypot(MEMBERS["e_pmra"], MEMBERS["e_pmdec"]) + 0.05

t = Table.read(os.path.join(TDIR, "track.st.C-19.martin2022.ecsv"))[::200]
tc = ac.SkyCoord(ra=t["ra"], dec=t["dec"], distance=t["distance"], pm_ra_cosdec=t["pm_ra_cosdec"],
                 pm_dec=t["pm_dec"]).transform_to(fr)
tp1, tp2, td = wrap(tc.phi1), tc.phi2.deg, tc.distance.to_value(u.kpc)
tpm1, tpm2 = tc.pm_phi1_cosphi2.to_value(MASYR), tc.pm_phi2.to_value(MASYR)

H = gp.Hamiltonian(gp.MilkyWayPotential2022())
def w0_of(p):
    p2, d, pm1, pm2, rv = p
    c = ac.SkyCoord(phi1=0*u.deg, phi2=p2*u.deg, distance=d*u.kpc, pm_phi1_cosphi2=pm1*MASYR,
                    pm_phi2=pm2*MASYR, radial_velocity=rv*KMS, frame=fr)
    return gd.PhaseSpacePosition(c.transform_to(ac.Galactocentric()).data)

def orbit(p, max_dphi1=170.):
    """Integrate both ways from phi1 = 0; keep each branch while phi1 is monotonic (one wrap of the stream)."""
    segs = []
    for sgn in (+1, -1):
        oc = H.integrate_orbit(w0_of(p), dt=sgn*0.25*u.Myr, n_steps=2400).to_coord_frame(fr)
        p1 = np.rad2deg(np.unwrap(np.deg2rad(wrap(oc.phi1))))
        d = np.sign(p1[1] - p1[0]); k = np.where(np.diff(p1)*d <= 0)[0]
        n = min(k[0] + 1 if k.size else p1.size, np.searchsorted(np.abs(p1 - p1[0]), max_dphi1))
        a = np.array([oc.phi2.deg, oc.distance.to_value(u.kpc), oc.pm_phi1_cosphi2.to_value(MASYR),
                      oc.pm_phi2.to_value(MASYR), oc.radial_velocity.to_value(KMS)])[:, :n]
        segs.append((p1[:n], a))
    p1 = np.concatenate([segs[0][0], segs[1][0][1:]]); a = np.concatenate([segs[0][1], segs[1][1][:, 1:]], axis=1)
    k = np.argsort(p1)
    return p1[k], a[:, k]
interp = lambda p1, a, x: np.array([np.interp(x, p1, ai) for ai in a])

def resid(p):
    p1, a = orbit(p); M = interp(p1, a, mp1); T = interp(p1, a, tp1)
    return np.concatenate([(mp2 - M[0])/0.6, (mpm1 - M[2])/epm, (mpm2 - M[3])/epm, (MEMBERS["vr"] - M[4])/10.,
                           (tp2 - T[0])/0.3, (td - T[1])/1.0, (tpm1 - T[2])/0.1, (tpm2 - T[3])/0.1])
p0 = [np.interp(0, tp1, tp2), 18., np.interp(0, tp1, tpm1), np.interp(0, tp1, tpm2), -190.]
fit = least_squares(resid, p0, x_scale=[0.5, 1, 0.1, 0.1, 10])
p1, a = orbit(fit.x); M = interp(p1, a, mp1)
print("orbit at phi1=0: phi2 %.3f deg, d %.2f kpc, pm (%.3f, %.3f) mas/yr, rv %.1f km/s" % tuple(fit.x))
for lab, r in [("dphi2 [deg]", mp2 - M[0]), ("dpm_phi1 [mas/yr]", mpm1 - M[2]),
               ("dpm_phi2 [mas/yr]", mpm2 - M[3]), ("drv [km/s]", MEMBERS["vr"] - M[4])]:
    print(f"  members {lab:<18} median {np.median(r):+6.2f}  rms {np.sqrt(np.mean(r**2)):6.2f}")
T = interp(p1, a, tp1)
print(f"  main body dphi2 rms {np.sqrt(np.mean((tp2 - T[0])**2)):.2f} deg, ddist rms {np.sqrt(np.mean((td - T[1])**2)):.2f} kpc")

# ---------------------------------------------------------------- track + summary
x = np.arange(np.floor(mp1.min()) - 2, np.ceil(mp1.max()) + 2 + 1e-9, args.step)
assert x.min() > p1.min() and x.max() < p1.max(), "orbit branch shorter than the members' extent"
A = interp(p1, a, x)
c = ac.SkyCoord(phi1=x*u.deg, phi2=A[0]*u.deg, distance=A[1]*u.kpc, pm_phi1_cosphi2=A[2]*MASYR,
                pm_phi2=A[3]*MASYR, radial_velocity=A[4]*KMS, frame=fr).icrs

def write_ecsv(tab, path):
    tab.write(path, format="ascii.ecsv", delimiter=",", overwrite=True)
    txt = open(path).read().replace("astropy.coordinates.angles.core.", "astropy.coordinates.angles.")
    open(path, "w").write(txt)

tr = QTable()
tr["ra"] = ac.Longitude(c.ra, wrap_angle=360*u.deg); tr["dec"] = ac.Latitude(c.dec)
tr["distance"] = ac.Distance(c.distance.to(u.kpc))
tr["pm_ra_cosdec"] = c.pm_ra_cosdec.to(MASYR); tr["pm_dec"] = c.pm_dec.to(MASYR)
tr["radial_velocity"] = c.radial_velocity.to(KMS)
write_ecsv(tr, os.path.join(TDIR, "track.st.C-19.yuan2025.ecsv"))

s = QTable()
s["StreamName"], s["StreamShortName"], s["InfoFlags"] = ["C-19"], ["C-19"], ["1111"]
for key, i in [("end_o", 0), ("end_f", -1), ("mid", np.argmin(np.abs(x - 0.5*(x[0] + x[-1]))))]:
    s[f"{key}.ra"] = ac.Longitude([c.ra.deg[i]]*u.deg, wrap_angle=360*u.deg)
    s[f"{key}.dec"] = ac.Latitude([c.dec.deg[i]]*u.deg)
    s[f"{key}.distance"] = ac.Distance([c.distance.to_value(u.kpc)[i]]*u.kpc)
    s[f"{key}.pm_ra_cosdec"] = [c.pm_ra_cosdec.to_value(MASYR)[i]]*MASYR
    s[f"{key}.pm_dec"] = [c.pm_dec.to_value(MASYR)[i]]*MASYR
    s[f"{key}.radial_velocity"] = [c.radial_velocity.to_value(KMS)[i]]*KMS
pole = fr.pole
s["pole.ra"] = ac.Longitude([pole.ra.deg]*u.deg, wrap_angle=360*u.deg)
s["pole.dec"] = ac.Latitude([pole.dec.deg]*u.deg); s["pole.distance"] = [1.0]*u.dimensionless_unscaled
s["width_phi2"] = [0.62]*u.deg                       # Yuan+25 sigma_phi2 (main body)
s["width_pm_phi1_cosphi2"] = [0.0]*MASYR; s["width_pm_phi2"] = [0.0]*MASYR
write_ecsv(s, os.path.join(TDIR, "track.st.C-19.yuan2025.summary.ecsv"))
print(f"track: {x.size} points, phi1 {x[0]:.1f}..{x[-1]:.1f}, Dec {c.dec.deg.min():.1f}..{c.dec.deg.max():.1f}")

# ---------------------------------------------------------------- master log
ROW = ("  st  1  C-19-Y25          C-19                yuan2025        Yuan2025                              -     1"
       "            0.62       Yuan2025       -9.0                  -----------               -9.0          ------------"
       "      10.9          Yuan2025          0.0       -------- apparent     \n")
mfile = os.path.join(LDIR, "master_log.txt")
out = []
for l in open(mfile).read().splitlines(keepends=True):
    tok = l.split()
    if not l.startswith("#") and len(tok) > 2:
        if tok[2] == "C-19-Y25": continue
        if tok[2] == "C-19-I21" and tok[1] == "1":
            l = l.replace("  st  1  C-19-I21", "  st  0  C-19-I21", 1)
    out.append(l)
last = max(i for i, l in enumerate(out) if not l.startswith("#") and len(l.split()) > 3 and l.split()[3] == "C-19")
out.insert(last + 1, ROW)
open(mfile, "w").write("".join(out))
print("master log: C-19-Y25 On, C-19-I21 Off")
