"""Add the Achelous stream (Chandra et al. 2026, arXiv:2612.35461) to the galstreams library.

st track built from the published Gaia DR4 members (Zenodo 10.5281/zenodo.25467660, members.csv, P_mem > 0.5):
  * frame: the paper's great circle (Sec. 3.3 footnote): pole (l, b) = (100.41, 60.88) deg, origin
    (l, b) = (65.59, -24.57) deg, phi1 increasing along the orbital motion (checked: the mean PM gives pm_phi1 > 0).
  * sky track: quadratic phi2(phi1) least-squares fit to the 268 members, over the members' 1st-99th percentile
    phi1 range (-10.4 to +14.0 deg; 24.4 deg, matching the quoted 24 deg length).
  * distance: constant 16.7 kpc ((m-M)0 = 16.1, Table 1); the paper gives no gradient.
  * PM: constant (pmra, pmdec) = (2.116, -0.297) mas/yr (Table 1); per-star PMs are not in the release.
  * RV: linear fit to the 12 member RVs vs phi1 (Table 1 mean -268 km/s).
  * width: Gaussian sigma_phi2 = 0.19 deg (Table 1).
The paper's own track is an agama particle-spray model that was not released, so this is an empirical stand-in.

Re-running is safe: existing master-log rows for this TrackName are replaced.
Usage: python scripts/add_achelous.py [--members members.csv]
"""
import os, argparse, warnings
import numpy as np, pandas as pd
import astropy.units as u, astropy.coordinates as ac
from astropy.table import QTable
import gala.coordinates as gc

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR, LDIR = os.path.join(HERE, "..", "galstreams", "tracks"), os.path.join(HERE, "..", "galstreams", "lib")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--members", default="/astro/store/shire/pferguso/projects/wayfinding/achelous/chandra2026_members.csv")
args = ap.parse_args()

MASYR, KMS = u.mas/u.yr, u.km/u.s
NAME, SHORT, REF, LATEX, SUF, YEAR = "Achelous", "Achl", "chandra2026", "Chandra2026", "C26", 2026
DIST, PMRA, PMDEC, WIDTH = 16.7, 2.116, -0.297, 0.19

pole = ac.SkyCoord(l=100.41*u.deg, b=60.88*u.deg, frame="galactic").icrs
org = ac.SkyCoord(l=65.59*u.deg, b=-24.57*u.deg, frame="galactic").icrs
with warnings.catch_warnings():                       # pole/origin are 89.995 deg apart; gala re-orthogonalises
    warnings.simplefilter("ignore")
    fr = gc.GreatCircleICRSFrame(pole=pole, origin=org)

m = pd.read_csv(args.members)
m = m[(m.structure == NAME) & (m.p_mem > 0.5)]
cm = ac.SkyCoord(m.ra.values*u.deg, m.dec.values*u.deg).transform_to(fr)
p1, p2 = cm.phi1.wrap_at(180*u.deg).deg, cm.phi2.deg
lo, hi = np.percentile(p1, [1, 99])
co = np.polyfit(p1, p2, 2)
rv_ok = m.v_hel_kms.notna().values
rv_co = np.polyfit(p1[rv_ok], m.v_hel_kms.values[rv_ok], 1)
print(f"{len(m)} members; phi1 {lo:.2f}..{hi:.2f}; phi2 poly {co}; resid std {np.std(p2 - np.polyval(co, p1)):.3f} deg")
print(f"RV(phi1) = {rv_co[1]:.1f} + {rv_co[0]:.2f} phi1 km/s ({rv_ok.sum()} stars)")

phi1 = np.linspace(lo, hi, 200)
c = ac.SkyCoord(phi1=phi1*u.deg, phi2=np.polyval(co, phi1)*u.deg, frame=fr).icrs
n = phi1.size
c = ac.SkyCoord(ra=c.ra, dec=c.dec, distance=np.full(n, DIST)*u.kpc, pm_ra_cosdec=np.full(n, PMRA)*MASYR,
                pm_dec=np.full(n, PMDEC)*MASYR, radial_velocity=np.polyval(rv_co, phi1)*KMS)
# sanity: phi1 increases along the motion
assert np.median(c.transform_to(fr).pm_phi1_cosphi2.value) > 0

def write_ecsv(t, path):
    t.write(path, format="ascii.ecsv", delimiter=",", overwrite=True)
    txt = open(path).read().replace("astropy.coordinates.angles.core.", "astropy.coordinates.angles.")
    open(path, "w").write(txt)

t = QTable()
t["ra"] = ac.Longitude(c.ra, wrap_angle=360*u.deg); t["dec"] = ac.Latitude(c.dec)
t["distance"] = ac.Distance(c.distance.to(u.kpc))
t["pm_ra_cosdec"] = c.pm_ra_cosdec.to(MASYR); t["pm_dec"] = c.pm_dec.to(MASYR)
t["radial_velocity"] = c.radial_velocity.to(KMS)
write_ecsv(t, os.path.join(TDIR, f"track.st.{NAME}.{REF}.ecsv"))

def pt(i):
    return dict(ra=c.ra.deg[i], dec=c.dec.deg[i], distance=DIST, pm_ra_cosdec=PMRA, pm_dec=PMDEC,
                radial_velocity=c.radial_velocity.to_value(KMS)[i])
sm = QTable()
sm["StreamName"], sm["StreamShortName"], sm["InfoFlags"] = [NAME], [SHORT], ["1111"]
for key, d in [("end_o", pt(0)), ("end_f", pt(-1)), ("mid", pt(int(np.argmin(np.abs(phi1 - 0.5*(lo + hi))))))]:
    sm[f"{key}.ra"] = ac.Longitude([d["ra"]]*u.deg, wrap_angle=360*u.deg)
    sm[f"{key}.dec"] = ac.Latitude([d["dec"]]*u.deg)
    sm[f"{key}.distance"] = ac.Distance([d["distance"]]*u.kpc)
    sm[f"{key}.pm_ra_cosdec"] = [d["pm_ra_cosdec"]]*MASYR; sm[f"{key}.pm_dec"] = [d["pm_dec"]]*MASYR
    sm[f"{key}.radial_velocity"] = [d["radial_velocity"]]*KMS
sm["pole.ra"] = ac.Longitude([fr.pole.ra.deg]*u.deg, wrap_angle=360*u.deg)
sm["pole.dec"] = ac.Latitude([fr.pole.dec.deg]*u.deg); sm["pole.distance"] = [0.0]*u.dimensionless_unscaled
sm["width_phi2"] = [0.0]*u.deg; sm["width_pm_phi1_cosphi2"] = [0.0]*MASYR; sm["width_pm_phi2"] = [0.0]*MASYR
write_ecsv(sm, os.path.join(TDIR, f"track.st.{NAME}.{REF}.summary.ecsv"))

# ---------------------------------------------------------------- master logs
tn = f"{NAME}-{SUF}"
line = (f"  {'st':<4}{1:<3}{tn:<18}{NAME:<20}{REF:<16}{LATEX:<38}"
        f"{'-':<6}{1:<13}{WIDTH:<11}{LATEX:<15}{-9.0:<22}{'-----------':<26}{-9.0:<14}"
        f"{'------------':<18}{-9.0:<14}{'-----------':<18}{0.0:<10}{'--------':<9}apparent     \n")
mfile = os.path.join(LDIR, "master_log.txt")
out = [l if l.endswith("\n") else l + "\n" for l in open(mfile).read().splitlines(keepends=True)
       if l.startswith("#") or len(l.split()) < 3 or l.split()[2] != tn]
at = next((i for i, l in enumerate(out) if not l.startswith("#") and len(l.split()) > 3 and l.split()[3] > NAME), len(out))
out.insert(at, line)
open(mfile, "w").write("".join(out))
for fn, txt in [("master_log.discovery_refs.txt", f"{NAME:<24}{YEAR:<18}{LATEX}\n"),
                ("master_log.comments.txt", f"{NAME:<19}-\n")]:
    p = os.path.join(LDIR, fn)
    L = [l if l.endswith("\n") else l + "\n" for l in open(p).read().splitlines(keepends=True) if l.strip()]
    if NAME not in {l.split()[0] for l in L[1:]}:
        L.append(txt)
    open(p, "w").write("".join(L))
print(f"wrote track.st.{NAME}.{REF}[.summary].ecsv; master logs updated ({tn})")
