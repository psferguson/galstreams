"""Add the Sutlej stream: the four segments of Burdett et al. 2026 (arXiv:2611.29794; default) and the two
branches of Nidever 2024 (MNRAS, arXiv:2308.05156; switched Off, as alternatives to segments 1 and 2).

Each piece is an ep track: great circle between the published end points, 200 knots, constant distance and PM,
RV = 0 (no RV measured). Library ep convention: end-point PMs 0, the mid-point carries the PM, mid RV = -999.

Values (from the papers' LaTeX source):
  Burdett+26 Sec 3.2: segment end points in Magellanic Stream coordinates (L_MS, B_MS) of Nidever+2008 (gala's
    MagellanicStreamNidever08); segment box |phi2| <= 0.375 deg -> width 0.375 deg; distances from the Hess fits,
    (m-M) = 17.4, 17.6, 17.5, 16.8 -> 30.2, 33.1, 31.6, 22.9 kpc.
  Nidever+24 Table 1: branch end points (RA, Dec) and widths (0.24, 0.29 deg); BHB distances 33.0 / 31.8 kpc
    (Branch 1 / 2, Fig. 5 caption).
  PM (both): the Nidever+24 mean observed PM, (pmra, pmdec) = (+0.08, -1.41) mas/yr (abstract).
Burdett+26 segment 1 straddles N24 Branch 1 and segment 2 follows Branch 2, so the N24 branches are filed under the
same names: Sutlej-1 and Sutlej-2.

Re-running is safe: existing master-log rows for these TrackNames are replaced.
Usage: python scripts/add_sutlej.py
"""
import os
import numpy as np
import astropy.units as u, astropy.coordinates as ac
from astropy.table import QTable
import gala.coordinates as gc

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR, LDIR = os.path.join(HERE, "..", "galstreams", "tracks"), os.path.join(HERE, "..", "galstreams", "lib")
MASYR, KMS = u.mas/u.yr, u.km/u.s
NPTS = 200
PMRA, PMDEC = 0.08, -1.41

def ms_to_icrs(L, B):
    c = ac.SkyCoord(L=L*u.deg, B=B*u.deg, frame=gc.MagellanicStreamNidever08()).icrs
    return c.ra.deg, c.dec.deg

#            name        ref            latex          suf   on  (ra1, dec1, ra2, dec2)                         dist   width
PIECES = [("Sutlej-1", "burdett2026", "Burdett2026", "B26", 1, (*ms_to_icrs(-26.0, -7.125), *ms_to_icrs(-36.0, -10.625)), 30.2, 0.375),
          ("Sutlej-2", "burdett2026", "Burdett2026", "B26", 1, (*ms_to_icrs(-30.5, -10.875), *ms_to_icrs(-37.0, -13.875)), 33.1, 0.375),
          ("Sutlej-3", "burdett2026", "Burdett2026", "B26", 1, (*ms_to_icrs(-27.0, -8.375), *ms_to_icrs(-37.0, -12.375)), 31.6, 0.375),
          ("Sutlej-4", "burdett2026", "Burdett2026", "B26", 1, (*ms_to_icrs(-26.0, -10.875), *ms_to_icrs(-32.0, -11.625)), 22.9, 0.375),
          ("Sutlej-1", "nidever2024", "Nidever2024", "N24", 0, (3.2, -55.2, 11.0, -61.6), 33.0, 0.24),
          ("Sutlej-2", "nidever2024", "Nidever2024", "N24", 0, (357.9, -53.2, 2.9, -60.3), 31.8, 0.29)]

def write_ecsv(t, path):
    t.write(path, format="ascii.ecsv", delimiter=",", overwrite=True)
    txt = open(path).read().replace("astropy.coordinates.angles.core.", "astropy.coordinates.angles.")
    open(path, "w").write(txt)

def endpoint_dict(c, i, pm=False, rv=0.0):
    return dict(ra=c.ra.deg[i], dec=c.dec.deg[i], distance=c.distance.to_value(u.kpc)[i],
                pm_ra_cosdec=PMRA if pm else 0.0, pm_dec=PMDEC if pm else 0.0, radial_velocity=rv)

rows = []
for name, ref, latex, suf, on, (ra1, dec1, ra2, dec2), dist, width in PIECES:
    e1, e2 = ac.SkyCoord(ra1*u.deg, dec1*u.deg), ac.SkyCoord(ra2*u.deg, dec2*u.deg)
    fr = gc.GreatCircleICRSFrame.from_endpoints(e1, e2)
    a, b = [wrap for wrap in (e.transform_to(fr).phi1.wrap_at(180*u.deg).deg for e in (e1, e2))]
    s = ac.SkyCoord(phi1=np.linspace(a, b, NPTS)*u.deg, phi2=np.zeros(NPTS)*u.deg, frame=fr).icrs
    c = ac.SkyCoord(ra=s.ra, dec=s.dec, distance=np.full(NPTS, dist)*u.kpc, pm_ra_cosdec=np.full(NPTS, PMRA)*MASYR,
                    pm_dec=np.full(NPTS, PMDEC)*MASYR, radial_velocity=np.zeros(NPTS)*KMS)
    m = ac.SkyCoord(phi1=0.5*(a + b)*u.deg, phi2=0*u.deg, frame=fr).icrs

    t = QTable()
    t["ra"] = ac.Longitude(c.ra, wrap_angle=360*u.deg); t["dec"] = ac.Latitude(c.dec)
    t["distance"] = ac.Distance(c.distance.to(u.kpc))
    t["pm_ra_cosdec"] = c.pm_ra_cosdec.to(MASYR); t["pm_dec"] = c.pm_dec.to(MASYR)
    t["radial_velocity"] = c.radial_velocity.to(KMS)
    write_ecsv(t, os.path.join(TDIR, f"track.ep.{name}.{ref}.ecsv"))

    mid = dict(ra=m.ra.deg, dec=m.dec.deg, distance=dist, pm_ra_cosdec=PMRA, pm_dec=PMDEC, radial_velocity=-999.0)
    sm = QTable()
    sm["StreamName"], sm["StreamShortName"], sm["InfoFlags"] = [name], [name.replace("Sutlej-", "Sut")], ["0220"]
    for key, d in [("end_o", endpoint_dict(c, 0)), ("end_f", endpoint_dict(c, -1)), ("mid", mid)]:
        sm[f"{key}.ra"] = ac.Longitude([d["ra"]]*u.deg, wrap_angle=360*u.deg)
        sm[f"{key}.dec"] = ac.Latitude([d["dec"]]*u.deg)
        sm[f"{key}.distance"] = ac.Distance([d["distance"]]*u.kpc)
        sm[f"{key}.pm_ra_cosdec"] = [d["pm_ra_cosdec"]]*MASYR; sm[f"{key}.pm_dec"] = [d["pm_dec"]]*MASYR
        sm[f"{key}.radial_velocity"] = [d["radial_velocity"]]*KMS
    sm["pole.ra"] = ac.Longitude([fr.pole.ra.deg]*u.deg, wrap_angle=360*u.deg)
    sm["pole.dec"] = ac.Latitude([fr.pole.dec.deg]*u.deg); sm["pole.distance"] = [0.0]*u.dimensionless_unscaled
    sm["width_phi2"] = [0.0]*u.deg; sm["width_pm_phi1_cosphi2"] = [0.0]*MASYR; sm["width_pm_phi2"] = [0.0]*MASYR
    write_ecsv(sm, os.path.join(TDIR, f"track.ep.{name}.{ref}.summary.ecsv"))
    rows.append(dict(on=on, trackname=f"{name}-{suf}", name=name, ref=ref, latex=latex, width=width))
    print(f"{name}-{suf}: ({ra1:.2f},{dec1:.2f}) -> ({ra2:.2f},{dec2:.2f}), {e1.separation(e2).deg:.1f} deg, {dist} kpc, On={on}")

# ---------------------------------------------------------------- master logs
def ml_line(r):
    return (f"  {'ep':<4}{r['on']:<3}{r['trackname']:<18}{r['name']:<20}{r['ref']:<16}{r['latex']:<38}"
            f"{'-':<6}{0:<13}{r['width']:<11}{r['latex']:<15}{-9.0:<22}{'-----------':<26}{-9.0:<14}"
            f"{'------------':<18}{-9.0:<14}{'-----------':<18}{0.0:<10}{'--------':<9}apparent     \n")
new_tn = {r["trackname"] for r in rows}
mfile = os.path.join(LDIR, "master_log.txt")
out = [l for l in open(mfile).read().splitlines(keepends=True)
       if l.startswith("#") or len(l.split()) < 3 or l.split()[2] not in new_tn]
out = [l if l.endswith("\n") else l + "\n" for l in out]
# keep alphabetical order by Name: insert before the first data row whose Name sorts after "Sutlej"
at = next((i for i, l in enumerate(out) if not l.startswith("#") and len(l.split()) > 3 and l.split()[3] > "Sutlej-4"), len(out))
out[at:at] = [ml_line(r) for r in sorted(rows, key=lambda r: (r["name"], -r["on"]))]
open(mfile, "w").write("".join(out))

for fn, fmt in [("master_log.discovery_refs.txt", lambda n: f"{n:<24}{2024:<18}Nidever2024\n"),
                ("master_log.comments.txt", lambda n: f"{n:<19}-\n")]:
    p = os.path.join(LDIR, fn)
    L = [l if l.endswith("\n") else l + "\n" for l in open(p).read().splitlines(keepends=True) if l.strip()]
    have = {l.split()[0] for l in L[1:]}
    L += [fmt(n) for n in sorted({r["name"] for r in rows}) if n not in have]
    open(p, "w").write("".join(L))
print("master logs updated")
