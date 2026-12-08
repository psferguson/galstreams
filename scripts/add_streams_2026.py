"""Add 2026 stream discoveries and updated tracks to the galstreams library.

Input: the 'galstreams_missing' table (CSV, one row per stream; columns name, category, reference,
ra1, dec1, ra2, dec2, dm, dist_kpc, pmra, pmdec, width_deg, ...) and the Beas Zenodo release.

What is written (galstreams/tracks + galstreams/lib/master_log*.txt):
  * Wayfinding (DELVE x Gaia DR4) candidates and extensions -> ep tracks, ref ferguson2026 (-F26)
  * Euclid DR1 streams                                       -> ep tracks, ref pelissier2026 (-P26), no PM
  * Tian+24 retrograde stream (our DR4 recovery values)      -> ep track,  ref tian2024 (-T24)
  * Beas                                                     -> st track from the Zenodo polynomial fits
                                                                (component A), ref shipp2026 (-S26)
  * Cocytos, Wambelong: new ep tracks along the existing G09 / S18 sky paths with the revised
    distance / PM (aganze2025 / ferguson2026); the old tracks are switched Off.
ep tracks follow the library's convention: great circle between the end points, N knots, constant
distance and PM, RV = 0; summary end-point PMs 0, mid-point carries the PM, mid RV = -999.

Re-running is safe: existing master-log rows for these TrackNames are replaced, not duplicated.

Usage: python scripts/add_streams_2026.py [--table CSV] [--beas DIR]
"""
import os, re, argparse, unicodedata
import numpy as np, pandas as pd
import astropy.units as u, astropy.coordinates as ac
from astropy.table import QTable, Table
import gala.coordinates as gc

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "galstreams")
TDIR, LDIR = os.path.join(PKG, "tracks"), os.path.join(PKG, "lib")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--table", default="/astro/store/shire/pferguso/projects/ls_magic_stream_search/notes/galstreams_missing/galstreams_missing.csv")
ap.add_argument("--beas", default="/astro/store/shire/pferguso/projects/gaia/dr4/new_stream/blobB_hb/zenodo_v2")
ap.add_argument("--npts", type=int, default=200, help="knots per ep track (library ep tracks use 200)")
args = ap.parse_args()

MASYR, KMS = u.mas/u.yr, u.km/u.s
#           refkey          latex           suffix year
REF = {"Wayfinding": ("ferguson2026", "Ferguson2026", "F26", 2026),
       "Euclid":     ("pelissier2026", "Pelissier2026", "P26", 2026),
       "Tian":       ("tian2024", "Tian2024", "T24", 2024),
       "Beas":       ("shipp2026", "Shipp2026", "S26", 2026),
       "Cocytos":    ("aganze2025", "Aganze2025", "A25", 2025)}

def clean_name(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()   # Isère -> Isere
    s = s.replace(" ext.", "-ext").replace("+", "").strip()
    return re.sub(r"\s+", "-", s)

OURS = {v[0] for v in REF.values()}            # ref keys written by this script (skip on re-runs)
existing_short = set()
for f in os.listdir(TDIR):
    if f.endswith(".summary.ecsv") and f.split(".")[3] not in OURS:
        existing_short.add(Table.read(os.path.join(TDIR, f))["StreamShortName"][0])
def short_name(name):
    if name.endswith("-ext"):                          # e.g. Ravi-ext -> RaviE, not a name that reads like the parent
        name = name[:-4].replace("-", "")[:4] + "E"
    base = name.replace("-", "")
    for k in range(3, len(base) + 1):
        if base[:k] not in existing_short:
            existing_short.add(base[:k]); return base[:k]
    raise ValueError(name)

def write_ecsv(t, path):
    """Comma-delimited, with the class paths the rest of the library uses (readable by older astropy)."""
    t.write(path, format="ascii.ecsv", delimiter=",", overwrite=True)
    txt = open(path).read().replace("astropy.coordinates.angles.core.", "astropy.coordinates.angles.")
    open(path, "w").write(txt)

def write_track(path, c):
    t = QTable()
    t["ra"] = ac.Longitude(c.ra, wrap_angle=360*u.deg); t["dec"] = ac.Latitude(c.dec)
    t["distance"] = ac.Distance(c.distance.to(u.kpc))
    t["pm_ra_cosdec"] = c.pm_ra_cosdec.to(MASYR); t["pm_dec"] = c.pm_dec.to(MASYR)
    t["radial_velocity"] = c.radial_velocity.to(KMS)
    write_ecsv(t, path)

def write_summary(path, name, sname, flags, end_o, end_f, mid, pole):
    """end_o/end_f/mid: dicts of ra,dec,distance,pm_ra_cosdec,pm_dec,radial_velocity (floats)."""
    t = QTable()
    t["StreamName"], t["StreamShortName"], t["InfoFlags"] = [name], [sname], [flags]
    for key, d in [("end_o", end_o), ("end_f", end_f), ("mid", mid)]:
        t[f"{key}.ra"] = ac.Longitude([d["ra"]]*u.deg, wrap_angle=360*u.deg)
        t[f"{key}.dec"] = ac.Latitude([d["dec"]]*u.deg)
        t[f"{key}.distance"] = ac.Distance([d["distance"]]*u.kpc)
        t[f"{key}.pm_ra_cosdec"] = [d["pm_ra_cosdec"]]*MASYR; t[f"{key}.pm_dec"] = [d["pm_dec"]]*MASYR
        t[f"{key}.radial_velocity"] = [d["radial_velocity"]]*KMS
    t["pole.ra"] = ac.Longitude([pole.ra.deg]*u.deg, wrap_angle=360*u.deg)
    t["pole.dec"] = ac.Latitude([pole.dec.deg]*u.deg); t["pole.distance"] = [0.0]*u.dimensionless_unscaled
    t["width_phi2"] = [0.0]*u.deg; t["width_pm_phi1_cosphi2"] = [0.0]*MASYR; t["width_pm_phi2"] = [0.0]*MASYR
    write_ecsv(t, path)

def pt(c, i, pm=True, rv=None):
    return dict(ra=c.ra.deg[i], dec=c.dec.deg[i], distance=c.distance.to_value(u.kpc)[i],
                pm_ra_cosdec=c.pm_ra_cosdec.to_value(MASYR)[i] if pm else 0.0,
                pm_dec=c.pm_dec.to_value(MASYR)[i] if pm else 0.0,
                radial_velocity=c.radial_velocity.to_value(KMS)[i] if rv is None else rv)

def ep_track(ra1, dec1, ra2, dec2, dist, pmra, pmdec, n):
    """Great circle between end points, constant distance and (ICRS) PM, as in the library's ep tracks."""
    e1, e2 = ac.SkyCoord(ra1*u.deg, dec1*u.deg), ac.SkyCoord(ra2*u.deg, dec2*u.deg)
    fr = gc.GreatCircleICRSFrame.from_endpoints(e1, e2)
    a, b = [e.transform_to(fr).phi1.wrap_at(180*u.deg).deg for e in (e1, e2)]
    s = ac.SkyCoord(phi1=np.linspace(a, b, n)*u.deg, phi2=np.zeros(n)*u.deg, frame=fr).icrs
    c = ac.SkyCoord(ra=s.ra, dec=s.dec, distance=np.full(n, dist)*u.kpc,
                    pm_ra_cosdec=np.full(n, pmra)*MASYR, pm_dec=np.full(n, pmdec)*MASYR,
                    radial_velocity=np.zeros(n)*KMS)
    m = ac.SkyCoord(phi1=0.5*(a + b)*u.deg, phi2=0*u.deg, frame=fr).icrs
    mid = dict(ra=m.ra.deg, dec=m.dec.deg, distance=dist, pm_ra_cosdec=pmra, pm_dec=pmdec, radial_velocity=-999.0)
    return c, mid, fr.pole

rows = []   # master-log entries: dict(imp, on, trackname, name, ref, latex, width, year)
def add_ep(name, refkey_group, ra1, dec1, ra2, dec2, dist, pmra, pmdec, width, comment="-", ra_dec_from=None):
    ref, latex, suf, year = REF[refkey_group]
    has_pm = np.isfinite(pmra) and np.isfinite(pmdec)
    if not has_pm: pmra = pmdec = 0.0
    c, mid, pole = ep_track(ra1, dec1, ra2, dec2, dist, pmra, pmdec, args.npts)
    flags = "0020" if has_pm else "0000"
    sname = short_name(name) if ra_dec_from is None else ra_dec_from
    write_track(os.path.join(TDIR, f"track.ep.{name}.{ref}.ecsv"), c)
    write_summary(os.path.join(TDIR, f"track.ep.{name}.{ref}.summary.ecsv"), name, sname, flags,
                  pt(c, 0, pm=False), pt(c, -1, pm=False), mid, pole)
    rows.append(dict(imp="ep", on=1, trackname=f"{name}-{suf}", name=name, ref=ref, latex=latex,
                     width=width, year=year, comment=comment))

# ---------------------------------------------------------------- new streams from the table
tab = pd.read_csv(args.table)
f = lambda v: float(v) if pd.notna(v) and str(v).strip() != "" else np.nan
for _, r in tab.iterrows():
    cat = r["category"]
    if cat.startswith("Wayfinding"): grp = "Wayfinding"
    elif cat.startswith("Euclid"): grp = "Euclid"
    elif r["name"].startswith("Tian+24"): grp = "Tian"
    else: continue                                     # Beas and the '(update)' rows are handled below
    name = "Tian24-retro" if grp == "Tian" else clean_name(r["name"])
    w = f(r["width_deg"])
    comment = f"extension_of_{name[:-4]}" if name.endswith("-ext") else "-"
    add_ep(name, grp, f(r.ra1), f(r.dec1), f(r.ra2), f(r.dec2), f(r.dist_kpc), f(r.pmra), f(r.pmdec),
           w if np.isfinite(w) else -1.0, comment=comment)

# ---------------------------------------------------------------- Beas (empirical track, Zenodo release)
poly = pd.read_csv(os.path.join(args.beas, "beas_track_polyfits.csv")).set_index(["component", "quantity"])
def pv(q, x):
    p = poly.loc[("A", q)]
    return np.polyval([0.0 if pd.isna(p[k]) else p[k] for k in ["c4", "c3", "c2", "c1", "c0"]], x)
lo, hi = poly.loc[("A", "phi2"), "phi1_min"], poly.loc[("A", "phi2"), "phi1_max"]
phi1 = np.arange(lo, hi + 1e-9, 0.25)
fr_b = gc.GreatCircleICRSFrame.from_endpoints(ac.SkyCoord(40.0*u.deg, -35.0*u.deg), ac.SkyCoord(323.0*u.deg, -61.7*u.deg))
dm = 16.1802 - 0.00163231*phi1                          # adopted distance relation (Zenodo README)
cb = ac.SkyCoord(phi1=phi1*u.deg, phi2=pv("phi2", phi1)*u.deg, distance=10**(dm/5 - 2)*u.kpc,
                 pm_phi1_cosphi2=pv("pm_phi1_cosphi2", phi1)*MASYR, pm_phi2=pv("pm_phi2", phi1)*MASYR,
                 radial_velocity=np.zeros(phi1.size)*KMS, frame=fr_b).icrs
ref, latex, suf, year = REF["Beas"]
write_track(os.path.join(TDIR, f"track.st.Beas.{ref}.ecsv"), cb)
im = np.argmin(np.abs(phi1 - 0.5*(lo + hi)))
write_summary(os.path.join(TDIR, f"track.st.Beas.{ref}.summary.ecsv"), "Beas", short_name("Beas"), "1110",
              pt(cb, 0), pt(cb, -1), pt(cb, im), fr_b.pole)
wb = float(tab.loc[tab.name == "Beas", "width_deg"].iloc[0])
rows.append(dict(imp="st", on=1, trackname=f"Beas-{suf}", name="Beas", ref=ref, latex=latex, width=wb, year=year, comment="-"))

# ---------------------------------------------------------------- updates along existing sky paths
def old_ends(fn):
    s = Table.read(os.path.join(TDIR, fn))
    return (s["end_o.ra"][0], s["end_o.dec"][0], s["end_f.ra"][0], s["end_f.dec"][0], s["StreamShortName"][0])
def upd(label):
    return tab.loc[tab.name == f"{label} (update)"].iloc[0]
oc = old_ends("track.ep.Cocytos.grillmair2009.summary.ecsv"); u_c = upd("Cocytos")
add_ep("Cocytos", "Cocytos", *oc[:4], f(u_c.dist_kpc), f(u_c.pmra), f(u_c.pmdec), 0.3, ra_dec_from=oc[4])
ow = old_ends("track.ep.Wambelong.shipp2018.summary.ecsv"); u_w = upd("Wambelong")
add_ep("Wambelong", "Wayfinding", *ow[:4], f(u_w.dist_kpc), f(u_w.pmra), f(u_w.pmdec), 0.4, ra_dec_from=ow[4])
SWITCH_OFF = {"Cocytos-G09", "Wambelong-S18"}
WIDTH_REF_OVERRIDE = {"Cocytos-A25": "Riley2020", "Wambelong-F26": "Riley2020"}   # widths kept from the old rows

# ---------------------------------------------------------------- master logs
def ml_line(r):
    wref = WIDTH_REF_OVERRIDE.get(r["trackname"], r["latex"] if r["width"] > 0 else "-----------")
    return (f"  {r['imp']:<4}{r['on']:<3}{r['trackname']:<18}{r['name']:<20}{r['ref']:<16}{r['latex']:<38}"
            f"{'-':<6}{0:<13}{r['width']:<11}{wref:<15}{-9.0:<22}{'-----------':<26}{-9.0:<14}"
            f"{'------------':<18}{-9.0:<14}{'-----------':<18}{0.0:<10}{'--------':<9}apparent     \n")

mfile = os.path.join(LDIR, "master_log.txt")
lines = open(mfile).read().splitlines(keepends=True)
new_tn = {r["trackname"] for r in rows}
out = []
for l in lines:
    tok = l.split()
    if not l.startswith("#") and len(tok) > 2:
        if tok[2] in new_tn: continue                                   # re-run: drop our old rows
        if tok[2] in SWITCH_OFF and tok[1] == "1":
            l = l.replace(f"  {tok[0]}  1  {tok[2]}", f"  {tok[0]}  0  {tok[2]}", 1)
    out.append(l)
def insert_rows(lines, new, col):
    """Put each new line after the last existing line with the same value in column col, else at the end."""
    lines = [l if l.endswith("\n") else l + "\n" for l in lines]
    for nl in new:
        key = nl.split()[col]
        idx = [i for i, l in enumerate(lines) if not l.startswith("#") and len(l.split()) > col and l.split()[col] == key]
        if idx: lines.insert(idx[-1] + 1, nl)
        else: lines.append(nl)
    return lines
open(mfile, "w").write("".join(insert_rows(out, [ml_line(r) for r in rows], 3)))

for fn, col_fmt in [("master_log.discovery_refs.txt", lambda r: f"{r['name']:<24}{r['year']:<18}{r['latex']}\n"),
                    ("master_log.comments.txt",       lambda r: f"{r['name']:<19}{r['comment']}\n")]:
    p = os.path.join(LDIR, fn)
    L = open(p).read().splitlines(keepends=True)
    have = {l.split()[0] for l in L[1:] if l.strip()}
    add = {r["name"]: col_fmt(r) for r in rows if r["name"] not in have}
    open(p, "w").write("".join(insert_rows([l for l in L if l.strip()], list(add.values()), 0)))

print(f"wrote {len(rows)} tracks:", ", ".join(r["trackname"] for r in rows))
print("switched Off:", ", ".join(sorted(SWITCH_OFF)))
