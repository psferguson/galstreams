"""Add the globular-cluster streams of Chen, Gnedin & Price-Whelan 2026 (ApJS 283, 60; arXiv:2510.14924;
"StarStream on Gaia") whose length exceeds 2 deg.

Data: public release https://github.com/ybillchen/StarStream_DR (Zenodo 10.5281/zenodo.18642691): per-cluster Gaia DR3
member lists (membership probability > 0.5, the paper's P_th) for 34 high-quality + 53 low-quality GCs, and the GC
table (l, b, d_sun [Hilker+2019 catalogue, i.e. Baumgardt-based], ...).  The paper publishes NO observed stream
length or track, so:
  length  = r90 = 90th percentile of the angular separation of the members from the GC (the paper's own length
            statistic, which it quotes for simulated streams; here applied to the detections, search radius 10 deg
            so r90 is capped near ~10 deg).  Selection: r90 > 2 deg.
  track   = great circle through the GC along the principal axis of the members' tangent-plane offsets (second
            moment about the GC); end points = 5th / 95th percentile of the along-axis offset.  Constant distance
            (the GC's), constant PM (median of the members), RV = 0.  ep-type track, InfoFlags 0220.
  width   = 1.4826*MAD of the members' offset perpendicular to the axis (deg).
Skipped: GCs that already have a galstreams stream (named GC or an active track passing within 1 deg of the GC), NGC 5024
(blended with the NGC 5053 stream; Chen+26 fit them jointly), and Sgr-stream contaminants (GC within 2 deg of the
Sagittarius-A20 track, incl. the four members Chen+26 flag: NGC 6715, Arp 2, Ter 7, Ter 8).
Re-running is safe: rows for these TrackNames are replaced.
Usage: python scripts/add_chen2026.py DR_DIR OUT_CSV [--dry]
"""
import os, sys
import numpy as np, h5py
import astropy.units as u, astropy.coordinates as ac
from astropy.table import QTable
import gala.coordinates as gc

DR, OUT = sys.argv[1], sys.argv[2]
DRY = "--dry" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
TDIR, LDIR = os.path.join(HERE, "..", "galstreams", "tracks"), os.path.join(HERE, "..", "galstreams", "lib")
MASYR, KMS = u.mas/u.yr, u.km/u.s
NPTS, RCUT = 200, 2.0
REF, LATEX, SUF = "chen2026", "Chen2026", "C26"

# GCs that already have a galstreams stream under another designation
ALIAS = {"NGC4590": "M68", "NGC6341": "M92", "NGC5904": "M5", "NGC5272": "M3", "NGC7089": "M2", "NGC7099": "M30",
         "NGC5139": "OmegaCen-Fimbulthul"}
MANUAL_SKIP = {"NGC5024": "blended with the (already catalogued) NGC5053 stream; Chen+26 fit the pair jointly",
               "NGC6715": "Sgr nucleus (M54); Sgr-stream member flagged by Chen+26",
               "Arp2": "Sgr-stream member flagged by Chen+26", "Ter7": "Sgr-stream member flagged by Chen+26",
               "Ter8": "Sgr-stream member flagged by Chen+26"}

def clean(n): return n.replace("_", "")

# re-run safety: drop this script's earlier master-log rows before loading the library
_mf = os.path.join(LDIR, "master_log.txt")
_L = open(_mf).read().splitlines(keepends=True)
open(_mf, "w").write("".join(l for l in _L if l.startswith("#") or len(l.split()) < 3 or not l.split()[2].endswith("-" + SUF)))
import galstreams
mw = galstreams.MWStreams(verbose=False, implement_Off=False)
# every stream Name in the master log, switched On or Off (a GC with only an Off track still "has a stream")
gc_named = {l.split()[3] for l in open(os.path.join(LDIR, "master_log.txt")) if not l.startswith("#") and len(l.split()) > 3
            and not l.split()[2].endswith("-" + SUF)}
on_tracks = [t for t in mw.keys() if mw.summary.loc[t, "On"]]
sgr = mw["Sagittarius-A20"].track

def nearest_track(c):
    best = (1e9, "")
    for t in on_tracks:
        s = c.separation(mw[t].track).deg.min()
        if s < best[0]: best = (s, t)
    return best

recs = []
for q in ("high", "low"):
    meta = {l.split()[0]: l.split() for l in open(f"{DR}/gc_{q}_quality.txt") if not l.startswith("#")}
    with h5py.File(f"{DR}/starstream_gaia_dr3_{q}_quality.hdf5") as f:
        for k in f:
            g = f[k]; ra, dec = g["ra"][:], g["dec"][:]
            pmra, pmdec = np.nanmedian(g["pmra"][:]), np.nanmedian(g["pmdec"][:])
            m = meta[k]; dist = float(m[3])
            c0 = ac.SkyCoord(l=float(m[1])*u.deg, b=float(m[2])*u.deg, frame="galactic").icrs
            s = ac.SkyCoord(ra*u.deg, dec*u.deg)
            r90 = np.percentile(c0.separation(s).deg, 90)
            name = clean(k); host = ALIAS.get(name, name)
            r = dict(q=q, gc=k, name=name, N=len(ra), d=dist, r90=r90, c0=c0, s=s, pm=(pmra, pmdec), status="add", reason="")
            if r90 <= RCUT: r["status"], r["reason"] = "short", f"r90={r90:.2f} deg <= {RCUT}"
            elif name in MANUAL_SKIP: r["status"], r["reason"] = "skip", MANUAL_SKIP[name]
            elif host in gc_named or name in gc_named: r["status"], r["reason"] = "skip", f"host GC already has a galstreams stream ({host})"
            else:
                sep, tn = nearest_track(c0)
                if sep < 1.0: r["status"], r["reason"] = "skip", f"known stream {tn} passes {sep:.2f} deg from the GC (not clearly distinct)"
                elif c0.separation(sgr).deg.min() < 2.0: r["status"], r["reason"] = "skip", f"within 2 deg of the Sagittarius-A20 track (Sgr contamination)"
                else: r["reason"] = f"nearest existing track {tn} at {sep:.1f} deg"
            if r["status"] == "add" and q != "high": r["status"], r["reason"] = "skip", "low-quality StarStream detection (only the high-quality sample is added)"
            recs.append(r)

def build(r):
    c0, s = r["c0"], r["s"]
    off = c0.skyoffset_frame()
    so = s.transform_to(off)
    dx, dy = so.lon.wrap_at(180*u.deg).deg, so.lat.deg
    w, v = np.linalg.eigh(np.array([[np.mean(dx*dx), np.mean(dx*dy)], [np.mean(dx*dy), np.mean(dy*dy)]]))
    ax = v[:, 1]                                   # principal axis (dx, dy)
    if ax[1] < 0: ax = -ax
    along = dx*ax[0] + dy*ax[1]; perp = -dx*ax[1] + dy*ax[0]
    a, b = np.percentile(along, [5, 95])
    pa = np.arctan2(ax[0], ax[1])*u.rad            # position angle of the axis (E of N)
    def at(t): return c0.directional_offset_by(pa if t >= 0 else pa + 180*u.deg, abs(t)*u.deg)
    e1, e2 = at(a), at(b)
    fr = gc.GreatCircleICRSFrame.from_endpoints(e1, e2)
    p1 = [e.transform_to(fr).phi1.wrap_at(180*u.deg).deg for e in (e1, e2)]
    sk = ac.SkyCoord(phi1=np.linspace(p1[0], p1[1], NPTS)*u.deg, phi2=np.zeros(NPTS)*u.deg, frame=fr).icrs
    mid = ac.SkyCoord(phi1=0.5*(p1[0] + p1[1])*u.deg, phi2=0*u.deg, frame=fr).icrs
    width = 1.4826*np.median(np.abs(perp - np.median(perp)))
    return e1, e2, fr, sk, mid, abs(b - a), width

def write_ecsv(t, path):
    t.write(path, format="ascii.ecsv", delimiter=",", overwrite=True)
    txt = open(path).read().replace("astropy.coordinates.angles.core.", "astropy.coordinates.angles.")
    open(path, "w").write(txt)

rows = []
for r in recs:
    if r["status"] != "add": continue
    e1, e2, fr, sk, mid, length, width = build(r)
    r.update(track_len=length, width=width, ends=(e1.ra.deg, e1.dec.deg, e2.ra.deg, e2.dec.deg))
    PMRA, PMDEC = r["pm"]; dist = r["d"]; name = r["name"]
    if DRY: continue
    t = QTable()
    t["ra"] = ac.Longitude(sk.ra, wrap_angle=360*u.deg); t["dec"] = ac.Latitude(sk.dec)
    t["distance"] = ac.Distance(np.full(NPTS, dist)*u.kpc)
    t["pm_ra_cosdec"] = np.full(NPTS, PMRA)*MASYR; t["pm_dec"] = np.full(NPTS, PMDEC)*MASYR
    t["radial_velocity"] = np.zeros(NPTS)*KMS
    write_ecsv(t, os.path.join(TDIR, f"track.ep.{name}.{REF}.ecsv"))
    sm = QTable()
    sm["StreamName"], sm["StreamShortName"], sm["InfoFlags"] = [name], [name], ["0220"]
    pts = {"end_o": (sk.ra.deg[0], sk.dec.deg[0], 0.0), "end_f": (sk.ra.deg[-1], sk.dec.deg[-1], 0.0), "mid": (mid.ra.deg, mid.dec.deg, 1.0)}
    for key, (ra_, dec_, withpm) in pts.items():
        sm[f"{key}.ra"] = ac.Longitude([ra_]*u.deg, wrap_angle=360*u.deg); sm[f"{key}.dec"] = ac.Latitude([dec_]*u.deg)
        sm[f"{key}.distance"] = ac.Distance([dist]*u.kpc)
        sm[f"{key}.pm_ra_cosdec"] = [PMRA*withpm]*MASYR; sm[f"{key}.pm_dec"] = [PMDEC*withpm]*MASYR
        sm[f"{key}.radial_velocity"] = [-999.0 if key == "mid" else 0.0]*KMS
    sm["pole.ra"] = ac.Longitude([fr.pole.ra.deg]*u.deg, wrap_angle=360*u.deg)
    sm["pole.dec"] = ac.Latitude([fr.pole.dec.deg]*u.deg); sm["pole.distance"] = [0.0]*u.dimensionless_unscaled
    sm["width_phi2"] = [0.0]*u.deg; sm["width_pm_phi1_cosphi2"] = [0.0]*MASYR; sm["width_pm_phi2"] = [0.0]*MASYR
    write_ecsv(sm, os.path.join(TDIR, f"track.ep.{name}.{REF}.summary.ecsv"))
    rows.append(dict(trackname=f"{name}-{SUF}", name=name, width=round(float(width), 2)))

import csv
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["gc", "quality", "N_members", "d_kpc", "r90_deg", "status", "reason", "track_len_deg", "width_deg", "end1_ra", "end1_dec", "end2_ra", "end2_dec", "pmra", "pmdec"])
    for r in sorted(recs, key=lambda r: (r["q"] != "high", -r["r90"])):
        e = r.get("ends", ("",)*4)
        w.writerow([r["gc"], r["q"], r["N"], r["d"], f"{r['r90']:.2f}", r["status"], r["reason"], f"{r.get('track_len', float('nan')):.2f}" if "track_len" in r else "", f"{r['width']:.2f}" if "width" in r else "", *[f"{x:.2f}" if x != "" else "" for x in e], f"{r['pm'][0]:.3f}", f"{r['pm'][1]:.3f}"])
print({k: sum(r["status"] == k for r in recs) for k in ("add", "skip", "short")}, "of", len(recs))
if DRY: sys.exit()

# ---------------------------------------------------------------- master logs
def ml_line(r):
    return (f"  {'ep':<4}{1:<3}{r['trackname']:<18}{r['name']:<20}{REF:<16}{LATEX:<38}"
            f"{'GC':<6}{0:<13}{r['width']:<11}{LATEX:<15}{-9.0:<22}{'-----------':<26}{-9.0:<14}"
            f"{'------------':<18}{-9.0:<14}{'-----------':<18}{0.0:<10}{'--------':<9}apparent     \n")
new_tn = {r["trackname"] for r in rows}
mfile = os.path.join(LDIR, "master_log.txt")
out = [l if l.endswith("\n") else l + "\n" for l in open(mfile).read().splitlines(keepends=True)
       if l.startswith("#") or len(l.split()) < 3 or l.split()[2] not in new_tn]
for r in sorted(rows, key=lambda r: r["name"]):           # insert after the last row whose Name sorts <= new Name
    idx = [i for i, l in enumerate(out) if not l.startswith("#") and len(l.split()) > 3 and l.split()[3].lower() <= r["name"].lower()]
    out.insert(idx[-1] + 1 if idx else len(out), ml_line(r))
open(mfile, "w").write("".join(out))
COMMENT = "Chen2026_StarStream_Gaia_members;_track=great-circle_fit_(members_PCA_through_GC);_d=host_GC_(Hilker2019);_pm=median_members"
for fn, fmt in [("master_log.discovery_refs.txt", lambda n: f"{n:<24}{2026:<18}{LATEX}\n"),
                ("master_log.comments.txt", lambda n: f"{n:<19}{COMMENT}\n")]:
    p = os.path.join(LDIR, fn)
    L = [l if l.endswith("\n") else l + "\n" for l in open(p).read().splitlines(keepends=True) if l.strip()]
    have = {l.split()[0] for l in L[1:]}
    L += [fmt(r["name"]) for r in sorted(rows, key=lambda r: r["name"]) if r["name"] not in have]
    open(p, "w").write("".join(L))
print("wrote", len(rows), "tracks")
