"""Download the three public datasets and cache them as arrays under data/<name>/.

    python -m cf.download apoptosis
    python -m cf.download bbbc048   [--zip local.zip]
    python -m cf.download synapse   [--zip local.zip ...]   (streams 125 GB, keeps ~1.4 GB)

Each cache: X.npy (N, C, H, W), y.npy, groups.npy, meta.json (channel and class names, truth).
"""
import argparse, io, json, os, re, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests

from .config import DATA, IMG

CHUNK = 1 << 22


def fetch(url, dest, headers=None):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    headers = dict(headers or {}, **({"Range": f"bytes={done}-"} if done else {}))
    print(f"  downloading {url}", flush=True)
    with requests.get(url, stream=True, timeout=120, headers=headers, allow_redirects=True) as r:
        r.raise_for_status()
        mode = "ab" if (done and r.status_code == 206) else "wb"
        with open(part, mode) as f:
            for b in r.iter_content(CHUNK):
                f.write(b)
    part.rename(dest)
    print(f"  saved {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
    return dest


def pad_crop(img, size):
    """Centre-pad or centre-crop an (H, W, ...) array to size x size."""
    h, w = img.shape[:2]
    out = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    sh, sw = max(0, (h - size) // 2), max(0, (w - size) // 2)
    crop = img[sh:sh + min(h, size), sw:sw + min(w, size)]
    dh, dw = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[dh:dh + crop.shape[0], dw:dw + crop.shape[1]] = crop
    return out


def save(name, X, y, groups, meta):
    out = DATA / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    np.save(out / "y.npy", np.asarray(y, dtype=np.int64))
    np.save(out / "groups.npy", np.asarray(groups, dtype=np.int64))
    meta["n"] = int(len(y))
    meta["class_counts"] = {meta["classes"][k]: int(v) for k, v in sorted(Counter(np.asarray(y).tolist()).items())}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  cached {name}: X {X.shape} {X.dtype}; classes {meta['class_counts']}", flush=True)


# ------------------------------------------------------------------ apoptosis (Kranich et al. 2020)
def apoptosis(local=None):
    import h5py
    f = Path(local[0]) if local else fetch("https://github.com/theislab/dali/raw/master/data/X_M1.h5",
                                            DATA / "raw" / "X_M1.h5")
    with h5py.File(f, "r") as h:
        X = np.transpose(h["X"][:], (0, 3, 1, 2))          # (N, 2, 32, 32) uint16
        y = h["y"][:].astype(np.int64)
        fn = [s.decode() for s in h["fnames"][:]]
    tissue = np.array([0 if " BM " in s else 1 for s in fn])
    save("apoptosis", X, y, tissue, dict(
        channels=["Brightfield", "MFG-E8-eGFP"], classes=["apoptotic", "EV-bound live"],
        groups=["bone marrow", "spleen"],
        truth={"important": ["MFG-E8-eGFP"],
               "source": "Kranich 2020; PXPermute 2024 (fluorescence > brightfield, confirmed by remove-and-retrain)"}))


# ------------------------------------------------------------------ BBBC048 (Eulenberg et al. 2017)
PHASES = {"G1": 0, "S": 1, "G2": 2, "Prophase": 3, "Metaphase": 3, "Anaphase": 3, "Telophase": 3}


def bbbc048(local=None):
    from PIL import Image
    z = Path(local[0]) if local else fetch("https://data.broadinstitute.org/bbbc/BBBC048/BBBC048v1.zip",
                                            DATA / "raw" / "BBBC048v1.zip")
    with zipfile.ZipFile(z) as outer:                 # the images sit in CellCycle.zip inside the download
        inner = [n for n in outer.namelist() if n.endswith("CellCycle.zip")]
        if inner:
            dest = DATA / "raw" / "CellCycle.zip"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(outer.read(inner[0]))
            z = dest
    size = IMG["bbbc048"]
    cells = defaultdict(dict)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            m = re.search(r"([^/]+)/(\d+)_Ch(\d+)\.[^/]*$", n)
            if m and m.group(1) in PHASES:
                cells[(m.group(1), int(m.group(2)))][int(m.group(3))] = n
        chans = sorted(Counter(c for d in cells.values() for c in d).items())
        print("  channel files found:", dict(chans), flush=True)
        n_max = max(v for _, v in chans)
        keep_ch = [c for c, v in chans if v == n_max]
        keys = sorted(k for k, d in cells.items() if all(c in d for c in keep_ch))
        print(f"  {len(keys)} cells with all of channels {keep_ch}", flush=True)
        X = np.zeros((len(keys), len(keep_ch), size, size), dtype=np.uint8)
        for i, k in enumerate(keys):
            for j, c in enumerate(keep_ch):
                im = np.asarray(Image.open(io.BytesIO(zf.read(cells[k][c]))).convert("L"))
                X[i, j] = pad_crop(im, size)
    y = np.array([PHASES[k[0]] for k in keys])
    names = [f"Ch{c}" for c in keep_ch]
    roles = infer_bbbc048_roles(X, y, names)
    save("bbbc048", X, y, np.zeros(len(y)), dict(
        channels=names, classes=["G1", "S", "G2", "Mitosis"], groups=["all"], channel_roles=roles,
        truth={"important": [r for r in (roles.get("PI"), roles.get("MPM2")) if r],
               "source": "Eulenberg 2017: labels were set from the PI (DNA) and MPM2 (mitosis) stains; the public "
                         "release holds PI but not MPM2. Which file channel is which was inferred from "
                         "intensities (see channel_roles)"}))


def infer_bbbc048_roles(X, y, names):
    """Guess which channel is which from physics: PI intensity doubles from G1 to G2,
    MPM2 lights up in mitosis, brightfield has the brightest background."""
    Xf = X.astype(np.float32)
    mean = lambda cls, c: Xf[y == cls, c].mean() + 1e-3
    border = np.concatenate([Xf[:, :, :3, :].reshape(len(Xf), len(names), -1),
                             Xf[:, :, -3:, :].reshape(len(Xf), len(names), -1)], 2).mean((0, 2))
    roles, left = {}, list(range(len(names)))
    bf = int(np.argmax(border)); roles["Brightfield"] = names[bf]; left.remove(bf)
    pi = max(left, key=lambda c: mean(2, c) / mean(0, c)); roles["PI"] = names[pi]; left.remove(pi)
    if len(left) >= 2:                                 # 4-channel export: MPM2 rises in mitosis
        mpm2 = max(left, key=lambda c: mean(3, c) / Xf[y < 3, c].mean()); roles["MPM2"] = names[mpm2]; left.remove(mpm2)
    if left:                                           # the public release has 3 channels: BF, darkfield, PI
        roles["Darkfield"] = names[left[0]]
    stats = {names[c]: {"G1": float(mean(0, c)), "G2": float(mean(2, c)), "Mitosis": float(mean(3, c)),
                        "border": float(border[c])} for c in range(len(names))}
    print("  inferred channel roles:", roles, flush=True)
    print("  per-channel mean intensity:", json.dumps(stats), flush=True)
    roles["_stats"] = stats
    return roles


# ------------------------------------------------------------------ Synapse formation (Essig et al., Dryad, CC0)
SYN_CH = ["Brightfield", "Antibody", "CD18", "F-Actin", "MHCII", "CD3", "P-CD3zeta", "Live-Dead"]


def dryad_headers():
    """Dryad serves file downloads through its API only to API accounts (anonymous: HTTP 401).
    Tokens last 10 hours, so with DRYAD_CLIENT_ID and DRYAD_CLIENT_SECRET set (from 'Create a Dryad
    API account' on your Dryad My account page) a fresh token is fetched for every zip.
    DRYAD_TOKEN alone also works, until it expires."""
    cid, secret = os.environ.get("DRYAD_CLIENT_ID"), os.environ.get("DRYAD_CLIENT_SECRET")
    tok = os.environ.get("DRYAD_TOKEN")
    if cid and secret:
        r = requests.post("https://datadryad.org/oauth/token", timeout=60,
                          data={"client_id": cid, "client_secret": secret, "grant_type": "client_credentials"})
        r.raise_for_status()
        tok = r.json()["access_token"]
        print("  got a fresh Dryad token", flush=True)
    if not tok:
        print("  no Dryad credentials set: Dryad will refuse the file downloads (HTTP 401)", flush=True)
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def dryad_zips():
    api = "https://datadryad.org"
    h = dryad_headers()
    ds = requests.get(f"{api}/api/v2/datasets/doi%3A10.5061%2Fdryad.ht76hdrk7", headers=h, timeout=60).json()
    ver = ds["_links"]["stash:version"]["href"]
    files = requests.get(api + ver + "/files", headers=h, timeout=60).json()["_embedded"]["stash:files"]
    return [(f["path"], api + f["_links"]["stash:download"]["href"]) for f in files if f["path"].endswith(".zip")]


# PXPermute's labelled subset: these 9 classes, live cells, conditions without a therapeutic antibody.
# The Dryad release also labels other categories (dead, out of focus, unknown, ...) and the antibody
# conditions; keeping those would make the antibody and live/dead channels informative.
SYN_CLASSES = ["B_cell", "T_cell", "T_cell_with_signaling", "T_cell_with_B_cell_fragments",
               "B_T_cell_in_one_layer", "Synapses_without_signaling", "Synapses_with_signaling",
               "No_cell_cell_interaction", "Multiplets"]


def no_antibody(condition):
    """-SEA / +SEA (superantigen) conditions; Teplizumab and the TCBs are therapeutic antibodies."""
    c = condition.lower()
    return "sea" in c and not any(k in c for k in ("tcb", "tepli"))


def cell_meta(member):
    """Experiment, donor and condition from data_path/Experiment_N/Donor_X/<condition>/<cell>.h5."""
    parts = Path(member).parts
    exp = next((p for p in parts if p.lower().startswith("experiment")), "unknown")
    i = next((k for k, p in enumerate(parts) if p.lower().startswith("donor")), None)
    donor = parts[i] if i is not None else "unknown"
    cond = parts[i + 1] if i is not None and i + 1 < len(parts) - 1 else "unknown"
    return exp, donor, cond


def synapse(local=None):
    import h5py
    size = IMG["synapse"]
    raw = DATA / "raw" / "synapse"
    raw.mkdir(parents=True, exist_ok=True)
    done_file = raw / "done.json"
    done = json.loads(done_file.read_text()) if done_file.exists() else {}
    sources = [(Path(p).name, p) for p in local] if local else dryad_zips()
    for name, url in sources:
        part_file = raw / f"{name}.labelled.npz"
        if name in done and part_file.exists() and "conditions" in np.load(part_file).files:
            print(f"  {name}: already processed", flush=True)
            continue
        zpath = Path(url) if local else fetch(url, raw / name, headers=dryad_headers())
        imgs, labels, members, n_all = [], [], [], 0
        with zipfile.ZipFile(zpath) as zf:
            for m in zf.namelist():
                if not m.endswith(".h5"):
                    continue
                n_all += 1
                with h5py.File(io.BytesIO(zf.read(m)), "r") as h:
                    if "label" not in h:
                        continue
                    lab = h["label"][()]
                    img = h["image"][()]
                lab = lab.decode() if isinstance(lab, bytes) else str(lab)
                if img.shape[-1] != len(SYN_CH) and img.shape[0] == len(SYN_CH):
                    img = np.moveaxis(img, 0, -1)
                imgs.append(np.moveaxis(pad_crop(img[..., :len(SYN_CH)], size), -1, 0).astype(np.uint16))
                labels.append(lab)
                members.append(m)
        meta = [cell_meta(m) for m in members]
        np.savez(part_file, X=np.stack(imgs) if imgs else np.zeros((0, 8, size, size), np.uint16),
                 labels=np.array(labels), members=np.array(members),
                 experiments=np.array([e for e, _, _ in meta]), donors=np.array([d for _, d, _ in meta]),
                 conditions=np.array([c for _, _, c in meta]))
        print(f"  {name}: {n_all} cells scanned, {len(labels)} labelled kept", flush=True)
        done[name] = len(labels)
        done_file.write_text(json.dumps(done))
        if not local:
            zpath.unlink()                       # free disk before the next 20-43 GB zip
    parts = [np.load(raw / f"{n}.labelled.npz") for n in done]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    labels, conds, donors = cat("labels"), cat("conditions"), cat("donors")
    import pandas as pd
    tab = pd.crosstab(pd.Series(labels, name="label"), pd.Series(conds, name="condition"), margins=True)
    print("  all labelled cells, by label and condition:\n" + tab.to_string(), flush=True)
    keep = np.array([l in SYN_CLASSES for l in labels]) & np.array([no_antibody(c) for c in conds])
    print(f"  kept {keep.sum()} of {len(keep)} labelled cells (PXPermute's 9 classes, no-antibody conditions; "
          f"PXPermute reports 5,221)", flush=True)
    if keep.sum() == 0:
        raise SystemExit("no cells matched the 9 classes and no-antibody conditions: check the table above "
                         "(condition folder names) and adjust SYN_CLASSES / no_antibody()")
    X = np.concatenate([p["X"] for p in parts])[keep]
    labels, donors = labels[keep], donors[keep]
    classes = [c for c in SYN_CLASSES if c in set(labels.tolist())]
    dlist = sorted(set(donors.tolist()))
    save("synapse", X, [classes.index(l) for l in labels], [dlist.index(d) for d in donors], dict(
        channels=SYN_CH, classes=classes, groups=dlist,
        conditions_kept=sorted(set(conds[keep].tolist())), n_labelled_total=int(len(keep)),
        truth={"important": ["MHCII", "CD3", "P-CD3zeta"], "null": ["Antibody", "Live-Dead"],
               "source": "Essig/Shetab Boushehri 2022; PXPermute 2024: in the subset of live cells without "
                         "antibody, Ab and live/dead carry no information; MHCII, CD3, P-CD3zeta are the "
                         "published top channels"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["apoptosis", "bbbc048", "synapse"])
    ap.add_argument("--zip", nargs="*", help="use local file(s) instead of downloading")
    a = ap.parse_args()
    globals()[a.which](a.zip)
