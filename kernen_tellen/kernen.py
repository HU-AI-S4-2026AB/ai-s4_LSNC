"""Alle functies voor het tellen van celkernen met Cellpose.

De notebooks in deze map roepen deze functies alleen aan:
- 1_labelen.ipynb    : Cellpose zoekt de kernen en zet elke foto klaar om na te kijken
- 2_corrigeren.ipynb : foto voor foto nakijken in het Cellpose-programma, voor/na bekijken en tellen

Mappen per vergroting (bijv. output/40x/):
    1_cellpose/       <naam>.npy = wat Cellpose vond (wordt nooit veranderd) + instellingen.csv
    2_nog_nakijken/   <naam>.tif + <naam>_seg.npy die je nog moet nakijken
    3_nagekeken/      <naam>.tif + <naam>_seg.npy die je hebt nagekeken (klaar, ook om bij te trainen)
    telling.csv       aantal kernen van alle foto's, met een kolom 'status'
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # voorkomt een 'OMP: Error #15'-crash; moet vóór cellpose/torch staan

import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage import io, exposure, segmentation

FOTO_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
INSTELLINGEN_CSV = "instellingen.csv"   # in 1_cellpose/: hoe elke foto gelabeld is

CELLPOSE_MAP  = "1_cellpose"       # wat Cellpose vond, nooit veranderd
NAKIJKEN_MAP  = "2_nog_nakijken"   # nog nakijken in het Cellpose-programma
NAGEKEKEN_MAP = "3_nagekeken"      # nagekeken: klaar


#  mappen en foto's

def maak_mappen(*mappen):
    """Maakt de mappen aan als ze nog niet bestaan."""
    for m in mappen:
        Path(m).mkdir(parents=True, exist_ok=True)


def mappen(vergroting, basis="output"):
    """Alle mappen van één vergroting, bijv. mappen("40x").out, .cellpose, .nakijken, .nagekeken"""
    out = Path(basis) / vergroting
    return SimpleNamespace(out=out,
                           cellpose=out / CELLPOSE_MAP,
                           nakijken=out / NAKIJKEN_MAP,
                           nagekeken=out / NAGEKEKEN_MAP)


def natuurlijke_volgorde(tekst):
    """Sorteersleutel zodat '2' vóór '10' komt (1, 2, ..., 10 in plaats van 1, 10, 2)."""
    tekst = Path(tekst).name if isinstance(tekst, Path) else str(tekst)
    return [int(stuk) if stuk.isdigit() else stuk.lower() for stuk in re.split(r"(\d+)", tekst)]


def sorteer(namen):
    """Sorteert namen of paden op natuurlijke volgorde (1, 2, ..., 10)."""
    return sorted(namen, key=natuurlijke_volgorde)


def seg_namen(map_):
    """Namen (zonder _seg.npy) van alle foto's met een _seg.npy in deze map, op volgorde."""
    return sorteer(p.name[:-len("_seg.npy")] for p in Path(map_).glob("*_seg.npy"))


def is_al_gelabeld(m, naam):
    """True als deze foto al in 2_nog_nakijken of 3_nagekeken staat. m = mappen(...)"""
    return any((map_ / f"{naam}_seg.npy").exists() for map_ in (m.nakijken, m.nagekeken))


def markeer_nagekeken(m, naam):
    """Verplaatst <naam>.tif + <naam>_seg.npy van 2_nog_nakijken naar 3_nagekeken."""
    bestanden = [f"{naam}.tif", f"{naam}_seg.npy"]
    for b in bestanden:
        if not (m.nakijken / b).exists():
            raise FileNotFoundError(f"'{m.nakijken / b}' bestaat niet.")
        if (m.nagekeken / b).exists():
            raise FileExistsError(f"'{m.nagekeken / b}' bestaat al, ik overschrijf niets.")
    m.nagekeken.mkdir(parents=True, exist_ok=True)
    for b in bestanden:
        shutil.move(str(m.nakijken / b), str(m.nagekeken / b))


def zoek_fotos(data_dir, namen=None):
    """Alle foto's in data_dir, of alleen de opgegeven bestandsnamen."""
    data_dir = Path(data_dir)
    if namen:
        return [data_dir / n for n in namen]
    fotos = sorteer(p for p in data_dir.iterdir() if p.suffix.lower() in FOTO_TYPES)
    if not fotos:
        raise FileNotFoundError(f"Geen foto's gevonden in '{data_dir.resolve()}'.")
    return fotos


def lees_foto(pad):
    """Leest een foto in. Kleurfoto's houden 3 kanalen (RGB), grijze foto's 1."""
    img = io.imread(pad)
    if img.ndim == 3:
        img = img[..., :3]   # eventueel 4e (transparantie) kanaal weg
    return img


#  kleur en kanaal

def is_grijs(img):
    """True als de foto geen kleur heeft (1 kanaal, of 3 gelijke kanalen)."""
    if img.ndim == 2:
        return True
    return all(np.array_equal(img[..., 0], img[..., c]) for c in (1, 2))


def is_blauw(img):
    """True als blauw het sterkste kanaal is (kernkleuring zoals Hoechst/DAPI)."""
    if is_grijs(img):
        return False
    r, g, b = (img[..., c].mean() for c in range(3))
    return b > r and b > g


def kies_kanaal(img, kanaal="auto"):
    """Maakt van de foto één grijs beeld waarop Cellpose zoekt.

    kanaal: "rood", "groen", "blauw", "grijs" of "auto".
    "auto": grijze foto blijft grijs, blauwe foto -> blauw kanaal,
            andere kleurfoto -> gemiddelde van de 3 kanalen.
    """
    if img.ndim == 2:
        return img
    if kanaal == "auto":
        kanaal = "grijs" if is_grijs(img) else ("blauw" if is_blauw(img) else "gemiddeld")
    if kanaal in ("grijs", "gemiddeld"):
        return img[..., 0] if is_grijs(img) else img.mean(axis=2).astype(img.dtype)
    return img[..., {"rood": 0, "groen": 1, "blauw": 2}[kanaal]]


#  voorbewerken

def naar_0_1(beeld):
    """Zet de pixels op een schaal van 0 tot 1 zonder het contrast te veranderen."""
    if np.issubdtype(beeld.dtype, np.integer):
        return beeld.astype(np.float32) / np.iinfo(beeld.dtype).max
    return np.clip(beeld.astype(np.float32), 0, 1)


def pas_contrast_aan(beeld, laag=1, hoog=99.8):
    """Rekt het contrast op: de donkerste `laag`% wordt 0, de lichtste (100-`hoog`)% wordt 1."""
    lo, hi = np.percentile(beeld, [laag, hoog])
    return exposure.rescale_intensity(beeld.astype(np.float32), in_range=(lo, hi), out_range=(0, 1))


def verklein(beeld, factor):
    """Maakt de foto `factor` keer kleiner (2 = half zo breed en hoog). 1 = niets doen."""
    return beeld[::factor, ::factor] if factor > 1 else beeld


#  Cellpose

def laad_model(model_pad=None):
    """Laadt Cellpose op het snelste apparaat. model_pad=None -> standaardmodel,
    of het pad naar een eigen (fine-getuned) model, bijv. 'fine_tune/output/models/cpsam_kernen'."""
    from cellpose import core, models
    apparaat, _ = core.assign_device(gpu=True)   # CUDA als die werkt, anders Mac-GPU (MPS), anders processor
    namen = {"cuda": "NVIDIA-videokaart (CUDA)", "mps": "Mac-GPU (MPS)"}
    print("Cellpose draait op:", namen.get(apparaat.type, "processor (CPU), dit is trager"))
    if model_pad:
        print("Eigen model:", model_pad)
        return models.CellposeModel(device=apparaat, pretrained_model=str(model_pad))
    return models.CellposeModel(device=apparaat)


def zoek_kernen(model, beeld, cellpose_normaliseert=True):
    """Laat Cellpose de kernen zoeken. Geeft een masker: 0 = achtergrond, 1, 2, 3... = kern.

    cellpose_normaliseert=False: Cellpose laat het contrast zoals het is
    (gebruik dit als je CONTRAST uit hebt staan).
    """
    norm = True if cellpose_normaliseert else {"lowhigh": [0, 1]}
    masks, _, _ = model.eval(beeld, batch_size=8, normalize=norm)
    return masks


def haal_kleine_weg(masks, min_px):
    """Haalt vlakjes kleiner dan min_px pixels weg (meestal vuil) en nummert opnieuw 1, 2, 3..."""
    te_klein = np.bincount(masks.ravel()) < min_px
    te_klein[0] = False
    masks = masks.copy()
    masks[te_klein[masks]] = 0
    return hernummer(masks)


def hernummer(masks):
    """Nummert de kernen opnieuw 1, 2, 3... zonder gaten."""
    masks, _, _ = segmentation.relabel_sequential(np.asarray(masks).astype(np.int32))
    return masks


#  Cellpose-programma (GUI)

def zet_klaar_voor_gui(naam, beeld, masks, edit_dir):
    """Schrijft <naam>.tif + <naam>_seg.npy, zodat je ze in het Cellpose-programma kunt openen."""
    from cellpose import utils
    edit_dir = Path(edit_dir)
    beeld_u8 = (np.clip(beeld, 0, 1) * 255).astype(np.uint8)
    assert beeld_u8.shape == masks.shape, (beeld_u8.shape, masks.shape)
    beeld_pad = edit_dir / f"{naam}.tif"
    io.imsave(beeld_pad, beeld_u8, check_contrast=False)
    np.save(edit_dir / f"{naam}_seg.npy", {
        "masks": masks.astype(np.uint16),
        "outlines": utils.masks_to_outlines(masks).astype(np.uint16) * masks.astype(np.uint16),
        "filename": str(beeld_pad.resolve()),
        "img": beeld_u8,
        "ismanual": np.zeros(masks.max(), bool),
    })


def open_in_cellpose(tif_pad):
    """Opent het Cellpose-programma met deze foto. Wacht tot je het venster sluit.

    De _seg.npy naast de .tif laadt vanzelf mee, en opslaan (Cmd/Ctrl + S)
    schrijft weer naar die _seg.npy. Geeft 0 terug als het programma gewoon is afgesloten.
    """
    tif_pad = Path(tif_pad).resolve()
    code = f"from cellpose.gui import gui; gui.run({str(tif_pad)!r})"
    omgeving = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"}
    return subprocess.run([sys.executable, "-c", code], env=omgeving).returncode   # 0 = gewoon afgesloten


def lees_gui_masker(seg_pad):
    """Leest het masker uit een _seg.npy die het Cellpose-programma heeft opgeslagen."""
    dat = np.load(seg_pad, allow_pickle=True).item()
    return hernummer(np.asarray(dat["masks"]).squeeze())


#  instellingen per foto bijhouden

def bewaar_instellingen(cellpose_dir, rij):
    """Onthoudt hoe een foto gelabeld is (kanaal, contrast, verkleining...) in 1_cellpose/instellingen.csv."""
    pad = Path(cellpose_dir) / INSTELLINGEN_CSV
    df = pd.read_csv(pad) if pad.exists() else pd.DataFrame()
    if len(df):
        df = df[df["foto"] != rij["foto"]]
    pd.concat([df, pd.DataFrame([rij])], ignore_index=True).to_csv(pad, index=False)


def lees_verkleining(cellpose_dir, naam, standaard=2):
    """Met welke factor deze foto verkleind is (nodig om oppervlaktes terug te rekenen).
    cellpose_dir = de map 1_cellpose/ met instellingen.csv."""
    pad = Path(cellpose_dir) / INSTELLINGEN_CSV
    if pad.exists():
        df = pd.read_csv(pad, dtype={"foto": str})
        rij = df[df["foto"] == naam]
        if len(rij):
            return int(rij["verkleinfactor"].iloc[0])
    return standaard   # foto's van voor deze csv zijn met factor 2 gedaan


#  bekijken en tellen

def toon_kernen(beeld, masks, titel=""):
    """Laat de foto zien met een geel randje om elke kern."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(beeld, cmap="gray")
    ax.contour(segmentation.find_boundaries(masks), [0.5], colors="yellow", linewidths=0.5)
    ax.set_title(titel or f"{masks.max()} kernen")
    ax.axis("off"); plt.tight_layout(); plt.show()


def toon_voor_na(beeld, oud, nieuw, titel=""):
    """Groen = rand van elke kern na jouw verbetering, rood = waar je iets hebt veranderd."""
    veranderd = (oud > 0) != (nieuw > 0)
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(beeld, cmap="gray")
    ax.contour(segmentation.find_boundaries(nieuw), [0.5], colors="lime", linewidths=0.5)
    ax.contour(veranderd, [0.5], colors="red", linewidths=0.9)
    ax.set_title(titel or f"{oud.max()} -> {nieuw.max()} kernen")
    ax.axis("off"); plt.tight_layout(); plt.show()


def tel_kernen(masks, verkleinfactor=1):
    """Aantal kernen en gemiddeld oppervlak (in pixels van de originele foto)."""
    groottes = np.bincount(masks.ravel())[1:] * verkleinfactor**2
    groottes = groottes[groottes > 0]
    return {
        "kernen": int(len(groottes)),
        "gem_oppervlak_px": int(groottes.mean()) if len(groottes) else 0,
        "mediaan_oppervlak_px": int(np.median(groottes)) if len(groottes) else 0,
        "bedekt_pct": round(100 * (masks > 0).mean(), 1),
    }
