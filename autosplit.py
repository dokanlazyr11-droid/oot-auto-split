"""Autosplitter par l'image pour Zelda Ocarina of Time (remake), relié à LiveSplit.

Fonctionne par route, comme SMO AutoSplit : une route est une liste de splits dans l'ordre du run.
Chaque split est une suite d'étapes (un objet obtenu, N écrans noirs, N écrans blancs). Le programme
n'attend que l'étape en cours ; quand la dernière étape d'un split est passée, il envoie le split à
LiveSplit (composant LiveSplit Server : clic droit > Control > Start Server, port 16834) et passe au split suivant.

Ajouter un objet : déposer une capture PNG dans images/ (nom du fichier = nom affiché), puis relancer.
Test sans interface : py -3.12 autosplit.py --selftest
"""
import collections
import ctypes
import json
import os
import socket
import sys
import threading
import time
from ctypes import wintypes

import cv2
import numpy as np
from PIL import Image, ImageGrab

# en .exe (PyInstaller), les dossiers images/routes et config.json sont à côté de l'exe
HERE = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "images")
ROUTES = os.path.join(HERE, "routes")
CFG = os.path.join(HERE, "config.json")
SIZE = (96, 64)                   # taille de comparaison
ZONE = (0.33, 0.05, 0.67, 0.45)   # zone comparée : l'objet au-dessus de Link (fractions de l'image)
BLACK, WHITE = "Écran noir", "Écran blanc"


ZONES = {}  # zone propre à certaines images (images/zones.json) ; sinon ZONE


# zone par défaut de chaque catégorie (réglées sur tes captures le 28/11) ; images/zones.json reste prioritaire
CAT_ZONES = {
    "Lieux": (0.1, 0.05, 0.9, 0.72),                               # décor de la carte de titre, sans le texte (toutes langues)
    "Objets": (0.3, 0.05, 0.7, 0.55),                              # l'objet au-dessus de Link
    "Donjons (cartes, boussoles, clés)": (0.3, 0.05, 0.7, 0.55),
    "Fin du jeu": (0.15, 0.1, 0.85, 0.9),
}


def zone_of(name, cat=None):
    if name in ZONES:
        return tuple(ZONES[name])
    return tuple(CAT_ZONES.get(cat or CATS.get(name, ""), ZONE))


def signature(bgr, cropped=False, zone=None):
    if cropped:  # l'image est déjà limitée à la zone
        return cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    zone = zone or ZONE
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = int(zone[0] * w), int(zone[1] * h), int(zone[2] * w), int(zone[3] * h)
    return cv2.resize(bgr[y0:y1, x0:x1], SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


def similarity(a, b):
    """Corrélation normalisée : 1 = identique, 0 = sans rapport."""
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0][0])


# Tolérance : on cherche la référence dans une zone un peu plus grande (décalage de ±PAD de la zone)
# et à plusieurs tailles (écran un peu zoomé / dézoomé, capture recadrée autrement).
PAD = 0.08
SCALES = (0.94, 1.0, 1.06)
_BASE = (SIZE[0] * (1 + 2 * PAD), SIZE[1] * (1 + 2 * PAD))
VIEW_SIZES = [(round(_BASE[0] * s), round(_BASE[1] * s)) for s in SCALES]


def search_box(w, h, zone):
    """Zone agrandie en pixels, bornée à l'image, + bords manquants (haut, bas, gauche, droite)."""
    x0, y0, x1, y1 = zone
    zw, zh = x1 - x0, y1 - y0
    X0, Y0 = round((x0 - PAD * zw) * w), round((y0 - PAD * zh) * h)
    X1, Y1 = round((x1 + PAD * zw) * w), round((y1 + PAD * zh) * h)
    box = (max(0, X0), max(0, Y0), min(w, X1), min(h, Y1))
    return box, (box[1] - Y0, Y1 - box[3], box[0] - X0, X1 - box[2])


def search_views(bgr, zone, cropped=False, borders=None):
    """Vues où chercher la référence : zone agrandie, aux tailles VIEW_SIZES.
    cropped=True : bgr est déjà la zone agrandie (capture d'écran rapide), borders = bords manquants."""
    if not cropped:
        h, w = bgr.shape[:2]
        (x0, y0, x1, y1), borders = search_box(w, h, zone)
        bgr = bgr[y0:y1, x0:x1]
    if borders and any(borders):
        bgr = cv2.copyMakeBorder(bgr, *borders, cv2.BORDER_REPLICATE)
    return [cv2.resize(bgr, s, interpolation=cv2.INTER_AREA).astype(np.float32) for s in VIEW_SIZES]


CATS = {}   # nom -> catégorie (= sous-dossier de images/ ; « Autres » pour les images posées à la racine)
PATHS = {}  # nom -> première image (vignette)
OTHER = "Autres"
CAT_ORDER = ["Lieux", "Objets", "Chants", "Médaillons et pierres", "Donjons (cartes, boussoles, clés)", "Fin du jeu"]
CACHE = os.path.join(IMG_DIR, "_cache_signatures.npz")


def image_files():
    """(catégorie, chemin) de toutes les images : images/*.png et images/<Catégorie>/*.png (sauf _ancien)."""
    for f in sorted(os.listdir(IMG_DIR)):
        p = os.path.join(IMG_DIR, f)
        if os.path.isdir(p):
            if not f.startswith("_"):
                for g in sorted(os.listdir(p)):
                    if g.lower().endswith((".png", ".jpg", ".jpeg")):
                        yield f, os.path.join(p, g)
        elif f.lower().endswith((".png", ".jpg", ".jpeg")):
            yield OTHER, p


def load_templates():
    """{nom: [signatures]}. « Nom@2.png », « Nom@3.png »… sont d'autres références du même objet
    (autre donjon, Link enfant/adulte, autre langue) : le score retenu est la meilleure des références.
    Les signatures sont gardées en cache (images/_cache_signatures.npz) pour démarrer vite."""
    out = {}
    try:
        ZONES.update(json.load(open(os.path.join(IMG_DIR, "zones.json"), encoding="utf-8")))
    except Exception:  # noqa: BLE001
        pass
    try:
        with np.load(CACHE, allow_pickle=False) as z:
            cache = dict(zip(z["keys"].tolist(), z["sigs"]))
    except Exception:  # noqa: BLE001
        cache = {}
    new, CATS_, PATHS_ = {}, {}, {}
    for cat, p in image_files():
        name = os.path.splitext(os.path.basename(p))[0].split("@")[0]
        zone = zone_of(name, CATS_.get(name, cat))
        key = f"{os.path.relpath(p, IMG_DIR)}|{os.path.getmtime(p):.0f}|{','.join(f'{v:.3f}' for v in zone)}"
        sig = cache.get(key)
        if sig is None:
            img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            sig = signature(img, zone=zone)
        new[key] = sig
        out.setdefault(name, []).append(sig)
        CATS_.setdefault(name, cat)
        PATHS_.setdefault(name, p)
    CATS.clear()
    CATS.update(CATS_)
    PATHS.clear()
    PATHS.update(PATHS_)
    if new and set(new) != set(cache):
        try:
            np.savez(CACHE, keys=np.array(list(new)), sigs=np.stack(list(new.values())))
        except OSError:
            pass
    return out


def categories():
    """[(catégorie, [noms])] dans l'ordre d'affichage."""
    cats = {}
    for n, c in CATS.items():
        cats.setdefault(c, []).append(n)
    order = [c for c in CAT_ORDER if c in cats] + sorted(c for c in cats if c not in CAT_ORDER)
    return [(c, sorted(cats[c], key=str.lower)) for c in order]


_SMALL = {}  # id(liste de références) -> (liste, références en demi-taille)
KEEP = 3     # références gardées pour la comparaison fine


def _half(a):
    return cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)


def best_score(views, refs):
    """Meilleure ressemblance entre l'écran (signature seule, ou liste de vues de search_views) et les références.
    Avec beaucoup de références : présélection rapide en demi-taille, puis comparaison fine des KEEP meilleures."""
    if not isinstance(views, list):
        return max(similarity(views, r) for r in refs)
    if len(refs) > KEEP:
        c = _SMALL.get(id(refs))
        if c is None or c[0] is not refs:
            c = _SMALL[id(refs)] = (refs, [_half(r) for r in refs])
        sv = _half(views[len(views) // 2])
        rough = [float(cv2.matchTemplate(sv, r, cv2.TM_CCOEFF_NORMED).max()) for r in c[1]]
        refs = [refs[k] for k in np.argsort(rough)[::-1][:KEEP]]
    mid = views[len(views) // 2]
    sc = [float(cv2.matchTemplate(mid, r, cv2.TM_CCOEFF_NORMED).max()) for r in refs]
    k = int(np.argmax(sc))  # les autres tailles : seulement pour la meilleure référence
    return max([sc[k]] + [float(cv2.matchTemplate(v, refs[k], cv2.TM_CCOEFF_NORMED).max()) for v in views if v is not mid])


def screen_kind(bgr):
    h, w = bgr.shape[:2]
    c = cv2.cvtColor(bgr[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)], cv2.COLOR_BGR2GRAY)
    m, s = float(c.mean()), float(c.std())
    if m < 10 and s < 6:
        return BLACK
    if m > 205 and s < 10:
        return WHITE
    return None


# ---------- fenêtres Windows ----------
user32 = ctypes.windll.user32


def list_windows():
    res = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                res.append((buf.value, hwnd))
        return True

    user32.EnumWindows(cb, 0)
    return res


def client_box(hwnd):
    r = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)) or r.right < 50 or r.bottom < 50:
        return None
    p = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(p))
    return (p.x, p.y, p.x + r.right, p.y + r.bottom)


_sct = threading.local()


def grab(box):
    """Capture d'écran rapide (mss, ~60 i/s) ; repli sur Pillow (~30 i/s) si mss manque."""
    try:
        import mss
        if not hasattr(_sct, "s"):
            _sct.s = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        m = {"left": box[0], "top": box[1], "width": box[2] - box[0], "height": box[3] - box[1]}
        return np.ascontiguousarray(np.asarray(_sct.s.grab(m))[:, :, :3])
    except ImportError:
        return cv2.cvtColor(np.array(ImageGrab.grab(bbox=box, all_screens=True)), cv2.COLOR_RGB2BGR)


# ---------- LiveSplit ----------
class LiveSplit:
    """Client du composant LiveSplit Server (texte sur TCP). Utilisé par deux fils, d'où le verrou."""

    def __init__(self, port=16834):
        self.port, self.sock, self.lock = port, None, threading.Lock()

    def _open(self, timeout):
        if self.sock is None:
            self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
            self.sock.settimeout(1.0)

    def send(self, cmd):
        with self.lock:
            for _ in range(2):
                try:
                    self._open(1.5)
                    self.sock.sendall((cmd + "\r\n").encode())
                    return True
                except OSError:
                    self.sock = None
        return False

    def ask(self, cmd):
        """Envoie une question (ex. getcurrenttimerphase) et renvoie la réponse, ou None."""
        with self.lock:
            try:
                self._open(0.4)
                self.sock.sendall((cmd + "\r\n").encode())
                data = b""
                while not data.endswith(b"\n"):
                    chunk = self.sock.recv(256)
                    if not chunk:
                        raise OSError("fermé")
                    data += chunk
                return data.decode(errors="replace").strip()
            except OSError:
                self.sock = None
                return None

    def connected(self):
        with self.lock:
            try:
                self._open(0.4)
                return True
            except OSError:
                self.sock = None
                return False


# ---------- suivi de la route ----------
class Tracker:
    """Avance dans la route. Une étape compte une fois par apparition de son écran."""

    def __init__(self, templates, route):
        self.t, self.route = templates, route
        self.split, self.comp, self.count = 0, 0, 0
        self.on, self.streak, self.gone = False, 0, 0

    def expected(self):
        while self.split < len(self.route):
            comps = self.route[self.split].get("components", [])
            if self.comp < len(comps):
                return comps[self.comp]
            self.split, self.comp, self.count = self.split + 1, 0, 0
        return None

    def step(self, frame, threshold, cropped=False, borders=None):
        """Renvoie (split terminé ou None, score, type d'écran). Le seuil propre au split (clé « threshold »
        de l'étape) remplace le seuil global. cropped/borders : voir search_views."""
        exp = self.expected()
        kind = screen_kind(frame)
        score = 0.0
        if exp is None:
            return None, score, kind
        name = exp["name"]
        if name in (BLACK, WHITE):
            hit = kind == name
        else:
            thr = float(exp.get("threshold") or threshold)
            score = best_score(search_views(frame, zone_of(name), cropped, borders), self.t[name]) \
                if kind is None and name in self.t else 0.0
            hit = score >= thr
        done = None
        if hit:
            self.gone, self.streak = 0, self.streak + 1
            if not self.on and self.streak >= 2:
                self.on = True
                self.count += 1
                if self.count >= int(exp.get("activations", 1)):
                    self.comp, self.count, self.on, self.streak = self.comp + 1, 0, False, 0
                    if self.comp >= len(self.route[self.split]["components"]):
                        done = self.route[self.split]
                        self.split, self.comp = self.split + 1, 0
        else:
            self.streak, self.gone = 0, self.gone + 1
            if self.gone >= 3:
                self.on = False
        return done, score, kind

    def jump(self, delta):
        self.goto(self.split + delta)

    def goto(self, split):
        self.split = max(0, min(len(self.route), split))
        self.comp = self.count = self.streak = 0
        self.on = False


def ls_index_of(route, split):
    """Index de split LiveSplit qui correspond à la position `split` de la route
    (les splits de la route marqués "split": false n'envoient rien à LiveSplit)."""
    return sum(1 for s in route[:split] if s.get("split", True))


def route_pos_for(route, k):
    """Position dans la route qui correspond à l'index de split LiveSplit k (inverse de ls_index_of)."""
    if k <= 0:
        return 0
    n = 0
    for i, s in enumerate(route):
        if s.get("split", True):
            n += 1
            if n == k:
                return i + 1
    return len(route)


# ---------- départ automatique ----------
DEP_DIR = os.path.join(IMG_DIR, "_depart")
JOURNAL = os.path.join(HERE, "journal")  # journal.txt + images des 4 s avant chaque départ du chrono


class Log(list):
    """Liste des messages affichés, recopiée dans journal\\journal.txt (avec la date)."""

    def append(self, s):
        super().append(s)
        try:
            os.makedirs(JOURNAL, exist_ok=True)
            with open(os.path.join(JOURNAL, "journal.txt"), "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%Y-%m-%d ") + s + "\n")
        except OSError:
            pass


def journal_images(why, recent, info):
    """Enregistre les dernières images (4 s, 10 i/s) dans journal\\<date>-<why>\\ en tâche de fond."""
    items = list(recent)

    def work():
        try:
            d = os.path.join(JOURNAL, time.strftime("%Y%m%d-%H%M%S-") + why)
            os.makedirs(d, exist_ok=True)
            now = time.time()
            for t, f in items:
                cv2.imencode(".jpg", f)[1].tofile(os.path.join(d, f"{t - now:+06.2f}.jpg"))
            with open(os.path.join(d, "info.txt"), "w", encoding="utf-8") as fh:
                fh.write(info + "\n")
            old = sorted(x for x in os.listdir(JOURNAL) if os.path.isdir(os.path.join(JOURNAL, x)))
            for x in old[:-30]:  # on garde les 30 derniers
                for f in os.listdir(os.path.join(JOURNAL, x)):
                    os.remove(os.path.join(JOURNAL, x, f))
                os.rmdir(os.path.join(JOURNAL, x))
        except OSError:
            pass

    threading.Thread(target=work, daemon=True).start()
# seulement les 2 boutons (Commencer / Annuler) de la boîte « Les données de sauvegarde automatique seront écrasées » :
# sans la phrase, une image d'une langue reconnaît aussi les autres (testé : polonais reconnu avec les seules images
# chinoises/anglaises), et le fond (nuit, plaine claire, ranch) pèse moins
DEP_ZONE = (0.39, 0.54, 0.61, 0.74)
# logo « THE LEGEND OF ZELDA » + bouclier de l'écran titre (sans le sous-titre, qui change avec la langue)
TITLE_ZONE = (0.3, 0.2, 0.72, 0.5)


class AutoStart:
    """Lance le chrono quand on valide « Commencer » sur l'écran de nouvelle partie.
    images/_depart/selectionne@*.png : la boîte avec « Commencer » sélectionné ;
    images/_depart/valide@*.png      : la même boîte juste après l'appui (plus aucun bouton sélectionné) ;
    images/_depart/titre@*.png       : l'écran titre (logo). Chrono déjà lancé : on ne relance (reset + départ)
                                       que si l'écran titre a été vu dans les TITLE_RECENT dernières secondes.
    Sécurité : si l'écran ne passe pas au noir dans les CONFIRM secondes (ex. bouton Annuler), on annule le départ."""
    CONFIRM = 4.0
    TITLE_RECENT = 30.0  # entre le dernier logo vu et la validation : 1 à 4,5 s sur les 9 départs testés

    def __init__(self):
        self.sel, self.ok, self.title = [], [], []
        if os.path.isdir(DEP_DIR):
            for f in sorted(os.listdir(DEP_DIR)):
                img = cv2.imdecode(np.fromfile(os.path.join(DEP_DIR, f), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                if f.startswith("titre"):
                    self.title.append(signature(img, zone=TITLE_ZONE))
                elif f.startswith("selectionne") or f.startswith("valide"):
                    (self.sel if f.startswith("selectionne") else self.ok).append(signature(img, zone=DEP_ZONE))
        self.title_t = 0.0
        self.reset()

    def see_title(self, region, cropped=False, borders=None):
        """Regarde si l'écran titre est affiché (region : image entière, ou zone TITLE_ZONE agrandie si cropped)."""
        if self.title and best_score(search_views(region, TITLE_ZONE, cropped, borders), self.title) >= 0.7:
            self.title_t = time.time()
            return True
        return False

    def title_recent(self):
        """Écran titre vu il y a peu (sans image titre@ dans _depart : pas de contrôle possible, on accepte)."""
        return not self.title or time.time() - self.title_t < self.TITLE_RECENT

    def reset(self):
        self.armed, self.streak, self.miss, self.started, self.black = False, 0, 0, None, False
        self.best_sel, self.why = 0.0, ""

    def ready(self):
        return bool(self.sel and self.ok)

    def step(self, region, cropped=False, borders=None):
        """region : l'image (entière, ou la zone DEP_ZONE agrandie si cropped). Renvoie "start", "cancel" ou None."""
        if self.started is not None:  # départ envoyé : on attend l'écran noir de l'intro
            if float(region.mean()) < 20:
                self.black = True
            if self.black:
                self.started = None
                return None
            if time.time() - self.started > self.CONFIRM:
                self.started = None
                return "cancel"
            return None
        v = search_views(region, DEP_ZONE, cropped, borders)
        a = best_score(v, self.sel)
        self.best_sel = max(self.best_sel, a) if self.armed or a >= 0.85 else 0.0
        self.streak = self.streak + 1 if a >= 0.85 else 0
        if self.streak >= 2:
            self.armed, self.miss = True, 0
        elif self.armed and a < 0.8:
            b = best_score(v, self.ok)
            if b >= 0.8 or float(region.mean()) < 25:
                self.why = (f"sélection max {self.best_sel:.2f}, puis sélection {a:.2f}, validé {b:.2f}, "
                            f"luminosité {float(region.mean()):.0f}")
                self.armed, self.started, self.black = False, time.time(), False
                return "start"
            self.miss += 1
            if self.miss > 30:  # ~0,5 s sans « Commencer » ni validation : curseur sur Annuler, menu fermé…
                self.armed = False
        return None


def selftest():
    t = load_templates()
    names = list(t)
    pairs = sorted(((max(similarity(x, y) for x in t[a] for y in t[b]), a, b)
                    for i, a in enumerate(names) for b in names[i + 1:]), reverse=True)
    print(f"{len(names)} images ; ressemblance maximale entre deux objets : {pairs[0][0]:.2f} ({pairs[0][1]} / {pairs[0][2]})")
    print("catégories :", "  ·  ".join(f"{c} ({len(ns)})" for c, ns in categories()))
    img = cv2.imdecode(np.fromfile(PATHS[names[0]], dtype=np.uint8), cv2.IMREAD_COLOR)
    black, other = np.zeros_like(img), np.full_like(img, 90)
    route = [{"name": "A", "components": [{"name": names[0], "activations": 1}, {"name": BLACK, "activations": 2}]},
             {"name": "B", "components": [{"name": BLACK, "activations": 1}]}]
    tr = Tracker(t, route)
    seq = [black, black, other, other, other, img, img, other, other, other, black, black, other, other, other,
           black, black, other, other, other, black, black]
    fired = [(k, d["name"]) for k, f in enumerate(seq) for d in [tr.step(f, 0.8)[0]] if d]
    print("splits déclenchés (image, nom) :", fired, "| attendu : A après le 2e noir suivant l'objet, puis B")


# ---------- interface ----------
BG, CARD, LINE, FG, DIM = "#0f1115", "#181b22", "#2a303c", "#e9ecf1", "#8a93a3"
ACC, GOOD, BAD, WARN = "#5b8cff", "#3ecf8e", "#f0616d", "#f5b84a"
SRC_CAM, SRC_WIN = "Caméra (OBS, carte de capture)", "Fenêtre à l'écran"


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk

    from PIL import ImageTk

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        user32.SetProcessDPIAware()
    os.makedirs(ROUTES, exist_ok=True)
    os.makedirs(IMG_DIR, exist_ok=True)  # .exe téléchargé seul : pas encore de dossier images
    templates = load_templates()
    cfg = {"threshold": 0.80, "window": "", "route": "", "source": SRC_CAM, "camera": 0,
           "camera_name": "OBS Virtual Camera", "port": 16834, "autostart": True,
           "restart": False}
    if os.path.exists(CFG):
        try:
            cfg.update({k: v for k, v in json.load(open(CFG, encoding="utf-8")).items() if k in cfg})
        except Exception:  # noqa: BLE001
            pass
    if cfg["source"] not in (SRC_CAM, SRC_WIN):
        cfg["source"] = SRC_WIN if cfg["source"].startswith("Fen") else SRC_CAM

    root = tk.Tk()
    root.title("OoT AutoSplit")
    root.configure(bg=BG)
    root.geometry("1040x790")
    root.minsize(960, 640)
    F = "Segoe UI"
    st = ttk.Style()
    st.theme_use("clam")
    st.configure(".", background=BG, foreground=FG, fieldbackground=CARD, bordercolor=LINE, lightcolor=LINE,
                 darkcolor=LINE, font=(F, 10))
    st.configure("TButton", background=CARD, foreground=FG, padding=(12, 7), borderwidth=1, relief="flat")
    st.map("TButton", background=[("active", LINE)])
    st.configure("Go.TButton", background=GOOD, foreground="#08130d", font=(F, 12, "bold"), padding=(26, 10))
    st.map("Go.TButton", background=[("active", "#63e0a8")])
    st.configure("Stop.TButton", background=BAD, foreground="#1a0709", font=(F, 12, "bold"), padding=(26, 10))
    st.map("Stop.TButton", background=[("active", "#ff8a94")])
    st.configure("TCombobox", arrowcolor=FG, padding=5)
    st.map("TCombobox", fieldbackground=[("readonly", CARD)], foreground=[("readonly", FG)])
    st.configure("TSpinbox", arrowcolor=FG, padding=4)
    st.configure("TRadiobutton", background=CARD, foreground=FG)
    st.map("TRadiobutton", background=[("active", CARD)])
    st.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=FG, rowheight=46, borderwidth=0,
                 font=(F, 10))
    st.map("Treeview", background=[("selected", "#27314a")], foreground=[("selected", FG)])
    st.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    root.option_add("*TCombobox*Listbox.background", CARD)
    root.option_add("*TCombobox*Listbox.foreground", FG)

    def lab(parent, text="", size=10, color=FG, bold=False, bg=None, **kw):
        return tk.Label(parent, text=text, fg=color, bg=bg or parent["bg"], font=(F, size, "bold" if bold else "normal"),
                        anchor="w", justify="left", **kw)

    def card(parent, title=None, hint=None):
        c = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        if title:
            lab(c, title, 11, bold=True).pack(anchor="w", padx=14, pady=(12, 0))
        if hint:
            lab(c, hint, 9, DIM, wraplength=420).pack(anchor="w", padx=14, pady=(2, 0))
        return c

    # vignettes des objets
    def thumb(name, size=(64, 40)):
        if name == BLACK:
            im = Image.new("RGB", size, (0, 0, 0))
        elif name == WHITE:
            im = Image.new("RGB", size, (235, 235, 235))
        else:
            path = PATHS.get(name)
            if not path:
                im = Image.new("RGB", size, (60, 60, 60))
            else:
                src = Image.open(path).convert("RGB")
                w, h = src.size
                z = zone_of(name)
                im = src.crop((int(z[0] * w), int(z[1] * h), int(z[2] * w), int(z[3] * h))).resize(size, Image.LANCZOS)
        return ImageTk.PhotoImage(im)

    events = list(templates) + [BLACK, WHITE]
    icons = {n: thumb(n) for n in events}
    big = {n: thumb(n, (300, 176)) for n in events}

    state = {"route": [], "name": cfg["route"], "run": False, "tracker": None, "frame": None, "info": "", "log": Log(),
             "score": 0.0, "kind": None, "video": False, "ls_ok": False, "fps": 0, "phase": None}
    ls = LiveSplit(int(cfg["port"]))
    wins = {}
    live = {"src": cfg["source"], "cam": int(cfg["camera"]), "thr": float(cfg["threshold"]), "win": cfg["window"],
            "auto": bool(cfg["autostart"]), "restart": bool(cfg["restart"])}
    auto = AutoStart()

    # ===== en-tête =====
    head = tk.Frame(root, bg=BG)
    head.pack(fill="x", padx=18, pady=(14, 6))
    lab(head, "OoT AutoSplit", 17, bold=True).pack(side="left")
    go = ttk.Button(head, text="▶  Démarrer", style="Go.TButton")
    go.pack(side="right")
    pills = tk.Frame(head, bg=BG)
    pills.pack(side="right", padx=16)

    def pill(text):
        f = tk.Frame(pills, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        f.pack(side="left", padx=4)
        dot = lab(f, "●", 10, DIM)
        dot.pack(side="left", padx=(10, 4), pady=5)
        t = lab(f, text, 9)
        t.pack(side="left", padx=(0, 10))
        return dot, t

    p_video, p_ls, p_fps = pill("Vidéo"), pill("LiveSplit"), pill("0 images/s")
    advice = lab(root, "", 10, WARN, bg=BG)
    advice.pack(fill="x", padx=20)

    # ===== onglets =====
    nav = tk.Frame(root, bg=BG)
    nav.pack(fill="x", padx=18, pady=(8, 0))
    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True, padx=18, pady=(8, 16))
    pages, tabs, cur = {}, {}, {"page": ""}

    def show(name):
        cur["page"] = name
        for n, p in pages.items():
            p.pack_forget()
            tabs[n].configure(fg=FG if n == name else DIM, bg=CARD if n == name else BG)
        pages[name].pack(fill="both", expand=True)

    for n in ("Suivi du run", "Ma route", "Réglages"):
        pages[n] = tk.Frame(body, bg=BG)
        b = tk.Label(nav, text=n, font=(F, 11, "bold"), bg=BG, fg=DIM, padx=18, pady=8, cursor="hand2")
        b.pack(side="left", padx=(0, 4))
        b.bind("<Button-1>", lambda e, n=n: show(n))
        tabs[n] = b
    dash, edit, sett = pages["Suivi du run"], pages["Ma route"], pages["Réglages"]

    # ===== page Suivi =====
    left = card(dash, "Ma route")
    left.pack(side="left", fill="y", padx=(0, 12))
    route_title = lab(left, "", 9, DIM)
    route_title.pack(anchor="w", padx=14)
    prog = ttk.Treeview(left, show="tree", selectmode="none", height=10)
    prog.column("#0", width=270)
    prog.pack(fill="both", expand=True, padx=8, pady=8)
    prog.tag_configure("done", foreground=GOOD)
    prog.tag_configure("cur", foreground=FG, background="#27314a")
    prog.tag_configure("todo", foreground=DIM)

    right = tk.Frame(dash, bg=BG)
    right.pack(side="left", fill="both", expand=True)
    views = tk.Frame(right, bg=BG)
    views.pack(fill="x")
    v1 = card(views, "Ce que je vois")
    v1.pack(side="left", padx=(0, 12))
    pv = tk.Frame(v1, bg="#000", width=384, height=216)
    pv.pack(padx=12, pady=12)
    pv.pack_propagate(False)
    preview = tk.Label(pv, bg="#000", bd=0, fg=DIM, text="Clique sur Démarrer", font=(F, 10))
    preview.pack(fill="both", expand=True)
    v2 = card(views, "Ce que j'attends")
    v2.pack(side="left", fill="y")
    wait_img = tk.Label(v2, bg=CARD, bd=0)
    wait_img.pack(padx=12, pady=(12, 4))
    wait_lbl = lab(v2, "—", 14, bold=True)
    wait_lbl.pack(anchor="w", padx=14)
    step_lbl = lab(v2, "", 9, DIM)
    step_lbl.pack(anchor="w", padx=14, pady=(0, 10))

    meter = card(right, "Ressemblance avec l'écran attendu")
    meter.pack(fill="x", pady=12)
    bar = tk.Canvas(meter, height=22, bg=CARD, highlightthickness=0)
    bar.pack(fill="x", padx=14, pady=(8, 2))
    meter_lbl = lab(meter, "", 9, DIM)
    meter_lbl.pack(anchor="w", padx=14, pady=(0, 10))

    ctl = tk.Frame(right, bg=BG)
    ctl.pack(fill="x")
    logc = card(right, "Splits envoyés")
    logc.pack(fill="both", expand=True, pady=(12, 0))
    log = tk.Listbox(logc, bg=CARD, fg=FG, bd=0, highlightthickness=0, activestyle="none", font=(F, 10), height=4)
    log.pack(fill="both", expand=True, padx=12, pady=8)

    # ===== page Ma route =====
    top = tk.Frame(edit, bg=BG)
    top.pack(fill="x", pady=(0, 10))
    lab(top, "Route :", 10, DIM).pack(side="left")
    route_var = tk.StringVar(value=cfg["route"])
    route_combo = ttk.Combobox(top, textvariable=route_var, state="readonly", width=28)
    route_combo.pack(side="left", padx=8)
    lab(top, "Les changements sont enregistrés automatiquement.", 9, DIM).pack(side="right")

    pal = card(edit, "1. Choisis un événement", "Double-clique pour l'ajouter à la fin de ta route.")
    pal.pack(side="left", fill="y", padx=(0, 12))
    pal_tv = ttk.Treeview(pal, show="tree", selectmode="browse")
    pal_tv.column("#0", width=250)
    ttk.Button(pal, text="Ajouter à la route  →", command=lambda: add_event()).pack(side="bottom", fill="x", padx=12, pady=12)
    find_var = tk.StringVar()
    find_row = tk.Frame(pal, bg=CARD)
    find_row.pack(fill="x", padx=12, pady=(8, 0))
    lab(find_row, "Rechercher :", 9, DIM).pack(side="left")
    ttk.Entry(find_row, textvariable=find_var).pack(side="left", fill="x", expand=True, padx=(6, 0))
    pal_tv.pack(fill="both", expand=True, padx=8, pady=(8, 0))
    CAT_PREFIX = "\x00cat:"  # identifiant des lignes « catégorie » (jamais un nom d'image)

    def fill_palette(*_):
        q = find_var.get().strip().lower()
        pal_tv.delete(*pal_tv.get_children())
        for cat, ns in [("Écrans", [BLACK, WHITE])] + categories():
            ns = [n for n in ns if q in n.lower() or q in cat.lower()]
            if not ns:
                continue
            cid = CAT_PREFIX + cat
            pal_tv.insert("", "end", iid=cid, text=f"  {cat}  ({len(ns)})", open=bool(q) or cat == "Écrans")
            for n in ns:
                pal_tv.insert(cid, "end", iid=n, text="  " + n, image=icons[n])

    find_var.trace_add("write", fill_palette)
    fill_palette()

    rc = card(edit, "2. Ordre du run", "Un split est envoyé à LiveSplit à chaque ligne, de haut en bas.")
    rc.pack(side="left", fill="both", expand=True)
    rt = ttk.Treeview(rc, show="tree", selectmode="browse", columns=("d",))
    rt.column("#0", width=250)
    rt.column("d", width=260)
    opt = tk.Frame(rc, bg=CARD)
    opt.pack(side="bottom", fill="x", padx=14, pady=12)
    rb = tk.Frame(rc, bg=CARD)
    rb.pack(side="bottom", fill="x", padx=12)
    rt.pack(fill="both", expand=True, padx=8, pady=8)
    lab(opt, "3. Réglages de la ligne choisie", 10, bold=True).grid(row=0, column=0, columnspan=6, sticky="w", pady=(0, 6))
    rep_var, bl_var, wh_var = tk.IntVar(value=1), tk.IntVar(value=0), tk.IntVar(value=0)
    for col, (txt, var, lo) in enumerate((("Nombre de fois", rep_var, 1), ("puis écrans noirs", bl_var, 0),
                                          ("puis écrans blancs", wh_var, 0))):
        lab(opt, txt, 9, DIM).grid(row=1, column=col * 2, sticky="w", padx=(0, 6))
        ttk.Spinbox(opt, from_=lo, to=50, textvariable=var, width=4, command=lambda: apply_opts()).grid(
            row=1, column=col * 2 + 1, padx=(0, 18))
    GLOBAL = "global"
    thr_var = tk.StringVar(value=GLOBAL)
    lab(opt, "Seuil", 9, DIM).grid(row=1, column=6, sticky="w", padx=(0, 6))
    thr_spin = ttk.Spinbox(opt, values=(GLOBAL,) + tuple(f"{v / 100:.2f}" for v in range(50, 100)), textvariable=thr_var,
                           width=7, command=lambda: apply_opts(), wrap=False)
    thr_spin.grid(row=1, column=7)
    lab(opt, "Exemple : « Marteau » puis 2 écrans noirs = le split part au 2e écran noir après le marteau.\n"
             "Seuil : « global » = celui des Réglages. Plus bas si ce split a du mal à partir, plus haut s'il part trop tôt.",
        9, DIM, wraplength=560).grid(row=2, column=0, columnspan=8, sticky="w", pady=(8, 0))

    # ===== page Réglages =====
    s1 = card(sett, "1. D'où vient l'image du jeu ?", "Avec OBS : clique sur « Démarrer la caméra virtuelle » dans OBS.")
    s1.pack(fill="x", pady=(0, 12))
    g1 = tk.Frame(s1, bg=CARD)
    g1.pack(fill="x", padx=14, pady=12)
    src_var = tk.StringVar(value=cfg["source"])
    ttk.Radiobutton(g1, text=SRC_CAM, value=SRC_CAM, variable=src_var).grid(row=0, column=0, sticky="w", pady=4)
    cam_var, cam_name = tk.IntVar(value=int(cfg["camera"])), tk.StringVar()
    cam_combo = ttk.Combobox(g1, textvariable=cam_name, state="readonly", width=44)
    cam_combo.grid(row=0, column=1, padx=12)
    ttk.Radiobutton(g1, text=SRC_WIN, value=SRC_WIN, variable=src_var).grid(row=1, column=0, sticky="w", pady=4)
    win_var = tk.StringVar(value=cfg["window"])
    win_combo = ttk.Combobox(g1, textvariable=win_var, state="readonly", width=44)
    win_combo.grid(row=1, column=1, padx=12)

    def refresh_sources():
        try:
            from pygrabber.dshow_graph import FilterGraph
            names = FilterGraph().get_input_devices()
        except Exception:  # noqa: BLE001
            names = [f"Caméra {k}" for k in range(10)]
        cam_combo["values"] = [f"{k} : {n}" for k, n in enumerate(names)]
        if names:
            k = names.index(cfg["camera_name"]) if cfg["camera_name"] in names else min(cam_var.get(), len(names) - 1)
            cam_combo.current(k)
            cam_var.set(k)
        wins.clear()
        wins.update({t: h for t, h in list_windows() if t != "OoT AutoSplit"})
        win_combo["values"] = sorted(wins)

    def pick_cam(_=None):
        cam_var.set(cam_combo.current())
        cfg["camera_name"] = cam_name.get().split(" : ", 1)[-1]

    cam_combo.bind("<<ComboboxSelected>>", pick_cam)
    ttk.Button(g1, text="Actualiser les listes", command=refresh_sources).grid(row=0, column=2, rowspan=2, padx=6)

    s2 = card(sett, "2. Connexion à LiveSplit", "Dans LiveSplit : clic droit → Control → Start Server.")
    s2.pack(fill="x", pady=(0, 12))
    g2 = tk.Frame(s2, bg=CARD)
    g2.pack(fill="x", padx=14, pady=12)
    lab(g2, "Port", 10).pack(side="left")
    port_var = tk.IntVar(value=int(cfg["port"]))
    ttk.Spinbox(g2, from_=1, to=65535, textvariable=port_var, width=8).pack(side="left", padx=8)
    conn_lbl = lab(g2, "", 10, DIM)

    def test_conn():
        ls.port, ls.sock = int(port_var.get()), None
        ok = ls.connected()
        conn_lbl.configure(text="Connecté" if ok else "Pas de réponse : le serveur n'est pas démarré", fg=GOOD if ok else BAD)

    ttk.Button(g2, text="Tester la connexion", command=test_conn).pack(side="left", padx=8)
    conn_lbl.pack(side="left", padx=8)

    s3 = card(sett, "3. Sensibilité", "Plus le seuil est haut, plus l'écran doit ressembler à l'image de référence. "
                                      "Baisse-le si un objet n'est pas reconnu, monte-le s'il se déclenche à tort.")
    s3.pack(fill="x")
    g3 = tk.Frame(s3, bg=CARD)
    g3.pack(fill="x", padx=14, pady=12)
    lab(g3, "Seuil de ressemblance", 10).pack(side="left")
    thr = tk.DoubleVar(value=cfg["threshold"])
    ttk.Spinbox(g3, from_=0.5, to=0.99, increment=0.01, textvariable=thr, width=6).pack(side="left", padx=8)
    lab(g3, "(0,80 par défaut)", 9, DIM).pack(side="left")

    s4 = card(sett, "4. Départ automatique", "Le chrono LiveSplit démarre dès que tu valides « Commencer » sur l'écran de "
                                              "nouvelle partie (« les données de sauvegarde automatique seront écrasées »). "
                                              "Si l'écran ne passe pas au noir dans les 4 s, le départ est annulé.")
    s4.pack(fill="x", pady=(12, 0))
    g4 = tk.Frame(s4, bg=CARD)
    g4.pack(fill="x", padx=14, pady=(10, 2))
    auto_var = tk.IntVar(value=1 if cfg["autostart"] else 0)
    tk.Checkbutton(g4, text="Lancer LiveSplit quand je commence une nouvelle partie", variable=auto_var, bg=CARD, fg=FG,
                   selectcolor=BG, activebackground=CARD, activeforeground=FG, font=(F, 10)).pack(side="left")
    lab(g4, f"({len(auto.sel)} + {len(auto.ok)} images dans images\\_depart)" if auto.ready()
        else "images\\_depart est vide : départ automatique inactif", 9, DIM if auto.ready() else WARN).pack(side="left", padx=10)

    g4b = tk.Frame(s4, bg=CARD)
    g4b.pack(fill="x", padx=14, pady=(0, 12))
    restart_var = tk.IntVar(value=1 if cfg["restart"] else 0)
    tk.Checkbutton(g4b, text="Si le chrono tourne encore : remettre à zéro et relancer quand je recommence une partie",
                   variable=restart_var, bg=CARD, fg=FG, selectcolor=BG, activebackground=CARD, activeforeground=FG,
                   font=(F, 10)).pack(side="left")

    # ===== routes =====
    def route_path(name):
        return os.path.join(ROUTES, name + ".json")

    def route_names():
        return sorted(os.path.splitext(f)[0] for f in os.listdir(ROUTES) if f.endswith(".json"))

    def save_route():
        if state["name"]:
            json.dump({"name": state["name"], "splits": state["route"]}, open(route_path(state["name"]), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)

    def load_route(name):
        try:
            state["route"] = json.load(open(route_path(name), encoding="utf-8")).get("splits", [])
        except Exception:  # noqa: BLE001
            state["route"] = []
        state["name"] = name
        state["route"][:] = [sp for sp in state["route"] if sp.get("components")]
        state["tracker"] = Tracker(templates, state["route"])
        refresh_route()

    def new_route():
        n = simpledialog.askstring("Nouvelle route", "Nom de la route :", parent=root)
        if n:
            state["route"], state["name"] = [], n
            state["tracker"] = Tracker(templates, state["route"])
            save_route()
            refresh_route()

    def del_route():
        if state["name"] and messagebox.askyesno("Route", f"Supprimer la route « {state['name']} » ?", parent=root):
            try:
                os.remove(route_path(state["name"]))
            except OSError:
                pass
            names = route_names()
            load_route(names[0]) if names else (state.update(route=[], name=""), refresh_route())

    ROUTE_TYPES = [("Route OoT AutoSplit", "*.json"), ("Tous les fichiers", "*.*")]

    def export_route():
        """Enregistre la route choisie dans un fichier, où l'on veut (pour la garder ou la partager)."""
        if not state["name"]:
            messagebox.showinfo("Route", "Choisis ou crée d'abord une route.", parent=root)
            return
        path = filedialog.asksaveasfilename(parent=root, title="Enregistrer la route dans un fichier",
                                            initialfile=state["name"] + ".json", defaultextension=".json",
                                            filetypes=ROUTE_TYPES)
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"format": "oot-auto-split route", "name": state["name"], "splits": state["route"]}, f,
                          ensure_ascii=False, indent=1)
        except OSError as e:
            messagebox.showerror("Route", f"Impossible d'enregistrer le fichier :\n{e}", parent=root)
            return
        state["log"].append(time.strftime("%H:%M:%S   ") + f"Route « {state['name']} » enregistrée dans {path}")
        messagebox.showinfo("Route", f"Route « {state['name']} » enregistrée :\n{path}", parent=root)

    def import_route():
        """Charge une route depuis un fichier : elle est ajoutée à la liste des routes puis ouverte."""
        path = filedialog.askopenfilename(parent=root, title="Charger une route", filetypes=ROUTE_TYPES)
        if not path:
            return
        try:
            with open(path, encoding="utf-8-sig") as f:
                data = json.load(f)
            splits = data.get("splits") if isinstance(data, dict) else data
            if not isinstance(splits, list) or not all(isinstance(sp, dict) and sp.get("components") for sp in splits):
                raise ValueError("ce fichier n'est pas une route de l'autosplit")
        except (OSError, ValueError) as e:
            messagebox.showerror("Route", f"Impossible de charger ce fichier :\n{e}", parent=root)
            return
        name = str(data.get("name") or "") if isinstance(data, dict) else ""
        name = "".join(ch for ch in (name or os.path.splitext(os.path.basename(path))[0]) if ch not in '<>:"/\\|?*').strip() or "Route"
        if name in route_names():
            if not messagebox.askyesno("Route", f"Une route « {name} » existe déjà.\nOui = la remplacer, Non = garder les deux.",
                                       parent=root):
                k = 2
                while f"{name} ({k})" in route_names():
                    k += 1
                name = f"{name} ({k})"
        state["route"], state["name"] = splits, name
        save_route()
        load_route(name)
        missing = sorted({c["name"] for sp in splits for c in sp["components"]} - set(templates) - {BLACK, WHITE})
        state["log"].append(time.strftime("%H:%M:%S   ") + f"Route « {name} » chargée ({len(splits)} splits)")
        if missing:
            messagebox.showwarning("Route", f"Route « {name} » chargée, mais il manque l'image de {len(missing)} événement(s) "
                                   "dans le dossier images (ils ne pourront pas partir tout seuls) :\n\n• " +
                                   "\n• ".join(missing[:15]) + ("\n…" if len(missing) > 15 else ""), parent=root)

    ttk.Button(top, text="Nouvelle", command=new_route).pack(side="left", padx=3)
    ttk.Button(top, text="Supprimer", command=del_route).pack(side="left", padx=3)
    ttk.Button(top, text="Sauvegarder…", command=export_route).pack(side="left", padx=(12, 3))
    ttk.Button(top, text="Charger…", command=import_route).pack(side="left", padx=3)
    route_combo.bind("<<ComboboxSelected>>", lambda e: load_route(route_var.get()))

    def detail(sp):
        c = sp["components"]
        out = []
        if int(c[0].get("activations", 1)) > 1:
            out.append(f"× {c[0]['activations']}")
        if c[0].get("threshold"):
            out.append(f"seuil {float(c[0]['threshold']):.2f}")
        out += [f"puis {x['name'].lower()} × {x.get('activations', 1)}" for x in c[1:]]
        return "   ".join(out)

    def refresh_route(select=None):
        route_combo["values"] = route_names()
        route_var.set(state["name"])
        route_title["text"] = state["name"] or "Aucune route : crée-la dans « Ma route »"
        rt.delete(*rt.get_children())
        for i, sp in enumerate(state["route"]):
            rt.insert("", "end", iid=str(i), text=f"  {i + 1}.  {sp['name']}", image=icons.get(sp["components"][0]["name"], ""),
                      values=(detail(sp),))
        if select is not None and 0 <= select < len(state["route"]):
            rt.selection_set(str(select))
            rt.see(str(select))
        if state["tracker"] is None or state["tracker"].route is not state["route"]:
            state["tracker"] = Tracker(templates, state["route"])
        draw_progress()

    def sel():
        s = rt.selection()
        return int(s[0]) if s else None

    def changed(select=None):
        save_route()
        state["tracker"] = Tracker(templates, state["route"])
        refresh_route(select)

    def add_event(_=None):
        s = pal_tv.selection()
        if not s:
            return
        if s[0].startswith(CAT_PREFIX):  # double-clic sur une catégorie : on l'ouvre / la ferme
            if _ is None:
                pal_tv.item(s[0], open=not pal_tv.item(s[0], "open"))
            return
        if not state["name"]:
            new_route()
            if not state["name"]:
                return
        state["route"].append({"name": s[0], "components": [{"name": s[0], "activations": 1}], "split": True})
        changed(len(state["route"]) - 1)

    pal_tv.bind("<Double-1>", add_event)

    def move(d):
        i = sel()
        if i is not None and 0 <= i + d < len(state["route"]):
            r = state["route"]
            r[i], r[i + d] = r[i + d], r[i]
            changed(i + d)

    def remove():
        i = sel()
        if i is not None:
            state["route"].pop(i)
            changed(min(i, len(state["route"]) - 1))

    def rename():
        i = sel()
        if i is not None:
            n = simpledialog.askstring("Renommer", "Nom affiché :", initialvalue=state["route"][i]["name"], parent=root)
            if n:
                state["route"][i]["name"] = n
                changed(i)

    for txt, cmd in (("▲ Monter", lambda: move(-1)), ("▼ Descendre", lambda: move(1)), ("Renommer", rename),
                     ("Supprimer", remove)):
        ttk.Button(rb, text=txt, command=cmd).pack(side="left", padx=(0, 6))

    def on_select(_=None):
        i = sel()
        if i is None:
            return
        c = state["route"][i]["components"]
        rep_var.set(int(c[0].get("activations", 1)))
        bl_var.set(next((int(x.get("activations", 1)) for x in c[1:] if x["name"] == BLACK), 0))
        wh_var.set(next((int(x.get("activations", 1)) for x in c[1:] if x["name"] == WHITE), 0))
        thr_var.set(f"{float(c[0]['threshold']):.2f}" if c[0].get("threshold") else GLOBAL)

    def apply_opts():
        i = sel()
        if i is None:
            return
        try:
            r, b, w = max(1, rep_var.get()), max(0, bl_var.get()), max(0, wh_var.get())
        except tk.TclError:
            return
        main_c = state["route"][i]["components"][0]
        main_c["activations"] = r
        try:
            t = float(thr_var.get().replace(",", "."))
            main_c["threshold"] = round(min(0.99, max(0.3, t)), 2)
        except ValueError:  # « global »
            main_c.pop("threshold", None)
        state["route"][i]["components"] = [main_c] + ([{"name": BLACK, "activations": b}] if b else []) + \
            ([{"name": WHITE, "activations": w}] if w else [])
        changed(i)

    rt.bind("<<TreeviewSelect>>", on_select)
    for w in opt.winfo_children():
        if isinstance(w, ttk.Spinbox):
            w.bind("<FocusOut>", lambda e: apply_opts())
            w.bind("<Return>", lambda e: apply_opts())

    def draw_progress():
        tr = state["tracker"]
        prog.delete(*prog.get_children())
        for i, sp in enumerate(state["route"]):
            if tr and i < tr.split:
                tag, mark = "done", "✓"
            elif tr and i == tr.split:
                tag, mark = "cur", "▶"
            else:
                tag, mark = "todo", " "
            prog.insert("", "end", iid=str(i), text=f" {mark}  {sp['name']}", image=icons.get(sp["components"][0]["name"], ""),
                        tags=(tag,))
        if tr and tr.split < len(state["route"]):
            prog.see(str(tr.split))

    # ===== capture =====
    def sync_live():
        live.update(src=src_var.get(), cam=cam_var.get(), thr=thr.get(), win=win_var.get(), auto=bool(auto_var.get()),
                    restart=bool(restart_var.get()))

    def loop():
        cap, cap_idx = None, None
        state["recent"] = recent = collections.deque(maxlen=40)
        n, tn = 0, time.time()
        while state["run"]:
            t0 = time.time()
            n += 1
            if t0 - tn >= 1.0:
                state["fps"], n, tn = n / (t0 - tn), 0, t0
                if "--debug" in sys.argv:
                    print(f"fps {state['fps']:.1f}", file=sys.stderr, flush=True)
            tr = state["tracker"]
            try:
                if live["src"] == SRC_CAM:
                    if cap is None or cap_idx != live["cam"]:
                        if cap is not None:
                            cap.release()
                        cap_idx = live["cam"]
                        cap = cv2.VideoCapture(cap_idx, cv2.CAP_DSHOW)
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        cap.set(cv2.CAP_PROP_FPS, 60)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        state["video"], state["info"] = False, "La caméra ne donne pas d'image. Dans OBS, démarre la caméra virtuelle."
                        cap.release()
                        cap = None
                        time.sleep(1.0)
                        continue
                else:
                    box = client_box(wins.get(live["win"], 0)) if live["win"] in wins else None
                    if not box:
                        state["video"], state["info"] = False, "Fenêtre introuvable : choisis-la dans Réglages."
                        time.sleep(0.5)
                        continue
                    # 60 i/s : on ne capture que la zone utile ; l'image entière sert seulement à l'aperçu
                    w, h = box[2] - box[0], box[3] - box[1]
                    exp = tr.expected()
                    z = zone_of(exp["name"]) if exp else ZONE
                    (x0, y0, x1, y1), borders = search_box(w, h, z)  # zone agrandie (tolérance de décalage)
                    frame = grab((box[0] + x0, box[1] + y0, box[0] + x1, box[1] + y1))
                    if n % 6 == 0:
                        state["frame"] = grab(box)
                    done, score, kind = tr.step(frame, live["thr"], cropped=True, borders=borders)
                    frame = None
                if frame is not None:
                    done, score, kind = tr.step(frame, live["thr"])
                    state["frame"] = frame
                if n % 6 == 0 and state["frame"] is not None:
                    recent.append((time.time(), cv2.resize(state["frame"], (640, 360), interpolation=cv2.INTER_AREA)))
                # départ automatique : chrono arrêté, ou départ en cours de confirmation, ou chrono déjà lancé
                # (run précédent pas remis à zéro, option « relancer »). Dans tous les cas il faut être passé par
                # l'écran titre juste avant : la boîte « retour à l'écran titre ? » du menu pause a les mêmes boutons.
                res, running = None, state["phase"] in ("Running", "Paused", "Ended")
                watch = state["phase"] == "NotRunning" or (running and live["restart"] and bool(auto.title))
                if live["auto"] and watch and auto.ready() and auto.started is None and auto.title and n % 6 == 0:
                    if frame is not None:
                        auto.see_title(frame)
                    else:
                        (x0, y0, x1, y1), b3 = search_box(w, h, TITLE_ZONE)
                        auto.see_title(grab((box[0] + x0, box[1] + y0, box[0] + x1, box[1] + y1)), True, b3)
                if live["auto"] and auto.ready() and (auto.started is not None or (watch and auto.title_recent())):
                    if frame is not None:
                        res = auto.step(frame)
                    else:
                        (x0, y0, x1, y1), b2 = search_box(w, h, DEP_ZONE)
                        res = auto.step(grab((box[0] + x0, box[1] + y0, box[0] + x1, box[1] + y1)), True, b2)
                elif auto.armed:
                    auto.reset()
                if res == "start":
                    restart = running
                    if restart:  # run précédent encore en cours : remise à zéro puis départ tout de suite
                        ls.send("reset")
                    ok = ls.send("starttimer")
                    state["self_start"] = time.time()
                    journal_images("relance" if restart else "depart", recent,
                                   f"chrono {state['phase']} · option relancer {'cochée' if live['restart'] else 'décochée'} · "
                                   f"écran titre vu il y a {time.time() - auto.title_t:.1f} s · {getattr(auto, 'why', '')}")
                    auto.title_t = 0.0  # il faudra repasser par l'écran titre pour relancer encore
                    state["phase"] = "Running"
                    state["tracker"] = Tracker(templates, state["route"])
                    state["log"].append(time.strftime("%H:%M:%S   ") + ("Nouvelle partie → LiveSplit remis à zéro et relancé"
                                        if restart else "Nouvelle partie → chrono lancé") + ("" if ok else "   (LiveSplit injoignable)"))
                elif res == "cancel":
                    ls.send("reset")
                    state["log"].append(time.strftime("%H:%M:%S   ") + "Pas d'écran noir après « Commencer » → départ annulé")
            except Exception as e:  # noqa: BLE001
                state["video"], state["info"] = False, f"Erreur de capture : {e}"
                time.sleep(0.5)
                continue
            state["video"], state["info"], state["score"], state["kind"] = True, "", score, kind
            if done:
                if state["phase"] != "Running" and done.get("split", True):
                    journal_images("split-chrono-arrete", recent, f"split « {done['name']} » envoyé alors que le chrono "
                                   f"était {state['phase']} (startorsplit le lance)")
                    state["self_start"] = time.time()
                ok = ls.send("startorsplit") if done.get("split", True) else True
                state["log"].append(time.strftime("%H:%M:%S   ") + done["name"] + ("" if ok else "   (LiveSplit injoignable)"))
            if cap is None:  # la caméra cadence déjà la boucle ; pour l'écran on attend la fin des 1/60 s
                while time.time() - t0 < 1 / 60 - 0.0005:
                    time.sleep(0.0005)
        if cap is not None:
            cap.release()
        state["video"], state["fps"] = False, 0

    def save_cfg():
        try:
            json.dump({"threshold": thr.get(), "window": win_var.get(), "route": state["name"], "source": src_var.get(),
                       "camera": cam_var.get(), "camera_name": cam_name.get().split(" : ", 1)[-1], "port": port_var.get(),
                       "autostart": bool(auto_var.get()), "restart": bool(restart_var.get())},
                      open(CFG, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except tk.TclError:
            pass

    def toggle():
        if state["run"]:
            state["run"] = False
            go.configure(text="▶  Démarrer", style="Go.TButton")
        elif not state["route"]:
            show("Ma route")
            messagebox.showinfo("Route vide", "Ajoute d'abord des événements à ta route.", parent=root)
        else:
            save_cfg()
            sync_live()
            ls.port, ls.sock = int(port_var.get()), None
            state["run"] = True
            go.configure(text="■  Arrêter", style="Stop.TButton")
            threading.Thread(target=loop, daemon=True).start()

    go.configure(command=toggle)

    def reset():
        state["tracker"] = Tracker(templates, state["route"])
        ls.send("reset")
        draw_progress()

    def nudge(d):
        state["tracker"].jump(d)
        ls.send("skipsplit" if d > 0 else "unsplit")
        draw_progress()

    ttk.Button(ctl, text="↺  Recommencer la route", command=reset).pack(side="left")
    ttk.Button(ctl, text="◀  Revenir d'un split", command=lambda: nudge(-1)).pack(side="left", padx=8)
    ttk.Button(ctl, text="Passer ce split  ▶", command=lambda: nudge(1)).pack(side="left")

    # ===== rafraîchissement =====
    last = {"pos": None, "wait": None, "shown": None}

    def draw_meter(score, threshold, kind, exp):
        bar.delete("all")
        w = max(bar.winfo_width(), 50)
        bar.create_rectangle(0, 4, w, 18, fill="#0f1115", outline=LINE)
        if exp and exp["name"] in (BLACK, WHITE):
            on = kind == exp["name"]
            bar.create_rectangle(0, 4, w if on else 0, 18, fill=GOOD, outline="")
            meter_lbl["text"] = ("Écran détecté" if on else "En attente de l'écran") + f" ({exp['name'].lower()})"
            return
        score = max(0.0, min(1.0, score))
        x = int(w * score)
        bar.create_rectangle(0, 4, x, 18, fill=GOOD if score >= threshold else ACC, outline="")
        tx = int(w * threshold)
        bar.create_line(tx, 0, tx, 22, fill=WARN, width=2)
        meter_lbl["text"] = f"{score:.2f}   —   le split part à partir de {threshold:.2f} (trait orange)"

    def set_pill(p, ok, text=None):
        p[0].configure(fg=GOOD if ok else (BAD if ok is False else DIM))
        if text:
            p[1].configure(text=text)

    def tick():
        try:
            sync_live()
        except Exception:  # noqa: BLE001  (saisie en cours dans un champ)
            pass
        tr = state["tracker"]
        exp = tr.expected() if tr else None
        key = (exp["name"] if exp else None)
        if key != last["wait"]:
            last["wait"] = key
            wait_img.configure(image=big.get(key, ""))
        if exp:
            n = int(exp.get("activations", 1))
            wait_lbl["text"] = exp["name"] + (f"   {tr.count} / {n}" if n > 1 else "")
            comps = state["route"][tr.split]["components"]
            step_lbl["text"] = f"Split {tr.split + 1} sur {len(state['route'])}" + \
                (f"   ·   étape {tr.comp + 1} sur {len(comps)}" if len(comps) > 1 else "")
        else:
            wait_lbl["text"] = "Route terminée" if state["route"] else "Aucune route"
            step_lbl["text"] = ""
        draw_meter(state["score"] if state["run"] else 0.0, float((exp or {}).get("threshold") or live["thr"]), state["kind"], exp)
        set_pill(p_video, state["video"] if state["run"] else None)
        set_pill(p_ls, state["ls_ok"])
        set_pill(p_fps, None, f"{state['fps']:.0f} images/s")
        if not state["route"]:
            advice["text"] = "Pour commencer : ouvre « Ma route » et ajoute les événements de ton run."
        elif not state["ls_ok"]:
            advice["text"] = "LiveSplit ne répond pas : dans LiveSplit, clic droit → Control → Start Server."
        elif state["run"] and state["info"]:
            advice["text"] = state["info"]
        elif not state["run"]:
            advice["text"] = "Tout est prêt : clique sur Démarrer avant de lancer ton run."
        else:
            advice["text"] = ""
        pos = (tr.split, tr.comp) if tr else None
        if pos != last["pos"]:
            last["pos"] = pos
            draw_progress()
        while state["log"]:
            log.insert(0, state["log"].pop(0))
        root.after(150, tick)

    def show_preview():
        f = state["frame"]
        if f is not None and f is not last["shown"] and cur["page"] == "Suivi du run":
            last["shown"] = f
            img = cv2.cvtColor(cv2.resize(f, (384, 216), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)
            preview.imgtk = ImageTk.PhotoImage(Image.fromarray(img))
            preview.configure(image=preview.imgtk, text="")
        root.after(16, show_preview)

    def watch_livesplit():
        """Surveille LiveSplit : connexion, remise à zéro de la route quand le chrono est remis à zéro, et
        suit les splits faits dans LiveSplit (Skip Split, Undo Split, split à la main) pour rester au même endroit."""
        before, idx_before = None, None
        while True:
            phase = ls.ask("getcurrenttimerphase")
            state["ls_ok"] = phase is not None
            state["phase"] = phase
            if phase == "Running" and before == "NotRunning" and time.time() - state.get("self_start", 0) > 3:
                state["log"].append(time.strftime("%H:%M:%S   ") + "Chrono lancé dans LiveSplit (pas par l'autosplit)")
                if state.get("recent") is not None:
                    journal_images("depart-livesplit", state["recent"], "chrono lancé dans LiveSplit lui-même "
                                   "(touche, clic ou autre programme), pas par l'autosplit")
            if phase == "NotRunning" and before in ("Running", "Paused", "Ended"):
                state["tracker"] = Tracker(templates, state["route"])
                state["log"].append(time.strftime("%H:%M:%S   ") + "LiveSplit remis à zéro → route recommencée")
            idx = None
            if phase in ("Running", "Paused", "Ended"):
                try:
                    idx = int(ls.ask("getsplitindex") or "x")
                except ValueError:
                    idx = None
            tr = state["tracker"]
            # seulement quand l'index change pendant le run (pas au départ du chrono -1 → 0) ; les splits envoyés
            # par l'autosplit lui-même sont déjà comptés dans la route, ils ne déclenchent donc rien ici
            if tr is not None and idx is not None and idx_before is not None and idx >= 0 and idx_before >= 0 \
                    and idx != idx_before and ls_index_of(tr.route, tr.split) != idx:
                tr.goto(route_pos_for(tr.route, idx))
                exp = tr.expected()
                what = "split passé dans LiveSplit" if idx > idx_before else "retour en arrière dans LiveSplit"
                state["log"].append(time.strftime("%H:%M:%S   ") + f"{what} → " +
                                    (f"on attend « {exp['name']} »" if exp else "route terminée"))
            if phase is not None:
                before = phase
            idx_before = idx if phase is not None else None
            time.sleep(0.3 if phase is not None else 2)

    refresh_sources()
    if cfg["window"] in wins:
        win_var.set(cfg["window"])
    names = route_names()
    if cfg["route"] in names:
        load_route(cfg["route"])
    elif names:
        load_route(names[0])
    else:
        refresh_route()
    show("Suivi du run" if state["route"] else "Ma route")
    threading.Thread(target=watch_livesplit, daemon=True).start()
    show_preview()
    tick()
    if "--start" in sys.argv:
        root.after(800, toggle)
    if "--page" in sys.argv:
        root.after(300, lambda: show(sys.argv[sys.argv.index("--page") + 1]))
    root.protocol("WM_DELETE_WINDOW", lambda: (state.update(run=False), save_cfg(), root.destroy()))
    root.mainloop()


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
