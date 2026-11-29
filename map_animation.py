#!/usr/bin/env python3
"""
map_animation.py  -  "India -> State -> Temple" map-zoom Short generator (1080x1920 mp4)

Kya karta hai (pipeline):
  1. Wikipedia se mandir ki photo (jpg) + coordinates download karta hai   (--wiki "Dwarkadhish Temple")
  2. rembg se background hata deta hai (transparent PNG), crop + 2D/sepia style
  3. India map -> State par smooth zoom -> mandir location par pop-up animation
  4. Upar breadcrumb (भारत → गुजरात), neeche Hindi caption jisme word-by-word highlight hota hai
  5. ffmpeg se mp4 (optional audio ke saath)

Install:
  pip install pillow numpy rembg onnxruntime
  ffmpeg installed hona chahiye
  Hindi font:  sudo apt install fonts-noto-core libfribidi0 libraqm0    (ya --font /path/to/Mukta-Bold.ttf)

Example:
  python map_animation.py --wiki "Dwarkadhish Temple" --state Gujarat --state-hi गुजरात \
         --caption "समुद्र तट पर द्वारका" --out dwarka.mp4

Note: Natural Earth ka border India ke official map se alag ho sakta hai (Kashmir). India me publish
karne ke liye official boundary GeoJSON ko --states-geojson se do (properties me "name" aur
"iso_a2"=="IN" hona chahiye, ya --india-only-file use karo).
"""
import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1080, 1920, 30
CY = H * 0.42                      # map ka screen-center (neeche caption ke liye jagah)
COS = math.cos(math.radians(22))   # simple equirectangular correction
UA = {"User-Agent": "map-animation/1.0 (personal project)"}
REMBG_MODEL = os.environ.get("REMBG_MODEL", "isnet-general-use")   # halka (~170MB) aur building ke liye achha
CACHE = os.path.expanduser("~/.cache/map_animation")
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
STATES_URL = NE + "ne_10m_admin_1_states_provinces.geojson"
COUNTRIES_URL = NE + "ne_50m_admin_0_countries.geojson"

# ---------------------------------------------------------------- colours
NEIGH = (176, 150, 108, 255)
TAN, CREAM = (214, 193, 150), (240, 231, 208)
TARGET = (246, 240, 220, 255)
GOLD = (214, 164, 60, 255)
RED = (190, 45, 25, 255)
INK = (40, 28, 20, 255)
PAPER = (250, 243, 226, 255)


# ---------------------------------------------------------------- helpers
def fetch(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def cached(url):
    p = os.path.join(CACHE, os.path.basename(url))
    if not os.path.exists(p):
        print("downloading", url, flush=True)
        os.makedirs(CACHE, exist_ok=True)
        with open(p, "wb") as f:
            f.write(fetch(url, 600))
    return p


def ease_io(x):
    x = min(max(x, 0.0), 1.0)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_back(x):
    x = min(max(x, 0.0), 1.0)
    c1, c3 = 1.9, 2.9
    return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2


def lerp(a, b, k):
    return a + (b - a) * k


# ---------------------------------------------------------------- geo
def feat_from(f):
    g = f["geometry"]
    if not g:
        return None
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []
    rings = []
    for poly in polys:
        r = np.array(poly[0], dtype=float)[:, :2]
        rings.append((r, (r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max())))
    return {"name": f["properties"].get("name") or f["properties"].get("NAME") or "", "rings": rings}


def load_geo(states_path, countries_path, state_name):
    states = json.load(open(states_path, encoding="utf-8"))["features"]
    india = [f for f in states
             if (f["properties"].get("iso_a2") == "IN" or f["properties"].get("admin") == "India")]
    target, others = None, []
    for f in india:
        ft = feat_from(f)
        if not ft:
            continue
        if ft["name"].lower() == state_name.lower():
            target = ft
        else:
            others.append(ft)
    if target is None:
        names = sorted(feat_from(f)["name"] for f in india if f["geometry"])
        sys.exit(f"State '{state_name}' nahi mila. Available: {', '.join(names)}")
    neigh = []
    for f in json.load(open(countries_path, encoding="utf-8"))["features"]:
        p = f["properties"]
        nm = p.get("NAME") or p.get("name") or ""
        if nm == "India" or (p.get("ISO_A2") or p.get("iso_a2")) == "IN":
            continue
        ft = feat_from(f)
        if ft:
            neigh.append(ft)
    return target, others, neigh


def bounds(feats):
    b = np.array([bb for f in feats for _, bb in f["rings"]])
    return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()


def fit(b, wf, hf):
    lo0, la0, lo1, la1 = b
    s = min(W * wf / ((lo1 - lo0) * COS), H * hf / (la1 - la0))
    return ((lo0 + lo1) / 2, (la0 + la1) / 2, s)


def draw_rings(d, feats, cam, ss, fill, outline=None, ow=1, step=1):
    cx, cy, s = cam
    for f in feats:
        for ring, bb in f["rings"]:
            x0 = W / 2 + (bb[0] - cx) * s * COS
            x1 = W / 2 + (bb[2] - cx) * s * COS
            y1 = CY - (bb[1] - cy) * s
            y0 = CY - (bb[3] - cy) * s
            if x1 < -50 or x0 > W + 50 or y1 < -50 or y0 > H + 50:
                continue
            if (x1 - x0) < 1.5 and (y1 - y0) < 1.5:
                continue
            r = ring[::step] if len(ring) > step * 8 else ring
            xy = np.column_stack([(W / 2 + (r[:, 0] - cx) * s * COS) * ss,
                                  (CY - (r[:, 1] - cy) * s) * ss]).ravel().tolist()
            d.polygon(xy, fill=fill)
            if outline:
                d.line(xy + xy[:2], fill=outline, width=ow, joint="curve")


def to_screen(lon, lat, cam):
    cx, cy, s = cam
    return W / 2 + (lon - cx) * s * COS, CY - (lat - cy) * s


# ---------------------------------------------------------------- temple image
def wiki_info(title):
    q = urllib.parse.urlencode({"action": "query", "format": "json", "redirects": 1, "titles": title,
                                "prop": "pageimages|coordinates", "piprop": "thumbnail",
                                "pithumbsize": 1200, "colimit": 1})
    d = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + q))
    page = next(iter(d["query"]["pages"].values()))
    thumb = page.get("thumbnail", {}).get("source")
    co = page.get("coordinates", [{}])[0]
    return (fetch(thumb) if thumb else None), co.get("lat"), co.get("lon")


GENERIC = re.compile(r"^(new project|img|image|photo|untitled|screenshot|design|canva|\d+|temple\d*$)", re.I)


def clean_name(stem):
    n = re.sub(r"\[.*?\]|\(.*?\)", " ", stem)
    n = re.sub(r"[_\-]+", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def plausible_name(stem):
    n = clean_name(stem)
    return bool(n) and not GENERIC.match(n) and len(n) >= 4


def wiki_geo(name):
    """Mandir ke naam se Wikipedia se (lat, lon, hindi title, matched title). Photo nahi leta."""
    def query(extra):
        q = urllib.parse.urlencode(dict({"action": "query", "format": "json", "redirects": 1,
                                         "prop": "coordinates|langlinks", "lllang": "hi", "lllimit": 1,
                                         "colimit": 1}, **extra))
        d = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + q))
        return next(iter(d.get("query", {}).get("pages", {"x": {}}).values()))

    def ok(page):
        co = (page.get("coordinates") or [{}])[0]
        la, lo = co.get("lat"), co.get("lon")
        if la is not None and 6 <= la <= 38 and 67 <= lo <= 98:        # India ke andar hi
            hi = (page.get("langlinks") or [{}])[0].get("*")
            return la, lo, hi, page.get("title")
        return None

    try:
        r = ok(query({"titles": name}))
        if r:
            return r
        sq = urllib.parse.urlencode({"action": "query", "format": "json", "list": "search",
                                     "srsearch": name + " temple India", "srlimit": 3})
        hits = json.loads(fetch("https://en.wikipedia.org/w/api.php?" + sq))["query"]["search"]
        for h in hits:
            r = ok(query({"titles": h["title"]}))
            if r:
                return r
    except Exception as e:                                             # network/API fail
        print("Wikipedia lookup fail:", e, flush=True)
    return None


def state_at(states_path, lat, lon):
    """Point kis state me hai (ray casting); coast par bahar ho to sabse paas wala state. -> (name, name_hi)"""
    feats = json.load(open(states_path, encoding="utf-8"))["features"]
    best, bd = None, 1e9
    for f in feats:
        p = f["properties"]
        if not (p.get("iso_a2") == "IN" or p.get("admin") == "India"):
            continue
        ft = feat_from(f)
        if not ft:
            continue
        for ring, bb in ft["rings"]:
            x, y = ring[:, 0], ring[:, 1]
            if bb[0] <= lon <= bb[2] and bb[1] <= lat <= bb[3]:
                x1, y1 = np.roll(x, -1), np.roll(y, -1)
                cond = ((y > lat) != (y1 > lat)) & (lon < (x1 - x) * (lat - y) / (y1 - y + 1e-12) + x)
                if cond.sum() % 2 == 1:
                    return ft["name"], p.get("name_hi")
            d = np.min(((x - lon) * COS) ** 2 + (y - lat) ** 2)
            if d < bd:
                best, bd = (ft["name"], p.get("name_hi")), d
    return best if best and bd < 4 else (None, None)                  # ~2 degree se door = shak


def knockout_white(img, thresh=38):
    """White/plain background wali illustration (jaisi aapne bheji) -> transparent, bina rembg ke."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    key = (255, 0, 255)
    for pt in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1)]:
        sm = sum(rgb.getpixel(pt))
        if rgb.getpixel(pt) != key and (sm > 690 or sm < 70):      # safed ya kaala background
            ImageDraw.floodfill(rgb, pt, key, thresh=thresh)
    arr = np.asarray(rgb)
    bgmask = (arr[..., 0] == 255) & (arr[..., 1] == 0) & (arr[..., 2] == 255)
    out = img.convert("RGBA")
    alpha = Image.fromarray(np.where(bgmask, 0, 255).astype("uint8"), "L").filter(ImageFilter.GaussianBlur(0.7))
    out.putalpha(alpha)
    return out


def flat_black_bg(img):
    """Chaaro kone ek jaise kaale = kaala background wali image (alpha nahi)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    pts = [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3), (w // 2, 2), (w // 2, h - 3), (2, h // 2), (w - 3, h // 2)]
    return all(sum(rgb.getpixel(p)) < 60 for p in pts)


def is_illustration(img):
    """Corners safed + kam colours = flat 2D illustration (photo nahi)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    corners = [rgb.getpixel(p) for p in [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)]]
    white = all(sum(c) > 720 for c in corners)
    small = np.asarray(rgb.resize((64, 64)))
    ncol = len({tuple(p // 32) for p in small.reshape(-1, 3)})
    return white and ncol < 90


def toon(img):
    """Photo ko 2D illustration look do (flat colours + dark outline) taaki bheji hui image jaisa lage."""
    a = img.getchannel("A")
    rgb = img.convert("RGB").filter(ImageFilter.MedianFilter(5))
    arr = np.asarray(rgb, float)
    arr = np.clip((arr / 255 - .5) * 1.15 + .56, 0, 1)
    arr = np.round(arr * 6) / 6                                  # posterize
    flat = Image.fromarray((arr * 255).astype("uint8"))
    edges = rgb.convert("L").filter(ImageFilter.GaussianBlur(1)).filter(ImageFilter.FIND_EDGES)
    e = np.asarray(edges, float)
    e = np.clip(e * 4, 0, 255) / 255
    ink = np.array([60, 40, 25], float)
    outl = np.asarray(flat, float) * (1 - e[..., None] * .75) + ink * e[..., None] * .75
    out = Image.fromarray(outl.astype("uint8")).convert("RGBA")
    out.putalpha(a)
    return out


def cartoon(img):
    """Photo -> 2D cartoon: detail bachi rehti hai (shape, khidki, khambhe), colours saaf + dark outline."""
    try:
        import cv2
    except ImportError:
        print("NOTE: opencv nahi mila -> simple toon style (behtar result: pip install opencv-python-headless)", flush=True)
        return toon(img)
    a = np.asarray(img.getchannel("A"))
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    sm = bgr
    for _ in range(3):
        sm = cv2.bilateralFilter(sm, 9, 40, 7)                 # edge bachate hue smooth
    sm = (np.round(sm / 20.0) * 20).clip(0, 255).astype(np.uint8)   # halka posterize (12+ levels)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 255)          # colour thoda gehra
    hsv[..., 2] = np.clip((hsv[..., 2] - 128) * 1.12 + 134, 0, 255)
    sm = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 3)
    k = max(3, (img.height // 90) | 1)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 2 * k + 1, 6)
    edges = cv2.erode(edges, np.ones((2, 2), np.uint8))        # lines thodi moti
    out = cv2.bitwise_and(sm, sm, mask=edges)
    out = cv2.addWeighted(out, 1.0, np.zeros_like(out), 0, 0)
    rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    res = Image.fromarray(rgb).convert("RGBA")
    res.putalpha(Image.fromarray(a))
    return res


def papercut(img, photo=False):
    """Paper-cut look: kam colours (flat layers), moti safed kinara, halka shadow."""
    a = img.getchannel("A")
    if photo:
        body = cartoon(img)                                            # photo: detail bachao
    else:
        rgb = img.convert("RGB").filter(ImageFilter.MedianFilter(5))
        q = rgb.quantize(colors=12, method=Image.MEDIANCUT, dither=Image.NONE).convert("RGB")
        arr = np.asarray(q, float) / 255
        arr = np.clip((arr - .5) * 1.12 + .52, 0, 1)                   # thoda vibrant
        body = Image.fromarray((arr * 255).astype("uint8")).convert("RGBA")
    body.putalpha(a.point(lambda v: 255 if v > 90 else 0).filter(ImageFilter.GaussianBlur(.8)))
    pad = max(14, img.height // 18)
    rad = max(5, img.height // 40)
    W2, H2 = img.width + pad * 2, img.height + pad * 2
    mask = Image.new("L", (W2, H2), 0)
    mask.paste(a.point(lambda v: 255 if v > 90 else 0), (pad, pad))
    border = mask.filter(ImageFilter.MaxFilter(2 * rad + 1)).filter(ImageFilter.GaussianBlur(1))
    out = Image.new("RGBA", (W2, H2), (0, 0, 0, 0))
    sh = Image.new("RGBA", (W2, H2), (40, 25, 10, 0))
    sh.putalpha(border.filter(ImageFilter.GaussianBlur(5)).point(lambda v: int(v * .45)))
    out.alpha_composite(sh, (4, 6))
    white = Image.new("RGBA", (W2, H2), (252, 248, 238, 255))
    white.putalpha(border)
    out.alpha_composite(white)
    out.alpha_composite(body, (pad, pad))
    return out


def make_sprite(img, remove_bg, style, height):
    has_alpha = img.mode in ("RGBA", "LA") and img.convert("RGBA").getchannel("A").getextrema()[0] < 250
    black_bg = (not has_alpha) and flat_black_bg(img)
    illus = (is_illustration(img) or black_bg) and not has_alpha
    if has_alpha:
        img = img.convert("RGBA")              # already transparent PNG: jaisa hai waisa
    elif illus:
        img = knockout_white(img)              # aapki jaisi image: sirf safed background hatao
    elif remove_bg:
        try:
            from rembg import remove
        except ImportError:
            sys.exit("rembg install karo:  pip install rembg onnxruntime   (ya --no-rembg agar PNG already transparent hai)")
        from rembg import new_session
        img = img.convert("RGB")
        if max(img.size) > 1600:                      # bahut badi photo par memory/slow: pehle chhota karo
            img.thumbnail((1600, 1600), Image.LANCZOS)
        img = remove(img, session=new_session(REMBG_MODEL))
    img = img.convert("RGBA")
    a = img.getchannel("A")
    if not illus and not has_alpha:
        a = a.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    elif black_bg:                                  # kaale kinare ki jhalar hatao: alpha 2px andar
        a = a.filter(ImageFilter.MinFilter(7)).filter(ImageFilter.GaussianBlur(1.0))
    img.putalpha(a)
    img = img.crop(a.point(lambda v: 255 if v > 20 else 0).getbbox())
    cov = np.asarray(img.getchannel("A")).astype(float).mean() / 255
    if cov > .93 and not illus and not has_alpha:
        print("WARNING: background hata nahi (mandir ek rectangle ban raha hai). --no-rembg hatao / rembg install karo, "
              "ya transparent PNG do.", flush=True)
    if img.width < 450:
        print(f"WARNING: image chhoti hai ({img.width}px chaudi) -> blur aayega. Kam se kam 600px chaudi PNG lo.", flush=True)
    img = img.resize((max(1, round(img.width * height / img.height)), height), Image.LANCZOS)
    if style == "auto":
        style = "original" if (illus or has_alpha) else "cartoon"
    if style == "toon":
        img = toon(img)
    elif style == "cartoon":
        img = cartoon(img)
    elif style == "papercut":
        img = papercut(img, photo=not illus)
    elif style == "sepia":   # photo ko map ke warm 2D look me milata hai
        rgb = np.asarray(img.convert("RGB"), float) / 255
        g = rgb @ np.array([.299, .587, .114])
        tint = np.stack([g + .10, g * .85 + .06, g * .60 + .02], -1)
        mix = np.clip(.40 * rgb + .60 * tint, 0, 1)
        mix = np.clip((mix - .5) * 1.15 + .5, 0, 1)
        out = Image.fromarray((mix * 255).astype("uint8")).convert("RGBA")
        out.putalpha(img.getchannel("A"))
        img = out
    return img


# ---------------------------------------------------------------- fonts / text
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/mukta/Mukta-Bold.ttf",
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    "C:/Windows/Fonts/NirmalaB.ttf", "/System/Library/Fonts/Kohinoor.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def get_font(path, size):
    for p in ([path] if path else []) + FONT_CANDIDATES:
        if p and os.path.exists(p):
            return ImageFont.truetype(p, size)
    sys.exit("Font nahi mila. --font /path/to/NotoSansDevanagari-Bold.ttf do.")


def pill(ui, parts, cy_, font):
    """Top breadcrumb: parts = ['भारत'] ya ['भारत','गुजरात'] (beech me arrow)."""
    d = ImageDraw.Draw(ui)
    gap = 70
    ws = [font.getlength(p) for p in parts]
    total = sum(ws) + gap * (len(parts) - 1) + 80
    x0 = (W - total) / 2
    h = font.size * 1.7
    d.rounded_rectangle([x0 + 5, cy_ + 8, x0 + total + 5, cy_ + h + 8], 10, fill=(0, 0, 0, 90))
    d.rounded_rectangle([x0, cy_, x0 + total, cy_ + h], 10, fill=PAPER)
    x = x0 + 40
    for i, (p, w) in enumerate(zip(parts, ws)):
        d.text((x, cy_ + h / 2), p, font=font, fill=INK, anchor="lm")
        x += w
        if i < len(parts) - 1:   # arrow haath se draw (font me glyph na ho to bhi chale)
            ax = x + 12
            ay = cy_ + h / 2
            d.line([ax, ay, ax + 38, ay], fill=INK, width=5)
            d.polygon([(ax + 46, ay), (ax + 30, ay - 12), (ax + 30, ay + 12)], fill=INK)
            x += gap


def caption(ui, words, hi, font):
    d = ImageDraw.Draw(ui)
    sp = font.getlength(" ") + 18
    ws = [font.getlength(w) for w in words]
    pad = 30
    total = sum(ws) + sp * (len(words) - 1) + 2 * pad + 10
    total = min(total, W - 100)
    h = font.size * 1.55
    x0, y0 = 50, H - 330
    d.rectangle([x0 + 6, y0 + 8, x0 + total + 6, y0 + h + 8], fill=(0, 0, 0, 90))
    d.rectangle([x0, y0, x0 + total, y0 + h], fill=PAPER)
    d.rectangle([x0, y0, x0 + 10, y0 + h], fill=RED)
    x = x0 + pad + 10
    for i, (w, wd) in enumerate(zip(words, ws)):
        on = i == hi
        if on:
            d.rectangle([x - 9, y0 + h * .13, x + wd + 9, y0 + h * .87], fill=RED)
        d.text((x, y0 + h / 2), w, font=font, fill=(255, 255, 255, 255) if on else INK, anchor="lm")
        x += wd + sp


# ---------------------------------------------------------------- background
def make_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W * .75)) ** 2 + ((yy - H * .38) / (H * .55)) ** 2)
    d = np.clip(d, 0, 1)[..., None]
    c0, c1 = np.array([186, 214, 214], np.float32), np.array([58, 72, 72], np.float32)
    rgb = c0 * (1 - d) + c1 * d
    bg = Image.fromarray(rgb.astype("uint8")).convert("RGBA")
    v = np.clip((d[..., 0] - .45) / .55, 0, 1) ** 1.5 * 150
    vig = Image.fromarray(v.astype("uint8"), "L")
    vig_rgba = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vig_rgba.putalpha(vig)
    return bg, vig_rgba


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", help="Wikipedia article title, e.g. 'Dwarkadhish Temple'")
    ap.add_argument("--temple", help="temples/ folder me mandir ka naam (e.g. dwarka), ya 'random' = folder se koi bhi")
    ap.add_argument("--temple-dir", default="temples")
    ap.add_argument("--place", help="mandir ka Wikipedia naam (location/state/Hindi naam ke liye), e.g. 'Dwarkadhish Temple'")
    ap.add_argument("--seed", type=int, help="random chunav fix karna ho to")
    ap.add_argument("--img", help="local mandir ki jpg/png (wiki ki jagah)")
    ap.add_argument("--no-rembg", action="store_true", help="image already transparent PNG hai")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--state", help="English state name (Natural Earth)")
    ap.add_argument("--state-hi")
    ap.add_argument("--india-hi", default="भारत")
    ap.add_argument("--caption")
    ap.add_argument("--word-times", help="comma separated start seconds per word, e.g. 0.3,0.9,1.4,2.0")
    ap.add_argument("--duration", type=float, default=6.5)
    ap.add_argument("--style", choices=["auto", "cartoon", "toon", "papercut", "sepia", "original"], default="auto")
    ap.add_argument("--temple-height", type=int, default=0, help="0 = auto (state ke size ke hisaab se)")
    ap.add_argument("--temple-frac", type=float, default=0.20, help="mandir ki height = state ki screen height ka itna hissa")
    ap.add_argument("--save-sprite", help="bana hua transparent mandir PNG yaha save karo (baad me --no-rembg --img se reuse)")
    ap.add_argument("--audio")
    ap.add_argument("--font")
    ap.add_argument("--ss", type=int, default=2, help="supersampling (1 = fast, 2 = smooth)")
    ap.add_argument("--states-geojson")
    ap.add_argument("--countries-geojson")
    ap.add_argument("--out", default="map_animation.mp4")
    a = ap.parse_args()

    # --- temples/ folder se mandir (image + metadata)
    if a.temple:
        d = a.temple_dir
        meta_all = {}
        mp = os.path.join(d, "temples.json")
        if os.path.exists(mp):
            meta_all = json.load(open(mp, encoding="utf-8"))
        if a.temple.lower() == "random":
            import random
            exts = (".png", ".webp", ".jpg", ".jpeg")
            files = {os.path.splitext(f)[0]: f for f in sorted(os.listdir(d)) if f.lower().endswith(exts)} if os.path.isdir(d) else {}
            ok = sorted(files)
            if not ok:
                sys.exit(f"{d}/ me koi image nahi mili (.png/.webp/.jpg).")
            good = [k for k in ok if k in meta_all or plausible_name(k)]
            if good and len(good) < len(ok):
                print("SKIP (naam se mandir pehchana nahi ja sakta, rename karo):", ", ".join(sorted(set(ok) - set(good))), flush=True)
                ok = good
            rnd = random.Random(a.seed) if a.seed is not None else random
            a.temple = rnd.choice(ok)
            print(f"random mandir chuna: {a.temple}  (total {len(ok)} me se)", flush=True)
        meta = meta_all.get(a.temple, {})
        if not a.img:
            cands = [os.path.join(d, a.temple + e) for e in (".png", ".webp", ".PNG", ".jpg", ".jpeg")]
            cands.insert(0, os.path.join(d, meta.get("file", "")) if meta.get("file") else "")
            found = [c for c in cands if c and os.path.isfile(c)]
            if not found:
                have = sorted(os.listdir(d)) if os.path.isdir(d) else []
                sys.exit(f"'{a.temple}' ki image {d}/ me nahi mili. Folder me hai: {', '.join(have) or '(folder nahi hai)'}")
            a.img = found[0]
        a.lat = a.lat if a.lat is not None else meta.get("lat")
        a.lon = a.lon if a.lon is not None else meta.get("lon")
        a.state = a.state or meta.get("state")
        a.state_hi = a.state_hi or meta.get("state_hi")
        a.caption = a.caption or meta.get("caption")
        a.place = a.place or meta.get("wiki") or (clean_name(a.temple) if plausible_name(a.temple) else None)

    # --- temple image + location
    raw, lat, lon = None, a.lat, a.lon
    if a.img:
        raw = open(a.img, "rb").read()
    elif a.wiki:
        raw, wlat, wlon = wiki_info(a.wiki)
        lat = lat if lat is not None else wlat
        lon = lon if lon is not None else wlon
        if raw is None:
            sys.exit("Wikipedia page par image nahi mili. --img se photo do.")
    else:
        sys.exit("--wiki ya --img do")
    if (lat is None or lon is None) and not a.img:
        sys.exit("Coordinates nahi mile. --lat aur --lon do.")
    src = Image.open(io.BytesIO(raw))
    hi_title = None
    place = a.place or (clean_name(os.path.splitext(os.path.basename(a.img))[0]) if a.img else None)
    if a.img and (lat is None or lon is None) and place and (a.place or plausible_name(place)):
        g = wiki_geo(place)
        if g:
            lat, lon, hi_title, matched = g
            print(f"Wikipedia: '{place}' -> '{matched}' ({lat:.4f}, {lon:.4f})", flush=True)
        else:
            print(f"NOTE: '{place}' ki location Wikipedia par nahi mili. Image ka naam mandir ke naam par rakho "
                  f"(e.g. 'Dwarkadhish Temple.png') ya temples.json me lat/lon do.", flush=True)
    if lat is not None and lon is not None:
        print(f"temple location: {lat:.4f}, {lon:.4f}", flush=True)

    # --- map data
    states_path = a.states_geojson or cached(STATES_URL)
    ne_hi = None
    if not a.state and lat is not None and lon is not None:
        nm, ne_hi = state_at(states_path, lat, lon)
        if nm:
            a.state = nm
            print(f"state (location se): {nm}", flush=True)
    a.state = a.state or "Gujarat"
    a.state_hi = a.state_hi or ne_hi or a.state
    a.caption = a.caption or hi_title or (place if place else "") or "मंदिर"
    target, others, neigh = load_geo(states_path,
                                     a.countries_geojson or cached(COUNTRIES_URL), a.state)
    if lat is None or lon is None:
        ring = max((r for r, _ in target["rings"]), key=len)
        x, y = ring[:, 0], ring[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        A = cr.sum() / 2
        lon = float(((x + x1) * cr).sum() / (6 * A)) if A else float(x.mean())
        lat = float(((y + y1) * cr).sum() / (6 * A)) if A else float(y.mean())
        print(f"NOTE: lat/lon nahi diya -> state ka beech ({lat:.3f}, {lon:.3f}) par mandir rakha. "
              f"Sahi jagah ke liye temples.json me lat/lon do.", flush=True)
    cam_india = fit(bounds(others + [target]), .86, .50)
    cam_state = fit(bounds([target]), .94, .52)
    bg, vig = make_bg()
    SS = a.ss

    # --- mandir ka size state (map) ke hisaab se: kabhi map se bada nahi
    tb = bounds([target])
    st_h = (tb[3] - tb[1]) * cam_state[2]
    st_w = (tb[2] - tb[0]) * cam_state[2] * COS
    th = a.temple_height or int(st_h * a.temple_frac)
    th = int(max(70, min(th, st_h * .30, 320)))
    S2 = 2                                             # sprite 2x banta hai, screen par downscale (sharp)
    sprite = make_sprite(src, not a.no_rembg, a.style, th * S2)
    if sprite.width / S2 > st_w * .38:                 # bahut chauda ho to width se bhi bound karo
        k = st_w * .38 / (sprite.width / S2)
        sprite = sprite.resize((int(sprite.width * k), int(sprite.height * k)), Image.LANCZOS)
    if a.save_sprite:
        sprite.save(a.save_sprite)
        print("sprite saved ->", a.save_sprite, flush=True)
    print(f"temple sprite: {sprite.width // S2}x{sprite.height // S2}px (state on screen: {st_w:.0f}x{st_h:.0f}px)", flush=True)

    f_pill, f_cap = get_font(a.font, 54), get_font(a.font, 58)
    words = a.caption.split()
    if a.word_times:
        wt = [float(x) for x in a.word_times.split(",")]
    else:
        wt = list(np.linspace(0.3, max(a.duration - 1.5, 1.0), len(words), endpoint=False))

    T_HOLD, T_ZOOM, T_POP = 1.0, 1.6, 3.1
    n = int(a.duration * FPS)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
    if a.audio:
        cmd += ["-i", a.audio, "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", a.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for i in range(n):
        t = i / FPS
        u = ease_io((t - T_HOLD) / T_ZOOM)
        drift = 1 + 0.03 * min(t / T_HOLD, 1) if t < T_HOLD else 1
        s = math.exp(lerp(math.log(cam_india[2] * drift), math.log(cam_state[2]), u))
        cam = (lerp(cam_india[0], cam_state[0], u), lerp(cam_india[1], cam_state[1], u), s)
        step = 1 if s > cam_state[2] * .5 else 4

        layer = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        draw_rings(d, neigh, cam, SS, NEIGH, step=step)
        oc = tuple(int(lerp(TAN[k], CREAM[k], u)) for k in range(3)) + (255,)
        draw_rings(d, others, cam, SS, oc, (190, 168, 120, 255), SS, step)
        draw_rings(d, [target], cam, SS, TARGET, GOLD, 4 * SS, step)
        layer = layer.resize((W, H), Image.LANCZOS)

        frame = bg.copy()
        sh = Image.new("RGBA", (W, H), (20, 32, 32, 0))
        sh.putalpha(layer.getchannel("A").filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * .45)))
        frame.alpha_composite(sh, (8, 14))
        frame.alpha_composite(layer)
        frame.alpha_composite(vig)

        # --- temple pin + pop-up (mandir ka neecha ka beech wala point = exact map location)
        if t >= T_POP:
            px, py = to_screen(lon, lat, cam)          # har frame map ke saath chipka rehta hai
            kk = (t - T_POP) / 0.6
            k = ease_back(kk)
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            sw, sh_ = max(1, int(sprite.width * k / S2)), max(1, int(sprite.height * k / S2))
            od.ellipse([px - sw * .5, py - 6, px + sw * .5, py + 8], fill=(0, 0, 0, 110))
            frame.alpha_composite(ov)
            sp = sprite.resize((sw, sh_), Image.LANCZOS)
            drop = (1 - min(kk, 1)) * 40
            frame.alpha_composite(sp, (int(px - sw / 2), int(py - sh_ + 4 - drop)))
            # location pin (mandir ke aage, exact coordinate par)
            pv = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            pd = ImageDraw.Draw(pv)
            r = 18 * min(max(kk * 2, 0), 1) + 4 * math.sin(max(t - T_POP, 0) * 5) * (kk > 1)
            pd.ellipse([px - r - 8, py - r * .45, px + r + 8, py + r * .45 + 14], outline=(190, 45, 25, 200), width=4)
            pd.ellipse([px - 10, py - 4, px + 10, py + 16], fill=RED, outline=(255, 255, 255, 255), width=3)
            frame.alpha_composite(pv)

        # --- UI text
        ui = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pill(ui, [a.india_hi] if t < T_HOLD + .6 else [a.india_hi, a.state_hi], 70, f_pill)
        hi = max(j for j, x in enumerate(wt) if t >= x) if t >= wt[0] else -1
        caption(ui, words, hi, f_cap)
        frame.alpha_composite(ui)

        ff.stdin.write(frame.convert("RGB").tobytes())
    ff.stdin.close()
    ff.wait()
    print("done ->", a.out)


if __name__ == "__main__":
    main()
