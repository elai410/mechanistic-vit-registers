"""FBX: a foreground x background crossed image set for interchange experiments.

Every image is a composite: one animal cutout pasted at a fixed place and scale onto one
clean background plate. Because the animal always sits in the same place,

  * two images that share the animal are pixel-identical on the animal, and
  * two images that share the background are pixel-identical wherever neither animal is.

That is what lets a token swap isolate one kind of information.

Real data comes from Oxford-IIIT Pet (animals with segmentation trimaps) and Places365
(scene backgrounds), both through torchvision. A synthetic generator is included so the
whole pipeline can be smoke-tested without downloading anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter

STANDARD_BOX_FRAC = 0.62     # the animal's box, longer side, as a share of the canvas in the standard image set
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Ten scene categories that rarely contain animals, five indoor and five outdoor.
DEFAULT_SCENES = [
    "/k/kitchen", "/l/living_room", "/b/bedroom", "/c/corridor", "/s/staircase",
    "/b/beach", "/f/forest_path", "/s/snowfield", "/s/street", "/m/mountain",
]
INDOOR = {"/k/kitchen", "/l/living_room", "/b/bedroom", "/c/corridor", "/s/staircase"}


def indoor_scenes(bg_dir: Optional[str] = None, n_synthetic: int = 0) -> np.ndarray:
    """For every scene number the plate loaders hand out, True if the category is indoors.

    Places365 plates are numbered in the order of DEFAULT_SCENES. Plates from a folder are
    numbered by sub-folder name in alphabetical order, and count as indoor when the name is
    one of the indoor categories above. In the synthetic smoke test scene 0 plays the indoor role.
    """
    if n_synthetic:
        return np.arange(n_synthetic) == 0
    if bg_dir:
        import os

        names = sorted(d for d in os.listdir(bg_dir) if os.path.isdir(os.path.join(bg_dir, d)))
        short = {s.rsplit("/", 1)[-1] for s in INDOOR}
        return np.array([n in short for n in names])
    return np.array([s in INDOOR for s in DEFAULT_SCENES])


# --------------------------------------------------------------------------------------
# Foregrounds
# --------------------------------------------------------------------------------------
@dataclass
class Foreground:
    rgb: np.ndarray        # (S, S, 3) float32 in [0, 1], the cutout placed on the canvas
    alpha: np.ndarray      # (S, S) float32 in [0, 1], soft mask of the animal
    species: int           # 0 cat, 1 dog
    breed: int
    uid: str


def prepare_foreground(
    image: Image.Image,
    mask: np.ndarray,
    canvas: int = 224,
    box_frac: float = STANDARD_BOX_FRAC,
    feather: float = 1.0,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Cut the object out and place it, centered and rescaled, on an empty canvas.

    mask      (H, W) bool, True on the object
    box_frac  the longer side of the object's bounding box becomes box_frac * canvas
    feather   Gaussian blur radius (canvas pixels) applied to the mask edge

    Returns (rgb, alpha) on the canvas, or None if the mask is empty.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = image.crop((int(x0), int(y0), int(x1), int(y1)))
    mcrop = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8))
    h, w = y1 - y0, x1 - x0
    scale = box_frac * canvas / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    crop = crop.resize((nw, nh), Image.BICUBIC)
    mcrop = mcrop.resize((nw, nh), Image.BILINEAR)
    rgb = np.zeros((canvas, canvas, 3), dtype=np.float32)
    alpha_img = Image.new("L", (canvas, canvas), 0)
    top, left = (canvas - nh) // 2, (canvas - nw) // 2
    rgb[top:top + nh, left:left + nw] = np.asarray(crop, dtype=np.float32) / 255.0
    alpha_img.paste(mcrop, (left, top))
    if feather > 0:
        alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(feather))
    alpha = np.asarray(alpha_img, dtype=np.float32) / 255.0
    return rgb, alpha


def patch_coverage(alpha: np.ndarray, patch: int = 14, threshold: float = 0.0) -> np.ndarray:
    """Fraction of each patch where alpha exceeds ``threshold``. Shape (grid, grid)."""
    S = alpha.shape[0]
    g = S // patch
    a = (alpha[: g * patch, : g * patch] > threshold).astype(np.float32)
    return a.reshape(g, patch, g, patch).mean(axis=(1, 3))


def patch_groups(alpha: np.ndarray, patch: int = 14) -> Dict[str, np.ndarray]:
    """Label every patch of one foreground. Each array is (grid * grid,) bool.

    fg_interior  every pixel of the patch is fully object (alpha == 1), so the patch is
                 pixel-identical on any background
    bg_pure      no object pixel at all, not even the feathered edge (alpha == 0), so the
                 patch shows only background
    boundary     everything else
    """
    solid = patch_coverage(alpha, patch, threshold=1.0 - 1e-6)
    touched = patch_coverage(alpha, patch, threshold=0.0)
    fg_interior = (solid == 1.0).reshape(-1)
    bg_pure = (touched == 0).reshape(-1)
    boundary = ~(fg_interior | bg_pure)
    return {"fg_interior": fg_interior, "bg_pure": bg_pure, "boundary": boundary}


# --------------------------------------------------------------------------------------
# The crossed set
# --------------------------------------------------------------------------------------
class FBX:
    """Holds F foreground cutouts and B background plates and composes any (f, b) image."""

    def __init__(
        self,
        fgs: Sequence[Foreground],
        bg_rgb: np.ndarray,
        bg_scene: Sequence[int],
        bg_uid: Sequence[str],
        patch: int = 14,
        device: str = "cpu",
    ):
        self.fgs = list(fgs)
        self.F, self.B = len(self.fgs), len(bg_rgb)
        self.patch = patch
        self.canvas = bg_rgb.shape[1]
        self.device = device
        self.fg_rgb = torch.from_numpy(np.stack([f.rgb for f in self.fgs])).permute(0, 3, 1, 2).to(device)
        self.fg_alpha = torch.from_numpy(np.stack([f.alpha for f in self.fgs]))[:, None].to(device)
        self.bg_rgb = torch.from_numpy(np.asarray(bg_rgb, dtype=np.float32)).permute(0, 3, 1, 2).to(device)
        self.species = np.array([f.species for f in self.fgs])
        self.breed = np.array([f.breed for f in self.fgs])
        self.scene = np.asarray(bg_scene)
        self.bg_uid = list(bg_uid)
        groups = [patch_groups(f.alpha, patch) for f in self.fgs]
        self.fg_interior = torch.from_numpy(np.stack([g["fg_interior"] for g in groups]))   # (F, P)
        self.bg_pure = torch.from_numpy(np.stack([g["bg_pure"] for g in groups]))           # (F, P)
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def images(self, f: Sequence[int], b: Sequence[int], normalize: bool = True, erase: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compose images for parallel index lists f and b. Returns (n, 3, S, S).

        erase  optional (n, P) bool: patches in which the plate is shown where the animal
               would be, so that part of the animal is gone from the image
        """
        f = torch.as_tensor(np.asarray(f), device=self.device, dtype=torch.long)
        b = torch.as_tensor(np.asarray(b), device=self.device, dtype=torch.long)
        a = self.fg_alpha[f]
        if erase is not None:
            g = self.canvas // self.patch
            keep = (~erase.bool()).to(self.device).view(-1, 1, g, g).float()
            a = a * keep.repeat_interleave(self.patch, dim=2).repeat_interleave(self.patch, dim=3)
        x = a * self.fg_rgb[f] + (1.0 - a) * self.bg_rgb[b]
        return (x - self._mean) / self._std if normalize else x

    # -- token groups for pairs ----------------------------------------------------------
    def common_bg(self, f1: Sequence[int], f2: Sequence[int]) -> torch.Tensor:
        """Patches that hold no object pixel in either image. (n, P) bool."""
        return self.bg_pure[np.asarray(f1)] & self.bg_pure[np.asarray(f2)]

    def shared_fg(self, f: Sequence[int]) -> torch.Tensor:
        """Interior object patches of the given foregrounds. (n, P) bool."""
        return self.fg_interior[np.asarray(f)]

    def common_background(self, *others: "FBX") -> torch.Tensor:
        """Positions that show pure background for every foreground of this set (and of the others). (P,) bool.

        At these positions two images on the same plate are pixel-identical whatever the animal.
        """
        keep = self.bg_pure.all(0)
        for o in others:
            keep = keep & o.bg_pure.all(0)
        return keep

    # -- pair sampling -------------------------------------------------------------------
    def pairs_delta_fg(self, n: int, seed: int = 0, cross_species: bool = True) -> Dict[str, np.ndarray]:
        """Pairs that share the background and differ in the animal.

        recipient = (f_rec, b), donor = (f_don, b). With cross_species=True the two animals
        are one cat and one dog.
        """
        rng = np.random.default_rng(seed)
        f_rec = rng.integers(0, self.F, size=n)
        f_don = np.empty(n, dtype=np.int64)
        for i, fr in enumerate(f_rec):
            if cross_species:
                pool = np.nonzero(self.species != self.species[fr])[0]
            else:
                pool = np.nonzero(np.arange(self.F) != fr)[0]
            f_don[i] = rng.choice(pool)
        b = rng.integers(0, self.B, size=n)
        return {"f_rec": f_rec, "b_rec": b, "f_don": f_don, "b_don": b.copy()}

    def pairs_delta_bg(self, n: int, seed: int = 0, cross_scene: bool = True) -> Dict[str, np.ndarray]:
        """Pairs that share the animal and differ in the background."""
        rng = np.random.default_rng(seed)
        f = rng.integers(0, self.F, size=n)
        b_rec = rng.integers(0, self.B, size=n)
        b_don = np.empty(n, dtype=np.int64)
        for i, br in enumerate(b_rec):
            if cross_scene and len(set(self.scene.tolist())) > 1:
                pool = np.nonzero(self.scene != self.scene[br])[0]
            else:
                pool = np.nonzero(np.arange(self.B) != br)[0]
            b_don[i] = rng.choice(pool)
        return {"f_rec": f, "b_rec": b_rec, "f_don": f.copy(), "b_don": b_don}

    def matched_sources(self, pr: Dict[str, np.ndarray], differs_in: str, seed: int = 0) -> Dict[str, np.ndarray]:
        """For every pair, a third image that shares with the donor the one thing the pair
        differs in, and differs from both images of the pair in the thing they share.

        differs_in "bg" (scene pairs: one animal, two plates): another animal, of the other
        species, on the donor's plate. differs_in "fg" (object pairs: two animals, one plate):
        the donor's animal on a plate from another scene category than the pair's plate.
        Returns {"f": animal index, "b": plate index} per pair.
        """
        assert differs_in in ("fg", "bg")
        rng = np.random.default_rng(seed)
        if differs_in == "bg":
            f = np.array([rng.choice(np.nonzero(self.species != self.species[a])[0]) for a in pr["f_rec"]], dtype=np.int64)
            return {"f": f, "b": np.asarray(pr["b_don"]).copy()}
        pools = [np.nonzero(self.scene != self.scene[p])[0] if len(set(self.scene.tolist())) > 1 else np.nonzero(np.arange(self.B) != p)[0] for p in pr["b_rec"]]
        b = np.array([rng.choice(pool) for pool in pools], dtype=np.int64)
        return {"f": np.asarray(pr["f_don"]).copy(), "b": b}

    def pairs_delta_both(self, n: int, seed: int = 0) -> Dict[str, np.ndarray]:
        """Pairs that differ in both the animal (other species) and the background."""
        p = self.pairs_delta_fg(n, seed=seed)
        q = self.pairs_delta_bg(n, seed=seed + 1)
        return {"f_rec": p["f_rec"], "b_rec": q["b_rec"], "f_don": p["f_don"], "b_don": q["b_don"]}

    def contact_sheet(self, path: str, n_f: int = 6, n_b: int = 6) -> None:
        """Save a grid of composites so the stimuli can be inspected by eye."""
        f = np.repeat(np.arange(min(n_f, self.F)), min(n_b, self.B))
        b = np.tile(np.arange(min(n_b, self.B)), min(n_f, self.F))
        x = self.images(f, b, normalize=False).clamp(0, 1).cpu()
        S, rows, cols = self.canvas, min(n_f, self.F), min(n_b, self.B)
        sheet = Image.new("RGB", (cols * S, rows * S))
        for i in range(len(f)):
            arr = (x[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(arr), ((i % cols) * S, (i // cols) * S))
        sheet.save(path)


def save_labeled_sheet(path: str, x: torch.Tensor, labels: Sequence[str], cols: int = 8, tile: int = 168) -> None:
    """Save images x (n, 3, S, S) in [0, 1] as a grid, each tile captioned with its label.

    Used to screen every plate and every cutout by eye before trusting a run.
    """
    from PIL import ImageDraw

    x = x.clamp(0, 1).cpu()
    n = x.shape[0]
    cols = min(cols, n)
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (255, 255, 255))
    for i in range(n):
        arr = (x[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        im = Image.fromarray(arr).resize((tile, tile), Image.BICUBIC)
        draw = ImageDraw.Draw(im)
        draw.rectangle([0, 0, tile, 13], fill=(0, 0, 0))
        draw.text((3, 1), str(labels[i])[: tile // 6], fill=(255, 255, 255))
        sheet.paste(im, ((i % cols) * tile, (i // cols) * tile))
    sheet.save(path)


# --------------------------------------------------------------------------------------
# Real data loaders (torchvision)
# --------------------------------------------------------------------------------------
def load_pet_foregrounds(
    root: str,
    split: str = "test",
    per_breed: int = 2,
    canvas: int = 224,
    seed: int = 0,
    min_area: float = 0.08,
    max_area: float = 0.45,
    download: bool = True,
    box_frac: float = STANDARD_BOX_FRAC,
) -> List[Foreground]:
    """Animal cutouts from Oxford-IIIT Pet, ``per_breed`` per breed, quality filtered.

    A cutout is kept if the solid mask covers between min_area and max_area of the canvas
    and its largest connected component holds at least 90% of the mask.
    Trimap values: 1 = pet, 2 = background, 3 = undecided border. Only 1 counts as pet.

    box_frac sets how large the animal is drawn (the longer side of its box as a share of the
    canvas). The choice of cutouts never depends on it: every cutout is judged at the standard
    size and then drawn at the requested one, so the same animals, in the same order and with
    the same sheet numbers, are used at every size.
    """
    from scipy import ndimage
    from torchvision.datasets import OxfordIIITPet

    ds = OxfordIIITPet(root, split=split, target_types=["category", "binary-category", "segmentation"], download=download)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))
    kept: Dict[int, int] = {}
    out: List[Foreground] = []
    n_breeds = len(ds.classes)
    for idx in order:
        breed = ds._labels[idx]
        if kept.get(breed, 0) >= per_breed:
            continue
        image, (_, species, trimap) = ds[idx]
        mask = np.asarray(trimap) == 1
        lab, n = ndimage.label(mask)
        if n == 0:
            continue
        sizes = ndimage.sum(mask, lab, index=range(1, n + 1))
        if sizes.max() < 0.9 * mask.sum():
            continue
        mask = lab == (int(np.argmax(sizes)) + 1)
        placed = prepare_foreground(image, mask, canvas=canvas)
        if placed is None:
            continue
        rgb, alpha = placed
        area = float((alpha > 0.5).mean())
        if not (min_area <= area <= max_area):
            continue
        if box_frac != STANDARD_BOX_FRAC:
            rgb, alpha = prepare_foreground(image, mask, canvas=canvas, box_frac=box_frac)
        out.append(Foreground(rgb=rgb, alpha=alpha, species=int(species), breed=int(breed), uid=ds._images[idx].stem))
        kept[breed] = kept.get(breed, 0) + 1
        if len(kept) == n_breeds and all(v >= per_breed for v in kept.values()):
            break
    return out


def load_places_backgrounds(
    root: str,
    scenes: Sequence[str] = tuple(DEFAULT_SCENES),
    per_scene: int = 2,
    canvas: int = 224,
    seed: int = 0,
    download: bool = True,
    exclude: Sequence[str] = (),
) -> Tuple[np.ndarray, List[int], List[str]]:
    """Background plates from the Places365 validation set (256 px version, about 0.5 GB).

    Returns (rgb (B, S, S, 3) float32, scene index per plate, file name per plate).
    Look at the contact sheet afterwards and drop any plate that shows an animal or person.
    ``exclude`` lists file names that must not be drawn, so that a second set of plates
    shares none with the first.
    """
    from torchvision.datasets import Places365

    try:
        ds = Places365(root, split="val", small=True, download=download)
    except RuntimeError:
        # older torchvision refuses to "download" when the image folder already exists
        ds = Places365(root, split="val", small=True, download=False)
    missing = [s for s in scenes if s not in ds.class_to_idx]
    if missing:
        raise KeyError(f"scene names not in Places365: {missing}. Examples of valid names: {ds.classes[:8]}")
    targets = np.asarray(ds.targets)
    rng = np.random.default_rng(seed)
    skip = set(exclude)
    rgb, scene, uid = [], [], []
    for k, name in enumerate(scenes):
        idxs = np.nonzero(targets == ds.class_to_idx[name])[0]
        if skip:
            idxs = np.array([i for i in idxs if str(ds.imgs[int(i)][0]).split("/")[-1] not in skip], dtype=np.int64)
        if len(idxs) < per_scene:
            raise ValueError(f"scene {name!r} has {len(idxs)} usable images, need {per_scene}")
        for idx in rng.choice(idxs, size=per_scene, replace=False):
            path, _ = ds.imgs[int(idx)]
            im = Image.open(path).convert("RGB").resize((canvas, canvas), Image.BICUBIC)
            rgb.append(np.asarray(im, dtype=np.float32) / 255.0)
            scene.append(k)
            uid.append(str(path).split("/")[-1])
    return np.stack(rgb), scene, uid


def load_folder_backgrounds(
    folder: str,
    per_scene: int = 2,
    canvas: int = 224,
    seed: int = 0,
    exclude: Sequence[str] = (),
) -> Tuple[np.ndarray, List[int], List[str]]:
    """Background plates from your own folder, one sub-folder per scene category.

        folder/kitchen/*.jpg, folder/beach/*.jpg, ...

    Use this if the Places365 server is slow, or to supply hand-picked plates.
    Returns the same triple as ``load_places_backgrounds``. ``exclude`` lists plates
    (as "scene/file") that must not be drawn.
    """
    import os

    exts = (".jpg", ".jpeg", ".png", ".webp")
    scenes = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    if not scenes:
        raise FileNotFoundError(f"no scene sub-folders found in {folder}")
    rng = np.random.default_rng(seed)
    skip = set(exclude)
    rgb, scene, uid = [], [], []
    for k, name in enumerate(scenes):
        files = sorted(f for f in os.listdir(os.path.join(folder, name)) if f.lower().endswith(exts))
        if skip:
            files = [f for f in files if f"{name}/{f}" not in skip]
        if len(files) < per_scene:
            raise ValueError(f"scene {name!r} has {len(files)} usable images, need {per_scene}")
        for f in rng.choice(files, size=per_scene, replace=False):
            im = Image.open(os.path.join(folder, name, f)).convert("RGB").resize((canvas, canvas), Image.BICUBIC)
            rgb.append(np.asarray(im, dtype=np.float32) / 255.0)
            scene.append(k)
            uid.append(f"{name}/{f}")
    return np.stack(rgb), scene, uid


# --------------------------------------------------------------------------------------
# The two image sets every experiment uses
# --------------------------------------------------------------------------------------
def load_test_set(
    root: str,
    fg_per_breed: int,
    bg_per_scene: int,
    bg_dir: Optional[str] = None,
    drop_fg: Sequence[int] = (),
    drop_bg: Sequence[int] = (),
    seed: int = 0,
    device: str = "cpu",
    box_frac: float = STANDARD_BOX_FRAC,
) -> Tuple["FBX", Dict[str, list]]:
    """The test grid: test-split cutouts on the screened plates.

    drop_fg and drop_bg are the numbers printed on animals.jpg and plates.jpg. Also returns
    a small record: the file names of every candidate plate, dropped or not (so a training
    set can avoid them), and the sheet numbers of the plates and cutouts that were kept.
    """
    fgs = load_pet_foregrounds(root, split="test", per_breed=fg_per_breed, seed=seed, box_frac=box_frac)
    if bg_dir:
        bg_rgb, bg_scene, bg_uid = load_folder_backgrounds(bg_dir, per_scene=bg_per_scene, seed=seed)
    else:
        bg_rgb, bg_scene, bg_uid = load_places_backgrounds(root, DEFAULT_SCENES, per_scene=bg_per_scene, seed=seed)
    kb = [i for i in range(len(bg_uid)) if i not in set(drop_bg)]
    kf = [i for i in range(len(fgs)) if i not in set(drop_fg)]
    data = FBX([fgs[i] for i in kf], bg_rgb[kb], [bg_scene[i] for i in kb], [bg_uid[i] for i in kb], device=device)
    return data, {"candidate_plates": list(bg_uid), "kept_plates": kb, "kept_cutouts": kf}


def load_training_set(
    root: str,
    test_bg_uid: Sequence[str],
    per_breed: int = 6,
    per_scene: int = 10,
    plates_per_animal: int = 12,
    bg_dir: Optional[str] = None,
    seed: int = 0,
    device: str = "cpu",
    box_frac: float = STANDARD_BOX_FRAC,
) -> Tuple["FBX", np.ndarray, np.ndarray]:
    """Composites for fitting heads and probes. They share no animal and no plate with the test grid.

    Animals come from the trainval split of Oxford-IIIT Pet (the test grid uses the test
    split). Plates are drawn from the same scene categories, leaving out every candidate
    plate of the test grid, so scene numbers mean the same thing in both sets. Each animal
    is placed on ``plates_per_animal`` plates drawn at random.

    Returns (data, f, b): the training images are data.images(f, b).
    """
    fgs = load_pet_foregrounds(root, split="trainval", per_breed=per_breed, seed=seed + 1000, box_frac=box_frac)
    if bg_dir:
        bg_rgb, bg_scene, bg_uid = load_folder_backgrounds(bg_dir, per_scene=per_scene, seed=seed + 1000, exclude=test_bg_uid)
    else:
        bg_rgb, bg_scene, bg_uid = load_places_backgrounds(root, DEFAULT_SCENES, per_scene=per_scene, seed=seed + 1000, exclude=test_bg_uid)
    data = FBX(fgs, bg_rgb, bg_scene, bg_uid, device=device)
    f, b = sample_cells(data.F, data.B, plates_per_animal, seed=seed + 1001)
    return data, f, b


def sample_cells(F: int, B: int, per_fg: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Index lists (f, b) that put every foreground on ``per_fg`` distinct backgrounds, drawn at random."""
    rng = np.random.default_rng(seed)
    k = min(per_fg, B)
    f = np.repeat(np.arange(F), k)
    b = np.concatenate([rng.choice(B, size=k, replace=False) for _ in range(F)])
    return f, b


# --------------------------------------------------------------------------------------
# Synthetic data (for smoke tests only)
# --------------------------------------------------------------------------------------
def synthetic_fbx(F: int = 8, B: int = 6, canvas: int = 224, seed: int = 0, device: str = "cpu") -> FBX:
    """Random blobs on random smooth backgrounds. Exercises the code, means nothing else."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:canvas, 0:canvas].astype(np.float32)
    fgs = []
    for i in range(F):
        species = i % 2
        src = Image.fromarray((rng.random((96, 96, 3)) * 255).astype(np.uint8)).resize((canvas, canvas), Image.BICUBIC)
        cy, cx = canvas / 2 + rng.normal(0, 6), canvas / 2 + rng.normal(0, 6)
        ry, rx = rng.uniform(40, 70), rng.uniform(40, 70)
        if species == 0:
            mask = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        else:
            mask = (np.abs(yy - cy) <= ry) & (np.abs(xx - cx) <= rx)
        rgb, alpha = prepare_foreground(src, mask, canvas=canvas)
        fgs.append(Foreground(rgb=rgb, alpha=alpha, species=species, breed=i % 4, uid=f"synthetic_fg_{i}"))
    bgs, scene, uid = [], [], []
    for j in range(B):
        low = Image.fromarray((rng.random((6, 6, 3)) * 255).astype(np.uint8)).resize((canvas, canvas), Image.BICUBIC)
        bgs.append(np.asarray(low, dtype=np.float32) / 255.0)
        scene.append(j % 3)
        uid.append(f"synthetic_bg_{j}")
    return FBX(fgs, np.stack(bgs), scene, uid, device=device)
