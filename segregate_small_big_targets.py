#!/usr/bin/env python3
"""
Segregate a dataset into SMALL-target and BIG-target subsets by manual review.

Every image is reviewed manually (no automatic decision).
Matplotlib window, no terminal input:
    S          = small target  -> small_targets/images + small_targets/masks
    B          = big target    -> big_targets/images   + big_targets/masks
    LEFT ARROW = go back to previous image, delete its copied files from the
                 folder it was saved to, and let you decide again
    Q / Esc    = quit (progress is saved, re-run to resume)

Expected layout:
    final_dataset/
        images/*.png
        masks/*.png

Output (created NEXT TO final_dataset, i.e. in its parent directory):
    small_targets/
        images/
        masks/
    big_targets/
        images/
        masks/
    segregation_meta/           (state, csv lists, log)

The original dataset is never modified: files are COPIED.
Images and masks keep their original filenames.

Usage:
    python segregate_small_big_targets.py
    python segregate_small_big_targets.py --dataset final_dataset
    python segregate_small_big_targets.py --dataset final_dataset --out /some/other/dir
"""
import argparse
import csv
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# action code -> (group directory, label)
ACTIONS = {
    "S": ("small_targets", "small_target"),
    "B": ("big_targets", "big_target"),
}
GROUPS = ("small_targets", "big_targets")
SUBDIRS = ("images", "masks")
META_DIR = "segregation_meta"

log = logging.getLogger("segregate")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def build_index(directory):
    files = {}
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            if p.stem in files:
                raise ValueError(f"Duplicate filename stem '{p.stem}' in {directory}.")
            files[p.stem] = p
    return files


def read_raw(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Cannot read image {path}")
    return img


def raw_for_display(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB)
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        img = (255 * (img - img.min()) / max(img.max() - img.min(), 1e-6)).astype(np.uint8)
    return img


def read_binary_mask(path, shape):
    """Return (uint8 0/255 mask, shape_mismatch). Missing/unreadable mask -> empty mask.
    Only used for DISPLAY / statistics; the original mask file is what gets copied."""
    if path is None:
        return np.zeros(shape, np.uint8), False
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        log.warning("Cannot read mask %s -> treating as empty", path)
        return np.zeros(shape, np.uint8), False
    mismatch = m.shape != shape
    if mismatch:
        log.warning("Shape mismatch for %s (mask %s vs image %s)", path.name, m.shape, shape)
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    thr = 0 if m.max() <= 1 else 127  # supports 0/1 and 0/255 masks
    return ((m > thr).astype(np.uint8)) * 255, mismatch


def mask_stats(mask):
    """Number of targets (8-connected), total mask area in pixels, area as % of image."""
    binary = (mask > 0).astype(np.uint8)
    n, _ = cv2.connectedComponents(binary, connectivity=8)
    area = int(binary.sum())
    pct = 100.0 * area / binary.size if binary.size else 0.0
    return n - 1, area, pct


def overlay(raw, mask):
    """Raw image with mask contours in red (visible even for tiny targets)."""
    rgb = raw_for_display(raw)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    rgb = rgb.copy()
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, cnts, -1, (255, 0, 0), 1)
    return rgb


def draw_panels(axes, raw, mask, item):
    for ax in axes:
        ax.clear()
        ax.axis("off")
    axes[0].imshow(raw_for_display(raw), cmap="gray")
    axes[0].set_title("Raw image")
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(f"Mask ({item['n_targets']} target(s), {item['area']} px, {item['pct']:.3f}% of image)")
    axes[2].imshow(overlay(raw, mask))
    axes[2].set_title("Overlay (red = mask contour)")


# ----------------------------------------------------------------------------
# Output manager
# ----------------------------------------------------------------------------
class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.meta = self.out / META_DIR
        self.meta.mkdir(parents=True, exist_ok=True)
        for g in GROUPS:
            for s in SUBDIRS:
                (self.out / g / s).mkdir(parents=True, exist_ok=True)
        self.state_file = self.meta / "state.json"
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}

    def _save_state(self):
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_file)

    def save(self, item, action):
        """Copy image + its original mask file into <group>/images and <group>/masks."""
        group, _ = ACTIONS[action]
        base = self.out / group
        name = item["img"].name
        shutil.copy2(item["img"], base / "images" / name)
        mask_name = None
        if item["mask"] is not None:
            mask_name = item["mask"].name
            shutil.copy2(item["mask"], base / "masks" / mask_name)
        else:
            log.warning("%s has no mask file; only the image was copied", name)
        self.state[name] = {"action": action, "mask": mask_name,
                            "time": datetime.now().isoformat(timespec="seconds")}
        self._save_state()
        self.write_lists()
        return base

    def undo(self, item):
        """Remove this image/mask from whichever group it was copied to."""
        name = item["img"].name
        mask_name = item["mask"].name if item["mask"] is not None else None
        recorded = self.state.get(name, {}).get("mask")
        for g in GROUPS:
            f = self.out / g / "images" / name
            if f.exists():
                f.unlink()
            for mn in {mask_name, recorded} - {None}:
                f = self.out / g / "masks" / mn
                if f.exists():
                    f.unlink()
        self.state.pop(name, None)
        self._save_state()
        self.write_lists()

    def write_lists(self):
        header = ["image", "action", "time"]
        rows = {g: [] for g in GROUPS}
        for name, st in sorted(self.state.items()):
            g, label = ACTIONS[st["action"]]
            rows[g].append([name, label, st["time"]])
        for g in GROUPS:
            with open(self.meta / f"{g}_list.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows[g])
            (self.meta / f"{g}_list.txt").write_text("".join(r[0] + "\n" for r in rows[g]))
        with open(self.meta / "all_decisions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header + ["group"])
            for g in GROUPS:
                for r in rows[g]:
                    w.writerow(r + [g])


# ----------------------------------------------------------------------------
# Interactive reviewer
# ----------------------------------------------------------------------------
class Reviewer:
    def __init__(self, queue, items, store):
        self.queue, self.items, self.store = queue, items, store
        self.idx = next((i for i, n in enumerate(queue) if n not in store.state), len(queue))
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []  # disable default matplotlib shortcuts
        self.fig, self.axes = plt.subplots(1, 3, figsize=(15, 6.5))
        self.fig.canvas.manager.set_window_title("Small / Big target segregation")
        self.title = self.fig.suptitle("", fontsize=11)
        self.fig.text(0.5, 0.02,
                      "S = Small target    B = Big target    "
                      "<- (left arrow) = Undo previous    Q = Quit",
                      ha="center", fontsize=12, weight="bold")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        self.show()

    def load(self, item):
        raw = read_raw(item["img"])
        mask, _ = read_binary_mask(item["mask"], raw.shape[:2])
        return raw, mask

    def show(self):
        n = len(self.queue)
        if self.idx >= n:
            for ax in self.axes:
                ax.clear()
                ax.axis("off")
            self.axes[1].text(0.5, 0.5, "All images segregated!\n\nPress <- to undo the last one\nor Q to quit",
                              ha="center", va="center", fontsize=16, transform=self.axes[1].transAxes)
            self.title.set_text(f"Done: {n}/{n} reviewed")
            log.info("All %d images done. Press LEFT to undo or Q to quit.", n)
        else:
            name = self.queue[self.idx]
            item = self.items[name]
            raw, mask = self.load(item)
            draw_panels(self.axes, raw, mask, item)
            flag = f"   |   FLAGGED: {', '.join(item['flags'])}" if item["flags"] else ""
            self.title.set_text(f"[{self.idx + 1}/{n}]  {name}   {raw.shape[1]}x{raw.shape[0]}{flag}")
            log.info("Showing [%d/%d] %s  targets=%d area=%dpx%s", self.idx + 1, n, name,
                     item["n_targets"], item["area"], flag)
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        key = (event.key or "").lower()
        if key in ("q", "escape"):
            plt.close(self.fig)
            return
        if key == "left":
            if self.idx == 0:
                log.info("Already at the first image, nothing to undo.")
                return
            self.idx -= 1
            name = self.queue[self.idx]
            prev = self.store.state.get(name, {}).get("action", "none")
            self.store.undo(self.items[name])
            log.info("UNDO %s (was '%s'); files removed from output folders", name, prev)
            self.show()
            return
        if key in ("s", "b") and self.idx < len(self.queue):
            action = key.upper()
            name = self.queue[self.idx]
            item = self.items[name]
            try:
                base = self.store.save(item, action)
            except Exception as e:  # stay on the same image
                log.error("Failed to save %s: %s", name, e)
                return
            log.info("[%d/%d] %s -> %s copied to %s", self.idx + 1, len(self.queue), name,
                     ACTIONS[action][1].upper(), base)
            self.idx += 1
            self.show()

    def on_close(self, _):
        done = sum(1 for n in self.queue if n in self.store.state)
        log.info("Window closed. Done %d/%d. Re-run the script to resume.", done, len(self.queue))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", default="final_dataset",
                    help="folder containing the images/ and masks/ subfolders")
    ap.add_argument("--images-dir", default="images")
    ap.add_argument("--masks-dir", default="masks")
    ap.add_argument("--out", default=None,
                    help="where small_targets/ and big_targets/ are created "
                         "(default: parent directory of --dataset, i.e. adjacent to it)")
    ap.add_argument("--order", choices=["name", "targets", "area"], default="name",
                    help="review order: by filename, by number of targets, or by total mask area (ascending)")
    args = ap.parse_args()

    ds = Path(args.dataset).resolve()
    out = Path(args.out).resolve() if args.out else ds.parent
    (out / META_DIR).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / META_DIR / "segregation.log", encoding="utf-8")])

    img_idx = build_index(ds / args.images_dir)
    mask_idx = build_index(ds / args.masks_dir)
    log.info("Dataset: %s", ds)
    log.info("Output : %s  (small_targets/, big_targets/)", out)
    log.info("Found %d images, %d masks", len(img_idx), len(mask_idx))

    store = Store(out)
    items = {}
    for stem, img_path in img_idx.items():
        mask_path = mask_idx.get(stem)
        flags = []
        try:
            raw = read_raw(img_path)
            mask, bad = read_binary_mask(mask_path, raw.shape[:2])
        except Exception as e:
            log.error("Skipping %s: %s", img_path.name, e)
            continue
        if mask_path is None:
            flags.append("mask missing")
        if bad:
            flags.append("shape mismatch")
        n_t, area, pct = mask_stats(mask)
        if mask_path is not None and n_t == 0:
            flags.append("empty mask")
        items[img_path.name] = {"img": img_path, "mask": mask_path, "n_targets": n_t,
                                "area": area, "pct": pct, "flags": flags}

    queue = list(items)
    if args.order == "targets":
        queue.sort(key=lambda n: (items[n]["n_targets"], n))
    elif args.order == "area":
        queue.sort(key=lambda n: (items[n]["area"], n))
    done = sum(1 for n in queue if n in store.state)
    log.info("Total: %d | already done: %d | remaining: %d", len(queue), done, len(queue) - done)

    if not queue:
        log.info("Nothing to do.")
        return
    # IMPORTANT: keep a strong reference. Matplotlib only holds WEAK references to
    # bound-method callbacks, so if the Reviewer object is garbage-collected the
    # key handler silently stops working.
    reviewer = Reviewer(queue, items, store)
    plt.show()
    del reviewer
    log.info("Finished. Decisions: %s", out / META_DIR / "all_decisions.csv")


if __name__ == "__main__":
    main()
    
