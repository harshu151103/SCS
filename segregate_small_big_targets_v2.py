#!/usr/bin/env python3
"""
Segregate a dataset into SMALL-target and BIG-target subsets by manual review.

Every image is reviewed manually (no automatic decision).
Matplotlib window, no terminal input:
    S          = small target  -> small_targets/images + small_targets/masks
    B          = big target    -> big_targets/images   + big_targets/masks
    RIGHT ARROW = skip the current image (nothing is copied) and move on
    LEFT ARROW  = go back to the previous decided image (small / big / skipped),
                  delete its copied files from the folder it was saved to and
                  let you decide again
    Q / Esc     = quit (progress is saved, re-run to resume)

Resume: just re-run the script. Already sorted images (found in small_targets/
and big_targets/) and skipped images (recorded in segregation_meta/state.json)
are not shown again. The output folders themselves are the source of truth, so
resume works even if state.json is missing. Skipped images are not revisited
unless you run with --only-skipped.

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
    python segregate_small_big_targets.py --dataset final_dataset --only-skipped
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
SKIP = "K"  # state code for a skipped image (nothing copied)
GROUP_ACTION = {"small_targets": "S", "big_targets": "B"}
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
        self.state = self._load_state()

    # ---- persistence -------------------------------------------------------
    def _load_state(self):
        if not self.state_file.exists():
            log.info("No state file at %s (will rebuild progress from output folders)", self.state_file)
            return {}
        try:
            state = json.loads(self.state_file.read_text())
            if not isinstance(state, dict):
                raise ValueError("state is not a dict")
            log.info("Loaded state file %s (%d entries)", self.state_file, len(state))
            return state
        except Exception as e:
            backup = self.state_file.with_suffix(".corrupt.json")
            shutil.copy2(self.state_file, backup)
            log.warning("State file unreadable (%s). Backed up to %s; rebuilding from output folders.", e, backup)
            return {}

    def _save_state(self):
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.state_file)

    @staticmethod
    def _now():
        return datetime.now().isoformat(timespec="seconds")

    # ---- resume: reconcile saved state with what is really on disk ----------
    def reconcile(self, names):
        """The output folders are the source of truth for S / B decisions:
          * image present in small_targets/ or big_targets/  -> counted as done
          * state says S/B but the image is not in that folder -> forgotten (shown again)
          * skipped images (K) live only in state.json
        This makes resume work even if state.json is missing, stale or from another run."""
        on_disk = {g: {p.name for p in (self.out / g / "images").iterdir() if p.is_file()} for g in GROUPS}
        recovered = dropped = 0
        for name in names:
            where = [g for g in GROUPS if name in on_disk[g]]
            if len(where) > 1:
                log.warning("%s exists in BOTH small_targets and big_targets; please fix manually", name)
            st = self.state.get(name)
            if st and st.get("action") in ("S", "B"):
                want = ACTIONS[st["action"]][0]
                if want in where:
                    continue
                if where:  # moved by hand -> trust disk
                    st["action"] = GROUP_ACTION[where[0]]
                    recovered += 1
                else:      # files gone -> not done any more
                    del self.state[name]
                    dropped += 1
            elif st and st.get("action") == SKIP:
                if where:  # has since been sorted -> trust disk
                    self.state[name] = {"action": GROUP_ACTION[where[0]], "mask": None, "time": self._now()}
                    recovered += 1
            elif where:    # no record but already copied -> recover
                self.state[name] = {"action": GROUP_ACTION[where[0]], "mask": None, "time": self._now()}
                recovered += 1
        if recovered or dropped:
            log.info("Resume: recovered %d decision(s) from output folders, forgot %d whose files are missing",
                     recovered, dropped)
        self._save_state()
        self.write_lists()

    # ---- operations --------------------------------------------------------
    def _remove_files(self, item):
        name = item["img"].name
        mask_names = {item["mask"].name} if item["mask"] is not None else set()
        recorded = self.state.get(name, {}).get("mask")
        if recorded:
            mask_names.add(recorded)
        for g in GROUPS:
            f = self.out / g / "images" / name
            if f.exists():
                f.unlink()
            for mn in mask_names:
                f = self.out / g / "masks" / mn
                if f.exists():
                    f.unlink()

    def save(self, item, action):
        """Copy image + its original mask file into <group>/images and <group>/masks."""
        group, _ = ACTIONS[action]
        base = self.out / group
        name = item["img"].name
        self._remove_files(item)  # never leave stale copies in the other group
        shutil.copy2(item["img"], base / "images" / name)
        mask_name = None
        if item["mask"] is not None:
            mask_name = item["mask"].name
            shutil.copy2(item["mask"], base / "masks" / mask_name)
        else:
            log.warning("%s has no mask file; only the image was copied", name)
        self.state[name] = {"action": action, "mask": mask_name, "time": self._now()}
        self._save_state()
        self.write_lists()
        return base

    def skip(self, item):
        """Mark as skipped: nothing is copied, only recorded in state.json."""
        name = item["img"].name
        self._remove_files(item)
        self.state[name] = {"action": SKIP, "mask": None, "time": self._now()}
        self._save_state()
        self.write_lists()

    def undo(self, item):
        """Forget the decision for this image (small / big / skipped) and delete its copies."""
        name = item["img"].name
        self._remove_files(item)
        self.state.pop(name, None)
        self._save_state()
        self.write_lists()

    def clear_skips(self, names):
        for n in names:
            if self.state.get(n, {}).get("action") == SKIP:
                del self.state[n]
        self._save_state()
        self.write_lists()

    def n_skipped(self, names):
        return sum(1 for n in names if self.state.get(n, {}).get("action") == SKIP)

    def write_lists(self):
        header = ["image", "action", "time"]
        rows = {g: [] for g in GROUPS}
        skipped = []
        for name, st in sorted(self.state.items()):
            if st["action"] == SKIP:
                skipped.append([name, "skipped", st["time"]])
            else:
                g, label = ACTIONS[st["action"]]
                rows[g].append([name, label, st["time"]])
        for g in GROUPS:
            with open(self.meta / f"{g}_list.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows[g])
            (self.meta / f"{g}_list.txt").write_text("".join(r[0] + "\n" for r in rows[g]))
        with open(self.meta / "skipped_list.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(skipped)
        (self.meta / "skipped_list.txt").write_text("".join(r[0] + "\n" for r in skipped))
        with open(self.meta / "all_decisions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header + ["group"])
            for g in GROUPS:
                for r in rows[g]:
                    w.writerow(r + [g])
            for r in skipped:
                w.writerow(r + ["skipped"])


# ----------------------------------------------------------------------------
# Interactive reviewer
# ----------------------------------------------------------------------------
class Reviewer:
    def __init__(self, queue, items, store):
        self.queue, self.items, self.store = queue, items, store
        self.idx = self.next_undecided(0)
        for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[k] = []  # disable default matplotlib shortcuts (left/right etc.)
        self.fig, self.axes = plt.subplots(1, 3, figsize=(15, 6.5))
        self.fig.canvas.manager.set_window_title("Small / Big target segregation")
        self.title = self.fig.suptitle("", fontsize=11)
        self.fig.text(0.5, 0.02,
                      "S = Small target    B = Big target    "
                      "Right arrow = Skip    Left arrow = Undo previous    Q = Quit",
                      ha="center", fontsize=12, weight="bold")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        if self.idx > 0:
            log.info("Resuming at image %d/%d (%s)", min(self.idx + 1, len(queue)), len(queue),
                     queue[self.idx] if self.idx < len(queue) else "end")
        self.show()

    # ---- navigation helpers --------------------------------------------------
    def decided(self, i):
        return self.queue[i] in self.store.state

    def next_undecided(self, start):
        """First index >= start that has no decision yet (len(queue) if none)."""
        i = start
        while i < len(self.queue) and self.decided(i):
            i += 1
        return i

    def prev_decided(self, start):
        """Closest index <= start that has a decision (small / big / skipped), or -1."""
        i = start
        while i >= 0 and not self.decided(i):
            i -= 1
        return i

    def counts(self):
        done = sum(1 for n in self.queue if n in self.store.state)
        return done, self.store.n_skipped(self.queue)

    def load(self, item):
        raw = read_raw(item["img"])
        mask, _ = read_binary_mask(item["mask"], raw.shape[:2])
        return raw, mask

    # ---- drawing -------------------------------------------------------------
    def show(self):
        n = len(self.queue)
        done, skipped = self.counts()
        if self.idx >= n:
            for ax in self.axes:
                ax.clear()
                ax.axis("off")
            msg = "All images reviewed!\n\nLeft arrow = undo the last one\nQ = quit"
            if skipped:
                msg += f"\n\n{skipped} image(s) were skipped.\nRe-run with --only-skipped to review them."
            self.axes[1].text(0.5, 0.5, msg, ha="center", va="center", fontsize=16,
                              transform=self.axes[1].transAxes)
            self.title.set_text(f"Done: {done}/{n} reviewed  |  skipped: {skipped}")
            log.info("All %d images reviewed (%d skipped). Left = undo, Q = quit.", n, skipped)
        else:
            name = self.queue[self.idx]
            item = self.items[name]
            raw, mask = self.load(item)
            draw_panels(self.axes, raw, mask, item)
            flag = f"   |   FLAGGED: {', '.join(item['flags'])}" if item["flags"] else ""
            self.title.set_text(f"[{self.idx + 1}/{n}]  {name}   {raw.shape[1]}x{raw.shape[0]}"
                                f"   |   done {done}, skipped {skipped}{flag}")
            log.info("Showing [%d/%d] %s  targets=%d area=%dpx%s", self.idx + 1, n, name,
                     item["n_targets"], item["area"], flag)
        self.fig.canvas.draw_idle()

    # ---- keys ----------------------------------------------------------------
    def on_key(self, event):
        key = (event.key or "").lower()
        if key in ("q", "escape"):
            plt.close(self.fig)
            return
        try:
            if key == "left":
                self.undo_previous()
            elif key == "right":
                self.skip_current()
            elif key in ("s", "b"):
                self.classify_current(key.upper())
        except Exception as e:  # never let a handler crash silently; stay where we are
            log.exception("Error while handling key '%s': %s", key, e)

    def undo_previous(self):
        j = self.prev_decided(self.idx - 1)
        if j < 0:
            log.info("Nothing to undo (no earlier decision).")
            return
        self.idx = j
        name = self.queue[j]
        prev = self.store.state.get(name, {}).get("action", "none")
        label = "skipped" if prev == SKIP else ACTIONS.get(prev, ("", prev))[1]
        self.store.undo(self.items[name])
        log.info("UNDO %s (was '%s'); copies removed, decide again", name, label)
        self.show()

    def skip_current(self):
        if self.idx >= len(self.queue):
            return
        name = self.queue[self.idx]
        self.store.skip(self.items[name])
        log.info("[%d/%d] %s -> SKIPPED", self.idx + 1, len(self.queue), name)
        self.idx = self.next_undecided(self.idx + 1)
        self.show()

    def classify_current(self, action):
        if self.idx >= len(self.queue):
            return
        name = self.queue[self.idx]
        try:
            base = self.store.save(self.items[name], action)
        except Exception as e:  # stay on the same image
            log.error("Failed to save %s: %s", name, e)
            return
        log.info("[%d/%d] %s -> %s copied to %s", self.idx + 1, len(self.queue), name,
                 ACTIONS[action][1].upper(), base)
        self.idx = self.next_undecided(self.idx + 1)
        self.show()

    def on_close(self, _):
        done, skipped = self.counts()
        log.info("Window closed. Done %d/%d (skipped %d). Re-run the script to resume.",
                 done, len(self.queue), skipped)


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
    ap.add_argument("--only-skipped", action="store_true",
                    help="review only the images you skipped earlier (they become undecided again)")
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
    store.reconcile(queue)  # resume: merge state.json with what is already in the output folders

    if args.only_skipped:
        queue = [n for n in queue if store.state.get(n, {}).get("action") == SKIP]
        if not queue:
            log.info("No skipped images to review.")
            return
        store.clear_skips(queue)  # they are undecided again; skipping again re-marks them
        log.info("--only-skipped: reviewing %d skipped image(s)", len(queue))

    done = sum(1 for n in queue if n in store.state)
    log.info("Total: %d | already done/skipped: %d | remaining: %d", len(queue), done, len(queue) - done)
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
  
