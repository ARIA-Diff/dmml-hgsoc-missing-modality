"""Whole-slide images: CLAM-style tissue segmentation, 256x256 tiles at 20x (0.5 um/px), UNI features (1,024-d).

Tiles with less than 50 % tissue are discarded; tiles are resized to 224x224 for UNI. No stain normalization.
Frozen sections and FFPE slides are processed identically.
"""
import os

import cv2
import numpy as np
import torch
from PIL import Image


def segment_tissue(slide, cfg):
    """Tissue mask as in CLAM: saturation channel, median blur, Otsu threshold, morphological closing."""
    lvl = slide.get_best_level_for_downsample(cfg.wsi.seg_level_downsample)
    ds = slide.level_downsamples[lvl]
    img = np.array(slide.read_region((0, 0), lvl, slide.level_dimensions[lvl]).convert("RGB"))
    sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[:, :, 1]
    sat = cv2.medianBlur(sat, cfg.wsi.median_blur)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    k = np.ones((cfg.wsi.closing_kernel, cfg.wsi.closing_kernel), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k) > 0
    return mask, ds


def tile_coordinates(slide, mask, mask_ds, cfg):
    """Non-overlapping tile origins (level-0 pixels) whose tissue fraction is at least 50 %."""
    mpp0 = float(slide.properties.get("openslide.mpp-x", 0.25))
    ds_t = cfg.wsi.target_mpp / mpp0                         # level-0 pixels per target pixel
    size0 = int(round(cfg.wsi.tile_size * ds_t))             # tile side in level-0 pixels
    W, H = slide.dimensions
    side_m = max(int(round(size0 / mask_ds)), 1)             # tile side in mask pixels
    coords = []
    for y in range(0, H - size0 + 1, size0):
        for x in range(0, W - size0 + 1, size0):
            mx, my = int(x / mask_ds), int(y / mask_ds)
            patch = mask[my:my + side_m, mx:mx + side_m]
            if patch.size and patch.mean() >= cfg.wsi.min_tissue_fraction:
                coords.append((x, y))
    return np.array(coords, dtype=np.int64), size0, ds_t


class TileDataset(torch.utils.data.Dataset):
    def __init__(self, slide_path, coords, size0, ds_t, cfg, transform):
        self.path, self.coords, self.size0, self.ds_t, self.cfg, self.tf = slide_path, coords, size0, ds_t, cfg, transform
        self.slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        import openslide
        if self.slide is None:
            self.slide = openslide.OpenSlide(self.path)
        lvl = self.slide.get_best_level_for_downsample(self.ds_t)
        lds = self.slide.level_downsamples[lvl]
        side = int(round(self.size0 / lds))
        x, y = self.coords[i]
        img = self.slide.read_region((int(x), int(y)), lvl, (side, side)).convert("RGB")
        ts = self.cfg.wsi.tile_size
        if img.size != (ts, ts):
            img = img.resize((ts, ts), Image.BILINEAR)
        return self.tf(img)                                  # resize to 224 and normalize inside the transform


def load_uni(cfg, device):
    import timm
    from torchvision import transforms
    model = timm.create_model(cfg.wsi.uni_hub_id, pretrained=True, init_values=1e-5, dynamic_img_size=True)
    model.eval().to(device)
    tf = transforms.Compose([
        transforms.Resize(cfg.wsi.resize_to),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return model, tf


@torch.no_grad()
def extract_slide(slide_path, slide_id, out_dir, cfg, model, tf, device, batch_size=128, num_workers=4):
    import openslide
    out = os.path.join(out_dir, f"{slide_id}.pt")
    if os.path.exists(out):
        return out
    slide = openslide.OpenSlide(slide_path)
    mask, mask_ds = segment_tissue(slide, cfg)
    coords, size0, ds_t = tile_coordinates(slide, mask, mask_ds, cfg)
    if len(coords) == 0:
        return None
    dl = torch.utils.data.DataLoader(TileDataset(slide_path, coords, size0, ds_t, cfg, tf),
                                     batch_size=batch_size, num_workers=num_workers)
    feats = []
    for x in dl:
        feats.append(model(x.to(device)).float().cpu())
    feats = torch.cat(feats).half()                          # [K, 1024]
    os.makedirs(out_dir, exist_ok=True)
    torch.save(feats, out)
    np.save(os.path.join(out_dir, f"{slide_id}_coords.npy"), coords)
    return out
