"""CT: resampling, HU windowing, TotalSegmentator region, 64^3 sub-volumes with anatomical site, frozen 3D encoder.

Pre-treatment contrast-enhanced abdomen-pelvis CT is resampled to 2 mm isotropic voxels (B-spline), clipped to
[-160, 240] HU and scaled to [0, 1]. The abdomino-pelvic cavity is the union of the organ labels dilated by 10 mm,
cropped between the diaphragm and the pelvic floor. Sub-volumes of 64^3 voxels (12.8 cm) are kept if at least 30 %
of their voxels lie inside the region. No manual contours are required.
"""
import os
import subprocess

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage as ndi


def read_ct(path):
    """DICOM series directory or a single image file; reoriented so that array z increases toward superior."""
    if os.path.isdir(path):
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(path))
        img = reader.Execute()
    else:
        img = sitk.ReadImage(path)
    return sitk.DICOMOrient(img, "LPS")


def resample_iso(img, spacing_mm):
    old_sp, old_sz = np.array(img.GetSpacing()), np.array(img.GetSize())
    new_sz = np.maximum(np.round(old_sz * old_sp / spacing_mm).astype(int), 1)
    rs = sitk.ResampleImageFilter()
    rs.SetOutputSpacing([spacing_mm] * 3)
    rs.SetSize([int(s) for s in new_sz])
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetOutputDirection(img.GetDirection())
    rs.SetInterpolator(sitk.sitkBSpline)
    rs.SetDefaultPixelValue(-1024)
    return rs.Execute(img)


def window(arr, lo, hi):
    return ((np.clip(arr, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def run_totalsegmentator(image_path, out_path, task="total"):
    """Multi-label segmentation with TotalSegmentator (command line)."""
    subprocess.run(["TotalSegmentator", "-i", image_path, "-o", out_path, "--ml", "--task", task], check=True)
    return out_path


def label_names(task="total"):
    from totalsegmentator.map_to_binary import class_map
    return class_map[task]                                    # {label id: organ name}


def region_and_sites(labels, names, cfg, spacing_mm):
    """Abdomino-pelvic region mask and the anatomical site of every voxel's nearest organ label."""
    c = cfg.ct
    ids_of = lambda lst: [i for i, n in names.items() if n in lst]
    organs = labels > 0
    dil = int(round(c.region_dilation_mm / spacing_mm))
    region = ndi.binary_dilation(organs, iterations=dil)
    up = np.isin(labels, ids_of(c.upper_bound_labels))
    lo = np.isin(labels, ids_of(c.lower_bound_labels))
    if up.any() and lo.any():                                   # z index increases toward superior
        z_hi, z_lo = np.where(up.any((1, 2)))[0].max(), np.where(lo.any((1, 2)))[0].min()
        region[:z_lo] = False
        region[z_hi + 1:] = False
    label_to_site = np.full(max(names) + 1, c.site_names.index("mesentery_other"), dtype=np.int64)
    for s_idx, s in enumerate(c.site_names):
        for lid in ids_of(c.site_label_map.get(s, [])):
            label_to_site[lid] = s_idx
    return region, label_to_site


def extract_subvolumes(arr, region, labels, label_to_site, cfg):
    """Non-overlapping 64^3 sub-volumes with >= 30 % of voxels inside the region."""
    n = cfg.ct.subvolume
    pad = [(0, (-s) % n) for s in arr.shape]
    arr_p, reg_p, lab_p = (np.pad(a, pad) for a in (arr, region, labels))
    # nearest organ label of any voxel (for the sub-volume centers)
    _, idx = ndi.distance_transform_edt(lab_p == 0, return_indices=True)
    subs, sites, centers = [], [], []
    for z in range(0, arr_p.shape[0], n):
        for y in range(0, arr_p.shape[1], n):
            for x in range(0, arr_p.shape[2], n):
                if reg_p[z:z + n, y:y + n, x:x + n].mean() < cfg.ct.min_inside_fraction:
                    continue
                c = (z + n // 2, y + n // 2, x + n // 2)
                nearest = lab_p[idx[0][c], idx[1][c], idx[2][c]]
                subs.append(arr_p[z:z + n, y:y + n, x:x + n])
                sites.append(label_to_site[nearest])
                centers.append(c)
    if not subs:
        return None, None, None
    return np.stack(subs), np.array(sites), np.array(centers)


def load_encoder(cfg, device):
    """3D ResNet-50 pre-trained with contrastive learning on CT lesions (Pai et al.); kept frozen."""
    from monai.networks.nets import resnet50
    net = resnet50(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=1, feed_forward=False)
    sd = torch.load(cfg.ct.encoder_weights, map_location="cpu")
    sd = sd.get("state_dict", sd)
    net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    for p in net.parameters():
        p.requires_grad = False
    return net.eval().to(device)


@torch.no_grad()
def encode(net, subs, device, batch_size=16):
    out = []
    for s in range(0, len(subs), batch_size):
        x = torch.from_numpy(subs[s:s + batch_size]).unsqueeze(1).to(device)
        out.append(net(x).flatten(1).float().cpu())
    return torch.cat(out)


def process_patient(patient_id, ct_path, cfg, net, device, out_dir, work_dir):
    out = os.path.join(out_dir, f"{patient_id}.pt")
    if os.path.exists(out):
        return out
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    img = resample_iso(read_ct(ct_path), cfg.ct.spacing_mm)
    hu_path = os.path.join(work_dir, f"{patient_id}_hu.nii.gz")
    sitk.WriteImage(img, hu_path)
    seg_path = run_totalsegmentator(hu_path, os.path.join(work_dir, f"{patient_id}_seg.nii.gz"),
                                    cfg.ct.totalsegmentator_task)
    labels = sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.ReadImage(seg_path), "LPS")).astype(np.int32)
    hu = sitk.GetArrayFromImage(img)
    names = label_names(cfg.ct.totalsegmentator_task)
    region, l2s = region_and_sites(labels, names, cfg, cfg.ct.spacing_mm)
    # region mask and HU image are kept for the radiomics ablation
    m = sitk.GetImageFromArray(region.astype(np.uint8))
    m.CopyInformation(img)
    sitk.WriteImage(m, os.path.join(work_dir, f"{patient_id}_region.nii.gz"))
    subs, sites, centers = extract_subvolumes(window(hu, cfg.ct.hu_min, cfg.ct.hu_max), region, labels, l2s, cfg)
    if subs is None:
        return None
    emb = encode(net, subs, device)
    torch.save({"emb": emb.half(), "site": torch.from_numpy(sites), "center": torch.from_numpy(centers)}, out)
    return out
