"""Zero-shot lesion detection on NIfTI scans with a trained detector.

    python infer.py scan.nii.gz [scan2.nii.gz ...] --out_dir maps
    python infer.py /path/to/dataset --out_dir maps            # every .nii, .nii.gz and .mgz in the folder
    python infer.py /path/to/healthy_controls --out_dir ref --calibrate 1.0   # site threshold: flags 1 % of healthy brain

Writes, next to each scan's stem under --out_dir:
    <stem>_seg.nii.gz     healthy anatomy (uint8; the label ids shown as idN in lut/pathology_compact.lut, not FreeSurfer ids)
    <stem>_dev.nii.gz     signed deviation map in (-1, 1) (float32), as the network outputs it
    <stem>_devmf.nii.gz   the same map after --postproc (default: 4 mm median filter), the map every reported number is read from
    <stem>_lesion.nii.gz  |filtered deviation| > --threshold inside the brain (uint8)

Defaults: 4 mm median filter (millimetres, so K / voxel size per axis), cutoff 0.2, and mirror averaging: the deviation map is averaged
over the scan and its left-right mirror image, which lowers healthy false positives at equal or better lesion Dice (--no-mirror for one pass).
Healthy brain flagged at these defaults differs by sequence; --calibrate picks the cutoff that flags a chosen
percentage of brain on your own healthy scans, which needs no lesion labels.

Any contrast, orientation and voxel size is accepted: the scan is reoriented to RAS, cropped to the head, scaled to its
[1st, 99th] percentile window, resampled to 1 mm, run through the network (one pass, two with mirror averaging) and written back on the
native grid.
BatchNorm layers use the statistics of the scan being inferred, the readout the reported model is evaluated with.
Pass --brain_mask (a SynthStrip mask, say) on skull-stripped scans so no label is emitted into the stripped void: one mask per
scan, or a folder holding a mask with the same file name as each scan.
"""
import argparse, glob, os, sys
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_datasets import (LABEL_LIST_SEGMENTATION, bn_batch_mode, cerebral_mask, from_ras, head_bbox,
                              normalize_like_training, to_ras)
from networks import model_from_state
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scoring"))
from dice_by_mask import apply_postproc

EXTS = (".nii.gz", ".nii", ".mgz")
DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "pathodraw_detector_s1_500k_ema.pth")


def mirror_merge(outputs, outputs_m, in_shape):
    """Test-time mirror averaging (--mirror): average each output map after the
    network has also seen the left-right mirrored scan. The mirrored outputs are
    cropped to the unpadded shape and flipped back along the RAS left-right axis
    (dim 2) before averaging, so a lesion stays on its own side. Only the
    regression/probability maps are averaged; the segmentation logits keep the
    original pass, because their left and right label channels would also have
    to be swapped and the detector does not read them."""
    def crop(t):
        return t[:, :, :in_shape[0], :in_shape[1], :in_shape[2]]
    if not isinstance(outputs, (tuple, list)):
        return outputs
    merged = [crop(outputs[0])]
    for a, b in zip(outputs[1:], outputs_m[1:]):
        if torch.is_tensor(a) and a.dim() == 5:
            merged.append(0.5 * (crop(a).float() + torch.flip(crop(b).float(), dims=[2])))
        else:
            merged.append(a)
    return type(outputs)(merged)


def normalize(x):
    """normalize_like_training (clip to the [1st, 99th] percentile of the foreground, rescale to [0, 1]). torch.quantile refuses
    more than 2^24 elements, so a larger foreground (a 512 x 512 x 250 clinical series) takes the same percentiles in numpy."""
    fg = x[x > 0]
    if fg.numel() <= 2 ** 24:
        return normalize_like_training(x)
    p_lo, p_hi = (torch.tensor(v, device=x.device, dtype=x.dtype) for v in np.percentile(fg.cpu().numpy(), [1, 99]))
    return ((x.clamp(min=0).clamp(min=p_lo, max=p_hi) - p_lo) / (p_hi - p_lo).clamp(min=1e-7)).clamp(0, 1)


def load_detector(ckpt_path, device, bn="batch"):
    ck = torch.load(ckpt_path, map_location=device)
    state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    n_out = state["final_conv.weight"].shape[0]
    if n_out == 58 and 57 not in LABEL_LIST_SEGMENTATION:
        LABEL_LIST_SEGMENTATION.extend([57, 58])
    model = model_from_state(state, device, out_channels=n_out).eval()
    if bn == "batch":
        bn_batch_mode(model)
    return model


def run_scan(model, path, device, target_mm=1.0, mirror=False):
    """Returns (seg, dev) on the scan's native grid: compact label indices and the signed deviation map.
    mirror: also run the left-right mirrored scan and average the deviation maps (segmentation from the original pass)."""
    nii = nib.load(path)
    if len(nii.shape) > 3:
        if int(np.prod(nii.shape[3:])) != 1:
            raise ValueError(f"{nii.shape[3:]} volumes in one file; pass a single 3D volume")
        nii = nii.__class__(np.asarray(nii.dataobj).reshape(nii.shape[:3]), nii.affine, nii.header)
    img, inv_ornt = to_ras(nii)
    # voxel sizes in the reoriented (RAS) axis order: input axis j becomes output axis ornt[j], so a scan stored slice-first
    # (sagittal or coronal 2D series) is resampled along the right axes
    ornt = nib.orientations.io_orientation(nii.affine)[:, 0].astype(int)
    zooms = np.empty(3, dtype=np.float32); zooms[ornt] = np.array(nii.header.get_zooms()[:3], dtype=np.float32)
    bbox = head_bbox(img)
    x = torch.from_numpy(img[bbox]).to(device)[None, None]
    x = normalize(x)
    crop_shape = tuple(x.shape[2:])
    resample = bool(np.any(np.abs(zooms - target_mm) > 0.05 * target_mm))
    if resample:
        size = np.maximum(np.round(np.array(crop_shape) * zooms / target_mm), 1).astype(int)
        x = F.interpolate(x, size=tuple(size), mode="trilinear", align_corners=False)
    shape = x.shape[2:]
    pads = [(32 - s % 32) % 32 for s in shape]
    x0, x = x, F.pad(x, (0, pads[2], 0, pads[1], 0, pads[0]))
    with torch.no_grad(), torch.amp.autocast(device.type):
        out = model(x)
        if mirror:   # flip the unpadded volume, pad it the same way, merge after cropping
            out = mirror_merge(out, model(F.pad(torch.flip(x0, dims=[2]), (0, pads[2], 0, pads[1], 0, pads[0]))), shape)
    logits, dev = out[0], out[1]
    logits = logits[:, :, :shape[0], :shape[1], :shape[2]].float()
    dev = dev[:, :, :shape[0], :shape[1], :shape[2]].float()
    if resample:
        logits = F.interpolate(logits, size=crop_shape, mode="trilinear", align_corners=False)
        dev = F.interpolate(dev, size=crop_shape, mode="trilinear", align_corners=False)
    seg_crop = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.int32)
    dev_crop = dev[0, 0].cpu().numpy()
    seg = np.zeros(img.shape, dtype=np.int32); seg[bbox] = seg_crop
    dev_full = np.zeros(img.shape, dtype=np.float32); dev_full[bbox] = dev_crop
    return nii, img, inv_ornt, seg, dev_full


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scans", nargs="+", help="NIfTI scans or glob patterns")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--threshold", type=float, default=0.2, help="|filtered deviation| above this is written to the _lesion map (default 0.2, the reported operating point)")
    p.add_argument("--postproc", default="median:4", help="filter applied to the deviation map before thresholding: median:K (K in mm) or none (default median:4)")
    p.add_argument("--calibrate", type=float, default=None, metavar="PCT",
                   help="treat the scans as healthy references: print and save (calibration.json) the cutoff that flags PCT %% of their brain on average")
    p.add_argument("--brain_mask", nargs="+", default=None, metavar="NIFTI",
                   help="one mask per scan, on the scan's grid; outputs are zero outside it")
    p.add_argument("--zero_is_outside", action="store_true",
                   help="skull-stripped scans: no labels where the image is exactly 0, so the lesion mask stays inside the brain; "
                        "the deviation map is left as computed (the convention behind the reported ATLAS and BraTS numbers)")
    p.add_argument("--bn", default="batch", choices=("batch", "running"),
                   help="BatchNorm statistics: of the scan being inferred (reported) or the stored running averages")
    p.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True,
                   help="average the deviation map over the scan and its left-right mirror image (default; twice the inference time). "
                        "--no-mirror reproduces the single-pass maps. A --calibrate cutoff applies only to maps made with the same setting")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = load_detector(args.checkpoint, device, args.bn)
    fs_ids = np.array(LABEL_LIST_SEGMENTATION, dtype=np.uint8)
    os.makedirs(args.out_dir, exist_ok=True)

    def expand(items):
        out = []
        for s in items:
            if os.path.isdir(s):
                out += sorted(os.path.join(s, f) for f in os.listdir(s) if f.endswith(EXTS))
            else:
                out += sorted(glob.glob(s)) or [s]
        return out

    paths = expand(args.scans)
    if not paths:
        sys.exit("no scans found")
    if args.brain_mask and len(args.brain_mask) == 1 and os.path.isdir(args.brain_mask[0]):
        masks = [os.path.join(args.brain_mask[0], os.path.basename(p)) for p in paths]
    else:
        masks = expand(args.brain_mask) if args.brain_mask else [None] * len(paths)
    if len(masks) != len(paths):
        sys.exit(f"{len(paths)} scans but {len(masks)} brain masks")
    spec = "" if args.postproc in ("", "none") else args.postproc
    bins = np.arange(0.0, 1.5001, 0.005); hists, n_brain = [], []
    def base(pth):
        b = os.path.basename(pth)
        for ext in EXTS:
            if b.endswith(ext):
                return b[: -len(ext)]
        return b

    # output names: the file name, prefixed with parent folder names where inputs share one (sub-01/FLAIR.nii.gz -> sub-01_FLAIR)
    stems, depth = [base(q) for q in paths], 0
    while len(set(stems)) < len(stems) and depth < 8:
        depth += 1
        dup = {x for x in stems if stems.count(x) > 1}
        stems = ["_".join(os.path.normpath(q).split(os.sep)[-1 - depth:-1] + [base(q)]) if st in dup else st for q, st in zip(paths, stems)]
    failed = []
    for path, mask_path, stem in zip(paths, masks, stems):
        out = os.path.join(args.out_dir, stem)
        if os.path.exists(out + "_dev.nii.gz") and not args.overwrite:
            print(f"{stem}: exists, skipped"); continue
        try:
            nii, img, inv_ornt, seg, dev = run_scan(model, path, device, mirror=args.mirror)
            if args.zero_is_outside:
                seg[img == 0] = 0   # labels only; the deviation values stay, so the median filter sees what the reported pipeline saw
            if mask_path:
                if not os.path.exists(mask_path):
                    raise FileNotFoundError(f"brain mask {mask_path} not found")
                void = to_ras(nib.load(mask_path))[0] <= 0
                if void.shape != seg.shape:
                    raise ValueError(f"brain mask shape {void.shape} differs from the scan's {seg.shape}")
                seg[void] = 0; dev[void] = 0
            # filter on the scan's own grid and orientation, with its voxel sizes, as the reported numbers were computed
            seg_n, dev_n = from_ras(seg, inv_ornt), from_ras(dev, inv_ornt)
            devmf = apply_postproc(dev_n, spec, nii.header.get_zooms()) if spec else dev_n
            brain = cerebral_mask(seg_n)
            lesion = (np.abs(devmf) > args.threshold) & brain
            if args.calibrate is not None:
                hists.append(np.histogram(np.abs(devmf[brain]), bins=bins)[0]); n_brain.append(int(brain.sum()))
            hdr = nib.Nifti1Header(); hdr.set_qform(nii.affine, 1); hdr.set_sform(nii.affine, 1)
            outs = [(fs_ids[seg_n], np.uint8, "_seg"), (dev_n, np.float32, "_dev"), (lesion.astype(np.uint8), np.uint8, "_lesion")]
            if spec:
                outs.insert(2, (devmf, np.float32, "_devmf"))
            for arr, dtype, suffix in outs:
                h = hdr.copy(); h.set_data_dtype(dtype)
                nib.save(nib.Nifti1Image(arr.astype(dtype), nii.affine, h), out + suffix + ".nii.gz")
            print(f"{stem}: lesion {int(lesion.sum())} voxels ({100 * lesion.sum() / max(int(brain.sum()), 1):.2f} % of brain), |filtered deviation| max {np.abs(devmf).max():.3f}")
        except Exception as e:
            failed.append(stem); print(f"{stem}: FAILED ({type(e).__name__}: {e})")
    if args.calibrate is not None and hists:
        above = np.cumsum(np.array(hists)[:, ::-1], axis=1)[:, ::-1]          # voxels >= each lower bin edge, per scan
        rate = np.mean(100.0 * above / np.array(n_brain)[:, None], axis=0)
        ok = np.nonzero(rate <= args.calibrate)[0]
        cut = float(bins[ok[0]]) if len(ok) else float(bins[-2])
        info = dict(target_pct=args.calibrate, threshold=cut, achieved_pct=float(rate[ok[0]]) if len(ok) else float(rate[-1]),
                    n_scans=len(hists), postproc=spec or "none", mirror=bool(args.mirror), checkpoint=os.path.basename(args.checkpoint))
        import json; json.dump(info, open(os.path.join(args.out_dir, "calibration.json"), "w"), indent=1)
        print(f"calibration on {len(hists)} healthy scans: --threshold {cut:.3f} flags {info['achieved_pct']:.2f} % of brain (target {args.calibrate} %)")
    if failed:
        sys.exit(f"{len(failed)} of {len(paths)} scans failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
