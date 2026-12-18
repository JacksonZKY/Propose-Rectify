import argparse
import csv
import json
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, CLIPImageProcessor

from model.PAR import PARForCausalLM
from model.llava import conversation as conversation_lib
from model.llava.constants import DEFAULT_IMAGE_TOKEN
from model.llava.mm_utils import tokenizer_image_token
from model.llava.model.language_model.llava_llama import LlavaConfig
from model.segment_anything.utils.transforms import ResizeLongestSide
from utils.utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN

PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
PIXEL_STD = torch.tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

_WARNED_MISSING_NPP = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standalone inference and evaluation for Propose-and-Rectify (PAR-7B)."
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="jacksonzky/PAR-7B",
        help="Hugging Face repo ID or local directory of the merged PAR checkpoint.",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Inference precision.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Target device.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Pixel-level binarization threshold.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Optional directory to save predicted masks, probability maps, and JSON results.",
    )

    # Input modes
    parser.add_argument("--image", type=str, default="", help="Path to a single input image.")
    parser.add_argument(
        "--noiseprint",
        type=str,
        default="",
        help="Path to the Noiseprint++ map for --image.",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="",
        help="Directory of images for batch inference.",
    )
    parser.add_argument(
        "--noiseprint_dir",
        type=str,
        default="",
        help="Directory of Noiseprint++ maps (<stem>_np++.png or <stem>.png).",
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default="",
        help="CSV file with columns: image_path,mask_path[,noiseprint_path].",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Compute detection and localization metrics when using --csv_path.",
    )
    return parser.parse_args()


def get_dtype(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.half
    return torch.float32


def load_par_model(model_path: str, dtype: torch.dtype, device: str):
    """Load the merged PAR-7B Hugging Face checkpoint without re-initializing modules."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token

    cls_token_idx = tokenizer.convert_tokens_to_ids("[CLS]")
    seg_token_idx = tokenizer.convert_tokens_to_ids("[SEG]")

    config = LlavaConfig.from_pretrained(model_path)
    model = PARForCausalLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        cls_token_idx=cls_token_idx,
        seg_token_idx=seg_token_idx,
    )
    model = model.to(device=device, dtype=dtype).eval()

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(device=device, dtype=dtype).eval()

    clip_processor = CLIPImageProcessor.from_pretrained(config.vision_tower)
    return model, tokenizer, clip_processor


def resolve_noiseprint_path(
    image_path: str,
    explicit_npp: Optional[str] = None,
    noiseprint_dir: str = "",
) -> Optional[str]:
    if explicit_npp and os.path.isfile(explicit_npp):
        return explicit_npp

    stem = os.path.splitext(os.path.basename(image_path))[0]
    if noiseprint_dir:
        for candidate in (f"{stem}_np++.png", f"{stem}.png"):
            p = os.path.join(noiseprint_dir, candidate)
            if os.path.isfile(p):
                return p

    if "Datasets/" in image_path:
        parts = image_path.split("Datasets/", 1)
        folder_path = os.path.join(parts[0], "Datasets/np++", parts[1])
        dir_name = os.path.dirname(folder_path)
        legacy_p = os.path.join(dir_name, f"{stem}_np++.png")
        if os.path.isfile(legacy_p):
            return legacy_p

    return None


def build_prompt_ids(tokenizer, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    conv = conversation_lib.conv_templates["llava_v1"].copy()
    conv.append_message(
        conv.roles[0],
        f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}\n"
        "Analyze the image thoroughly to determine whether it is authentic or tampered. "
        "Mask the most suspicious manipulated region.",
    )
    conv.append_message(
        conv.roles[1],
        "[CLS] The image appears tampered. The most likely tampered region is [SEG]",
    )
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, return_tensors="pt").unsqueeze(0).to(device)
    attention_masks = input_ids.ne(tokenizer.pad_token_id).to(device)
    return input_ids, attention_masks


def preprocess_sample(
    image_path: str,
    noiseprint_path: Optional[str],
    clip_processor: CLIPImageProcessor,
    transform1024: ResizeLongestSide,
    transform512: ResizeLongestSide,
    dtype: torch.dtype,
    device: str,
) -> Dict:
    global _WARNED_MISSING_NPP

    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")
    image_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = image_rgb.shape[:2]

    if noiseprint_path and os.path.isfile(noiseprint_path):
        npp = cv2.imread(noiseprint_path, cv2.IMREAD_GRAYSCALE)
        if npp is None:
            raise FileNotFoundError(f"Failed to read Noiseprint++ map: {noiseprint_path}")
    else:
        if not _WARNED_MISSING_NPP:
            print(
                "[Warning] Noiseprint++ map not provided/found; falling back to a zero map. "
                "For paper-grade results, extract Noiseprint++ with TruFor and pass --noiseprint / --noiseprint_dir."
            )
            _WARNED_MISSING_NPP = True
        npp = np.zeros((orig_h, orig_w), dtype=np.uint8)

    images_clip = (
        clip_processor.preprocess(image_rgb, return_tensors="pt")["pixel_values"]
        .to(device=device, dtype=dtype)
    )

    img_512 = torch.from_numpy(transform512.apply_image(image_rgb)).permute(2, 0, 1).contiguous().float()
    img_512 = F.pad(img_512, (0, 512 - img_512.shape[2], 0, 512 - img_512.shape[1])) / 255.0
    images_512 = img_512.unsqueeze(0).to(device=device, dtype=dtype)

    npp_512 = torch.from_numpy(transform512.apply_image(npp)).unsqueeze(0).contiguous().float()
    npp_512 = F.pad(npp_512, (0, 512 - npp_512.shape[2], 0, 512 - npp_512.shape[1])) / 255.0
    noiseprint_512 = npp_512.unsqueeze(0).to(device=device, dtype=dtype)

    img_1024_np = transform1024.apply_image(image_rgb)
    resize_hw = img_1024_np.shape[:2]
    img_1024 = (
        torch.from_numpy(img_1024_np).permute(2, 0, 1).contiguous().float() - PIXEL_MEAN
    ) / PIXEL_STD
    img_1024 = F.pad(img_1024, (0, 1024 - img_1024.shape[2], 0, 1024 - img_1024.shape[1]))
    images_1024 = img_1024.unsqueeze(0).to(device=device, dtype=dtype)

    return {
        "images": images_1024,
        "images_clip": images_clip,
        "images_512": images_512,
        "noiseprint_512": noiseprint_512,
        "resize_hw": resize_hw,
        "orig_hw": (orig_h, orig_w),
    }


def collect_samples(args) -> List[Dict]:
    samples = []
    if args.image:
        npp = resolve_noiseprint_path(args.image, args.noiseprint or None, args.noiseprint_dir)
        samples.append({"image_path": args.image, "mask_path": None, "noiseprint_path": npp})
    elif args.image_dir:
        for fname in sorted(os.listdir(args.image_dir)):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                img_path = os.path.join(args.image_dir, fname)
                npp = resolve_noiseprint_path(img_path, None, args.noiseprint_dir)
                samples.append({"image_path": img_path, "mask_path": None, "noiseprint_path": npp})
    elif args.csv_path:
        with open(args.csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            first_row = next(reader, None)
            rows = []
            if first_row:
                if os.path.isfile(first_row[0].strip()):
                    rows.append(first_row)
                rows.extend(reader)
            for row in rows:
                if not row:
                    continue
                img_path = row[0].strip()
                mask_val = row[1].strip() if len(row) > 1 else ""
                mask_path = None if not mask_val or mask_val == "None" else mask_val
                explicit_npp = None
                if len(row) > 2:
                    npp_val = row[2].strip()
                    if npp_val and npp_val != "None":
                        explicit_npp = npp_val
                npp = resolve_noiseprint_path(img_path, explicit_npp, args.noiseprint_dir)
                samples.append({"image_path": img_path, "mask_path": mask_path, "noiseprint_path": npp})
    else:
        raise ValueError("Specify one of --image, --image_dir, or --csv_path.")
    return samples


def main():
    args = parse_args()
    dtype = get_dtype(args.precision)

    print(f"Loading PAR model from {args.model_path} ({args.precision}) on {args.device}...")
    model, tokenizer, clip_processor = load_par_model(args.model_path, dtype, args.device)
    input_ids, attention_masks = build_prompt_ids(tokenizer, args.device)
    offset = torch.tensor([0, 1], dtype=torch.long, device=args.device)

    transform1024 = ResizeLongestSide(1024)
    transform512 = ResizeLongestSide(512)
    samples = collect_samples(args)

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    predictions = []
    # Evaluation accumulators
    cls_correct = 0
    cls_total = 0
    tp_cls = fp_cls = fn_cls = 0
    inter_sum = 0.0
    union_sum = 0.0
    giou_list = []
    pf1_list = []

    with torch.no_grad():
        for idx, sample in enumerate(tqdm(samples, desc="Running PAR")):
            img_path = sample["image_path"]
            prep = preprocess_sample(
                img_path,
                sample["noiseprint_path"],
                clip_processor,
                transform1024,
                transform512,
                dtype,
                args.device,
            )
            orig_h, orig_w = prep["orig_hw"]
            dummy_label = torch.zeros((orig_h, orig_w), device=args.device)

            out = model.evaluate_forward(
                images=prep["images"],
                images_clip=prep["images_clip"],
                images_512=prep["images_512"],
                noiseprint_512=prep["noiseprint_512"],
                input_ids=input_ids,
                attention_masks=attention_masks,
                offset=offset,
                label_list=[dummy_label],
                resize_list=[prep["resize_hw"]],
                masks_list=None,
            )

            probs = F.softmax(out["logits"].float(), dim=-1)[0]
            auth_prob = float(probs[0].item())
            tamp_prob = float(probs[1].item())
            pred_cls = 1 if tamp_prob >= auth_prob else 0
            pred_label = "Tampered" if pred_cls == 1 else "Authentic"

            prob_map = torch.sigmoid(out["pred_masks"][0][0].float()).cpu().numpy()
            bin_mask = (prob_map > args.threshold).astype(np.uint8) * 255

            record = {
                "image": img_path,
                "prediction": pred_label,
                "authentic_prob": round(auth_prob, 6),
                "tampered_prob": round(tamp_prob, 6),
            }

            if args.output_dir:
                stem = os.path.splitext(os.path.basename(img_path))[0]
                prefix = f"{idx:04d}_{stem}" if len(samples) > 1 else stem
                mask_out = os.path.join(args.output_dir, f"{prefix}_mask.png")
                prob_out = os.path.join(args.output_dir, f"{prefix}_prob.png")
                cv2.imwrite(mask_out, bin_mask)
                cv2.imwrite(prob_out, (prob_map * 255.0).clip(0, 255).astype(np.uint8))
                record["mask_path"] = mask_out
                record["prob_path"] = prob_out

            predictions.append(record)

            if len(samples) == 1:
                print(
                    f"Prediction: {pred_label} | P(Authentic)={auth_prob:.4f}, "
                    f"P(Tampered)={tamp_prob:.4f}, Mask pixels > {args.threshold}: "
                    f"{(bin_mask > 0).mean() * 100:.2f}%"
                )

            if args.eval:
                gt_cls = 1 if sample["mask_path"] and os.path.isfile(sample["mask_path"]) else 0
                cls_total += 1
                if pred_cls == gt_cls:
                    cls_correct += 1
                if pred_cls == 1 and gt_cls == 1:
                    tp_cls += 1
                elif pred_cls == 1 and gt_cls == 0:
                    fp_cls += 1
                elif pred_cls == 0 and gt_cls == 1:
                    fn_cls += 1

                if gt_cls == 1:
                    gt_mask = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
                    if gt_mask is None:
                        raise FileNotFoundError(f"Failed to read GT mask: {sample['mask_path']}")
                    if gt_mask.shape[:2] != (orig_h, orig_w):
                        gt_mask = cv2.resize(gt_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                    gt_bin = gt_mask > 127
                    pred_bin = prob_map > args.threshold

                    inter = float(np.logical_and(pred_bin, gt_bin).sum())
                    union = float(np.logical_or(pred_bin, gt_bin).sum())
                    fp_pix = float(np.logical_and(pred_bin, ~gt_bin).sum())
                    fn_pix = float(np.logical_and(~pred_bin, gt_bin).sum())

                    inter_sum += inter
                    union_sum += union
                    giou_list.append(1.0 if union == 0 else inter / (union + 1e-5))
                    if union == 0:
                        pf1_list.append(1.0)
                    else:
                        prec = inter / (inter + fp_pix + 1e-5)
                        rec = inter / (inter + fn_pix + 1e-5)
                        pf1_list.append(2.0 * prec * rec / (prec + rec + 1e-5))

    if args.output_dir:
        with open(os.path.join(args.output_dir, "predictions.json"), "w") as f:
            json.dump(predictions, f, indent=2)

    if args.eval and cls_total > 0:
        img_acc = cls_correct / cls_total * 100.0
        img_prec = tp_cls / (tp_cls + fp_cls) if (tp_cls + fp_cls) > 0 else 0.0
        img_rec = tp_cls / (tp_cls + fn_cls) if (tp_cls + fn_cls) > 0 else 0.0
        img_f1 = 2 * img_prec * img_rec / (img_prec + img_rec) if (img_prec + img_rec) > 0 else 0.0
        pixel_giou = float(np.mean(giou_list)) if giou_list else 0.0
        pixel_ciou = inter_sum / (union_sum + 1e-10) if union_sum > 0 else 0.0
        pixel_f1 = float(np.mean(pf1_list)) if pf1_list else 0.0

        metrics = {
            "num_samples": cls_total,
            "num_tampered": len(giou_list),
            "threshold": args.threshold,
            "image_accuracy": round(img_acc, 4),
            "image_f1": round(img_f1, 4),
            "pixel_f1": round(pixel_f1, 4),
            "pixel_giou": round(pixel_giou, 4),
            "pixel_ciou": round(pixel_ciou, 4),
        }
        print("\nEvaluation Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        if args.output_dir:
            with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
