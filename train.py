import argparse
import os
import shutil
import sys
import time
from functools import partial
import deepspeed
import numpy as np
import torch
import tqdm
import transformers
from peft import LoraConfig, get_peft_model
from torch.utils.tensorboard import SummaryWriter
from model.PAR import PARForCausalLM
from model.llava.model.language_model.llava_llama import LlavaConfig
from model.llava import conversation as conversation_lib
from utils.forensics_dataset import collate_fn, FrsDataset
from utils.batch_sampler import BatchSampler, DistributedEvalSampler
import torch.distributed as dist
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         AverageMeter, ProgressMeter, Summary, dict_to_cuda,
                         intersectionAndUnionGPU_FP_FN)
import random
import torch.nn.functional as F
import json

def parse_args(args):
    parser = argparse.ArgumentParser(description="PAR Model Training")
    parser.add_argument("--local_rank", default=0, type=int, help="node rank")
    parser.add_argument(
        "--version", default="xinlai/LISA-7B-v1-explanatory"
    )
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for training and evaluation",
    )
    parser.add_argument("--image_size", default=1024, type=int, help="image size")
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument("--lora_r", default=8, type=int)
    parser.add_argument(
        "--vision-tower", default="openai/clip-vit-large-patch14", type=str
    )

    parser.add_argument("--val_dataset", default="val", type=str)
    parser.add_argument("--dataset_dir", default="./dataset", type=str)
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="PAR", type=str)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--steps_per_epoch", default=100, type=int)
    parser.add_argument(
        "--batch_size", default=4, type=int, help="batch size per device per step"
    )
    parser.add_argument(
        "--grad_accumulation_steps",
        default=10,
        type=int,
    )
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=5e-5, type=float)

    parser.add_argument("--num_classes", type=int, default=2,
                       help="Number of classes for authenticity classification")
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=1.0, type=float)
    parser.add_argument("--cls_loss_weight", default=1.0, type=float)
    parser.add_argument("--mask_loss_weight", default=1.0, type=float)
    parser.add_argument("--lora_alpha", default=16, type=int)
    parser.add_argument("--lora_dropout", default=0.05, type=float)
    parser.add_argument("--lora_target_modules", default="q_proj,v_proj", type=str)
    parser.add_argument("--beta1", default=0.9, type=float)
    parser.add_argument("--beta2", default=0.95, type=float)
    parser.add_argument("--no_eval", action="store_true", default=False)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument("--vision_pretrained", default="", type=str)
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--print_freq", default=1, type=int)
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--auto_resume", action="store_true", default=False)
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        type=str,
        choices=["llava_v1", "llava_llama_2"],
    )
    parser.add_argument("--test", action="store_true", default=False)
    parser.add_argument("--test_csv_paths_file", type=str, default="")
    return parser.parse_args(args)

def main(args):
    args = parse_args(args)
    deepspeed.init_distributed()
    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    if args.local_rank == 0:
        os.makedirs(args.log_dir, exist_ok=True)
        writer = SummaryWriter(args.log_dir)
    else:
        writer = None


    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    tokenizer.pad_token = tokenizer.unk_token
    num_added_token = tokenizer.add_tokens("[CLS]")
    num_added_token = tokenizer.add_tokens("[SEG]")
    args.cls_token_idx = tokenizer("[CLS]", add_special_tokens=False).input_ids[0]
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
        )

    model_args = {
        "train_mask_decoder": args.train_mask_decoder,
        "out_dim": args.out_dim,
        "cls_loss_weight": args.cls_loss_weight,
        "mask_loss_weight": args.mask_loss_weight,
        "dice_loss_weight": args.dice_loss_weight,
        "bce_loss_weight": args.bce_loss_weight,
        "cls_token_idx": args.cls_token_idx,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": None,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
    }
    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half
    cfg = LlavaConfig.from_pretrained(args.version)
    model, loading_info = PARForCausalLM.from_pretrained(
        args.version,
        config=cfg,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        ignore_mismatched_sizes=True,
        output_loading_info=True,
        **model_args,
    )

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=args.local_rank)

    missing_keys = loading_info.get("missing_keys", [])
    if any("forensics_branch" in k for k in missing_keys):
        sam_ckpt = (
            args.vision_pretrained
            if (args.vision_pretrained and os.path.isfile(args.vision_pretrained))
            else None
        )
        need_visual_init = (sam_ckpt is not None) or any(
            "visual_model" in k for k in missing_keys
        )
        if any("visual_model" in k for k in missing_keys) and sam_ckpt is None:
            raise FileNotFoundError(
                "Base checkpoint does not contain SAM weights; pass --vision_pretrained /path/to/sam_vit_h_4b8939.pth"
            )
        model.get_model().vision_pretrained = sam_ckpt
        model.get_model().initialize_par_modules(
            model.get_model().config, init_visual_model=need_visual_init
        )
        model.get_model().text_hidden_fcs.to(dtype=torch_dtype)
        model.get_model().forensics_branch.to(dtype=torch_dtype)
        if need_visual_init:
            model.get_model().visual_model.to(dtype=torch_dtype)

    for p in vision_tower.parameters():
        p.requires_grad = False

    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = False


    conversation_lib.default_conversation = conversation_lib.conv_templates[
        args.conv_type
    ]

    lora_r = args.lora_r
    if lora_r > 0:
        def find_linear_layers(model, lora_target_modules):
            cls = torch.nn.Linear
            lora_module_names = set()
            for name, module in model.named_modules():
                if (
                    isinstance(module, cls)
                    and all(
                        [
                            x not in name
                            for x in [
                                "visual_model",
                                "vision_tower",
                                "mm_projector",
                                "text_hidden_fcs",
                                "forensics_branch",
                            ]
                        ]
                    )
                    and any([x in name for x in lora_target_modules])
                ):
                    lora_module_names.add(name)
            return sorted(list(lora_module_names))
        lora_alpha = args.lora_alpha
        lora_dropout = args.lora_dropout
        lora_target_modules = find_linear_layers(
                model, args.lora_target_modules.split(",")
        )
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_target_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    model.resize_token_embeddings(len(tokenizer))

    for n, p in model.named_parameters():
        if "lm_head" in n:
            p.requires_grad = False

    fixed_filter_keys = (
        "feature_extractor.srm.conv.",
        "feature_extractor.sobel.sobel_x.0.",
        "feature_extractor.sobel.sobel_y.0.",
        "feature_extractor.bayar.final_kernel",
    )
    for n, p in model.named_parameters():
        if any(
            [
                x in n
                for x in ["embed_tokens", "mask_decoder", "text_hidden_fcs","forensics_branch"]
            ]
        ) and not any(k in n for k in fixed_filter_keys):
            p.requires_grad = True

    world_size = torch.cuda.device_count()
    args.distributed = world_size > 1

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accumulation_steps,
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "weight_decay": 0.0,
                "betas": (args.beta1, args.beta2),
            },
        },
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "total_num_steps": args.epochs * args.steps_per_epoch,
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": 100,
                "warmup_type": "linear",
            },
        },
        "fp16": {
            "enabled": args.precision == "fp16",
            "loss_scale": 0,
            "initial_scale_power": 12,
            "loss_scale_window": 1000,
            "min_loss_scale": 1,
            "hysteresis": 2
        },
        "gradient_clipping": 1.0,
        "bf16": {
            "enabled": args.precision == "bf16",
        },
        "zero_optimization": {
            "stage": 2,
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e8,
            "allgather_bucket_size": 5e8,
            },
    }


    model_engine, optimizer, _, scheduler = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config,
        training_data=None,
    )

    if args.auto_resume and len(args.resume) == 0:
        resume = os.path.join(args.log_dir,  "ckpt_model")
        if os.path.exists(resume):
            args.resume = resume

    if args.resume:
        load_path, client_state = model_engine.load_checkpoint(args.resume)
        with open(os.path.join(args.resume, "latest"), "r") as f:
            ckpt_dir = f.readlines()[0].strip()
        args.start_epoch = (
            int(ckpt_dir.replace("global_step", "")) // args.steps_per_epoch
        )
        print(
            "resume training from {}, start from epoch {}".format(
                args.resume, args.start_epoch
            )
        )

    if args.test:
        test_results = []
        with open(args.test_csv_paths_file, "r") as f:
            test_csv_paths = [line.strip() for line in f.readlines()]
            print(f"Testing on {len(test_csv_paths)} datasets")
        for csv_path in test_csv_paths:
            test_dataset = FrsDataset(
                csv_path=csv_path,
                tokenizer=tokenizer,
                vision_tower=args.vision_tower,
            )
            test_sampler = DistributedEvalSampler(
                dataset=test_dataset,
                world_size=torch.cuda.device_count(),
                rank=args.local_rank
            )
            test_loader = torch.utils.data.DataLoader(
                test_dataset,
                batch_sampler=test_sampler,
                num_workers=args.workers,
                pin_memory=True,
                collate_fn=partial(
                    collate_fn,
                    tokenizer=tokenizer,
                    conv_type=args.conv_type,
                    use_mm_start_end=args.use_mm_start_end,
                    local_rank=args.local_rank,
                ),
            )
            dataset_name = csv_path.split("/")[-1].split(".")[0]
            print(f"Testing on {dataset_name}")
            image_f1, accuracy, giou, ciou, f1 = validate(test_loader, model_engine, 0, writer, args, mode="test")
            test_results.append({
                "dataset": dataset_name,
                "image f1": image_f1,
                "image accuracy": accuracy,
                "pixel giou": giou,
                "pixel ciou": ciou,
                "pixel f1": f1,
            })

        def convert_to_serializable(obj):
            if isinstance(obj, np.float32):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        test_results_serializable = convert_to_serializable(test_results)
        if args.local_rank == 0:
            with open(os.path.join(args.log_dir, "test_results.json"), "w") as f:
                json.dump(test_results_serializable, f, indent=4)
            print("Testing completed. Results saved to test_results.json")
        if args.distributed:
            dist.barrier()
        sys.exit(0)


    train_dataset = FrsDataset(
            csv_path=args.dataset_dir,
            tokenizer=tokenizer,
            vision_tower=args.vision_tower,
            split="train",
    )
    print(f"\nInitializing datasets:")
    print(f"Training split size: {len(train_dataset)}")

    if args.no_eval == False:

        val_dataset = FrsDataset(
            csv_path=args.val_dataset,
            tokenizer=tokenizer,
            vision_tower=args.vision_tower,
            split="validation",
        )
        print(
            f"Training with {len(train_dataset)} examples and validating with {len(val_dataset)} examples."
        )
    else:
        val_dataset = None
        print(f"Training with {len(train_dataset)} examples.")

    batch_sampler = BatchSampler(
        dataset=train_dataset,
        batch_size=ds_config["train_micro_batch_size_per_gpu"],
        world_size=torch.cuda.device_count(),
        rank=args.local_rank,

    )


    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
            cls_token_idx=args.cls_token_idx,
        ),
    )


    if val_dataset is not None:
        val_sampler = DistributedEvalSampler(
            dataset=val_dataset,
            world_size=torch.cuda.device_count(),
            rank=args.local_rank
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_sampler=val_sampler,
            num_workers=args.workers,
            pin_memory=True,
            collate_fn=partial(
                 collate_fn,
                 tokenizer=tokenizer,
                 conv_type=args.conv_type,
                 use_mm_start_end=args.use_mm_start_end,
                 local_rank=args.local_rank,
             ),
        )

    train_iter = iter(train_loader)

    best_acc, best_score, cur_ciou, best_pixel_f1 = 0.0, 0.0, 0.0, 0.0

    if args.eval_only:
        image_f1, acc, giou, ciou, pixel_f1 = validate(val_loader, model_engine, 0, writer, args)
        exit()

    validation_epochs = [i for i in range(1, args.epochs+1, 2)]
    if args.local_rank == 0:
        print(f"\nTraining Configuration:")
        print(f"Total epochs: {args.epochs}")
        print(f"Validation will be performed after epochs: {validation_epochs}")
    for epoch in range(args.start_epoch, args.epochs):

        train_iter = train(
            train_loader,
            model_engine,
            epoch,
            scheduler,
            writer,
            train_iter,
            args,
        )

        torch.distributed.barrier()
        backup_dir = os.path.join(args.log_dir, "ckpt_model_", str(epoch))
        model_engine.save_checkpoint(backup_dir)

        if (epoch) in validation_epochs:
            if args.local_rank == 0:
                print(f"\nPerforming validation after epoch {epoch + 1}")

            if args.no_eval == False:
                image_f1, acc, giou, ciou, pixel_f1 = validate(val_loader, model_engine, epoch, writer, args, mode="val")
                giou = giou*100
                ciou = ciou*100
                pixel_f1 = pixel_f1*100

                is_best_iou = giou > best_score
                best_score = max(giou, best_score)
                cur_ciou = ciou if is_best_iou else cur_ciou

                is_best_acc = acc > best_acc
                best_acc = max(acc, best_acc)

                is_best_pixel_f1 = pixel_f1 > best_pixel_f1
                best_pixel_f1 = max(pixel_f1, best_pixel_f1)

                is_best = is_best_iou or is_best_acc

                if args.local_rank == 0:
                    print(f"Current accuracy: {acc:.2f}%, Best accuracy: {best_acc:.2f}%")
                    print(f"Current ciou: {cur_ciou:.2f}%, Current giou: {giou:.2f}%, Best giou: {best_score:.2f}%")
                    print(f"Current pixel f1: {pixel_f1:.2f}%")

        else:
            if args.local_rank == 0:
                print(f"Epoch {epoch + 1} completed. Skipping validation.")


        if epoch == args.epochs - 1:
            save_dir = os.path.join(args.log_dir, "final_checkpoint")
            if args.local_rank == 0:
                if os.path.exists(save_dir):
                    shutil.rmtree(save_dir)
            torch.distributed.barrier()
            model_engine.save_checkpoint(save_dir)
            if args.local_rank == 0:
                print(f"\nTraining completed. Final checkpoint saved to {save_dir}")

def train(
    train_loader,
    model,
    epoch,
    scheduler,
    writer,
    train_iter,
    args,
):
    """Main training loop."""
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4f")
    cls_losses = AverageMeter("ClsLoss", ":.4f")
    mask_bce_losses = AverageMeter("MaskBCELoss", ":.4f")
    mask_dice_losses = AverageMeter("MaskDICELoss", ":.4f")
    mask_losses = AverageMeter("MaskLoss", ":.4f")
    progress = ProgressMeter(
        args.steps_per_epoch,
        [batch_time, losses, cls_losses, mask_bce_losses, mask_dice_losses, mask_losses],
        prefix="Epoch: [{}]".format(epoch),
    )
    model.train()
    end = time.time()

    for global_step in range(args.steps_per_epoch):
        model.zero_grad()
        for i in range(args.grad_accumulation_steps):
            try:
                input_dict = next(train_iter)
            except:
                train_iter = iter(train_loader)
                input_dict = next(train_iter)

            data_time.update(time.time() - end)
            input_dict = dict_to_cuda(input_dict)
            if args.precision == "fp16":
                input_dict["images"] = input_dict["images"].half()
                input_dict["images_clip"] = input_dict["images_clip"].half()
                input_dict["images_512"] = input_dict["images_512"].half()
                input_dict["noiseprint_512"] = input_dict["noiseprint_512"].half()
            elif args.precision == "bf16":
                input_dict["images"] = input_dict["images"].bfloat16()
                input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
                input_dict["images_512"] = input_dict["images_512"].bfloat16()
                input_dict["noiseprint_512"] = input_dict["noiseprint_512"].bfloat16()
            else:
                input_dict["images"] = input_dict["images"].float()
                input_dict["images_clip"] = input_dict["images_clip"].float()
                input_dict["images_512"] = input_dict["images_512"].float()
                input_dict["noiseprint_512"] = input_dict["noiseprint_512"].float()
            output_dict = model(**input_dict)
            loss = output_dict["loss"]
            cls_loss = output_dict["cls_loss"]
            mask_bce_loss = output_dict["mask_bce_loss"]
            mask_dice_loss = output_dict["mask_dice_loss"]
            mask_loss = output_dict["mask_loss"]
            losses.update(loss.item(), input_dict["images"].size(0))
            cls_losses.update(cls_loss.item(), input_dict["images"].size(0))
            if (input_dict["cls_labels"] == 1).any():
                mask_bce_losses.update(mask_bce_loss.item(), input_dict["images"].size(0))
                mask_dice_losses.update(mask_dice_loss.item(), input_dict["images"].size(0))
                mask_losses.update(mask_loss.item(), input_dict["images"].size(0))
            model.backward(loss)
            model.step()

        batch_time.update(time.time() - end)
        end = time.time()

        step = epoch * args.steps_per_epoch + global_step + 1
        if global_step % args.print_freq == 0:
            if args.distributed:
                batch_time.all_reduce()
                data_time.all_reduce()
                losses.all_reduce()
                cls_losses.all_reduce()
                mask_bce_losses.all_reduce()
                mask_dice_losses.all_reduce()
                mask_losses.all_reduce()
            if args.local_rank == 0:
                progress.display(global_step + 1)
                writer.add_scalar("train/loss", losses.avg, step)
                writer.add_scalar("train/cls_loss", cls_losses.avg, step)
                writer.add_scalar("train/mask_bce_loss", mask_bce_losses.avg, step)
                writer.add_scalar("train/mask_dice_loss", mask_dice_losses.avg, step)
                writer.add_scalar("train/mask_loss", mask_losses.avg, step)
                writer.add_scalar("metrics/total_secs_per_batch", batch_time.avg, step)
                writer.add_scalar("metrics/data_secs_per_batch", data_time.avg, step)
            batch_time.reset()
            data_time.reset()
            losses.reset()
            cls_losses.reset()
            mask_bce_losses.reset()
            mask_dice_losses.reset()
            mask_losses.reset()

        if global_step != 0:
            curr_lr = scheduler.get_last_lr()
            if args.local_rank == 0:
                writer.add_scalar("train/lr", curr_lr[0], step)


        if args.distributed:
            torch.distributed.barrier()

    return train_iter

def validate(val_loader, model_engine, epoch, writer, args, sample_ratio=None, mode="val"):
    """
    Validate the model with option for random sampling
    Args:
        sample_ratio: if None, use all data; if float (e.g., 0.1), randomly sample that portion
    """
    model_engine.eval()
    correct = 0
    total = 0
    num_classes = args.num_classes
    confusion_matrix = torch.zeros(num_classes, num_classes, device='cuda')
    intersection_meter = AverageMeter("Intersec", ":6.3f", Summary.SUM)
    union_meter = AverageMeter("Union", ":6.3f", Summary.SUM)
    acc_iou_meter = AverageMeter("gIoU", ":6.3f", Summary.SUM)
    pixel_f1_meter = AverageMeter("Pixel F1", ":6.3f", Summary.SUM)
    for meter in (intersection_meter, union_meter, acc_iou_meter, pixel_f1_meter):
        meter.sum = np.zeros(2, dtype=np.float64)


    total_batches = len(val_loader)
    if sample_ratio is not None:
        num_batches = max(1, int(total_batches * sample_ratio))

        sample_indices = set(random.sample(range(total_batches), num_batches))
        print(f"\nValidating on {num_batches}/{total_batches} randomly sampled batches...")

    for batch_idx, input_dict in enumerate(tqdm.tqdm(val_loader)):

        if sample_ratio is not None and batch_idx not in sample_indices:
            continue
        torch.cuda.empty_cache()
        input_dict = dict_to_cuda(input_dict)

        if args.precision == "fp16":
            input_dict["images"] = input_dict["images"].half()
            input_dict["images_clip"] = input_dict["images_clip"].half()
            input_dict["images_512"] = input_dict["images_512"].half()
            input_dict["noiseprint_512"] = input_dict["noiseprint_512"].half()
        elif args.precision == "bf16":
            input_dict["images"] = input_dict["images"].bfloat16()
            input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
            input_dict["images_512"] = input_dict["images_512"].bfloat16()
            input_dict["noiseprint_512"] = input_dict["noiseprint_512"].bfloat16()
        else:
            input_dict["images"] = input_dict["images"].float()
            input_dict["images_clip"] = input_dict["images_clip"].float()
            input_dict["images_512"] = input_dict["images_512"].float()
            input_dict["noiseprint_512"] = input_dict["noiseprint_512"].float()
        input_dict['inference'] = True
        with torch.no_grad():
            output_dict = model_engine(**input_dict)


        logits = output_dict["logits"]
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        cls_labels = input_dict["cls_labels"]
        correct += (preds == cls_labels).sum().item()
        total += cls_labels.size(0)

        for t, p in zip(cls_labels, preds):
            confusion_matrix[t.long(), p.long()] += 1


        if cls_labels[0] > 0:
            pred_masks = output_dict["pred_masks"]
            masks_list = (output_dict["gt_masks"][0] > 0.5).int()
            output_list = (torch.sigmoid(pred_masks[0]) > 0.5).int()
            assert len(pred_masks) == 1
            assert masks_list.shape[0] == output_list.shape[0] == 1, f"masks_list.shape: {masks_list.shape}, output_list.shape: {output_list.shape}"

            intersection, union, acc_iou, pixel_f1 = 0.0, 0.0, 0.0, 0.0
            for mask_i, output_i in zip(masks_list, output_list):
                intersection_i, union_i, fp_i, fn_i = intersectionAndUnionGPU_FP_FN(
                    output_i.contiguous().clone(), mask_i.contiguous(), 2, ignore_index=255
                )
                intersection += intersection_i
                union += union_i
                acc_iou += intersection_i / (union_i + 1e-5)
                acc_iou[union_i == 0] += 1.0

                precision = intersection_i / (intersection_i + fp_i + 1e-5)
                recall = intersection_i / (intersection_i + fn_i + 1e-5)
                pixel_f1 += 2 * (precision * recall) / (precision + recall + 1e-5)
                pixel_f1[union_i == 0] += 1.0

            intersection, union = intersection.cpu().numpy(), union.cpu().numpy()
            acc_iou = acc_iou.cpu().numpy() / masks_list.shape[0]
            pixel_f1 = pixel_f1.cpu().numpy() / masks_list.shape[0]
            intersection_meter.update(intersection)
            union_meter.update(union)
            acc_iou_meter.update(acc_iou, n=masks_list.shape[0])
            pixel_f1_meter.update(pixel_f1, n=masks_list.shape[0])


    if args.distributed:
        intersection_meter.all_reduce()
        union_meter.all_reduce()
        acc_iou_meter.all_reduce()
        pixel_f1_meter.all_reduce()

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    ciou = iou_class[1] if len(iou_class) > 1 else 0.0
    giou = acc_iou_meter.avg[1] if len(acc_iou_meter.avg) > 1 else 0.0
    pixel_f1 = pixel_f1_meter.avg[1] if len(pixel_f1_meter.avg) > 1 else 0.0

    if args.distributed:
        cls_counts = torch.tensor([correct, total], dtype=torch.long, device=confusion_matrix.device)
        dist.all_reduce(cls_counts, op=dist.ReduceOp.SUM)
        correct = int(cls_counts[0].item())
        total = int(cls_counts[1].item())
        dist.all_reduce(confusion_matrix, op=dist.ReduceOp.SUM)

    accuracy = correct / total * 100.0 if total > 0 else 0.0
    confusion_matrix = confusion_matrix.cpu()

    class_names = ['Real', 'Tampered']
    per_class_metrics = {}
    for i in range(num_classes):
        tp = confusion_matrix[i, i]
        fp = confusion_matrix[:, i].sum() - tp
        fn = confusion_matrix[i, :].sum() - tp
        tn = confusion_matrix.sum() - (tp + fp + fn)


        total_class_samples = confusion_matrix[i, :].sum()


        class_accuracy = float(tp / total_class_samples) if total_class_samples > 0 else 0.0
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * (precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class_metrics[class_names[i]] = {
            'accuracy': class_accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }


    pixel_correct = intersection_meter.sum[1]
    pixel_total = union_meter.sum[1]
    pixel_accuracy = pixel_correct / (pixel_total + 1e-10) * 100.0
    image_f1 = per_class_metrics['Tampered']['f1']

    if args.local_rank == 0 and mode == "val":
        writer.add_scalar("val/accuracy", accuracy, epoch)
        writer.add_scalar("val/image_f1", image_f1, epoch)
        writer.add_scalar("val/pixel_f1", pixel_f1, epoch)
        writer.add_scalar("val/giou", giou, epoch)
        writer.add_scalar("val/ciou", ciou, epoch)
        writer.add_scalar("val/pixel_accuracy", pixel_accuracy, epoch)
        for class_name, metrics in per_class_metrics.items():
            for metric_name, value in metrics.items():
                writer.add_scalar(f"val/{class_name.lower().replace('/', '_')}_{metric_name}", value, epoch)

        validation_type = "Full" if sample_ratio is None else f"Sampled ({sample_ratio*100}%)"
        print(f"\n{validation_type} Validation Results:")
        print(f"giou: {giou:.4f}, ciou: {ciou:.4f}, pixel_f1: {pixel_f1:.4f}")
        print(f"Classification Accuracy: {accuracy:.4f}%, Image F1: {image_f1:.4f}")
        print(f"Pixel Accuracy: {pixel_accuracy:.4f}%")
        print(f"Total correct classifications: {correct}")
        print(f"Total classification samples: {total}")
        print("\nPer-Class Metrics:")
        for class_name, metrics in per_class_metrics.items():
            print(f"\n{class_name}:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1 Score:  {metrics['f1']:.4f}")

        print("\nConfusion Matrix:")
        print("Predicted ")
        print("Actual ")
        print(f"{'':20}", end="")
        for name in class_names:
            print(f"{name:>12}", end="")
        print()

        for i, class_name in enumerate(class_names):
            print(f"{class_name:20}", end="")
            for j in range(num_classes):
                print(f"{confusion_matrix[i, j]:12.0f}", end="")
            print()

    return per_class_metrics['Tampered']['f1'], accuracy, giou, ciou, pixel_f1


if __name__ == "__main__":
    main(sys.argv[1:])
