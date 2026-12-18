from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_PATCH_TOKEN)

from .llava.model.language_model.llava_llama import (LlavaLlamaForCausalLM,
                                                     LlavaLlamaModel)

from .segment_anything import build_sam_vit_h

from .forensics_model import ForensicsBranch, load_frs_config


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale=1000,
    eps=1e-6,
):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss

class PARMetaModel:
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(PARMetaModel, self).__init__(config)

        self.config = config
        if not hasattr(self.config, "train_mask_decoder"):
            self.config.train_mask_decoder = kwargs["train_mask_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained", None)
            self.initialize_par_modules(self.config)

    def initialize_par_modules(self, config, init_visual_model: bool = True):
        if init_visual_model or not hasattr(self, "visual_model"):
            self.visual_model = build_sam_vit_h(self.vision_pretrained)
        for param in self.visual_model.parameters():
            param.requires_grad = False
        if config.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True


        in_dim = config.hidden_size
        out_dim = config.out_dim
        text_fc = [
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, 512),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])

        self.text_hidden_fcs.train()

        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True

        frs_config = load_frs_config()
        self.forensics_branch = ForensicsBranch(frs_config)

        self.forensics_branch.train()
        fixed_filter_keys = (
            "feature_extractor.srm.conv.",
            "feature_extractor.sobel.sobel_x.0.",
            "feature_extractor.sobel.sobel_y.0.",
            "feature_extractor.bayar.final_kernel",
        )
        for name, param in self.forensics_branch.named_parameters():
            param.requires_grad = not any(k in name for k in fixed_filter_keys)


class PARModel(PARMetaModel, LlavaLlamaModel):
    def __init__(self, config, **kwargs):
        super(PARModel, self).__init__(config, **kwargs)

        print("\nInitializing PARModel:")
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False
        self.config.vision_hidden_size = 256
        self.config.fc_hidden_size = 1408
        self.config.llm_input_size = 1024

class PARForCausalLM(LlavaLlamaForCausalLM):
    def __init__(self, config, **kwargs):
        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14"
            )
        else:
            config.mm_vision_tower = config.vision_tower

        kwargs.pop("ce_loss_weight", None)
        kwargs.pop("moe_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", 1.0)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", 1.0)
        self.cls_loss_weight = kwargs.pop("cls_loss_weight", 1.0)
        self.mask_loss_weight = kwargs.pop("mask_loss_weight", 1.0)

        self.cls_token_idx = kwargs.pop("cls_token_idx", 32004)
        self.seg_token_idx = kwargs.pop("seg_token_idx", 32003)
        super().__init__(config)
        self.model = PARModel(config, **kwargs)
        if not hasattr(self.model, "visual_model"):
            self.model.initialize_par_modules(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _get_num_image_patch_offset(self) -> int:
        vt = self.get_vision_tower()
        if vt is not None and hasattr(vt, "num_patches"):
            return vt.num_patches - 1
        return 255
    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        with torch.no_grad():
            image_embeddings_list = []
            for i in range(pixel_values.shape[0]):
                torch.cuda.empty_cache()
                image_embeddings = self.model.visual_model.image_encoder(
                    pixel_values[i].unsqueeze(0)
                )
                image_embeddings_list.append(image_embeddings)
            torch.cuda.empty_cache()
            image_embeddings = torch.cat(image_embeddings_list, 0)
        return image_embeddings

    def forward(self, **kwargs):
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        else:
            return self.model_forward(**kwargs)

    def model_forward(
        self,
        images: torch.FloatTensor,
        images_clip: torch.FloatTensor,
        images_512: torch.FloatTensor,
        noiseprint_512: torch.FloatTensor,
        input_ids: torch.LongTensor,
        cls_labels: torch.LongTensor,
        labels:torch.LongTensor,
        attention_masks: torch.LongTensor,
        offset: torch.LongTensor,
        masks_list: List[torch.FloatTensor],
        cls_labels_list: List[torch.LongTensor],
        label_list: List[torch.Tensor],
        resize_list: List[tuple],
        inference: bool = False,
        **kwargs,
    ):
        if images.size(0) != images_clip.size(0):
            raise ValueError(f"Batch size mismatch: images {images.size(0)} != images_clip {images_clip.size(0)}")
        image_embeddings = self.get_visual_embs(images)
        B, C, H, W = image_embeddings.shape

        assert B == len(offset) - 1
        patch_offset = self._get_num_image_patch_offset()
        cls_token_mask = (input_ids[:,1:] == self.cls_token_idx)
        cls_token_mask = torch.cat([
            cls_token_mask,
            torch.zeros((cls_token_mask.shape[0], 1), dtype=torch.bool, device=input_ids.device)
            ],
            dim=1)
        cls_token_mask =  torch.cat(
            [
            torch.zeros((cls_token_mask.shape[0], patch_offset), dtype=torch.bool, device=input_ids.device),
            cls_token_mask,
            ],
                dim=1,
            )
        if inference:
            n_batch = 1
            length = input_ids.shape[0]
            assert images_clip.shape[0] == 1
            images_clip_extend = images_clip.expand(length, -1, -1, -1).contiguous()
            output_hidden_states = []
            for i in range(n_batch):
                start_i, end_i = i * length, min((i + 1) * length, input_ids.shape[0])
                output_i = super().forward(
                    images=images_clip_extend[: end_i - start_i],
                    attention_mask=attention_masks[start_i:end_i],
                    input_ids=input_ids[start_i:end_i],
                    output_hidden_states=True,
                )
                output_hidden_states.append(output_i.hidden_states)
                torch.cuda.empty_cache()
            output_hidden_states_list = []
            output_hidden_states_level = torch.cat(output_hidden_states, dim=0)
            output_hidden_states_list.append(output_hidden_states_level)
            output_hidden_states = output_hidden_states_list
            output = None
        else:
            images_clip_list = []
            for i in range(len(offset) - 1):
                start_i, end_i = offset[i], offset[i + 1]
                images_clip_i = (
                    images_clip[i]
                    .unsqueeze(0)
                    .expand(end_i - start_i, -1, -1, -1)
                    .contiguous()
                )
                images_clip_list.append(images_clip_i)
            images_clip = torch.cat(images_clip_list, dim=0)
            output = super().forward(
                images=images_clip,
                attention_mask=attention_masks,
                input_ids=input_ids,
                labels=None,
                output_hidden_states=True,
            )
            output_hidden_states = output.hidden_states

        cls_loss = 0
        seg_token_mask = input_ids[:, 1:] == self.seg_token_idx
        seg_token_mask = torch.cat(
            [
                seg_token_mask,
                torch.zeros((seg_token_mask.shape[0], 1), dtype=torch.bool, device=input_ids.device),
            ],
            dim=1,
        )

        seg_token_mask = torch.cat(
            [torch.zeros((seg_token_mask.shape[0], patch_offset), dtype=torch.bool, device=input_ids.device), seg_token_mask],
            dim=1,
        )
        last_hidden = output_hidden_states[-1] if isinstance(output_hidden_states, (tuple, list)) else output_hidden_states
        hidden_states = []
        hidden_states.append(self.model.text_hidden_fcs[0](last_hidden))
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)
        pred_embeddings = last_hidden_state[seg_token_mask].unsqueeze(1)
        cls_embeddings = last_hidden_state[cls_token_mask].unsqueeze(1)
        enhanced_image_embeddings, enhanced_pred_embeddings, logits = self.model.forensics_branch(images_512, noiseprint_512, cls_embeddings, pred_embeddings, image_embeddings)
        loss_fct = nn.CrossEntropyLoss()
        cls_loss = loss_fct(logits, cls_labels)
        cls_result = logits


        assert len(self.model.text_hidden_fcs) == 1
        mask_bce_loss = 0
        mask_dice_loss = 0
        num_masks = 0
        if (cls_labels == 1).any():
            multimask_output = False
            pred_masks = []
            for i in range(len(enhanced_pred_embeddings)):
                pre_text_embeds=enhanced_pred_embeddings[i].unsqueeze(1)
                (
                    sparse_embeddings,
                    dense_embeddings,
                ) = self.model.visual_model.prompt_encoder(
                    points=None,
                    boxes=None,
                    masks=None,
                    text_embeds=pre_text_embeds,
                )
                sparse_embeddings = sparse_embeddings.to(enhanced_pred_embeddings[i].dtype)
                low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                    image_embeddings=enhanced_image_embeddings[i].unsqueeze(0),
                    image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=multimask_output,
                )

                pred_mask = self.model.visual_model.postprocess_masks(
                    low_res_masks,
                    input_size=resize_list[i],
                    original_size=label_list[i].shape,
                )
                pred_masks.append(pred_mask[:, 0])
            torch.cuda.empty_cache()
            model_output = output
            gt_masks = masks_list
            assert len(pred_masks) == len(gt_masks)

            if inference:
                return {
            "pred_masks": pred_masks,
            "gt_masks": gt_masks,
            "logits": logits,
            }
            for batch_idx in range(len(pred_masks)):
                if cls_labels[batch_idx] == 0:
                    continue
                gt_mask = gt_masks[batch_idx]
                pred_mask = pred_masks[batch_idx]
                assert (
                    gt_mask.shape[0] == pred_mask.shape[0]
                ), "gt_mask.shape: {}, pred_mask.shape: {}".format(
                    gt_mask.shape, pred_mask.shape
                )
                mask_bce_loss += (
                    sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
                )
                mask_dice_loss += (
                    dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
                )
                num_masks += gt_mask.shape[0]

            mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
            mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
            mask_loss = mask_bce_loss + mask_dice_loss
        else:
            if inference:
                return {
                    "pred_masks": [],
                    "gt_masks": masks_list,
                    "logits": logits,
                }
            mask_bce_loss = torch.tensor(0.0, device=cls_loss.device)
            mask_dice_loss = torch.tensor(0.0, device=cls_loss.device)
            mask_loss = torch.tensor(0.0, device=cls_loss.device)
        loss = self.mask_loss_weight * mask_loss + self.cls_loss_weight * cls_loss
        return {
            "loss": loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
            "cls_loss": cls_loss,
            "logits": logits,
            "cls_hidden_state": cls_result,
        }

    def evaluate_forward(
        self,
        images: torch.FloatTensor,
        images_clip: torch.FloatTensor,
        images_512: torch.FloatTensor,
        noiseprint_512: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_masks: torch.LongTensor,
        offset: torch.LongTensor,
        label_list: List[torch.Tensor],
        resize_list: List[tuple],
        masks_list: Optional[List[torch.FloatTensor]] = None,
        **kwargs,
    ):
        if images.size(0) != images_clip.size(0):
            raise ValueError(f"Batch size mismatch: images {images.size(0)} != images_clip {images_clip.size(0)}")
        image_embeddings = self.get_visual_embs(images)
        B, C, H, W = image_embeddings.shape

        assert B == len(offset) - 1
        patch_offset = self._get_num_image_patch_offset()
        cls_token_mask = (input_ids[:,1:] == self.cls_token_idx)
        cls_token_mask = torch.cat([
            cls_token_mask,
            torch.zeros((cls_token_mask.shape[0], 1), dtype=torch.bool, device=input_ids.device)
            ],
            dim=1)
        cls_token_mask =  torch.cat(
            [
            torch.zeros((cls_token_mask.shape[0], patch_offset), dtype=torch.bool, device=input_ids.device),
            cls_token_mask,
            ],
                dim=1,
            )

        n_batch = images.shape[0]
        length = input_ids.shape[0]
        assert images_clip.shape[0] == 1
        images_clip_extend = images_clip.expand(length, -1, -1, -1).contiguous()
        output_hidden_states = []
        for i in range(n_batch):
            start_i, end_i = i * length, min((i + 1) * length, input_ids.shape[0])
            output_i = super().forward(
                images=images_clip_extend[: end_i - start_i],
                attention_mask=attention_masks[start_i:end_i],
                input_ids=input_ids[start_i:end_i],
                output_hidden_states=True,
            )
            output_hidden_states.append(output_i.hidden_states)
            torch.cuda.empty_cache()
        output_hidden_states_list = []
        output_hidden_states_level = torch.cat(output_hidden_states, dim=0)
        output_hidden_states_list.append(output_hidden_states_level)
        output_hidden_states = output_hidden_states_list
        seg_token_mask = input_ids[:, 1:] == self.seg_token_idx
        seg_token_mask = torch.cat(
            [
                seg_token_mask,
                torch.zeros((seg_token_mask.shape[0], 1), dtype=torch.bool, device=input_ids.device),
            ],
            dim=1,
        )

        seg_token_mask = torch.cat(
            [torch.zeros((seg_token_mask.shape[0], patch_offset), dtype=torch.bool, device=input_ids.device), seg_token_mask],
            dim=1,
        )
        last_hidden = output_hidden_states[-1] if isinstance(output_hidden_states, (tuple, list)) else output_hidden_states
        hidden_states = []
        hidden_states.append(self.model.text_hidden_fcs[0](last_hidden))
        last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)
        pred_embeddings = last_hidden_state[seg_token_mask].unsqueeze(1)
        cls_embeddings = last_hidden_state[cls_token_mask].unsqueeze(1)
        enhanced_image_embeddings, enhanced_pred_embeddings, logits = self.model.forensics_branch(images_512, noiseprint_512, cls_embeddings, pred_embeddings, image_embeddings)

        multimask_output = False

        pred_masks = []
        for i in range(len(enhanced_pred_embeddings)):
            (
                sparse_embeddings,
                dense_embeddings,
            ) = self.model.visual_model.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
                text_embeds=enhanced_pred_embeddings[i].unsqueeze(1),
            )
            sparse_embeddings = sparse_embeddings.to(enhanced_pred_embeddings[i].dtype)
            low_res_masks, iou_predictions = self.model.visual_model.mask_decoder(
                image_embeddings=enhanced_image_embeddings[i].unsqueeze(0),
                image_pe=self.model.visual_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
            )

            pred_mask = self.model.visual_model.postprocess_masks(
                low_res_masks,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )

            pred_masks.append(pred_mask[:, 0])
        gt_masks = masks_list
        if gt_masks is not None:
            assert len(pred_masks) == len(gt_masks)

        return {
            "pred_masks": pred_masks,
            "gt_masks": gt_masks,
            "logits": logits,
        }
