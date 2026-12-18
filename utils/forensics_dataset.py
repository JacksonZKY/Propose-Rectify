import csv
import os

import cv2
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor

from model.llava import conversation as conversation_lib
from model.llava.constants import DEFAULT_IMAGE_TOKEN, IGNORE_INDEX
from model.llava.mm_utils import tokenizer_image_token
from model.segment_anything.utils.transforms import ResizeLongestSide
from .utils import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN






def collate_fn(
    batch, tokenizer=None, conv_type="llava_v1", use_mm_start_end=True, local_rank=-1, cls_token_idx=None
):
    image_path_list = []
    images_list = []
    images_clip_list = []
    images_512_list = []
    noiseprint_512_list = []
    conversation_list = []
    masks_list = []
    label_list = []
    cls_labels_list = []
    resize_list = []
    questions_list = []
    sampled_classes_list = []
    offset_list = [0]
    cnt = 0
    inferences = []
    has_text_description = []


    for (
        image_path,
        images,
        images_clip,
        images_512,
        noiseprint_512,
        conversations,
        masks,
        label,
        cls_labels,
        resize,
        questions,
        sampled_classes,
        inference,
        has_text,
    ) in batch:
        image_path_list.append(image_path)
        images_list.append(images)
        images_clip_list.append(images_clip)
        images_512_list.append(images_512)
        noiseprint_512_list.append(noiseprint_512)
        conversation_list.extend(conversations)
        masks_list.append(masks.float())
        label_list.append(label)
        cls_labels_list.append(torch.tensor(cls_labels))
        resize_list.append(resize)
        questions_list.append(questions)
        sampled_classes_list.append(sampled_classes)
        cnt += len(conversations)
        offset_list.append(cnt)
        inferences.append(inference)
        has_text_description.append(has_text)


    if use_mm_start_end:
        for i in range(len(conversation_list)):
            replace_token = DEFAULT_IMAGE_TOKEN
            replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
            conversation_list[i] = conversation_list[i].replace(DEFAULT_IMAGE_TOKEN, replace_token)


    original_input_ids = [
        tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
        for prompt in conversation_list
    ]
    original_lengths = [len(ids) for ids in original_input_ids]


    input_ids = torch.nn.utils.rnn.pad_sequence(
        original_input_ids, batch_first=True, padding_value=tokenizer.pad_token_id
    )
    attention_masks = input_ids.ne(tokenizer.pad_token_id)


    targets = []
    for i, conversation in enumerate(conversation_list):
        if has_text_description[i]:
            target = input_ids[i].clone()
        else:
            target = torch.full_like(input_ids[i], IGNORE_INDEX)
        targets.append(target)

    targets = torch.stack(targets)
    conv = conversation_lib.default_conversation.copy()


    sep = conv.sep + conv.roles[1] + ": " if conv_type == "llava_v1" else "[/INST] "


    for idx, (conversation, target, orig_len) in enumerate(zip(conversation_list, targets, original_lengths)):
        rounds = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_INDEX

        for i, rou in enumerate(rounds):
            if rou == "":
                break

            parts = rou.split(sep)
            if len(parts) != 2:
                print(f"Warning: Unexpected format in conversation {idx}")
                continue

            parts[0] += sep


            if DEFAULT_IMAGE_TOKEN in conversation:
                round_len = len(tokenizer_image_token(rou, tokenizer))
                instruction_len = len(tokenizer_image_token(parts[0], tokenizer)) - 2
            else:
                round_len = len(tokenizer(rou).input_ids)
                instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            target[cur_len : cur_len + instruction_len] = IGNORE_INDEX
            cur_len += round_len


        total_len = orig_len

        if cur_len != total_len:
            print(f"Length mismatch in conversation {idx}:")
            print(f"cur_len: {cur_len}, total_len: {total_len}")
            print(f"conversation: {conversation}")


        assert cur_len == total_len, f"Length mismatch: cur_len={cur_len}, total_len={total_len}"

        target[cur_len:] = IGNORE_INDEX


    if not inferences[0]:
        truncate_len = tokenizer.model_max_length - 255
        if input_ids.shape[1] > truncate_len:
            input_ids = input_ids[:, :truncate_len]
            targets = targets[:, :truncate_len]
            attention_masks = attention_masks[:, :truncate_len]



    return {
        "image_paths": image_path_list,
        "images": torch.stack(images_list, dim=0),
        "images_clip": torch.stack(images_clip_list, dim=0),
        "images_512": torch.stack(images_512_list, dim=0),
        "noiseprint_512": torch.stack(noiseprint_512_list, dim=0),
        "input_ids": input_ids,
        "cls_labels": torch.stack(cls_labels_list).view(-1),
        "labels": targets,
        "attention_masks": attention_masks,
        "masks_list": masks_list,
        "cls_labels_list": cls_labels_list,
        "label_list": label_list,
        "resize_list": resize_list,
        "offset": torch.LongTensor(offset_list),
        "questions_list": questions_list,
        "sampled_classes_list": sampled_classes_list,
        "inference": inferences[0],
        "conversation_list": conversation_list,
    }

class FrsDataset(torch.utils.data.Dataset):
    pixel_mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    pixel_std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    img_size = 1024
    ignore_label = 255

    def __init__(
        self,
        csv_path,
        tokenizer,
        vision_tower,
        split="train",
        precision: str = "fp32",
        image_size: int = 224,
    ):
        self.image_size = image_size
        self.tokenizer = tokenizer
        self.precision = precision
        self.split = split

        self.transform1024 = ResizeLongestSide(1024)
        self.transform512 = ResizeLongestSide(512)
        self.clip_image_processor = CLIPImageProcessor.from_pretrained(vision_tower)


        self.images = []
        self.mask_paths = {}
        self.noiseprint_paths = {}
        self.cls_labels = []

        with open(csv_path, "r", newline="") as f:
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
            mask_path = "None" if not mask_val or mask_val == "None" else mask_val

            npp_val = row[2].strip() if len(row) > 2 else ""
            if npp_val and npp_val != "None":
                noiseprint_path = npp_val
            else:
                noiseprint_path = self.extract_noiseprint_path(img_path)

            if os.path.exists(noiseprint_path) and os.path.exists(img_path):
                self.images.append(img_path)
                self.noiseprint_paths[img_path] = noiseprint_path
            else:
                print(f"Noiseprint path {noiseprint_path} does not exist") if not os.path.exists(noiseprint_path) else print(f"Image path {img_path} does not exist")
                continue

            if mask_path == "None" or not os.path.exists(mask_path):
                self.cls_labels.append(0)
            else:
                self.cls_labels.append(1)
                self.mask_paths[img_path] = mask_path

        print(f"\nDataset Statistics for {split} split:")
        print(f"Total images: {len(self.images)}")
        print(f"Real images: {sum(1 for label in self.cls_labels if label == 0)}")
        print(f"Tampered images: {sum(1 for label in self.cls_labels if label == 1)}")

    def __len__(self):
        return len(self.images)

    def extract_noiseprint_path(self, path):
        """
        Resolve the Noiseprint++ map path for an image.
        If 'Datasets/' is in the path, maps under 'Datasets/np++/..._np++.png';
        otherwise looks next to the image with '_np++.png' suffix.
        """
        dir_name, file_name = os.path.split(path)
        base_name, _ = os.path.splitext(file_name)
        modified_file_name = f"{base_name}_np++.png"
        if "Datasets/" in path:
            parts = path.split("Datasets/", 1)
            folder_path = os.path.join(parts[0], "Datasets/np++", parts[1])
            return os.path.join(os.path.dirname(folder_path), modified_file_name)
        return os.path.join(dir_name, modified_file_name)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize pixel values and pad to a square input."""
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.img_size - h
        padw = self.img_size - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def pad_image(self, x, target_size=(512, 512)):
        h, w = x.shape[-2:]
        padh = target_size[0] - h
        padw = target_size[1] - w
        x = F.pad(x, (0, padw, 0, padh))
        return x

    def _generate_response(self, cls_label=None, image_name=None):
        """Return fixed prompt template containing [CLS] and [SEG] tokens."""
        return "[CLS] The image appears tampered. The most likely tampered region is [SEG]"

    def __getitem__(self, idx):
        max_retries = min(5, len(self.images))
        last_err = None
        for attempt in range(max_retries):
            cur_idx = (idx + attempt) % len(self.images)
            try:
                image_path = self.images[cur_idx]
                image_name = os.path.basename(image_path)
                cls_labels = self.cls_labels[cur_idx]

                image = cv2.imread(image_path)
                if image is None:
                    raise FileNotFoundError(f"Failed to read image: {image_path}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                image_512 = self.transform512.apply_image(image)
                image_512 = torch.from_numpy(image_512).permute(2, 0, 1).contiguous()
                image_512 = self.pad_image(image_512, (512, 512)) / 255.0

                npp_path = self.noiseprint_paths[image_path]
                noiseprint = cv2.imread(npp_path, cv2.IMREAD_GRAYSCALE)
                if noiseprint is None:
                    raise FileNotFoundError(f"Failed to read Noiseprint++ map: {npp_path}")
                noiseprint_512 = self.transform512.apply_image(noiseprint)
                noiseprint_512 = torch.from_numpy(noiseprint_512).unsqueeze(0).contiguous()
                noiseprint_512 = self.pad_image(noiseprint_512, (512, 512)) / 255.0

                image_clip = self.clip_image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]

                image = self.transform1024.apply_image(image)
                resize = image.shape[:2]
                image = self.preprocess(torch.from_numpy(image).permute(2, 0, 1).contiguous())

                mask = torch.zeros((1, resize[0], resize[1]))

                if cls_labels != 0:
                    mask_path = self.mask_paths.get(image_path)
                    if mask_path and os.path.exists(mask_path):
                        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                        if mask_img is None:
                            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
                        mask_img = self.transform1024.apply_image(mask_img)
                        mask_img = mask_img / 255.0
                        mask = torch.from_numpy(mask_img).unsqueeze(0)

                conv = conversation_lib.default_conversation.copy()
                conv.append_message(
                    conv.roles[0],
                    f"{DEFAULT_IMAGE_TOKEN}\nAnalyze the image thoroughly to determine whether it is authentic or tampered. Mask the most suspicious manipulated region.",
                )

                response = self._generate_response(cls_labels, image_name)
                conv.append_message(conv.roles[1], response)
                conversation = conv.get_prompt()
                has_text = None
                labels = torch.ones(mask.shape[1], mask.shape[2]) * self.ignore_label

                return image_path, image, image_clip, image_512, noiseprint_512, [conversation], mask, labels, cls_labels, resize, None, None, False, has_text
            except Exception as e:
                last_err = e
                print(f"[Warning] Skipping sample {cur_idx} ({self.images[cur_idx]}): {e}")
        raise RuntimeError(f"Failed to load dataset sample after {max_retries} attempts: {last_err}")

def save_tensor_as_image(tensor, save_path):
    """
    Converts a PyTorch tensor (C, H, W) to an image and saves it correctly.

    Args:
        tensor (torch.Tensor): Input tensor with shape (C, H, W) and values in [0, 1].
        save_path (str): Path to save the image.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Input must be a PyTorch tensor.")
    if tensor.dim() != 3:
        raise ValueError("Tensor must have 3 dimensions (C, H, W).")


    tensor = tensor.permute(1, 2, 0)


    if tensor.max() <= 1.0:
        tensor = (tensor * 255).clamp(0, 255).byte()


    image = tensor.cpu().numpy()


    if image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


    cv2.imwrite(save_path, image)
    print(f"Image saved to {save_path}")


if __name__ == '__main__':

    import argparse
    import transformers
    parser = argparse.ArgumentParser(description="Test FrsSegDataset")
    parser.add_argument('--csv_file', type=str, default='./Datasets/refs/train.csv', help='Path to the CSV file containing image and mask paths')
    parser.add_argument('--version', type=str, default='liuhaotian/llava-llama-2-13b-chat-lightning-preview', help='Model version')
    parser.add_argument('--vision_tower', type=str, default="openai/clip-vit-large-patch14", help='Vision tower model path')
    parser.add_argument('--model_max_length', type=int, default=1024, help='Maximum model length')
    parser.add_argument('--split', type=str, default='validation', help='Split')
    args = parser.parse_args()


    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[SEG]")
    tokenizer.add_tokens("[CLS]")


    vision_tower = args.vision_tower



    dataset = FrsDataset(csv_path=args.csv_file, tokenizer=tokenizer, vision_tower=vision_tower, split=args.split)



    output = dataset[-1]