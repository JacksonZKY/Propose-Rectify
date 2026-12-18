export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

deepspeed --master_port=12345 train.py \
  --version="xinlai/LISA-7B-v1-explanatory" \
  --vision_pretrained="PATH_TO_SAM_ViT-H" \
  --dataset_dir="" \
  --val_dataset="" \
  --batch_size=4 \
  --exp_name="PAR" \
  --model_max_length=500 \
  --precision="bf16" \
  --epochs=20 \
  --steps_per_epoch=100 \
  --lr=0.00005 \
  --workers=8 \
  --lora_r=8 \
  --lora_alpha=16
##--resume='./checkpoint/PAR/checkpoint.pth'
##--test
