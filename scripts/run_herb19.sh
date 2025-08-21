#!/bin/bash

set -e
set -x

CUDA_VISIBLE_DEVICES=4 python train.py \
    --dataset_name 'herbarium_19' \
    --batch_size 128 \
    --grad_from_block 4 \
    --epochs 200 \
    --num_workers 8 \
    --use_ssb_splits \
    --sup_weight 0.35 \
    --weight_decay 5e-5 \
    --transform 'imagenet' \
    --lr 0.1 \
    --eval_funcs 'v2' \
    --warmup_teacher_temp 0.07 \
    --teacher_temp 0.04 \
    --warmup_teacher_temp_epochs 30 \
    --memax_weight 1 \
    --ffn_num 64 \
    --vpt_num -1 \
    --scale '0.4'\
    --beta 5e-2\
    --temperature_r 10.\
    --alpha 5e-2\
    --ra 'ra'\
    --moe_num 8\
    --exp_name herb19_simgcd_l8_ffn512_s4_temp10_ra
