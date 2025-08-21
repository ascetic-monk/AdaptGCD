import argparse

import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits

from util.general_utils import AverageMeter, init_experiment
from util.cluster_and_log_utils import log_accs_from_preds
from config import exp_root
from model import info_nce_logits, SupConLoss, DistillLoss, ContrastiveLearningViewGenerator, \
    get_params_groups

import models.vit_image as vit_image
from easydict import EasyDict
import os

# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch.nn.functional as F
import random
from models.custom_modules import Block, Attention


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim, use_bn=False, norm_last_layer=True,
                 nlayers=3, hidden_dim=2048, bottleneck_dim=256):
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        elif nlayers != 0:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)
        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        if isinstance(x, tuple):
            x, assign = x
        else:
            assign = None
        x_proj = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, p=2)
        # x = x.detach()
        logits = self.last_layer(x)
        if assign is not None:
            return x, x_proj, logits, assign
        else:
            return x, x_proj, logits

# src_mask




import matplotlib.pyplot as plt
def test(model, test_loader, epoch, save_name, args):

    model.eval()


    preds, targets = [], []
    mask = np.array([])

    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):
        images = images.cuda(non_blocking=True)
        with torch.no_grad():
            _, _, logits, list_assign = model(images)


            pred = logits.argmax(1).cpu().numpy()
            preds.append(pred)
            targets.append(label.cpu().numpy())
            mask = np.append(mask,
                             np.array([True if x.item() in range(len(args.train_classes)) else False for x in label]))

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)

    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask,
                                                    T=epoch, eval_funcs=args.eval_funcs, save_name=save_name,
                                                    args=args)
    print(('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc)))
    return all_acc, old_acc, new_acc




if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='cluster', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    # parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2', 'v2p'])
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    # parser.add_argument('--dataset_name', type=str, default='aircraft',
    parser.add_argument('--dataset_name', type=str, default='cub',
                                            help='options: cifar10, cifar100, imagenet_100, cub, scars, fgvc_aricraft, herbarium_19')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', action='store_true', default=True)

    # parser.add_argument('--grad_from_block', type=int, default=4)
    parser.add_argument('--grad_from_block', type=int, default=6)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--sup_weight', type=float, default=0.35)
    parser.add_argument('--n_views', default=2, type=int)

    parser.add_argument('--memax_weight', type=float, default=2)
    parser.add_argument('--warmup_teacher_temp', default=0.07, type=float,
                        help='Initial value for the teacher temperature.')
    parser.add_argument('--teacher_temp', default=0.04, type=float,
                        help='Final value (after linear warmup)of the teacher temperature.')
    parser.add_argument('--warmup_teacher_temp_epochs', default=30, type=int,
                        help='Number of warmup epochs for the teacher temperature.')

    parser.add_argument('--fp16', action='store_true', default=False)
    parser.add_argument('--print_freq', default=10, type=int)
    parser.add_argument('--exp_name', default='simgcd_cub_prompt', type=str)

    parser.add_argument('--ffn_num', default=512, type=int)
    parser.add_argument('--vpt_num', default=-1, type=int)
    parser.add_argument('--scale', default="0.4", type=str)
    parser.add_argument('--lr_batchformer', default=1e-1, type=float)
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--temperature_r', default=5, type=float)
    parser.add_argument('--moe_mark', default=4, type=int)
    parser.add_argument('--moe_num', default=8, type=int)
    parser.add_argument('--model_path_load', default='none', type=str)
    # memory_monitor(memory_gpu=22000)

    # ----------------------
    # INIT
    # ----------------------
    args = parser.parse_args()
    device = torch.device('cuda:0')
    args = get_class_splits(args)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.moe_mark = args.moe_num // 2
    args.ffn_num = args.ffn_num * args.moe_num if args.moe_num > 0 else args.ffn_num

    init_experiment(args, runner_name=['simgcd'])
    args.logger.info(f'Using evaluation function {args.eval_funcs[0]} to print results')

    torch.backends.cudnn.benchmark = True
    setup_seed(args.seed)

    # ----------------------
    # BASE MODEL
    # ----------------------
    args.interpolation = 3
    args.crop_pct = 0.875

    tuning_config = EasyDict(
        # AdaptFormer
        ffn_adapt=(args.ffn_num > 0),
        ffn_option="parallel",
        ffn_adapter_layernorm_option="none",  # out
        ffn_adapter_init_option="lora",
        ffn_adapter_scalar=args.scale,
        ffn_num=args.ffn_num,
        d_model=768,
        # VPT related
        vpt_on=(args.vpt_num > 0),
        vpt_num=args.vpt_num,
        temperature_r=args.temperature_r,
        moe_mark=args.moe_num // 2,
        moe_num=args.moe_num
    )
    backbone = vit_image.__dict__['vit_base_patch16'](
        num_classes=0,
        global_pool=False,
        drop_path_rate=0.0,
        tuning_config=tuning_config,
        grad_from_block=args.grad_from_block,
    )

    backbone_dino = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
    # load pre-trained model
    msg = backbone.load_state_dict(backbone_dino.state_dict(), strict=False)
    print(msg)

    if args.warmup_model_dir is not None:
        args.logger.info(f'Loading weights from {args.warmup_model_dir}')
        backbone.load_state_dict(torch.load(args.warmup_model_dir, map_location='cpu'))

    # NOTE: Hardcoded image size as we do not finetune the entire ViT model
    args.image_size = 224
    args.feat_dim = 768
    args.num_mlp_layers = 3
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes

    # ----------------------
    # HOW MUCH OF BASE MODEL TO FINETUNE
    # ----------------------
    for m in backbone.parameters():
        m.requires_grad = False

    ## Only finetune layers from block 'args.grad_from_block' onwards
    # print('tunable parameters %d' %(sum(p.numel() for p in backbone.parameters() if p.requires_grad)))

    if (args.ffn_num > 0) or (args.vpt_num > 0):
        for name, m in backbone.named_parameters():
            if name in msg.missing_keys:
                m.requires_grad = True
    else:
        for name, m in backbone.named_parameters():
            if 'block' in name:
                block_num = int(name.split('.')[1])
                if block_num >= args.grad_from_block:
                    m.requires_grad = True

    args.logger.info('model build')

    # --------------------
    # CONTRASTIVE TRANSFORM
    # --------------------
    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)
    # --------------------
    # DATASETS
    # --------------------
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(args.dataset_name,
                                                                                         train_transform,
                                                                                         test_transform,
                                                                                         args)

    # --------------------
    # SAMPLER
    # Sampler which balances labelled and unlabelled examples in each batch
    # --------------------
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sample_weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset))

    # --------------------
    # DATALOADERS
    # --------------------
    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False,
                              sampler=sampler, drop_last=True, pin_memory=True)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=256, shuffle=False, pin_memory=False)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    projector = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    model = nn.Sequential(backbone, projector).to(device)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)


    model_path_ = os.path.join(args.model_path_load, 'checkpoints/model.pt')
    #print(model_path)
    checkpoints = torch.load(model_path_)
    model.load_state_dict(checkpoints['model'])
    

    # ----------------------
    # TRAIN
    # ----------------------
    all_acc, old_acc, new_acc = test(model, test_loader_unlabelled, epoch=100,
                                     save_name='Train ACC Unlabelled', args=args)