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
import tensorboard
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch.nn.functional as F
import random
from models.custom_modules import Block, Attention
import time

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


def calculate_cls_loss(student_out, class_labels, mask_lab):
    # clustering, sup
    sup_logits = torch.cat([f[mask_lab] for f in (student_out / 0.1).chunk(2)], dim=0)
    sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
    cls_loss = nn.CrossEntropyLoss()(sup_logits, sup_labels)
    return cls_loss


def calculate_cluster_loss(student_out, epoch, cluster_criterion):
    teacher_out = student_out.detach()
    # clustering, unsup
    cluster_loss = cluster_criterion(student_out, teacher_out, epoch)
    avg_probs = (student_out / 0.1).softmax(dim=1).mean(dim=0)
    me_max_loss = - torch.sum(torch.log(avg_probs ** (-avg_probs))) + math.log(float(len(avg_probs)))
    cluster_loss += args.memax_weight * me_max_loss
    return cluster_loss


def calculate_contrastive_loss(student_proj):
    # represent learning, unsup
    contrastive_logits, contrastive_labels = info_nce_logits(features=student_proj)
    contrastive_loss = torch.nn.CrossEntropyLoss()(contrastive_logits, contrastive_labels)
    return contrastive_loss


def calculate_sup_con_loss(student_proj, class_labels, mask_lab):
    # representation learning, sup
    student_proj = torch.cat([f[mask_lab].unsqueeze(1) for f in student_proj.chunk(2)], dim=1)
    student_proj = torch.nn.functional.normalize(student_proj, dim=-1)
    sup_con_labels = class_labels[mask_lab]
    sup_con_loss = SupConLoss()(student_proj, labels=sup_con_labels)
    return sup_con_loss


def return_pos_neg_pairs(feat):
    feat_detach = feat.detach()
    feat_norm = feat_detach / torch.norm(feat_detach, 2, 1, keepdim=True)
    cosine_dist = torch.mm(feat_norm, feat_norm.t())

    _, pos_idx = torch.topk(cosine_dist, 2, dim=1)
    pos_idx = pos_idx[:, 1].cpu().numpy()
    _, neg_idx = torch.topk(-cosine_dist, 1, dim=1)
    neg_idx = neg_idx[:, 0].cpu().numpy()
    return pos_idx, neg_idx


def calculate_orca_loss(prob, prob2, pos_idx, neg_idx, args):
    triplet_loss = nn.TripletMarginLoss(margin=0.4)
    prob, prob2 = F.normalize(prob, dim=1, p=2), F.normalize(prob2, dim=1, p=2)

    loss = triplet_loss(prob, prob2[pos_idx], prob2[neg_idx])
    return loss




# add other constraints
# topk expert

def calculate_ra(list_assign, student_feat, student_out, class_labels, mask_lab, args):
    out_cls = student_out.argmax(dim=-1)[:2 * args.batch_size]
    out_cls[:args.batch_size][mask_lab] = class_labels[mask_lab]
    out_cls[args.batch_size:][mask_lab] = class_labels[mask_lab]
    # lr_rounte
    if args.moe_num > 0:
        I_norm = torch.ones(args.moe_num, device=out_cls.device)  # wrong in the previous version
        I_norm = I_norm / I_norm.sum()

    I_1d = out_cls < args.num_labeled_classes

    if args.ra == 'ra':
        I = torch.zeros(2, args.moe_num, device=out_cls.device)

        I[0, :args.moe_mark] = 1.
        I[0, args.moe_mark:] = 0
        I[0] = I[0] / I[0].sum()
        I[1, args.moe_mark:] = 1.
        I[1, :args.moe_mark] = 0
        I[1] = I[1] / I[1].sum()
    else:
        I = None

    loss_ra = 0.

    for idx, ass in enumerate(list_assign):
        ass = F.softmax(ass / 0.1, dim=-1)

        if args.ra == 'ra':
            if I_1d.sum() == len(I_1d):
                loss_ra += args.alpha * (F.kl_div(ass[I_1d].mean(0).log(), I[0]))
            else:
                loss_ra += args.alpha * (F.kl_div(ass[I_1d].mean(0).log(), I[0]) + \
                                                     F.kl_div(ass[~I_1d].mean(0).log(), I[1]))
            loss_ra += args.beta * F.kl_div(ass.mean(0).log(), I_norm ) #
        elif args.ra == 'uniform':
            loss_ra += args.beta * F.kl_div(ass.mean(0).log(), I_norm)  #
        else:
            loss_ra += 0.

    return loss_ra

def train(student, train_loader, test_loader, unlabelled_train_loader, args):
    params_groups = get_params_groups(student, args)
    optimizer = SGD(params_groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    fp16_scaler = None
    if args.fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 1e-3,
    )

    cluster_criterion = DistillLoss(
        args.warmup_teacher_temp_epochs,
        args.epochs,
        args.n_views,
        args.warmup_teacher_temp,
        args.teacher_temp,
    )

    # # inductive
    # best_test_acc_lab = 0
    # # transductive
    # best_train_acc_lab = 0
    # best_train_acc_ubl = 0
    # best_train_acc_all = 0

    pre_batch_data = []

    for epoch in range(args.epochs):
        loss_record = AverageMeter()

        student.train()
        time_start = time.time()
        for batch_idx, batch in enumerate(train_loader):
            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]

            class_labels, mask_lab = class_labels.cuda(non_blocking=True), mask_lab.cuda(non_blocking=True).bool()
            images = torch.cat(images, dim=0).cuda(non_blocking=True)

            with torch.cuda.amp.autocast(fp16_scaler is not None):
                student_feat, student_proj, student_out, list_assign = student(images)

                student_feat, _ = student_feat.chunk(2)
                loss_cv = calculate_ra(list_assign, student_feat, student_out, class_labels, mask_lab, args)

                cls_loss = calculate_cls_loss(student_out, class_labels, mask_lab)
                cluster_loss = calculate_cluster_loss(student_out, epoch, cluster_criterion)
                contrastive_loss = calculate_contrastive_loss(student_proj)
                sup_con_loss = calculate_sup_con_loss(student_proj, class_labels, mask_lab)

                pstr = ''
                pstr += f'cls_loss: {cls_loss.item():.4f} '
                pstr += f'cluster_loss: {cluster_loss.item():.4f} '
                pstr += f'sup_con_loss: {sup_con_loss.item():.4f} '
                pstr += f'contrastive_loss: {contrastive_loss.item():.4f} '

                loss = 0
                loss += ((1 - args.sup_weight) * cluster_loss + args.sup_weight * cls_loss) # / 4
                loss += (1 - args.sup_weight) * contrastive_loss + args.sup_weight * sup_con_loss

                loss += loss_cv

            # Train acc
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad()
            if fp16_scaler is None:
                loss.backward()
                optimizer.step()
            else:
                fp16_scaler.scale(loss).backward()
                fp16_scaler.step(optimizer)
                fp16_scaler.update()

            if batch_idx % args.print_freq == 0:
                args.logger.info('Epoch: [{}][{}/{}]\t loss {:.5f}\t {}'
                                 .format(epoch, batch_idx, len(train_loader), loss.item(), pstr))
        # print(time.time() - time_start)
        args.logger.info('Train Epoch: {} Avg Loss: {:.4f} '.format(epoch, loss_record.avg))

        args.logger.info('Testing on unlabelled examples in the training data...')
        # time_start = time.time()
        all_acc, old_acc, new_acc = test(student, unlabelled_train_loader, epoch=epoch,
                                         save_name='Train ACC Unlabelled', args=args)
        # print(time.time() - time_start)
        # args.logger.info('Testing on disjoint test set...')
        # all_acc_test, old_acc_test, new_acc_test = test(student, test_loader, epoch=epoch, save_name='Test ACC', args=args)
        # args.writer.add_scalar('Train/loss', loss_record.avg, epoch)
        args.writer.add_scalar('Train/All', all_acc, epoch)
        args.writer.add_scalar('Train/Old', old_acc, epoch)
        args.writer.add_scalar('Train/New', new_acc, epoch)
        args.logger.info('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))
        # args.logger.info('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test, new_acc_test))

        # Step schedule
        exp_lr_scheduler.step()

        save_dict = {
            'model': student.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1,
        }

        # if epoch in list(range(19,200,20)):
        #     torch.save(save_dict, args.model_path[:-3] + str(epoch) + f'.pt')
        torch.save(save_dict, args.model_path)
        args.logger.info("model saved to {}.".format(args.model_path))

        # if old_acc_test > best_test_acc_lab:
        #
        #     args.logger.info(f'Best ACC on old Classes on disjoint test set: {old_acc_test:.4f}...')
        #     args.logger.info('Best Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))
        #
        #     torch.save(save_dict, args.model_path[:-3] + f'_best.pt')
        #     args.logger.info("model saved to {}.".format(args.model_path[:-3] + f'_best.pt'))
        #
        #     # inductive
        #     best_test_acc_lab = old_acc_test
        #     # transductive
        #     best_train_acc_lab = old_acc
        #     best_train_acc_ubl = new_acc
        #     best_train_acc_all = all_acc
        #
        # args.logger.info(f'Exp Name: {args.exp_name}')
        # args.logger.info(f'Metrics with best model on test set: All: {best_train_acc_all:.4f} Old: {best_train_acc_lab:.4f} New: {best_train_acc_ubl:.4f}')


def test(model, test_loader, epoch, save_name, args):
    model.eval()

    preds, targets = [], []
    mask = np.array([])
    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):
        images = images.cuda(non_blocking=True)
        with torch.no_grad():
            _, _, logits, _ = model(images)
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(label.cpu().numpy())
            mask = np.append(mask,
                             np.array([True if x.item() in range(len(args.train_classes)) else False for x in label]))

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask,
                                                    T=epoch, eval_funcs=args.eval_funcs, save_name=save_name,
                                                    args=args)

    return all_acc, old_acc, new_acc


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='cluster', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    # parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2', 'v2p'])
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    parser.add_argument('--dataset_name', type=str, default='cub',
                        help='options: cifar10, cifar100, imagenet_100, cub, scars, fgvc_aricraft, herbarium_19')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', action='store_true', default=True)

    parser.add_argument('--grad_from_block', type=int, default=6, help='The lowest index of blocks inserted adapters. ')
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

    parser.add_argument('--ffn_num', default=64, type=int, help='The bottleneck dimension. ')
    parser.add_argument('--vpt_num', default=-1, type=int)
    parser.add_argument('--scale', default="0.4", type=str)
    parser.add_argument('--lr_rounte', default=1e-1, type=float)
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--moe_num', default=8, type=int, help='The expert count. ')
    parser.add_argument('--ra', default='none', type=str, help='The selection of routing assignment constraint, set ra to utilize the compete constraint.' )
    parser.add_argument('--alpha', default=1., type=float, help='The balancing factor alpha.')
    parser.add_argument('--beta', default=1e-1, type=float, help='The balancing factor beta.')
    parser.add_argument('--temperature_r', default=5, type=float, help='The temperature of expert assignment.')

    # memory_monitor(memory_gpu=22000)

    # ----------------------
    # INIT
    # ----------------------
    args = parser.parse_args()
    device = torch.device('cuda:0')
    args = get_class_splits(args)
    args.moe_mark = args.moe_num // 2
    args.ffn_num = args.ffn_num * args.moe_num if args.moe_num > 0 else args.ffn_num 

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)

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
        moe_mark=args.moe_mark,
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
    # backbone_dino = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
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
    # test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers,
    #                                   batch_size=256, shuffle=False, pin_memory=False)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    projector = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    model = nn.Sequential(backbone, projector).to(device)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)


    # ----------------------
    # TRAIN
    # ----------------------
    # train(model, train_loader, test_loader_labelled, test_loader_unlabelled, args)
    train(model, train_loader, None, test_loader_unlabelled, args)
