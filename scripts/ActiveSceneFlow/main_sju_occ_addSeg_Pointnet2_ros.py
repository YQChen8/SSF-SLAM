#!/usr/bin/env python3

import argparse
from pathlib import Path
import importlib
import tempfile

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import numpy as np
from tensorboardX import SummaryWriter
from tqdm import tqdm

from ros_io import (DEFAULT_MODEL, cloud_message, load_tflow, model_file,
                    prepare_experiment, read_checkpoint, require_pointnet2,
                    solve_rt as slove_RT_by_SVD)

require_pointnet2()

from utils.datasets.my_carla import Batch
from TFlowV3_Occlussion import TFlow, multiScaleLoss

version_str = './TFlowV3_Occlussion.py'

import rospy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float64MultiArray
from pyquaternion import Quaternion
from sklearn.mixture import GaussianMixture
from collections import Counter
import matplotlib.pyplot as plt


def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace = True


class IOStream:
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
        nn.init.kaiming_normal_(m.weight.data)
    if classname.find('Conv1d') != -1:
        nn.init.kaiming_normal_(m.weight.data)


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def criterion(pred_flow, flow, mask=None):
    if mask is None:
        loss = torch.mean(torch.sum((pred_flow - flow) * (pred_flow - flow), dim=1) / 2.0)
    else:
        loss = torch.mean(mask * torch.sum((pred_flow - flow) * (pred_flow - flow), dim=1) / 2.0)
    return loss


def error(sf_pred, sf_gt, mask=None):
    sf_pred = sf_pred.permute(0, 2, 1).cpu().numpy()
    sf_gt = sf_gt.permute(0, 2, 1).cpu().numpy()
    if mask is None:
        mask = np.ones([sf_pred.shape[0], sf_pred.shape[1]])
    else:
        mask = mask.squeeze(-1).cpu().numpy()

    l2_norm = np.linalg.norm(sf_gt - sf_pred, axis=-1)
    sf_norm = np.linalg.norm(sf_gt, axis=-1)
    if mask is not None:
        l2_norm *= mask
        sf_norm *= mask
    # EPE3D = l2_norm.mean()
    mask_sum = np.sum(mask, 1)
    EPE3D = np.sum(l2_norm, 1) / (mask_sum + 1e-10)
    EPE3D = np.mean(EPE3D)

    relative_err = l2_norm / (sf_norm + 1e-10)

    acc3d_strict = np.sum(np.logical_or((l2_norm < 0.05) * mask, (relative_err < 0.05) * mask), axis=1).astype(float)
    acc3d_relax = np.sum(np.logical_or((l2_norm < 0.1) * mask, (relative_err < 0.1) * mask), axis=1).astype(float)
    outlier = np.sum(np.logical_or((l2_norm >= 0.3) * mask, (relative_err >= 0.1) * mask), axis=1).astype(float)

    acc3d_strict = acc3d_strict[mask_sum > 0] / mask_sum[mask_sum > 0]
    acc3d_strict = np.mean(acc3d_strict)
    acc3d_relax = acc3d_relax[mask_sum > 0] / mask_sum[mask_sum > 0]
    acc3d_relax = np.mean(acc3d_relax)
    outlier = outlier[mask_sum > 0] / mask_sum[mask_sum > 0]
    outlier = np.mean(outlier)

    return EPE3D, acc3d_strict, acc3d_relax, outlier


@torch.no_grad()
def test_one_epoch(args, net, test_loader, epoch=0):

    experiment_dir = args.pointnet_seg_root / "log" / "sem_seg" / args.log_dir
    model_logs = sorted((experiment_dir / "logs").glob("*"))
    model_name = model_logs[0].name.split(".")[0] if model_logs else args.seg_model
    sys.path.insert(0, str(args.pointnet_seg_root / "models"))
    module = importlib.import_module(model_name)
    classifier = module.get_model(2).cuda()
    checkpoint = read_checkpoint(experiment_dir / "checkpoints" / "best_model.pth")
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()

    # Keep plots separate from the external classifier and earlier runs.
    output_root = Path(args.model_dir) / args.exp_name
    visual_dir = Path(tempfile.mkdtemp(prefix="visual-", dir=output_root))
    rospy.loginfo("Writing PointNet plots to %s", visual_dir)
    net.eval()
    total_loss = 0
    total_epe = 0
    total_acc3d = 0
    total_acc3d_2 = 0
    outliers = 0
    c_total_epe = 0
    c_total_acc3d = 0
    c_total_acc3d_2 = 0
    c_outliers = 0
    num_examples = 0
    use_savefile = False
    use_publish_ros = True
    use_visual = True
    np_epe3d = []
    np_acc_s = []
    np_acc_r = []
    np_outlier = []
    total_time = 0.0
    with tqdm(enumerate(test_loader), total=len(test_loader), smoothing=0.9) as pbar:
        for i, data in enumerate(test_loader):
            # pc1, pc2, flow = data
            pc1 = data['sequence'][0]
            pc2 = data['sequence'][1]
            flow = data['ground_truth'][1]
            flow_gt_seg = data['mask'][0].flatten().numpy()
            # print(flow_gt_seg.shape)
            # print(type(flow_gt_seg))
            # exit()
            # pc1, pc2, flow, mask1 = data 
            pc1 = pc1.contiguous().cuda().float()
            pc2 = pc2.contiguous().cuda().float()

            pc1 = pc1.transpose(2, 1).contiguous()
            pc2 = pc2.transpose(2, 1).contiguous()

            flow = flow.contiguous().cuda().float()
            # flow,_,_,_ = torch.split(flow,2048,1) # 2048
            flow = flow.transpose(2, 1).contiguous()
            if args.dataset == 'Carla3D':
                mask1 = data['ground_truth'][0]
                mask1 = torch.ones([pc1.shape[0], pc1.shape[-1], 3]).contiguous().cuda()
            else:
                mask1 = mask1.cuda().float()

            batch_size = pc1.size(0)
            num_examples += batch_size

            # resample 10 times
            pred_flow_sum = torch.zeros(pc1.shape[0], 3, pc1.shape[-1]).cuda()
            pred_c_flow_sum = torch.zeros(pc1.shape[0], 3, pc1.shape[-1]).cuda()

            repeat_num = 1  # args.repeat_num
            if repeat_num > 1:
                for j in range(repeat_num):
                    # print(i)
                    perm = torch.randperm(pc1.shape[2])
                    points1_perm = pc1[:, :, perm]
                    points2_perm = pc2[:, :, perm]
                    pred_c_flow_sum = pred_c_flow_sum
                    with torch.no_grad():
                        # flow_pred, fps_pc1_idxs = net(points1_perm, points2_perm, feats1_perm, feats2_perm)
                        flow_pred, fps_pc1_idxs = net(points1_perm, points2_perm)
                    pred_flow_sum[:, :, perm] += flow_pred[0]
                    pred_flow_sum = pred_flow_sum
            else:
                with torch.no_grad():
                    # coarse_sf = torch.zeros_like(flow)
                    # flow_pred, fps_pc1_idxs = net(pc1, pc2, feats1, feats2)
                    flow_pred, fps_pc1_idxs = net(pc1, pc2)
                pred_flow_sum += flow_pred[0]

            pred_flow_sum /= repeat_num

            if use_savefile:
                name_fmt = "{:0>6}".format(str(i)) + '.npz'
                np_src = pc1.permute(0, 2, 1).squeeze(0).cpu().numpy()
                np_tgt = pc2.permute(0, 2, 1).squeeze(0).cpu().numpy()
                gt = flow.permute(0, 2, 1).squeeze(0).cpu().numpy()
                np_flow = pred_flow_sum.permute(0, 2, 1).cpu().detach().squeeze(0).numpy()
                np.savez('./results/' + name_fmt, pos1=np_src, pos2=np_tgt, flow=np_flow, gt=gt)
            if use_publish_ros:
                np_src = pc1.permute(0, 2, 1).squeeze(0).cpu().numpy()  # 这个是点云
                np_flow = pred_flow_sum.permute(0, 2, 1).cpu().detach().squeeze(0).numpy()  # 这个是网络算出来的场景流
                flow_gt = flow.permute(0, 2, 1).squeeze(0).cpu().numpy()  # 这个是场景流的真值


                velodyne_points_pub.publish(cloud_message(np_src, intensity=True))

                ################################################################ 发布点云、里程计、轨迹、地图

                # move_gt = data['ground_truth'][1].squeeze(1)
                # move_gt_seg = data['mask'][0].squeeze(1)
                # np_flow = np_flow.data.numpy()
                # np_flow_temp = np.concatenate([np_flow, np_flow, np_flow], axis=1)
                temp = np.pad(np_flow, ((0, 0), (0, 3)), 'constant')
                np_flow_temp = np.concatenate([np_src, temp], axis=1) # 点云+场景流一起喂进去分类
                # np_flow_temp = np.pad(np_src, ((0, 0), (0, 6)), 'constant')
                np_flow_temp = torch.Tensor(np_flow_temp).unsqueeze(0)
                np_flow_temp= np_flow_temp.float().cuda()
                np_flow_temp = np_flow_temp.transpose(2, 1)

                seg_pred, trans_feat = classifier(np_flow_temp)
                pred_val = seg_pred.contiguous().cpu().data.numpy()
                pred_seg = np.argmax(pred_val, 2).flatten()

                bg_index = np.argwhere(pred_seg == 0).flatten()  # 找出背景label所在的索引

                target = np_src[bg_index] + np_flow[bg_index]
                source = np_src[bg_index]

                R, t = slove_RT_by_SVD(target, source)
                q = Quaternion(matrix=R)
                q = [q.x, q.y, q.z, q.w]
                t = t.flatten()

                para_t_q = np.hstack((t, q))
                para_t_q = Float64MultiArray(data=para_t_q)
                odom_pub.publish(para_t_q)
                # print(para_t_q)
                ####################################################################可视化分类结果#######################
                if use_visual:
                    fig, ax = plt.subplots(2, 3, figsize=(30, 20))
                    map_color = {0: 'r', 1: 'g'}
                    map_size = {0: 0.5, 1: 5}
                    ########################################同时画一下聚类分类的结果##################################
                    GM_move_gt = np.concatenate((np_flow, np_src), axis=1)
                    GM_model = GaussianMixture(n_components=2)
                    # print(move_dis.shape)
                    # 调用 fit 方法对数据进行聚类，先用高斯模糊算法，感觉效果比较好
                    GM_all_label = GM_model.fit_predict(GM_move_gt)  # 这个是所有分类
                    # print(Counter(all_label))
                    GM_bg_label = Counter(GM_all_label).most_common(1)[0][0]  # 找出出现最多的label作为背景label
                    # print('Most label\n', bg_label)  # 调用Counter函数
                    GM_bg_label_index = np.argwhere(GM_all_label == GM_bg_label).flatten()  # 找出背景label所在的索引
                    # print(bg_label_index.shape)
                    # GM_bg_label_index = GM_bg_label_index[0: -1:10]
                    # print(bg_label_index.shape)
                    # exit()
                    # print(bg_index)
                    GM_all_label = np.ones_like(GM_all_label)  # 更新所有分类数组
                    GM_all_label[GM_bg_label_index] = 0  # 把背景直接二分类，背景标为0
                    color = list(map(lambda x: map_color[x], GM_all_label))
                    size = list(map(lambda x: map_size[x], GM_all_label))
                    ax[0][0].set_xlim(-100, 100)
                    ax[0][0].set_ylim(-100, 100)
                    ax[1][0].set_xlim(-20, 20)
                    ax[1][0].set_ylim(-20, 20)
                    ax[0][0].scatter(np_src[:, 0], np_src[:, 1], c=color, s=size)
                    ax[1][0].scatter(np_flow[:, 0], np_flow[:, 1], c=color, s=size)  # 绘制原始数据点，颜色按照聚类标签区分

                    ########################################下面是网络分类##################################
                    color = list(map(lambda x: map_color[x], pred_seg))
                    size = list(map(lambda x: map_size[x], pred_seg))
                    ax[0][1].set_xlim(-100, 100)
                    ax[0][1].set_ylim(-100, 100)
                    ax[1][1].set_xlim(-20, 20)
                    ax[1][1].set_ylim(-20, 20)
                    ax[0][1].scatter(np_src[:, 0], np_src[:, 1], c=color, s=size)
                    ax[1][1].scatter(np_flow[:, 0], np_flow[:, 1], c=color, s=size)  # 绘制原始数据点，颜色按照聚类标签区分
                    # ax.scatter3D(points[:, 0], points[:, 1], points[:, 2], c=kmeans.labels_)  # 绘制原始数据点，颜色按照聚类标签区分
                    # # ax.scatter3D(move_gt[:, 0], move_gt[:, 1], move_gt[:, 2], c=color)  # 绘制原始数据点，颜色按照聚类标签区分
                    # plt.subplot(211)
                    # plt.show()  # 显示图像
                    # my_accuracy_score(move_gt_seg, all_label)
                    # my_accuracy_score(move_gt_seg, all_label_test)
                    # exit()
                    # exit()python plt.scatter 透明度
                    color = list(map(lambda x: map_color[x], flow_gt_seg))
                    size = list(map(lambda x: map_size[x], flow_gt_seg))
                    # color = list(map(lambda x: map_color[x], move_gt_seg))
                    ax[0][2].set_xlim(-100, 100)
                    ax[0][2].set_ylim(-100, 100)
                    ax[1][2].set_xlim(-20, 20)
                    ax[1][2].set_ylim(-20, 20)
                    ax[0][2].scatter(np_src[:, 0], np_src[:, 1], c=color, s=size)
                    ax[1][2].scatter(np_flow[:, 0], np_flow[:, 1], c=color, s=size)  # 绘制原始数据点，颜色按照聚类标签区分
                    # plt.subplot(212)
                    fig.tight_layout()
                    plt.savefig(visual_dir / f"{i}.jpg")
                    plt.close('all') #关闭传入的 figure 对象


            # if flow is not None:
            if repeat_num > 1:
                loss = criterion(pred_flow_sum, flow)
            else:
                loss = multiScaleLoss(flow_pred, flow, mask1, fps_pc1_idxs)
                # loss = multiScaleLoss(flow_pred, flow, fgrnd_inds_s.cuda(), fps_pc1_idxs)

            total_loss += loss.item() * batch_size
            epe_3d, acc_3d, acc_3d_2, outlier = error(pred_flow_sum, flow)

            np_epe3d.append(epe_3d)
            np_acc_s.append(acc_3d)
            np_acc_r.append(acc_3d_2)
            np_outlier.append(outlier)

            total_epe += epe_3d * batch_size
            total_acc3d += acc_3d * batch_size
            total_acc3d_2 += acc_3d_2 * batch_size
            outliers += outlier * batch_size

            # print('batch EPE 3D: %f\tACC 3D: %f\tACC 3D 2: %f' % (epe_3d, acc_3d, acc_3d_2))
            # total_loss += loss.item() * batch_size
            pbar.set_postfix({blue('Loss'): '{0:1.5f}'.format(total_loss * 1.0 / num_examples)})  # 输入一个字典，显示实验指标
            pbar.update(1)
        plt.close('all')
    # plt.ioff()  # 关闭画图的窗口
    # plt.show()
    # print('Total Time Consuming is %.4f, '%(total_time / num_examples))
    plt.show()
    boardio.add_scalar('Eval/EPE_3d', total_epe * 1.0 / num_examples, epoch)
    boardio.add_scalar('Eval/ACC_3d', total_acc3d * 1.0 / num_examples, epoch)
    boardio.add_scalar('Eval/ACC_3d_2', total_acc3d_2 * 1.0 / num_examples, epoch)
    boardio.add_scalar('Eval/Outlier', outliers * 1.0 / num_examples, epoch)
    boardio.add_scalar('Eval/Mean_loss', total_loss * 1.0 / num_examples, epoch)
    # file_path = args.dataset_path + '/results'
    # np.savez(file_path, epe3d=np_epe3d, acc3d=np_acc_s, acc3dr=np_acc_r, outlier=np_outlier)
    return total_loss * 1.0 / num_examples, total_epe * 1.0 / num_examples, total_acc3d * 1.0 / num_examples, total_acc3d_2 * 1.0 / num_examples, outliers * 1.0 / num_examples


def train_one_epoch(args, net, train_loader, opt, epoch=0):
    net.train()
    num_examples = 0
    total_loss = 0.0
    epoch_loss = 0.0
    data_size = len(train_loader)
    step = 100  # args.step

    with tqdm(enumerate(train_loader), total=len(train_loader)) as pbar:
        for i, data in enumerate(train_loader):
            pc1 = data['sequence'][0]
            pc2 = data['sequence'][1]

            flow = data['ground_truth'][1]
            # pc1, pc2, flow, mask1 = data
            pc1 = pc1.contiguous().cuda().float()
            pc2 = pc2.contiguous().cuda().float()

            pc1 = pc1.transpose(2, 1).contiguous()
            # pc2,_,_,_ = torch.split(pc2,2048,1) # 2048
            pc2 = pc2.transpose(2, 1).contiguous()

            flow = flow.contiguous().cuda().float()
            # flow,_,_,_ = torch.split(flow,2048,1) # 2048
            flow = flow.transpose(2, 1).contiguous()
            # mask1,_,_,_ = torch.split(mask1,2048,1) # 2048
            if args.dataset == 'Carla3D':
                mask1 = data['ground_truth'][0]
                mask1 = torch.ones([pc1.shape[0], pc1.shape[-1], 3]).contiguous().cuda()
            else:
                mask1 = mask1.cuda().float()

            batch_size = pc1.size(0)
            opt.zero_grad()
            num_examples += batch_size
            # pred_flows, fps_pc1_idxs = net(pc1, pc2, feats1, feats2)
            pred_flows, fps_pc1_idxs = net(pc1, pc2)

            loss = multiScaleLoss(pred_flows, flow, mask1, fps_pc1_idxs)
            # epe_3d, acc_3d, acc_3d_2, outlier = error(pred_flows[0].detach(), flow, mask1)
            loss.backward()
            opt.step()
            total_loss += loss.item() * batch_size
            # total_loss += (loss.item() + 0.1 * lr_loss.item() + 0.01 * sp_loss2.item()) * batch_size
            epoch_loss += loss.item() * batch_size

            if (i + 1) % step == 0:
                epoch_cnt = epoch * np.round(data_size / step) + (i + 1) / step - 1
                # print("%s: %d, %s: %f" % (blue('Epoch'), epoch_cnt, blue('mean loss'), epoch_loss / step / batch_size))
                # out_str = 'Train/Epoch' + str(args.step) + '_loss'
                out_str = 'Train/Epoch100' + '_loss'
                boardio.add_scalar(out_str, epoch_loss / step / batch_size, epoch_cnt)
                epoch_loss = 0.0
            # print("%s: %d, %s: %f" % (blue('Epoch'), i, blue('mean loss'), total_loss * 1.0 / num_examples))
            pbar.set_postfix({blue('Loss'): '{0:1.5f}'.format(total_loss * 1.0 / num_examples)})  # 输入一个字典，显示实验指标
            pbar.update(1)

    boardio.add_scalar('Train/Loss', total_loss * 1.0 / num_examples, epoch)
    for param_group in opt.param_groups:
        lr = float(param_group['lr'])
        break
    boardio.add_scalar('Train/learning_rate', lr, epoch)
    return total_loss * 1.0 / num_examples


def test(args, net, test_loader, boardio, textio):
    test_loss, epe, acc, acc_2, outlier = test_one_epoch(args, net, test_loader)
    textio.cprint('==FINAL TEST==')
    textio.cprint(
        'mean test loss: %f\tEPE 3D: %f\tACC 3D: %f\tACC 3D 2: %f\tOutlier: %f' % (test_loss, epe, acc, acc_2, outlier))


def exp_lr_scheduler(optimizer, global_step, init_lr, decay_steps, decay_rate, lr_clip, staircase=True):
    """Decay learning rate by a factor of 0.1 every lr_decay_epoch epochs."""
    if staircase:
        lr = init_lr * decay_rate ** (global_step // decay_steps)
    else:
        lr = init_lr * decay_rate ** (global_step / decay_steps)
    lr = max(lr, lr_clip)

    if global_step % decay_steps == 0:
        print('LR is set to {}'.format(lr))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


def train(args, net, train_loader, test_loader, boardio, textio):
    if args.use_sgd:
        print("Use SGD")
        opt = optim.SGD(net.parameters(), lr=args.lr * 100, momentum=args.momentum, weight_decay=1e-4)
    else:
        print("Use Adam")
        opt = optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)

    # scheduler = MultiStepLR(opt, milestones=[75, 150, 200], gamma=0.1)

    # scheduler = StepLR(opt, 80, gamma=0.7)
    # Refine
    # scheduler = StepLR(opt, 40, gamma=0.8)

    best_test_loss = np.inf
    for epoch in range(args.epochs):
        global_step = epoch * len(train_loader) * args.batch_size
        lr = exp_lr_scheduler(opt, global_step, args.lr, args.decay_steps, args.decay_rate, 0.00001, staircase=True)
        textio.cprint('==epoch: %d==' % epoch)
        textio.cprint('==global_step: %d==' % global_step)
        textio.cprint('==learning_rate: %f==' % lr)
        train_loss = train_one_epoch(args, net, train_loader, opt, epoch)
        textio.cprint('mean train EPE loss: %f' % train_loss)

        test_loss, epe, acc, acc_2, outlier = test_one_epoch(args, net, test_loader, epoch)
        textio.cprint(
            '%s: %f\tEPE 3D: %f\tACC 3D: %f\tACC 3D 2: %f\tOutlier: %f' % (
                blue('mean test loss'), test_loss, epe, acc, acc_2, outlier))
        if best_test_loss >= epe:
            best_test_loss = epe
            # textio.cprint('best test loss till now: %f' % best_test_loss)
            if torch.cuda.device_count() > 1:
                torch.save(net.module.state_dict(), '%s%s/models/model.best.t7' % (args.model_dir, args.exp_name))
            else:
                torch.save(net.state_dict(), '%s%s/models/model.best.t7' % (args.model_dir, args.exp_name))
        textio.cprint('%s till now: %f' % (red('best test loss'), best_test_loss))
        # scheduler.step()

    if torch.cuda.device_count() > 1:
        torch.save(net.module.state_dict(), '%s%s/models/model.best.final.t7' % (args.model_dir, args.exp_name))
    else:
        torch.save(net.state_dict(), '%s%s/models/model.best.final.t7' % (args.model_dir, args.exp_name))


def main():
    global velodyne_points_pub
    global odom_pub
    rospy.init_node('velodyne_points_odometry_node', anonymous=True)
    velodyne_points_pub = rospy.Publisher('velodyne_points', PointCloud2, queue_size=100)
    odom_pub = rospy.Publisher('frame_odom1', Float64MultiArray, queue_size=100)  # 里程计话题发布者
    rate = rospy.Rate(10)  # 10hz
    rospy.loginfo("\033[1;32m----> PointCloudOdometry Started.\033[0m")

    parser = argparse.ArgumentParser(description='Point Cloud Registration')
    # parser.add_argument('--exp_name', type=str, default='exp', metavar='N', help='Name of the experiment')
    parser.add_argument('--exp_name', type=str, default='TFlow_carla4_finetune', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--model', type=str, default='TFlow', metavar='N',
                        choices=['TFlow'],
                        help='Model to use, [TFlow]')
    parser.add_argument('--dataset', type=str, default='Carla3D', metavar='N',
                        help='Name of the dataset mode:[HPLFlowNet, FlowNet3D, Carla3D]')
    parser.add_argument('--dataset_cls', type=str, default='Carla3D',
                        metavar='N', choices=['Kitti', 'FT3D', 'Carla3D'],
                        help='dataset to use: [Kitti, FT3D, Carla]')
    parser.add_argument('--n_points', type=int, default=8192,
                        help='Point Number [default: 8192]')
    parser.add_argument('--n_iter', type=int, default=9)
    parser.add_argument('--act_steps', type=int, default=3)
    parser.add_argument('--repeat_num', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.5, metavar='N',
                        help='Dropout ratio in transformer')
    parser.add_argument('--batch_size', type=int, default=1, metavar='batch_size',
                        help='batch size')
    parser.add_argument('--test_batch_size', type=int, default=1, metavar='batch_size',
                        help='batch size')
    parser.add_argument('--epochs', type=int, default=600, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', action='store_true', default=False,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--decay_steps', type=float, default=600000, metavar='M',
                        help='SGD momentum (default: 200000)')
    parser.add_argument('--decay_rate', type=float, default=0.7, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1234, metavar='S',
                        help='random seed (default: 1234)')
    parser.add_argument('--eval', action='store_true', default=True,
                        help='evaluate the model')
    parser.add_argument('--dataset_path', default=rospy.get_param('~DATASET_PATH', None),
                        help='CARLA recording root or sequence directory')
    parser.add_argument('--param_config', type=str, default='configs/config_train.yaml', metavar='N',
                        help='Dataset config file path')
    parser.add_argument('--model_dir', type=str, default='checkpoints/', metavar='N',
                        help='Pretrained model path')
    parser.add_argument('--pretrained', action='store_true', default=False,
                        help='load pretrained model for training')
    parser.add_argument('--rm_history', type=bool, default=True, metavar='N',
                        help='Prepare a new experiment directory for training')
    parser.add_argument('--use_ot', type=bool, default=False, metavar='N',
                        help='Whether to estimtate the foreground motion fields')
    parser.add_argument('--step', type=int, default=100, metavar='S',
                        help='TensorBoard interval (default: 100)')
    parser.add_argument('--n_workers', type=int, default=4, metavar='S',
                        help='number of data loader workers (default: 4)')
    parser.add_argument('--model_path', default=rospy.get_param('~MODEL_PATH', None),
                        help='TFlow checkpoint file or directory containing model.best.t7')
    parser.add_argument('--log_freq', type=int, default=10)
    parser.add_argument('--plot_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--val_files_num', type=int, default=282)
    # eval setting
    parser.add_argument('--eval_plot_freq', type=int, default=10)
    parser.add_argument('--random_dataset', action='store_true', default=True,
                        help='Use a shared input root for both data splits')

    parser.add_argument('--seg_model', type=str, default='my_pointnet2_sem_seg',
                        help='model name [default: pointnet_sem_seg]')
    parser.add_argument('--log_dir', type=str, default='my_pointnet2_sem_seg', help='Log path [default: None]')
    # parser.add_argument('--optimizer', type=str, default='Adam', help='Adam or SGD [default: Adam]')
    ##################################################################################################################
    args, unknown = parser.parse_known_args()
    if not args.dataset_path:
        parser.error("Set DATASET_PATH or --dataset_path")
    args.dataset_path = os.path.expanduser(args.dataset_path)
    args.model_dir = os.path.join(os.path.expanduser(args.model_dir), "")
    if args.eval:
        args.rm_history = False
        if args.batch_size != 1:
            parser.error("ROS publishing requires --batch_size 1")
        args.model_path = str(model_file(args.model_path))
    default_root = Path(__file__).resolve().parent / "Pointnet_Pointnet2_pytorch-master"
    args.pointnet_seg_root = Path(rospy.get_param("~POINTNET_SEG_ROOT", str(default_root))).expanduser()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    device_ids = [0]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    # torch.autograd.set_detect_anomaly(True)f

    global blue
    blue = lambda x: '\033[1;32m' + x + '\033[0m'
    global red
    red = lambda x: '\033[1;35m' + x + '\033[0m'
    global boardio

    prepare_experiment(args, version_str)
    if args.eval:
        file_dir = args.model_dir + args.exp_name + '/eval/'
        if not os.path.exists(file_dir):
            os.makedirs(file_dir)
    else:
        file_dir = args.model_dir + args.exp_name

    boardio = SummaryWriter(log_dir=file_dir)
    global textio
    textio = IOStream(file_dir + '/run.log')
    textio.cprint(str(args))
    # Path to dataset

    if args.dataset == 'HPLFlowNet':
        if args.dataset_cls == 'FT3D':
            from utils.datasets.flyingthings3d_hplflownet import FT3D
            # lr_lambda = lambda epoch: 1.0 if epoch < 50 else 0.1
            # dataset = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode="train")
            # test_dataset = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode=mode)
        elif args.dataset_cls == 'Kitti':
            from utils.datasets.kitti_hplflownet import Kitti
            # dataset = Kitti(root_dir=args.dataset_path, nb_points=args.n_points, mode="train")
            # test_dataset = Kitti(root_dir=args.dataset_path, nb_points=args.n_points, mode=mode)
    elif args.dataset == 'FlowNet3D':
        if args.dataset_cls == 'FT3D':
            from utils.datasets.flyingthings3d_flownet3d import FT3D
            # lr_lambda = lambda epoch: 1.0 if epoch < 340 else 0.1
            # dataset = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode="train")
            # test_dataset = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode=mode)
        elif args.dataset_cls == 'Kitti':
            from utils.datasets.kitti_flownet3d import Kitti
    elif args.dataset == 'Carla3D':
        from utils.datasets.my_carla import CARLA3D
    else:
        raise ValueError("Invalid dataset name: " + args.dataset)

    # Training dataset
    # ft3d_train = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode="train", timeout=2)
    use_test = True
    mode = "test" if use_test else "val"
    assert mode == "val" or mode == "test", "Problem with mode " + mode
    if args.dataset_cls == 'FT3D':
        dataset = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode="train")
        test_dataset = FT3D(root_dir=args.dataset_path, nb_points=args.n_points, mode=mode)
    elif args.dataset_cls == 'Kitti':
        dataset = Kitti(root_dir=args.dataset_path, nb_points=args.n_points, mode="train")
        test_dataset = Kitti(root_dir=args.dataset_path, nb_points=args.n_points, mode="val")
    elif args.dataset_cls == 'Carla3D':
        # npoints = 40000
        use_fg_inds = True
        if args.random_dataset:
            dataset = CARLA3D(root_dir=args.dataset_path, nb_points=args.n_points, mode="train",
                              use_fg_inds=use_fg_inds)
            test_dataset = CARLA3D(root_dir=args.dataset_path, nb_points=args.n_points, mode="test",
                                   use_fg_inds=use_fg_inds)
        else:
            dataset = CARLA3D(root_dir=args.dataset_path + 'train/', nb_points=args.n_points, mode="train",
                              use_fg_inds=use_fg_inds)
            test_dataset = CARLA3D(root_dir=args.dataset_path + 'val/', nb_points=args.n_points, mode="test",
                                   use_fg_inds=use_fg_inds)
    else:
        raise ValueError("Invalid dataset_cls name: " + args.dataset_cls)

    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size, shuffle=True, num_workers=args.n_workers, pin_memory=True,
        collate_fn=Batch, drop_last=True, timeout=0, persistent_workers=args.n_workers > 0)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size, shuffle=False, num_workers=args.n_workers, pin_memory=True,
        collate_fn=Batch, drop_last=False, timeout=0, persistent_workers=args.n_workers > 0)

    if args.model == 'TFlow':
        net = TFlow(npoint=args.n_points).cuda()
        # net.apply(weights_init)

        net = nn.DataParallel(net, device_ids=device_ids)
        rospy.loginfo("TFlow device IDs: %s", device_ids)

        if args.eval or args.pretrained:
            checkpoint = model_file(args.model_path or DEFAULT_MODEL)
            rospy.loginfo("Loading TFlow checkpoint %s", checkpoint)
            load_tflow(net, checkpoint)
    else:
        raise ValueError("Unknown model: " + args.model)

    if args.eval:
        test(args, net, test_loader, boardio, textio)
    else:
        train(args, net, train_loader, test_loader, boardio, textio)

    boardio.close()
    textio.close()


if __name__ == '__main__':
    main()
