import sys
import os
import torch

# 将路径添加到 Python 搜索路径
sys.path.append("/mnt/petrelfs/renchengwei/Self-Forcing-Plus/modelPI3")
import torchvision
import torchvision.io as io
from Pi3.pi3.models.pi3 import Pi3
from Pi3.pi3.utils.basic import load_images_as_tensor
from einops import rearrange
import torch.nn.functional as F
from transform import proj_pointmap_with_rgb_to_new_view, proj_pointmap_with_rgb_to_new_m_view, pointmap_src2dst, relpointmap2ndc, recover_focal_shift, proj_pointmap_with_rgb_to_new_m_view_efficient, pointmap_src2dst_efficient
from forward_warp_utils_pytorch import forward_warp
import utils3d
import random
import cv2
import numpy as np
import torchvision.transforms.functional as TF
from generate_traj.generate_traj import Spiral
# def video_to_tensor(video_path, target_size=None):
#     """
#     将单个视频转换为形状为 (b=1, v, 3, h, w) 的PyTorch张量
    
#     参数:
#         video_path: 视频文件路径
#         target_size: 可选，元组 (h, w)，指定帧的目标尺寸，不指定则使用原始尺寸
    
#     返回:
#         tensor: 形状为 (1, v, 3, h, w) 的张量，值范围 [0, 1]，数据类型为float32
#         frame_count: 视频的总帧数
#     """
#     # 打开视频文件
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise ValueError(f"无法打开视频文件: {video_path}")
    
#     frames = []
#     while True:
#         # 读取一帧
#         ret, frame = cap.read()
#         if not ret:
#             break  # 读取完毕
        
#         # 转换BGR（OpenCV默认）为RGB
#         frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
#         # 调整尺寸（如果指定）
#         if target_size is not None:
#             h, w = target_size
#             frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        
#         frames.append(frame)
    
#     cap.release()  # 释放资源
#     frame_count = len(frames)
#     if frame_count == 0:
#         raise ValueError("视频中未读取到任何帧")
    
#     # 转换为numpy数组 (v, h, w, 3)
#     frames_np = np.stack(frames, axis=0)
    
#     # 转换为PyTorch张量并调整维度顺序为 (v, 3, h, w)
#     # 同时将值从 [0, 255] 归一化到 [0, 1]
#     frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
    
#     # 增加batch维度 (1, v, 3, h, w)
#     final_tensor = frames_tensor.unsqueeze(0)
#     return final_tensor
import cv2
import numpy as np
import torch
import random

def video_to_tensor(video_path, target_size=None, target_frames=81):
    """
    将单个视频转换为形状为 (b=1, v=81, 3, h, w) 的PyTorch张量。
    若帧数不足81，则复制后几帧补齐；若帧数超过81，则随机丢弃多余帧。
    
    参数:
        video_path: 视频文件路径
        target_size: 可选，(h, w)，指定帧的目标尺寸
        target_frames: 目标帧数，默认81
    
    返回:
        tensor: 形状为 (1, target_frames, 3, h, w) 的张量，范围 [0, 1]，float32
        frame_count: 原始视频的总帧数
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if target_size is not None:
            h, w = target_size
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        frames.append(frame)
    
    cap.release()
    frame_count = len(frames)
    
    if frame_count == 0:
        raise ValueError("视频中未读取到任何帧")
    
    # 调整帧数
    if frame_count < target_frames:
        # 复制最后几帧补齐
        while len(frames) < target_frames:
            frames.append(frames[-1])
    elif frame_count > target_frames:
        # frames = frames[:target_frames]
        # 随机丢弃多余帧
        selected_indices = sorted(random.sample(range(frame_count), target_frames))
        frames = [frames[i] for i in selected_indices]
    
    # 转换为张量
    frames_np = np.stack(frames, axis=0)  # (v, h, w, 3)
    frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
    final_tensor = frames_tensor.unsqueeze(0)  # (1, v, 3, h, w)
    
    return final_tensor


class Pi3_model():
    def __init__(self, device=torch.device("cuda:0"), dtype = torch.bfloat16, warp_op_size = [224, 384]):
        # self.device =  device
        self.device = device
        self.dtype = dtype
        self.warp_op_size = warp_op_size
        self.pred_chunk_size = 20
        self._prepare_Pi3_model()

    def _prepare_Pi3_model(self) -> None:
        Pi3_model = Pi3.from_pretrained("/mnt/petrelfs/renchengwei/Pi3/ckpt/Pi3")
        self.Pi3_model = Pi3_model
        self.Pi3_model.to(device=self.device, dtype=self.dtype)
        self.Pi3_model.eval()
        self.Pi3_model.requires_grad_(False)
        
    
    def forward(self,video,spiral=False):
        # Resize the map to fit the patch operation, the spatial dim should be divisible by 14
        # video = video_to_tensor(video_path, target_size=self.warp_op_size)
        
        # 我们这里拿到的就是0 - 1
        Pi3_in_images = video.to(dtype=self.dtype, device=self.device) # b v 3 h w, [0, 1]
        first_frame = Pi3_in_images[:, 0] # b c h w 
        
        # 原本的video是-1 - 1的
        # Pi3_in_images = video.to(dtype=self.dtype, device=self.device) # b v 3 h w, [-1, 1]
        # first_frame = Pi3_in_images[:, 0] # b c h w
        # Pi3_in_images = Pi3_in_images * 0.5 + 0.5 # [-1, 1] to [0, 1]

        b, v_num_w_lc, _, h,w = Pi3_in_images.shape
        # dobule check:
        # if h != self.input_spatial_size[0] or w!=self.input_spatial_size[1]:
        #     print("Waring: Different Size")
        self.input_spatial_size = [h,w]
        self.sample_size = [h,w]
        Pi3_width = 518
        # Calculate height maintaining aspect ratio, divisible by 14
        Pi3_height = round(h * (Pi3_width / w) / 14) * 14
        Pi3_ratio_height = Pi3_height / h
        Pi3_ratio_width = Pi3_width / w
        Pi3_in_images_to_interp = rearrange(Pi3_in_images, "b v c h w -> (b v) c h w", v=v_num_w_lc)
        Pi3_in_images = F.interpolate(
            Pi3_in_images_to_interp, size=(Pi3_height, Pi3_width), mode="bilinear", align_corners=True
        )  # (b v) c h w
        Pi3_in_images = rearrange(Pi3_in_images, "(b v) c h w -> b v c h w", v=v_num_w_lc)
    
        with torch.amp.autocast(self.device.type, dtype=self.dtype):
            results = self.Pi3_model(Pi3_in_images)  # b v 3 h w
        point_maps = results["points"]  # b v h w 3
        c2w = results["camera_poses"]  # b v 4 4
        conf_wo_sigmoid = results["conf"]  # b v h w 1
        conf_masks = torch.sigmoid(conf_wo_sigmoid[..., 0]) > 0.2  # b v h w
        # use recover_focal_shift function from MoGe
        local_points = results["local_points"]

        original_height, original_width = local_points.shape[2], local_points.shape[3]
        aspect_ratio = original_width / original_height
        focal, shift = recover_focal_shift(local_points.float(), conf_masks.float())
        focal, shift = focal.to(device="cpu", dtype=self.dtype), shift.to(device="cpu", dtype=self.dtype)
        fx, fy = focal / 2 * (1 + aspect_ratio **2)** 0.5 / aspect_ratio, focal / 2 * (1 + aspect_ratio **2)** 0.5

        intrinsic = utils3d.torch.intrinsics_from_focal_center(fx, fy, 0.5, 0.5).to(device=self.device, dtype=self.dtype)  # normed intrinsics
        intrinsic[:, :, 0, 0] = intrinsic[:, :, 0, 0] * Pi3_width  # fx
        intrinsic[:, :, 1, 1] = intrinsic[:, :, 1, 1] * Pi3_height  # fy
        intrinsic[:, :, 0, 2] = intrinsic[:, :, 0, 2] * Pi3_width  # cx
        intrinsic[:, :, 1, 2] = intrinsic[:, :, 1, 2] * Pi3_height  # cy


        # convert to current camera's relative coordinates system
        src_c2w = torch.eye(4).unsqueeze(0).unsqueeze(0).repeat(b, 1, 1, 1).to(device=self.device, dtype=c2w.dtype) # b 1 4 4
        # in: b 3 v h w, out: b 3 v h w

        # recover the original size
        if hasattr(self, "warp_op_size") and self.warp_op_size is not None:
            op_ratio_width = self.warp_op_size[1] / self.input_spatial_size[1]
            op_ratio_height = self.warp_op_size[0] / self.input_spatial_size[0]
            intrinsic[:, :, 0, :] = intrinsic[:, :, 0, :] / Pi3_ratio_width * op_ratio_width
            intrinsic[:, :, 1, :] = intrinsic[:, :, 1, :] / Pi3_ratio_height * op_ratio_height
        else:
            intrinsic[:, :, 0, :] = intrinsic[:, :, 0, :] / Pi3_ratio_width
            intrinsic[:, :, 1, :] = intrinsic[:, :, 1, :] / Pi3_ratio_height

        # scale the fx and fy due to scaling the point maps (world coords)
        # intrinsic[:, :, 0, 0] = intrinsic[:, :, 0, 0] / scale.squeeze(-1)
        # intrinsic[:, :, 1, 1] = intrinsic[:, :, 1, 1] / scale.squeeze(-1)

        # rescale Point Maps
        point_maps = rearrange(point_maps, "b v h w c -> (b v) c h w") # (b v) 3 h w
        if hasattr(self, "warp_op_size") and self.warp_op_size is not None:
            point_maps = F.interpolate(
                point_maps, size=(self.warp_op_size[0], self.warp_op_size[1]), mode="bilinear", align_corners=True
            )
        else:
            point_maps = F.interpolate(
                point_maps, size=(self.input_spatial_size[0], self.input_spatial_size[1]), mode="bilinear", align_corners=True
            )
        point_maps = rearrange(point_maps, "(b v) c h w -> b c v h w", v=v_num_w_lc) # b 3 v h w
        if conf_wo_sigmoid is not None:
            conf_wo_sigmoid = rearrange(conf_wo_sigmoid, "b v h w c -> (b v) c h w")
            if hasattr(self, "warp_op_size") and self.warp_op_size is not None:
                conf_wo_sigmoid = F.interpolate(
                    conf_wo_sigmoid, size=(self.warp_op_size[0], self.warp_op_size[1]), mode="bilinear", align_corners=True
                )
            else:
                conf_wo_sigmoid = F.interpolate(
                    conf_wo_sigmoid, size=(self.input_spatial_size[0], self.input_spatial_size[1]), mode="bilinear", align_corners=True
                )

            conf_wo_sigmoid = rearrange(conf_wo_sigmoid, "(b v) c h w -> b v c h w", v=v_num_w_lc) # b 1 v h w
            conf = torch.sigmoid(conf_wo_sigmoid) # b v 1 h w
            conf_thresh = random.uniform(0.1, 0.6)

        else:
            conf = None
            conf_thresh = None

        # warp
        if hasattr(self, "warp_op_size") and self.warp_op_size is not None:
            rgb = F.interpolate(Pi3_in_images_to_interp, size=(self.warp_op_size[0], self.warp_op_size[1]), mode="bilinear", align_corners=True)
            point_maps = rearrange(point_maps, "b c v h w -> (b v) c h w")
            ptmap = F.interpolate(point_maps, size=(self.warp_op_size[0], self.warp_op_size[1]), mode="bilinear", align_corners=True)

            rgb = rearrange(rgb, "(b v) c h w -> b v c h w", v=v_num_w_lc) # [0, 1]
            ptmap = rearrange(point_maps, "(b v) c h w -> b v c h w", v=v_num_w_lc)
        else:
            rgb = rearrange(Pi3_in_images_to_interp, "(b v) c h w -> b v c h w", v=v_num_w_lc) # [0, 1]
            ptmap = rearrange(point_maps, "b c v h w -> b v c h w")

        # remove the GT frames
        rgb = rgb[:, :-self.pred_chunk_size*4]
        ptmap = ptmap[:, :-self.pred_chunk_size*4]
        conf = conf[:, :-self.pred_chunk_size*4] if conf is not None else None
        c2w_wo_lc = c2w.clone()
        intrinsic_wo_lc = intrinsic.clone()
        # print(intrinsic[0][0],11111111111111)

        rgb = rgb * 2. - 1. # [-1, 1]
        # print(rgb.shape,ptmap.shape,intrinsic_wo_lc.shape)
        # torch.Size([1, 1, 3, 224, 384]) torch.Size([1, 1, 3, 224, 384]) torch.Size([1, 81, 3, 3])
        target_view_num = c2w_wo_lc[:, -4*self.pred_chunk_size-1:].shape[1]
        rgb_in = rgb[:, 0:1].expand(-1, target_view_num, -1, -1, -1)
        rgb_in = rearrange(rgb_in, "b v c h w -> (b v) c h w")
        ptmap_in = ptmap[:, 0:1].expand(-1, target_view_num, -1, -1, -1)
        ptmap_in = rearrange(ptmap_in, "b v c h w -> (b v) h w c")
        c2w_wo_lc_in = rearrange(c2w_wo_lc[:, -4*self.pred_chunk_size-1:], "b v m n -> (b v) m n") # 81 4 4
        w2c_wo_lc_in = torch.linalg.inv(c2w_wo_lc_in.float()).to(dtype=ptmap_in.dtype)
        intrinsic_wo_lc_in = rearrange(intrinsic_wo_lc[:, -4*self.pred_chunk_size-1:], "b v m n -> (b v) m n")
        intrinsic_in = intrinsic[:, 0:1].expand(-1, target_view_num, -1, -1)
        intrinsic_in = rearrange(intrinsic_in, "b v m n -> (b v) m n")

        if spiral:
            point = ptmap_in[0].reshape(-1,3).float().cpu().numpy()
            first_pose = c2w_wo_lc_in[0,:,:].float().cpu().numpy()
            spiral = Spiral(first_pose,point,nframe=81)
            trajs = spiral()
            trajs = torch.from_numpy(trajs).to(dtype=torch.float32, device=self.device)
            rgb_in = rgb_in # rgb_in: 首帧img，扩展成81帧： 81 3 h w。保持不变
            w2c_wo_lc_in = torch.linalg.inv(trajs).to(dtype=torch.bfloat16) # w2c_wo_lc_in [81, 4, 4]，需要生成的4x4的一个pose矩阵
            intrinsic_in = intrinsic_in # [81, 3, 3] 首帧进行扩展。保持不变
            intrinsic_wo_lc_in = intrinsic_in  # [81, 3, 3] 全部帧的内参。通intrinsic_in即可
            ptmap_in = ptmap_in # [81, 224, 384, 3]首帧进行扩展，保持不变。

        # print(w2c_wo_lc_in.shape,intrinsic_in.shape,intrinsic_wo_lc_in.shape,ptmap_in.shape)
        # rgb_in: 首帧img，扩展成81帧： 81 3 h w
        # w2c_wo_lc_in [81, 4, 4]

        projed_rgb, mask, _, _, _ = forward_warp(
            frame1=rgb_in, #
            mask1=None,
            depth1=None,
            transformation1=None,
            transformation2=w2c_wo_lc_in, #
            intrinsic1=intrinsic_in, #
            intrinsic2=intrinsic_wo_lc_in, #
            is_image=True,
            cameraray_filtering=False,
            is_depth=False,
            render_depth=False,
            world_points1=ptmap_in, #
            foreground_masking=True,
            boundary_mask=torch.ones_like(rgb_in[:, 0], device=rgb_in.device, dtype=torch.bool),
            # mesh_downsample_factor=4 if self.sample_size[0] < 480 else (8 if self.sample_size[0] < 720 else 16),
            mesh_downsample_factor=4 if self.warp_op_size[0] < 480 else (8 if self.warp_op_size[0] < 720 else 16),
        )

        if hasattr(self, "warp_op_size") and self.warp_op_size is not None:
            projed_rgb = F.interpolate(projed_rgb, size=(self.input_spatial_size[0], self.input_spatial_size[1]), mode="bilinear", align_corners=True)
            mask = F.interpolate(mask, size=(self.input_spatial_size[0], self.input_spatial_size[1]), mode="bilinear", align_corners=True)
            projed_rgb = rearrange(projed_rgb, "(b v) c h w -> b c v h w", v=target_view_num)
            mask = rearrange(mask, "(b v) c h w -> b c v h w", v=target_view_num)
        else:
            projed_rgb = rearrange(projed_rgb, "(b v) c h w -> b c v h w", v=target_view_num)
            mask = rearrange(mask, "(b v) c h w -> b c v h w", v=target_view_num)

        res = dict()
        res["project_imgs"] = projed_rgb
        res["project_masks"] = mask # 0代表黑色/空白
        res["first_frame"] = first_frame
        
        return res 


def main():
    P = Pi3_model()
    video_path = "/mnt/petrelfs/renchengwei/Self-Forcing-Plus/valid_data/videos/8.mp4"
    video_path = video_to_tensor(video_path, target_size=[224,384], target_frames=81)
    
    # 1 3 17 480 832
    res = P.forward(video_path,spiral=True) 
    print(torch.max(res["project_imgs"]),torch.min(res["project_imgs"]))
    print(torch.max(res["project_masks"]),torch.min(res["project_masks"]))
    print(torch.max(res["first_frame"]),torch.min(res["first_frame"]))
    print(res["project_imgs"].shape,res["project_masks"].shape,res["first_frame"].shape)
    

    video = res["project_imgs"].squeeze(0)  # (3, 81, 224, 384)
    video = (video + 1) / 2 
    video = video.permute(1, 2, 3, 0)  # (T, H, W, C)
    video = video.clamp(0, 1)  # 确保像素范围在[0,1]
    torchvision.io.write_video("output_video.mp4", (video * 255).byte(), fps=10)
    mask = res["project_masks"].squeeze(0).squeeze(0)  # (81, 224, 384)
    mask = mask.unsqueeze(-1).repeat(1, 1, 1, 3)  # (81, 224, 384, 3)
    mask = mask.clamp(0, 1)
    torchvision.io.write_video("mask_video.mp4", (mask * 255).byte(), fps=10)


if __name__ == "__main__":
    main() 