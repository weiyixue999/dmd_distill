import torch
import torch.nn.functional as F
import numpy as np
from functools import partial
from typing import Tuple
# from pytorch3d.renderer import (
#     PointsRasterizationSettings,
#     PointsRenderer,
#     PointsRasterizer,
#     AlphaCompositor,
#     PerspectiveCameras,
# )
# from pytorch3d.structures import Pointclouds
import copy

def proj_pointmap_with_rgb_to_new_view(world_pointmap_and_rgb, new_c2w, intrinsic, confs=None, confs_thresh=0.0):
    """
    将包含XYZ和RGB的世界坐标系下的点云映射到新视角，并处理深度冲突，选择最近点。

    Args:
        world_pointmap_and_rgb (torch.Tensor): B x V x 6 x H x W，
                                                世界坐标系下的点。
                                                最后一维的形状是 (X, Y, Z, R, G, B)。
        new_c2w (torch.Tensor): B x 1 x 4 x 4，新相机到世界坐标系的变换矩阵。
        intrinsic (torch.Tensor): B x 1 x 3 x 3，新相机的内参矩阵。
        confs (torch.Tensor): B x V x 1 x H x W，点的置信度。
        confs_thresh (float): 置信度阈值，低于此值的点将被忽略。

    Returns:
        tuple: (output_pointmap, mask)
            output_pointmap (torch.Tensor): B x 1 x 6 x H x W，新视角下的点云 (XYZ + RGB)。
            mask (torch.Tensor): B x 1 x H x W，指示当前像素是否有有效点映射到。
    """
    B, V, D_total, H, W = world_pointmap_and_rgb.shape # D_total 应该是 6 (3 for XYZ, 3 for RGB)
    in_dtype = world_pointmap_and_rgb.dtype
    op_dtype = torch.float32
    world_pointmap_and_rgb = world_pointmap_and_rgb.to(dtype=op_dtype)
    new_c2w = new_c2w.to(dtype=op_dtype)
    intrinsic = intrinsic.to(dtype=op_dtype)
    
    if D_total != 6:
        raise ValueError("world_pointmap_and_rgb's channel dimension must be 6 (XYZ + RGB).")

    # 1. 准备数据：展平 pointmap_and_rgb
    # (B, V, 6, H, W) -> (B, V*H*W, 6)
    flat_world_data = world_pointmap_and_rgb.permute(0, 1, 3, 4, 2).reshape(B, V * H * W, D_total)
    if confs is not None:
        flat_confs = confs.permute(0, 1, 3, 4, 2).reshape(B, V * H * W)
    else:
        flat_confs = None
    
    # 分离 XYZ 和 RGB
    flat_world_points_xyz = flat_world_data[..., :3] # (B, N_points, 3)
    flat_world_points_rgb = flat_world_data[..., 3:] # (B, N_points, 3)

    # 添加齐次坐标 '1' -> (B, N_points, 4)
    ones = torch.ones_like(flat_world_points_xyz[..., :1])
    homogeneous_world_points = torch.cat([flat_world_points_xyz, ones], dim=-1) # (B, N_points, 4)

    # 扩展矩阵以进行批处理
    # new_c2w: (B, 1, 4, 4) -> (B, 4, 4)
    new_c2w_batch = new_c2w.squeeze(1)
    # intrinsic: (B, 1, 3, 3) -> (B, 3, 3)
    intrinsic_batch = intrinsic.squeeze(1)

    # 2. 计算新相机的 世界到相机 (W2C) 变换矩阵
    # (B, 4, 4)
    new_w2c = torch.inverse(new_c2w_batch)

    # 扩展 W2C 矩阵以与所有点进行批处理
    # (B, 4, 4) -> (B, 1, 4, 4) -> (B, N_points, 4, 4)
    expanded_new_w2c = new_w2c.unsqueeze(1).repeat(1, V * H * W, 1, 1)

    # 3. 将世界坐标系中的点转换到新相机的坐标系 (仅XYZ)
    # P_new_camera_homogeneous = W2C @ P_world_homogeneous
    # (B, N_points, 4, 4) @ (B, N_points, 4, 1) -> (B, N_points, 4, 1)
    points_new_camera_homogeneous = torch.matmul(expanded_new_w2c, homogeneous_world_points.unsqueeze(-1))
    # (B, N_points, 3)
    points_new_camera_xyz = points_new_camera_homogeneous[..., :3, 0]

    # 4. 将新相机坐标系中的点投影到图像平面
    # 扩展内参矩阵
    # (B, 3, 3) -> (B, 1, 3, 3) -> (B, N_points, 3, 3)
    expanded_intrinsic = intrinsic_batch.unsqueeze(1).repeat(1, V * H * W, 1, 1)

    # P_image_homogeneous = K @ P_new_camera_xyz
    # (B, N_points, 3, 3) @ (B, N_points, 3, 1) -> (B, N_points, 3, 1)
    projected_points_homogeneous = torch.matmul(expanded_intrinsic, points_new_camera_xyz.unsqueeze(-1))

    # 归一化像素坐标
    depth = projected_points_homogeneous[..., 2, 0] # (B, N_points)
    # 避免除以零，将小于等于零的深度设置为一个小的正值
    depth_safe = torch.clamp(depth, min=1e-6)
    u = projected_points_homogeneous[..., 0, 0] / depth_safe
    v = projected_points_homogeneous[..., 1, 0] / depth_safe

    # 5. 初始化输出张量和辅助张量
    # output_pointmap 存储新视图下的 3D 点 (这里选择存储相机坐标下的点) 和 RGB
    output_pointmap = torch.zeros((B, 1, D_total, H, W), device=world_pointmap_and_rgb.device, dtype=op_dtype)
    # mask 存储是否有有效点映射到
    mask = torch.zeros((B, 1, H, W), device=world_pointmap_and_rgb.device, dtype=torch.bool)
    # 深度缓冲区，用于处理深度冲突，初始化为无穷大
    depth_buffer = torch.full((B, 1, H, W), float('inf'), device=world_pointmap_and_rgb.device, dtype=op_dtype)

    # 6. 处理有效像素和深度冲突
    # 检查有效性：像素坐标在图像范围内且深度为正
    valid_u = (u >= 0) & (u < W)
    valid_v = (v >= 0) & (v < H)
    valid_depth = (depth > 0)
    if flat_confs is not None:
        valid_confs = (flat_confs > confs_thresh)

    # 合并所有有效性条件
    valid_points_mask_flat = valid_u & valid_v & valid_depth # (B, N_points)
    if flat_confs is not None:
        valid_points_mask_flat &= valid_confs

    # 获取有效点的索引
    batch_indices, point_indices = torch.where(valid_points_mask_flat)

    if len(batch_indices) > 0:
        # 将浮点像素坐标转换为整数像素坐标
        u_int = u[batch_indices, point_indices].long()
        v_int = v[batch_indices, point_indices].long()
        
        current_depths = depth[batch_indices, point_indices]
        
        # 批量更新：通过比较深度来处理冲突
        # 获取当前 depth_buffer 中对应位置的深度
        existing_depths = depth_buffer[batch_indices, 0, v_int, u_int]

        # 找到新的点比现有深度更近（更小）的位置
        is_closer = (current_depths < existing_depths)

        # 过滤出那些更近的点及其索引
        closer_batch_indices = batch_indices[is_closer]
        closer_point_indices = point_indices[is_closer]
        closer_u_int = u_int[is_closer]
        closer_v_int = v_int[is_closer]
        closer_depths = current_depths[is_closer]
        
        # 更新深度缓冲区
        depth_buffer[closer_batch_indices, 0, closer_v_int, closer_u_int] = closer_depths
        
        # 更新 output_pointmap 和 mask
        # XYZ 部分
        output_pointmap[closer_batch_indices, 0, :3, closer_v_int, closer_u_int] = \
            flat_world_points_xyz[closer_batch_indices, closer_point_indices] # (B, 1, 3, H, W)
        # RGB 部分 (从原始的 flat_world_points_rgb 中选择对应的 RGB 值)
        output_pointmap[closer_batch_indices, 0, 3:, closer_v_int, closer_u_int] = \
            flat_world_points_rgb[closer_batch_indices, closer_point_indices] # (B, 1, 3, H, W)
        
        # 标记 mask 为 True
        mask[closer_batch_indices, 0, closer_v_int, closer_u_int] = True
    else:
        # warn if no valid points are found
        print("Warning: No valid points found after projection.")

    output_pointmap = output_pointmap.to(dtype=in_dtype)  # 恢复原始数据类型
    mask = mask.to(dtype=in_dtype)  # 恢复原始数据类型

    return output_pointmap, mask


def proj_pointmap_with_rgb_to_new_m_view(world_pointmap_and_rgb, new_c2w, intrinsic, confs=None, confs_thresh=0.0):
    """
    将包含XYZ和RGB的世界坐标系下的点云映射到M个新视角，并处理深度冲突，选择最近点。

    Args:
        world_pointmap_and_rgb (torch.Tensor): B x V x 6 x H x W，
                                                世界坐标系下的点。
                                                最后一维的形状是 (X, Y, Z, R, G, B)。
        new_c2w (torch.Tensor): B x M x 4 x 4，新相机到世界坐标系的变换矩阵。
        intrinsic (torch.Tensor): B x M x 3 x 3，新相机的内参矩阵。
        confs (torch.Tensor, optional): B x V x 1 x H x W，点的置信度。
                                        如果提供，将用于过滤低于conf_thresh的点。
        confs_thresh (float): 置信度阈值，低于此值的点将被忽略。

    Returns:
        tuple: (output_pointmap, mask)
            output_pointmap (torch.Tensor): B x M x 6 x H x W，新视角下的点云 (XYZ + RGB)。
            mask (torch.Tensor): B x M x H x W，指示当前像素是否有有效点映射到。
    """
    B, V, D_total, H, W = world_pointmap_and_rgb.shape 
    _, M, _, _ = new_c2w.shape # Extract M dimension from new_c2w

    in_dtype = world_pointmap_and_rgb.dtype
    op_dtype = torch.float32 # Perform operations in float32 for numerical stability
    device = world_pointmap_and_rgb.device

    # Convert inputs to float32
    world_pointmap_and_rgb = world_pointmap_and_rgb.to(dtype=op_dtype)
    new_c2w = new_c2w.to(dtype=op_dtype)
    intrinsic = intrinsic.to(dtype=op_dtype)
    
    if D_total != 6:
        raise ValueError("world_pointmap_and_rgb's channel dimension must be 6 (XYZ + RGB).")

    # 1. Prepare Data: Flatten pointmap_and_rgb
    # (B, V, 6, H, W) -> (B, V*H*W, 6)
    flat_world_data = world_pointmap_and_rgb.permute(0, 1, 3, 4, 2).reshape(B, V * H * W, D_total)
    # (B, N_points, 3) for XYZ
    flat_world_points_xyz = flat_world_data[..., :3] 
    # (B, N_points, 3) for RGB
    flat_world_points_rgb = flat_world_data[..., 3:] 

    # Add homogeneous coordinate '1' -> (B, N_points, 4)
    ones_homogeneous = torch.ones_like(flat_world_points_xyz[..., :1])
    homogeneous_world_points = torch.cat([flat_world_points_xyz, ones_homogeneous], dim=-1) 

    # Handle confidences if provided
    if confs is not None:
        # (B, V, 1, H, W) -> (B, V*H*W)
        flat_confs = confs.permute(0, 1, 3, 4, 2).reshape(B, V * H * W)
        # Apply confidence threshold
        valid_confs = (flat_confs > confs_thresh)
    else:
        flat_confs = None # No confidence filtering if confs is None
        valid_confs = None # Initialize to None for later checks

    # 2. Reshape and expand matrices for batched processing across M views
    # new_c2w: (B, M, 4, 4)
    # intrinsic: (B, M, 3, 3)

    # 3. Compute World-to-Camera (W2C) transformation for each new view
    # (B, M, 4, 4) -> (B*M, 4, 4) for inverse operation
    new_w2c_flat_BM = torch.inverse(new_c2w.reshape(B * M, 4, 4)) # (B*M, 4, 4)

    # Expand homogeneous_world_points for M views
    # (B, N_points, 4) -> (B, 1, N_points, 4) -> (B, M, N_points, 4) -> (B*M, N_points, 4)
    # homogeneous_world_points_expanded = homogeneous_world_points.unsqueeze(1).repeat(1, M, 1, 1).reshape(B * M, V * H * W, 4)
    homogeneous_world_points_expanded = homogeneous_world_points.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M, V * H * W, 4)

    # Expand W2C matrix to multiply with all points
    # (B*M, 4, 4) -> (B*M, 1, 4, 4) -> (B*M, N_points, 4, 4)
    # expanded_new_w2c_for_points = new_w2c_flat_BM.unsqueeze(1).repeat(1, V * H * W, 1, 1)
    expanded_new_w2c_for_points = new_w2c_flat_BM.unsqueeze(1).expand(-1, V * H * W, -1, -1)

    # 4. Transform world points to new camera coordinates (XYZ only)
    # P_new_camera_homogeneous = W2C @ P_world_homogeneous
    # (B*M, N_points, 4, 4) @ (B*M, N_points, 4, 1) -> (B*M, N_points, 4, 1)
    points_new_camera_homogeneous = torch.matmul(expanded_new_w2c_for_points, homogeneous_world_points_expanded.unsqueeze(-1))
    # (B*M, N_points, 3)
    points_new_camera_xyz = points_new_camera_homogeneous[..., :3, 0]

    # 5. Project points from new camera coordinates to image plane
    # Flatten intrinsic for (B*M, 3, 3)
    intrinsic_flat_BM = intrinsic.reshape(B * M, 3, 3)
    # Expand intrinsic matrix for points
    # (B*M, 3, 3) -> (B*M, 1, 3, 3) -> (B*M, N_points, 3, 3)
    expanded_intrinsic_for_points = intrinsic_flat_BM.unsqueeze(1).repeat(1, V * H * W, 1, 1)

    # P_image_homogeneous = K @ P_new_camera_xyz
    # (B*M, N_points, 3, 3) @ (B*M, N_points, 3, 1) -> (B*M, N_points, 3, 1)
    projected_points_homogeneous = torch.matmul(expanded_intrinsic_for_points, points_new_camera_xyz.unsqueeze(-1))

    # Normalize pixel coordinates
    depth = projected_points_homogeneous[..., 2, 0] # (B*M, N_points)
    # Clamp depth to avoid division by zero and handle points behind the camera
    depth_safe = torch.clamp(depth, min=1e-6)
    u = projected_points_homogeneous[..., 0, 0] / depth_safe
    v = projected_points_homogeneous[..., 1, 0] / depth_safe

    # 6. Initialize output tensors and auxiliary buffers
    # Output pointmap will have shape (B, M, 6, H, W)
    output_pointmap = torch.zeros((B, M, D_total, H, W), device=device, dtype=op_dtype)
    # Mask will have shape (B, M, H, W)
    mask = torch.zeros((B, M, H, W), device=device, dtype=torch.bool)
    # Depth buffer for conflict resolution (B, M, H, W), initialized to infinity
    depth_buffer = torch.full((B, M, H, W), float('inf'), device=device, dtype=op_dtype)

    # 7. Process valid pixels and handle depth conflicts
    # Check validity: pixel coordinates within image bounds and positive depth
    valid_u = (u >= 0) & (u < W)
    valid_v = (v >= 0) & (v < H)
    valid_depth = (depth > 0)

    # Combine all validity conditions
    # This mask is (B*M, N_points)
    valid_points_mask_flat_BM = valid_u & valid_v & valid_depth 
    if valid_confs is not None:
        # (B, N_points) -> (B, 1, N_points) -> (B, M, N_points) -> (B*M, N_points)
        valid_points_mask_flat_BM &= valid_confs.unsqueeze(1).repeat(1, M, 1).reshape(B * M, V * H * W)
        # valid_points_mask_flat_BM &= valid_confs.unsqueeze(1).expand(-1, M, -1).reshape(B * M, V * H * W)

    # Get indices of valid points
    # these indices are flat across B*M, not just B
    flat_bm_indices, point_indices = torch.where(valid_points_mask_flat_BM)

    if len(flat_bm_indices) > 0:
        # Convert flat B*M index back to separate B and M indices
        batch_indices = flat_bm_indices // M
        view_indices = flat_bm_indices % M

        # Get integer pixel coordinates
        u_int = u[flat_bm_indices, point_indices].long()
        v_int = v[flat_bm_indices, point_indices].long()
        
        current_depths = depth[flat_bm_indices, point_indices]
        
        # Batch update: resolve conflicts by comparing depths
        # Get existing depths from the buffer for the current pixel locations and views
        existing_depths = depth_buffer[batch_indices, view_indices, v_int, u_int]

        # Find where the new point is closer (smaller depth)
        is_closer = (current_depths < existing_depths)

        # Filter for only the closer points and their indices
        closer_batch_indices = batch_indices[is_closer]
        closer_view_indices = view_indices[is_closer]
        closer_point_indices = point_indices[is_closer]
        closer_u_int = u_int[is_closer]
        closer_v_int = v_int[is_closer]
        closer_depths = current_depths[is_closer]
        
        # Update the depth buffer with the new minimum depths
        depth_buffer[closer_batch_indices, closer_view_indices, closer_v_int, closer_u_int] = closer_depths
        
        # Update output_pointmap (XYZ + RGB) and mask
        # XYZ part (points_new_camera_xyz has shape (B*M, N_points, 3))
        # Select relevant xyz points and reshape for scatter-like assignment
        selected_xyz = points_new_camera_xyz[closer_batch_indices * M + closer_view_indices, closer_point_indices]
        output_pointmap[closer_batch_indices, closer_view_indices, :3, closer_v_int, closer_u_int] = selected_xyz#.permute(1, 0)

        # RGB part (flat_world_points_rgb has shape (B, N_points, 3))
        # Select relevant rgb points (note: RGB comes from flat_world_points_rgb which is indexed by B, original N_points)
        selected_rgb = flat_world_points_rgb[closer_batch_indices, closer_point_indices]
        output_pointmap[closer_batch_indices, closer_view_indices, 3:, closer_v_int, closer_u_int] = selected_rgb#.permute(1, 0)
        
        # Mark mask as True for these pixels
        mask[closer_batch_indices, closer_view_indices, closer_v_int, closer_u_int] = True
    else:
        print("Warning: No valid points found after projection for any view.")

    # Convert output back to original input dtype
    output_pointmap = output_pointmap.to(dtype=in_dtype)
    mask = mask.to(dtype=in_dtype) 

    return output_pointmap, mask



@torch.no_grad()
def proj_pointmap_with_rgb_to_new_m_view_efficient(
    world_pointmap_and_rgb, new_c2w, intrinsic, confs=None, confs_thresh=0.0, chunk_size=200_000
):
    """
    更高效的点云多视角投影版本，显著降低显存使用。
    """
    B, V, D_total, H, W = world_pointmap_and_rgb.shape 
    _, M, _, _ = new_c2w.shape
    device = world_pointmap_and_rgb.device
    op_dtype = torch.float32
    in_dtype = world_pointmap_and_rgb.dtype

    # (1) 准备数据
    world_pointmap_and_rgb = world_pointmap_and_rgb.to(op_dtype)
    new_c2w = new_c2w.to(op_dtype)
    intrinsic = intrinsic.to(op_dtype)

    flat_world = world_pointmap_and_rgb.permute(0, 1, 3, 4, 2).reshape(B, V * H * W, D_total)
    world_xyz = flat_world[..., :3]
    world_rgb = flat_world[..., 3:]

    ones = torch.ones_like(world_xyz[..., :1])
    homo_world = torch.cat([world_xyz, ones], dim=-1)  # (B, N, 4)

    if confs is not None:
        flat_confs = confs.permute(0, 1, 3, 4, 2).reshape(B, V * H * W)
        valid_mask_conf = flat_confs > confs_thresh
    else:
        valid_mask_conf = torch.ones((B, V * H * W), device=device, dtype=torch.bool)

    # (2) 计算 W2C
    new_w2c = torch.inverse(new_c2w)  # (B, M, 4, 4)
    intrinsic_flat = intrinsic.reshape(B * M, 3, 3)
    new_w2c_flat = new_w2c.reshape(B * M, 4, 4)

    # 输出初始化
    output_pointmap = torch.zeros((B, M, D_total, H, W), device=device, dtype=op_dtype)
    mask = torch.zeros((B, M, H, W), device=device, dtype=torch.bool)
    depth_buffer = torch.full((B, M, H, W), float('inf'), device=device, dtype=op_dtype)

    # (3) 按 chunk 投影，节省显存
    N_points = V * H * W
    for start in range(0, N_points, chunk_size):
        end = min(start + chunk_size, N_points)
        pts = homo_world[:, start:end, :]  # (B, n, 4)
        pts_valid = valid_mask_conf[:, start:end]  # (B, n)
        rgb_chunk = world_rgb[:, start:end, :]  # (B, n, 3)

        # 扩展为 (B*M, n, 4)
        pts_expanded = pts.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M, -1, 4)
        rgb_expanded = rgb_chunk.unsqueeze(1).expand(-1, M, -1, -1).reshape(B * M, -1, 3)
        valid_expanded = pts_valid.unsqueeze(1).expand(-1, M, -1).reshape(B * M, -1)

        # (4) 世界 -> 相机
        pts_cam = torch.einsum("bij,bnj->bni", new_w2c_flat, pts_expanded)  # (B*M, n, 4)
        xyz_cam = pts_cam[..., :3]

        # (5) 相机 -> 像素
        proj = torch.einsum("bij,bnj->bni", intrinsic_flat, xyz_cam)  # (B*M, n, 3)
        depth = proj[..., 2]
        depth_safe = torch.clamp(depth, min=1e-6)
        u = proj[..., 0] / depth_safe
        v = proj[..., 1] / depth_safe

        # (6) 有效像素掩码
        valid = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (depth > 0) & valid_expanded

        bm_idx, pt_idx = torch.where(valid)
        if bm_idx.numel() == 0:
            continue

        u_int = u[bm_idx, pt_idx].long()
        v_int = v[bm_idx, pt_idx].long()
        d_val = depth[bm_idx, pt_idx]
        b_idx = bm_idx // M
        m_idx = bm_idx % M

        # 比较深度缓冲区
        exist_depth = depth_buffer[b_idx, m_idx, v_int, u_int]
        is_closer = d_val < exist_depth
        if is_closer.sum() == 0:
            continue

        b_idx = b_idx[is_closer]
        m_idx = m_idx[is_closer]
        v_int = v_int[is_closer]
        u_int = u_int[is_closer]
        d_val = d_val[is_closer]
        pt_idx = pt_idx[is_closer]
        bm_idx = bm_idx[is_closer]

        # 更新缓冲区
        depth_buffer[b_idx, m_idx, v_int, u_int] = d_val

        # 更新 XYZ
        xyz = xyz_cam[bm_idx, pt_idx]
        output_pointmap[b_idx, m_idx, :3, v_int, u_int] = xyz

        # 更新 RGB
        rgb = rgb_expanded[bm_idx, pt_idx]
        output_pointmap[b_idx, m_idx, 3:, v_int, u_int] = rgb

        mask[b_idx, m_idx, v_int, u_int] = True

    return output_pointmap.to(in_dtype), mask.to(in_dtype)


def pointmap_src2dst(ptmaps, src_c2w, dst_c2w):
    """
    Args:
        ptmaps: Tensor of shape [B, 3, V, H, W], the 3D points in the source camera's coords
        src_c2w: Tensor of shape [B, 1, 4, 4] representing the source camera-to-world matrices
        dst_c2w: Tensor of shape [B, 1, 4, 4] representing the target camera-to-world matrices
    Returns:
        rel_ptmaps: Tensor of shape [B, 3, V, H, W], 3D points in last camera's local coords
    """
    # B, _, _, _ = c2ws.shape
    B, _, V, H, W = ptmaps.shape
    orig_dtype = ptmaps.dtype
    ops_dtype = torch.float32

    ptmaps = ptmaps.to(ops_dtype)
    src_c2w = src_c2w.to(ops_dtype)
    dst_c2w = dst_c2w.to(ops_dtype)

    # relative transform: source_cam -> world -> target_cam
    rel_w2cs = torch.inverse(dst_c2w) @ src_c2w   # [B, 1, 4, 4]
    rel_w2cs = rel_w2cs.expand(-1, V, -1, -1)     # [B, V, 4, 4]

    # Reshape for transformation
    ptmaps = ptmaps.permute(0, 2, 3, 4, 1)  # [B, V, H, W, 3]
    ptmaps_flat = ptmaps.reshape(B, V, H * W, 3)  # [B, V-, HW, 3]

    # Homogeneous coords
    ones = torch.ones_like(ptmaps_flat[..., :1])
    ptmaps_h = torch.cat([ptmaps_flat, ones], dim=-1)  # [B, V, HW, 4]

    # Transform to each view's local camera coords
    ptmaps_h = ptmaps_h.transpose(-1, -2)  # [B, V, 4, HW]
    transformed_h = torch.matmul(rel_w2cs, ptmaps_h)  # [B, V, 4, HW]
    transformed_h = transformed_h.transpose(-1, -2)  # [B, V, HW, 4]

    # Drop homogeneous component
    transformed = transformed_h[..., :3]  # [B, V, HW, 3]
    transformed = transformed.reshape(B, V, H, W, 3)  # [B, V, H, W, 3]
    transformed = transformed.permute(0, 4, 1, 2, 3)  # [B, 3, V, H, W]
    transformed = transformed.to(orig_dtype)

    return transformed


def pointmap_src2dst_efficient(ptmaps, src_c2w, dst_c2w, chunk_size=65536):
    """
    Memory-efficient version of pointmap_src2dst.
    Args:
        ptmaps: [B, 3, V, H, W]
        src_c2w, dst_c2w: [B, 1, 4, 4]
        chunk_size: number of pixels to process per chunk
    Returns:
        transformed: [B, 3, V, H, W]
    """
    B, _, V, H, W = ptmaps.shape
    device = ptmaps.device
    dtype = ptmaps.dtype

    ptmaps = ptmaps.to(torch.float32)
    src_c2w = src_c2w.to(torch.float32)
    dst_c2w = dst_c2w.to(torch.float32)

    # Compute relative transform
    rel_w2cs = torch.inverse(dst_c2w) @ src_c2w  # [B, 1, 4, 4]

    # Preallocate output
    out = torch.empty((B, 3, V, H, W), device=device, dtype=torch.float32)

    for v in range(V):
        # flatten current view’s points: [B, 3, HW]
        pts = ptmaps[:, :, v].reshape(B, 3, -1)  # [B, 3, HW]
        ones = torch.ones((B, 1, pts.shape[-1]), device=device)
        pts_h = torch.cat([pts, ones], dim=1)  # [B, 4, HW]

        # Process by chunk to save memory
        for i in range(0, pts_h.shape[-1], chunk_size):
            chunk = pts_h[:, :, i:i+chunk_size]  # [B, 4, C]
            # rel_w2cs: [B, 1, 4, 4] → broadcast to [B, 4, 4]
            transformed_chunk = torch.einsum("bij,bjk->bik", rel_w2cs.squeeze(1), chunk)
            out[:, :, v, :, :].reshape(B, 3, -1)[:, :, i:i+chunk_size] = transformed_chunk[:, :3, :]

    return out.to(dtype)



def relpointmap2ndc(relptmaps, intrinsic):
    """
    将当前相机坐标系下的pointmap转换为NDC坐标系 (使用标准的透视投影模型)。
    Args:
        relptmaps: Tensor of shape [B, 3, V, H, W], the 3D points in the current camera's coords.
                   Assumes Z is positive depth.
        intrinsic: Tensor of shape [B, 1, 3, 3] representing the camera intrinsic matrix.
    Returns:
        ndc_ptmaps: Tensor of shape [B, 3, V, H, W], 3D points in NDC coordinates.
    """
    B, _, V, H, W = relptmaps.shape
    orig_dtype = relptmaps.dtype
    ops_dtype = torch.float32

    relptmaps = relptmaps.to(ops_dtype)
    intrinsic = intrinsic.to(ops_dtype)

    # [B, 3, V, H, W] -> [B, V*H*W, 3]
    points_cam = relptmaps.permute(0, 2, 3, 4, 1).reshape(B, V * H * W, 3)

    # near = points_cam.view(B, -1).min(dim=1, keepdim=True).values # [B, 1]
    # far = points_cam.view(B, -1).max(dim=1, keepdim=True).values # [B, 1]
    near = torch.quantile(points_cam[:, -H*W:, 2].view(B, -1), q=0.001, dim=1, keepdim=True)
    far = torch.quantile(points_cam[:, -H*W:, 2].view(B, -1), q=0.999, dim=1, keepdim=True)
    # print(near, far, torch.quantile(points_cam[:, -H*W:, 2].view(B, -1), q=0.0, dim=1, keepdim=True), torch.quantile(points_cam[:, -H*W:, 2].view(B, -1), q=1.0, dim=1, keepdim=True))
    # near = near * 0.99
    # far = far * 1.01
    near = near * 0.95
    far = far * 1.05
    near = near.clamp(min=1e-6)  # 避免除以0
    far = far.clamp(min=1e-6)    # 避免除以0
    
    # 提取相机内参
    # K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    fx = intrinsic[:, 0, 0, 0].unsqueeze(-1)
    fy = intrinsic[:, 0, 1, 1].unsqueeze(-1)
    cx = intrinsic[:, 0, 0, 2].unsqueeze(-1)
    cy = intrinsic[:, 0, 1, 2].unsqueeze(-1)

    # 提取相机空间坐标
    X_cam = points_cam[..., 0]
    Y_cam = points_cam[..., 1]
    # Z_cam = points_cam[..., 2].clamp(min=1e-6) # 避免除以0
    Z_cam = points_cam[..., 2].clamp(min=near) # 避免除以0

    # 1. 投影到像素坐标 (u, v)
    u_pix = fx * X_cam / Z_cam + cx
    v_pix = fy * Y_cam / Z_cam + cy

    # 2. 将像素坐标 (u, v) 归一化到 NDC 空间 [-1, 1]
    # 注意: Y轴方向可能需要反转，取决于你的坐标系约定
    # v_ndc = 1 - 2 * v_pix / (H - 1) # Y轴向下为正
    u_ndc = 2 * u_pix / (W - 1) - 1   # Y轴向上为正
    v_ndc = 2 * v_pix / (H - 1) - 1

    # 3. 将相机空间深度 Z_cam 归一化到 NDC 空间 [-1, 1] (透视投影)
    # z_ndc = A + B/Z_cam, where A and B are derived from near and far planes
    AA = (far + near) / (far - near)
    BB = -2 * far * near / (far - near)
    z_ndc = AA + BB / Z_cam # [B, V*H*W]

    # 组合成最终的 NDC 坐标
    ndc_flat = torch.stack([u_ndc, v_ndc, z_ndc], dim=-1) # [B, V*H*W, 3]

    # Reshape back to the original format
    ndc_ptmaps = ndc_flat.reshape(B, V, H, W, 3).permute(0, 4, 1, 2, 3) # [B, 3, V, H, W]
    ndc_ptmaps = torch.clamp(ndc_ptmaps, min=-5.0, max=5.0)
    # print(ndc_ptmaps[:, 0, -1].max(), ndc_ptmaps[:, 0, -1].min())
    # print(ndc_ptmaps[:, 1, -1].max(), ndc_ptmaps[:, 1, -1].min())
    # print(ndc_ptmaps[:, 2, -1].max(), ndc_ptmaps[:, 2, -1].min())
    # print(ndc_ptmaps.max(), ndc_ptmaps.min())
    # print(ndc_ptmaps.max(), ndc_ptmaps.min())
    # print(ndc_ptmaps.max(), ndc_ptmaps.min())
    # exit(0)

    return ndc_ptmaps.to(orig_dtype), (near, far)


def ndc2relptmaps(ndc_ptmaps, intrinsic, near_far):
    """
    Args:
        ndc_ptmaps: Tensor of shape [B, 3, V, H, W], 3D points in NDC coordinates.
        intrinsic: Tensor of shape [B, 1, 3, 3] representing the camera intrinsic matrix.
    Returns:
        relptmaps: Tensor of shape [B, 3, V, H, W], 3D points in the current camera's coords.
    """
    B, _, V, H, W = ndc_ptmaps.shape
    orig_dtype = ndc_ptmaps.dtype
    ops_dtype = torch.float32

    near, far = near_far

    ndc_ptmaps = ndc_ptmaps.to(ops_dtype)
    intrinsic = intrinsic.to(ops_dtype)

    # [B, 3, V, H, W] -> [B, V*H*W, 3]
    ndc_flat = ndc_ptmaps.permute(0, 2, 3, 4, 1).reshape(B, V * H * W, 3)

    # 提取相机内参
    # K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    fx = intrinsic[:, 0, 0, 0].unsqueeze(-1)
    fy = intrinsic[:, 0, 1, 1].unsqueeze(-1)
    cx = intrinsic[:, 0, 0, 2].unsqueeze(-1)
    cy = intrinsic[:, 0, 1, 2].unsqueeze(-1)

    # 提取NDC坐标
    u_ndc = ndc_flat[..., 0]
    v_ndc = ndc_flat[..., 1]
    z_ndc = ndc_flat[..., 2]

    # 1. 将NDC坐标转换回像素坐标
    u_pix = (u_ndc + 1) * (W - 1) / 2
    v_pix = (v_ndc + 1) * (H - 1) / 2
    
    # 从z_ndc = AA + BB/Z_cam 反推 Z_cam
    AA = (far + near) / (far - near)
    BB = -2 * far * near / (far - near)
    Z_cam = BB / (z_ndc - AA)
    Z_cam = Z_cam.clamp(min=1e-6)  # 避免除以0

    # 3. 从像素坐标和深度恢复相机空间坐标
    X_cam = (u_pix - cx) * Z_cam / fx
    Y_cam = (v_pix - cy) * Z_cam / fy

    # 组合成相机空间坐标
    cam_flat = torch.stack([X_cam, Y_cam, Z_cam], dim=-1)  # [B, V*H*W, 3]

    # Reshape back to the original format
    relptmaps = cam_flat.reshape(B, V, H, W, 3).permute(0, 4, 1, 2, 3)  # [B, 3, V, H, W]

    return relptmaps.to(orig_dtype)


def pointmap_relative2world(relptmaps, c2ws):
    """
    Args:
        relptmaps: Tensor of shape [B, 3, V, H, W], 3D points in the current camera's coords.
        c2ws: Tensor of shape [B, V, 4, 4] representing camera-to-world matrices
    Returns:
        world_ptmaps: Tensor of shape [B, 3, V, H, W], 3D points in world coordinates.
    """
    B, _, _, _ = c2ws.shape
    _, _, V, H, W = relptmaps.shape
    orig_dtype = relptmaps.dtype
    ops_dtype = torch.float32

    relptmaps = relptmaps.to(ops_dtype)
    c2ws = c2ws.to(ops_dtype)

    # 获取参考相机（最后一个相机）的c2w矩阵
    c2ws_ref = c2ws[:, -1:]  # [B, 1, 4, 4]
    
    # 但是，我们需要的是从相对坐标系到世界坐标系的变换
    # 实际上，我们需要应用参考相机的c2w变换
    world_c2ws = c2ws_ref.expand(-1, V, -1, -1)  # [B, V, 4, 4]

    # Reshape for transformation
    relptmaps = relptmaps.permute(0, 2, 3, 4, 1)  # [B, V, H, W, 3]
    relptmaps_flat = relptmaps.reshape(B, V, H * W, 3)  # [B, V, HW, 3]

    # Homogeneous coords
    ones = torch.ones_like(relptmaps_flat[..., :1])
    relptmaps_h = torch.cat([relptmaps_flat, ones], dim=-1)  # [B, V, HW, 4]

    # Transform from relative camera coords to world coords
    relptmaps_h = relptmaps_h.transpose(-1, -2)  # [B, V, 4, HW]
    transformed_h = torch.matmul(world_c2ws, relptmaps_h)  # [B, V, 4, HW]
    transformed_h = transformed_h.transpose(-1, -2)  # [B, V, HW, 4]

    # Drop homogeneous component
    transformed = transformed_h[..., :3]  # [B, V, HW, 3]
    transformed = transformed.reshape(B, V, H, W, 3)  # [B, V, H, W, 3]
    transformed = transformed.permute(0, 4, 1, 2, 3)  # [B, 3, V, H, W]
    transformed = transformed.to(orig_dtype)

    return transformed




def solve_optimal_focal_shift(uv: np.ndarray, xyz: np.ndarray):
    "Solve `min |focal * xy / (z + shift) - uv|` with respect to shift and focal"
    from scipy.optimize import least_squares
    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(uv: np.ndarray, xy: np.ndarray, z: np.ndarray, shift: np.ndarray):
        xy_proj = xy / (z + shift)[: , None]
        f = (xy_proj * uv).sum() / np.square(xy_proj).sum()
        err = (f * xy_proj - uv).ravel()
        return err

    solution = least_squares(partial(fn, uv, xy, z), x0=0, ftol=1e-3, method='lm')
    optim_shift = solution['x'].squeeze().astype(np.float32)

    xy_proj = xy / (z + optim_shift)[: , None]
    optim_focal = (xy_proj * uv).sum() / np.square(xy_proj).sum()

    return optim_shift, optim_focal


def solve_optimal_shift(uv: np.ndarray, xyz: np.ndarray, focal: float):
    "Solve `min |focal * xy / (z + shift) - uv|` with respect to shift"
    from scipy.optimize import least_squares
    uv, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(uv: np.ndarray, xy: np.ndarray, z: np.ndarray, shift: np.ndarray):
        xy_proj = xy / (z + shift)[: , None]
        err = (focal * xy_proj - uv).ravel()
        return err

    solution = least_squares(partial(fn, uv, xy, z), x0=0, ftol=1e-3, method='lm')
    optim_shift = solution['x'].squeeze().astype(np.float32)

    return optim_shift



def normalized_view_plane_uv(width: int, height: int, aspect_ratio: float = None, dtype: torch.dtype = None, device: torch.device = None) -> torch.Tensor:
    "UV with left-top corner as (-width / diagonal, -height / diagonal) and right-bottom corner as (width / diagonal, height / diagonal)"
    if aspect_ratio is None:
        aspect_ratio = width / height
    
    span_x = aspect_ratio / (1 + aspect_ratio ** 2) ** 0.5
    span_y = 1 / (1 + aspect_ratio ** 2) ** 0.5

    u = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, dtype=dtype, device=device)
    v = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, dtype=dtype, device=device)
    u, v = torch.meshgrid(u, v, indexing='xy')
    uv = torch.stack([u, v], dim=-1)
    return uv



def recover_focal_shift(points: torch.Tensor, mask: torch.Tensor = None, focal: torch.Tensor = None, downsample_size: Tuple[int, int] = (64, 64)):
    """
    Recover the depth map and FoV from a point map with unknown z shift and focal.

    Note that it assumes:
    - the optical center is at the center of the map
    - the map is undistorted
    - the map is isometric in the x and y directions

    ### Parameters:
    - `points: torch.Tensor` of shape (..., H, W, 3)
    - `downsample_size: Tuple[int, int]` in (height, width), the size of the downsampled map. Downsampling produces approximate solution and is efficient for large maps.

    ### Returns:
    - `focal`: torch.Tensor of shape (...) the estimated focal length, relative to the half diagonal of the map
    - `shift`: torch.Tensor of shape (...) Z-axis shift to translate the point map to camera space
    """
    shape = points.shape
    height, width = points.shape[-3], points.shape[-2]
    diagonal = (height ** 2 + width ** 2) ** 0.5

    points = points.reshape(-1, *shape[-3:])
    mask = None if mask is None else mask.reshape(-1, *shape[-3:-1])
    focal = focal.reshape(-1) if focal is not None else None
    uv = normalized_view_plane_uv(width, height, dtype=points.dtype, device=points.device)  # (H, W, 2)

    points_lr = F.interpolate(points.permute(0, 3, 1, 2), downsample_size, mode='nearest').permute(0, 2, 3, 1)
    uv_lr = F.interpolate(uv.unsqueeze(0).permute(0, 3, 1, 2), downsample_size, mode='nearest').squeeze(0).permute(1, 2, 0)
    mask_lr = None if mask is None else F.interpolate(mask.to(torch.float32).unsqueeze(1), downsample_size, mode='nearest').squeeze(1) > 0
    
    uv_lr_np = uv_lr.cpu().numpy()
    points_lr_np = points_lr.detach().cpu().numpy()
    focal_np = focal.cpu().numpy() if focal is not None else None
    mask_lr_np = None if mask is None else mask_lr.cpu().numpy()
    optim_shift, optim_focal = [], []
    for i in range(points.shape[0]):
        points_lr_i_np = points_lr_np[i] if mask is None else points_lr_np[i][mask_lr_np[i]]
        uv_lr_i_np = uv_lr_np if mask is None else uv_lr_np[mask_lr_np[i]]
        if uv_lr_i_np.shape[0] < 2:
            optim_focal.append(1)
            optim_shift.append(0)
            continue
        if focal is None:
            optim_shift_i, optim_focal_i = solve_optimal_focal_shift(uv_lr_i_np, points_lr_i_np)
            optim_focal.append(float(optim_focal_i))
        else:
            optim_shift_i = solve_optimal_shift(uv_lr_i_np, points_lr_i_np, focal_np[i])
        optim_shift.append(float(optim_shift_i))
    optim_shift = torch.tensor(optim_shift, device=points.device, dtype=points.dtype).reshape(shape[:-3])

    if focal is None:
        optim_focal = torch.tensor(optim_focal, device=points.device, dtype=points.dtype).reshape(shape[:-3])
    else:
        optim_focal = focal.reshape(shape[:-3])

    return optim_focal, optim_shift


def todevice(batch, device, callback=None, non_blocking=False):
    ''' Transfer some variables to another device (i.e. GPU, CPU:torch, CPU:numpy).

    batch: list, tuple, dict of tensors or other things
    device: pytorch device or 'numpy'
    callback: function that would be called on every sub-elements.
    '''
    if callback:
        batch = callback(batch)

    if isinstance(batch, dict):
        return {k: todevice(v, device) for k, v in batch.items()}

    if isinstance(batch, (tuple, list)):
        return type(batch)(todevice(x, device) for x in batch)

    x = batch
    if device == 'numpy':
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
    elif x is not None:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if torch.is_tensor(x):
            x = x.to(device, non_blocking=non_blocking)
    return x

def to_numpy(x): return todevice(x, 'numpy')
def to_cpu(x): return todevice(x, 'cpu')
def to_cuda(x): return todevice(x, 'cuda')


def render_pcd(pts3d,imgs,masks,views,renderer,device,nbv=False):
    imgs = to_numpy(imgs)
    pts3d = to_numpy(pts3d)

    if masks == None:
        pts = torch.from_numpy(np.concatenate([p for p in pts3d])).view(-1, 3).to(device)
        col = torch.from_numpy(np.concatenate([p for p in imgs])).view(-1, 3).to(device)
    else:
        # masks = to_numpy(masks)
        pts = torch.from_numpy(np.concatenate([p[m] for p, m in zip(pts3d, masks)])).to(device)
        col = torch.from_numpy(np.concatenate([p[m] for p, m in zip(imgs, masks)])).to(device)
        
    point_cloud = Pointclouds(points=[pts], features=[col]).extend(views)
    images = renderer(point_cloud)

    if nbv:
        color_mask = torch.ones(col.shape).to(device)
        point_cloud_mask = Pointclouds(points=[pts],features=[color_mask]).extend(views)
        view_masks = renderer(point_cloud_mask)
    else: 
        view_masks = None

    return images, view_masks

def setup_renderer(cameras, image_size):
    # Define the settings for rasterization and shading.
    raster_settings = PointsRasterizationSettings(
        image_size=image_size,
        radius = 0.01,
        points_per_pixel = 10,
        bin_size = 0
    )

    renderer = PointsRenderer(
        rasterizer=PointsRasterizer(cameras=cameras, raster_settings=raster_settings),
        compositor=AlphaCompositor()
    )

    render_setup =  {'cameras': cameras, 'raster_settings': raster_settings, 'renderer': renderer}

    return render_setup


def run_render(pcd, imgs,masks, H, W, camera_traj, camera_intrinsic, num_views, nbv=False):
    op_dtype = torch.float32
    in_dtype = imgs.dtype

    pcd = pcd.to(op_dtype)
    imgs = imgs.to(op_dtype)
    camera_traj = camera_traj.to(op_dtype)
    camera_intrinsic = camera_intrinsic.to(op_dtype)

    cams = generate_pytorch3d_cameras(camera_traj, camera_intrinsic, H, W, imgs.device)
    render_setup = setup_renderer(cams, image_size=(H,W))
    renderer = render_setup['renderer']
    render_results, viewmask = render_pcd(pcd, imgs, masks, num_views,renderer, imgs.device,nbv=False)

    render_results = render_results.to(in_dtype)
    viewmask = viewmask.to(in_dtype) if viewmask is not None else None

    return render_results, viewmask


def sphere2pose(c2ws_input, theta, phi, r, device,x=None,y=None):
    c2ws = copy.deepcopy(c2ws_input)

    #先沿着世界坐标系z轴方向平移再旋转
    c2ws[:,2,3] += r
    if x is not None:
        c2ws[:,1,3] += y
    if y is not None:
        c2ws[:,0,3] += x

    theta = torch.deg2rad(torch.tensor(theta)).to(device)
    sin_value_x = torch.sin(theta)
    cos_value_x = torch.cos(theta)
    rot_mat_x = torch.tensor([[1, 0, 0, 0],
                    [0, cos_value_x, -sin_value_x, 0],
                    [0, sin_value_x, cos_value_x, 0],
                    [0, 0, 0, 1]]).unsqueeze(0).repeat(c2ws.shape[0],1,1).to(device)
    
    phi = torch.deg2rad(torch.tensor(phi)).to(device)
    sin_value_y = torch.sin(phi)
    cos_value_y = torch.cos(phi)
    rot_mat_y = torch.tensor([[cos_value_y, 0, sin_value_y, 0],
                    [0, 1, 0, 0],
                    [-sin_value_y, 0, cos_value_y, 0],
                    [0, 0, 0, 1]]).unsqueeze(0).repeat(c2ws.shape[0],1,1).to(device)
    
    c2ws = torch.matmul(rot_mat_x,c2ws)
    c2ws = torch.matmul(rot_mat_y,c2ws)

    return c2ws 

def generate_candidate_poses(c2ws_anchor,H,W,fs,c,theta, phi,num_candidates,device):
    # Initialize a camera.
    """
    The camera coordinate sysmte in COLMAP is right-down-forward
    Pytorch3D is left-up-forward
    """
    if num_candidates == 2:
        thetas = np.array([0,-theta])
        phis = np.array([phi,phi])
    elif num_candidates == 3:
        thetas = np.array([0,-theta,theta/2.]) #avoid too many downward
        phis = np.array([phi,phi,phi])
    else:
        raise ValueError("NBV mode only supports 2 or 3 candidates per iteration.")
    
    c2ws_list = []

    for th, ph in zip(thetas,phis):
        c2w_new = sphere2pose(c2ws_anchor, np.float32(th), np.float32(ph), r=None, device= device)
        c2ws_list.append(c2w_new)
    c2ws = torch.cat(c2ws_list,dim=0)
    num_views = c2ws.shape[0]

    R, T = c2ws[:,:3, :3], c2ws[:,:3, 3:]
    ## 将dust3r坐标系转成pytorch3d坐标系
    R = torch.stack([-R[:,:, 0], -R[:,:, 1], R[:,:, 2]], 2) # from RDF to LUF for Rotation
    new_c2w = torch.cat([R, T], 2)
    w2c = torch.linalg.inv(torch.cat((new_c2w, torch.Tensor([[[0,0,0,1]]]).to(device).repeat(new_c2w.shape[0],1,1)),1))
    R_new, T_new = w2c[:,:3, :3].permute(0,2,1), w2c[:,:3, 3] # convert R to row-major matrix
    image_size = ((H, W),)  # (h, w)
    cameras = PerspectiveCameras(focal_length=fs, principal_point=c, in_ndc=False, image_size=image_size, R=R_new, T=T_new, device=device)
    return cameras,thetas,phis


def generate_pytorch3d_cameras(c2ws, intrinsic, H, W, device):
    R, T = c2ws[:,:3, :3], c2ws[:,:3, 3:]
    ## 将dust3r坐标系转成pytorch3d坐标系
    R = torch.stack([-R[:,:, 0], -R[:,:, 1], R[:,:, 2]], 2) # from RDF to LUF for Rotation
    new_c2w = torch.cat([R, T], 2)
    w2c = torch.linalg.inv(torch.cat((new_c2w, torch.Tensor([[[0,0,0,1]]]).to(device).repeat(new_c2w.shape[0],1,1)),1))
    R_new, T_new = w2c[:,:3, :3].permute(0,2,1), w2c[:,:3, 3] # convert R to row-major matrix
    image_size = ((H, W),)  # (h, w)

    fs = torch.stack([intrinsic[:, 0, 0], intrinsic[:, 1, 1]], dim=1)
    c = torch.stack([intrinsic[:, 0, 2], intrinsic[:, 1, 2]], dim=1)

    cameras = PerspectiveCameras(focal_length=fs, principal_point=c, in_ndc=False, image_size=image_size, R=R_new, T=T_new, device=device)
    return cameras