import numpy as np
import torch
import open3d as o3d

class Traj_Base():
    def __init__(self, 
                 xyz,
                 nframe = 81) -> None:
        # scene是一个class
        # 需要有dpt参数 H W
        # 需要有 intrinsic参数 3x3
        self.nframe = nframe
        self.min_percentage = 30
        self.max_percentage = 70
        self.xyz = xyz # Nx3
        self._radius()

    def _radius(self):
        if self.xyz.ndim > 2: self.xyz = self.xyz.reshape(-1,3)
        # get range
        _min = np.percentile(self.xyz,self.min_percentage,axis=0)
        _max = np.percentile(self.xyz,self.max_percentage,axis=0)
        _range = _max - _min
        self.radius = np.mean(_range)
        # self.ave_x = np.mean(self.xyz[:, 0])
        # self.ave_y = np.mean(self.xyz[:, 1])
        # self.ave_z = np.mean(self.xyz[:, 2])
        # set radius to mean range of three axes
        self.radius = np.mean(_range)

    def rot_by_look_at(self, camera_position, target_position, camera_up):
        # look at direction
        direction = target_position - camera_position
        direction /= np.linalg.norm(direction)
        up = -camera_up # For the image origin is left-up: y is inverse
        up /= np.linalg.norm(up)
        # calculate rotation matrix
        right = np.cross(up, direction)
        right /= np.linalg.norm(right)
        up = np.cross(direction, right)
        rotation_matrix = np.column_stack([right, up, direction])
        return rotation_matrix

    def trans_by_look_at(self, camera_triples):
        '''
        camera_triples list: [(pos:numpy,target:numpy,up:numpy)]
        pos: camera position 
        target: look at position
        up: approximate camera up direction
        coor-system: z(forward) x(right) y(down)
        '''
        camera_poses = []
        for camera in camera_triples:
            pos,target,up = camera
            rotation_matrix = self.rot_by_look_at(pos,target,up)
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation_matrix
            transform_matrix[:3,  3] = pos
            camera_poses.append(transform_matrix[None])
        camera_poses = np.concatenate(camera_poses,axis=0)
        return camera_poses

    def camera_target_up(self):
        pass
    
    def __call__(self):
        camera_triples = self.camera_target_up()
        trajs = self.trans_by_look_at(camera_triples)
        return trajs

class Spiral(Traj_Base):
    def __init__(self, first_pose,xyz,nframe=81) -> None:
        super().__init__(xyz, nframe)
        # special parameters for spiral
        self.rot_ratio = 0.28
        self.look_at_ratio = 0.8
        self.forward_ratio = 1.2
        self.backward_ratio = 0.1
        self.first_pose = first_pose

    def camera_target_up(self):
        # get positions
        t = np.linspace(0, 1, self.nframe)
        r = np.sin(2 * np.pi * t) * self.radius * self.rot_ratio
        # rotation angles at each frame
        theta = 2 * np.pi * t * self.nframe 
        # try not to change y (up-down for floor and sky)
        x = r * np.cos(theta) # t=0 - theta=0 - x=r
        y = r * np.sin(theta) * 0.3 # 0
        z = -r
        z[z<0]*=self.forward_ratio
        z[z>0]*=self.backward_ratio
        pos = np.vstack([x,y,z]).T
        camera_ups = np.array([[0,-1.,0]]).repeat(self.nframe,axis=0)
        #
        targets = np.array([[0,0,self.radius*self.look_at_ratio]]).repeat(self.nframe,axis=0)
        cameras = []
        for i in range(self.nframe):
            cameras.append((pos[i],targets[i],camera_ups[i]))
        return cameras

    def __call__(self):
        '''
        Spiral: A look down version
        Some modifications than the typical spiral for better sway.
        '''
        cameras = self.camera_target_up()
        trajs = self.trans_by_look_at(cameras)
        trajs = [np.linalg.inv(traj)[None] for traj in trajs]
        trajs.reverse()
        trajs = np.concatenate(trajs,axis=0)
        # 将trajs转换到第一帧
        # self.first_pose:4x4
        # trajs:81 4 4
        return self.first_pose@trajs
import json
import numpy as np

def save_camera_json(pose, fx, fy, width, height, output_path="camera.json"):
    """
    将 (N,4,4) 的相机外参矩阵数组保存为 camera.json 文件。

    参数:
        pose: np.ndarray, shape = (N, 4, 4)
        fx, fy: float
        width, height: int
        output_path: str, 输出 json 路径
    """
    cameras = []
    n = pose.shape[0]

    for i in range(n):
        # 提取旋转和平移
        R = pose[i][:3, :3].tolist()     # 3×3旋转矩阵
        t = pose[i][:3, 3].tolist()      # 平移向量 (position)

        # 构造条目
        cam_info = {
            "id": i,
            "img_name": f"{i+1:05d}",  # 00001, 00002, ...
            "width": width,
            "height": height,
            "position": t,
            "rotation": R,
            "fy": float(fy),
            "fx": float(fx)
        }

        cameras.append(cam_info)

    # 写入 JSON 文件
    with open(output_path, "w") as f:
        json.dump(cameras, f, indent=4)

    print(f"✅ Camera JSON 已保存至: {output_path}")


def main():
    # 读取cam_pose
    camera_pose = torch.load("camera_extrs.pt")
    # 读取gs点云的xyz
    first_pose = camera_pose[0].cpu().numpy()
    first_pose = np.vstack([first_pose, [0, 0, 0, 1]])
    pcd = o3d.io.read_point_cloud("gaussians.ply")
    points = np.array(pcd.points)
    s = Spiral(first_pose=first_pose,xyz=points)
    trajs = s() # 81 4 4 array
    # 读取内参
    intr = torch.load("camera_intrs_resize.pt")
    fx,fy = intr[0][0,0]/5,intr[0][1,1]/5
    width = 384*2
    height = 224*2

    save_camera_json(trajs, fx, fy, width, height)

if __name__ == "__main__":
    main()
