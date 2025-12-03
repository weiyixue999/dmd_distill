from utils.lmdb import get_array_shape_from_lmdb, retrieve_row_from_lmdb
from torch.utils.data import Dataset
import numpy as np
import torch
import lmdb
import json
from pathlib import Path
from PIL import Image
import os
import torchvision.transforms.functional as TF
from modelPI3.PI3_cls import Pi3_model
from tqdm import tqdm
import cv2
import random

class TextDataset(Dataset):
    def __init__(self, prompt_path, extended_prompt_path=None):
        with open(prompt_path, encoding="utf-8") as f:
            self.prompt_list = [line.rstrip() for line in f]

        if extended_prompt_path is not None:
            with open(extended_prompt_path, encoding="utf-8") as f:
                self.extended_prompt_list = [line.rstrip() for line in f]
            assert len(self.extended_prompt_list) == len(self.prompt_list)
        else:
            self.extended_prompt_list = None

    def __len__(self):
        return len(self.prompt_list)

    def __getitem__(self, idx):
        batch = {
            "prompts": self.prompt_list[idx],
            "idx": idx,
        }
        if self.extended_prompt_list is not None:
            batch["extended_prompts"] = self.extended_prompt_list[idx]
        return batch

class TextFolderDataset(Dataset):
    def __init__(self, data_path, max_count=30000):
        self.texts = []
        count = 1
        for file in os.listdir(data_path):
            if file.endswith(".txt"):
                with open(os.path.join(data_path, file), "r") as f:
                    text = f.read().strip()
                    self.texts.append(text)
                    count += 1
                    if count > max_count:
                        break

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {"prompts": self.texts[idx], "idx": idx}

class ODERegressionLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.env = lmdb.open(data_path, readonly=True,
                             lock=False, readahead=False, meminit=False)

        self.latents_shape = get_array_shape_from_lmdb(self.env, 'latents')
        self.max_pair = max_pair

    def __len__(self):
        return min(self.latents_shape[0], self.max_pair)

    def __getitem__(self, idx):
        """
        Outputs:
            - prompts: List of Strings
            - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        latents = retrieve_row_from_lmdb(
            self.env,
            "latents", np.float16, idx, shape=self.latents_shape[1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.env,
            "prompts", str, idx
        )
        return {
            "prompts": prompts,
            "ode_latent": torch.tensor(latents, dtype=torch.float32)
        }

class ShardingLMDBDataset(Dataset):
    def __init__(self, data_path: str, max_pair: int = int(1e8)):
        self.envs = []
        self.index = []

        for fname in sorted(os.listdir(data_path)):
            path = os.path.join(data_path, fname)
            env = lmdb.open(path,
                            readonly=True,
                            lock=False,
                            readahead=False,
                            meminit=False)
            self.envs.append(env)

        self.latents_shape = [None] * len(self.envs)
        for shard_id, env in enumerate(self.envs):
            self.latents_shape[shard_id] = get_array_shape_from_lmdb(env, 'latents')
            for local_i in range(self.latents_shape[shard_id][0]):
                self.index.append((shard_id, local_i))

            # print("shard_id ", shard_id, " local_i ", local_i)

        self.max_pair = max_pair

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        """
            Outputs:
                - prompts: List of Strings
                - latents: Tensor of shape (num_denoising_steps, num_frames, num_channels, height, width). It is ordered from pure noise to clean image.
        """
        shard_id, local_idx = self.index[idx]

        latents = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "latents", np.float16, local_idx,
            shape=self.latents_shape[shard_id][1:]
        )

        if len(latents.shape) == 4:
            latents = latents[None, ...]

        prompts = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "prompts", str, local_idx
        )

        img = retrieve_row_from_lmdb(
            self.envs[shard_id],
            "img", np.uint8, local_idx,
            shape=(480, 832, 3)
        )
        img = Image.fromarray(img)
        img = TF.to_tensor(img).sub_(0.5).div_(0.5)

        project_imgs = retrieve_row_from_lmdb(
            self.envs[shard_id],
            'project_imgs', np.uint8, local_idx,
            shape=(480, 832, 3)
        )

        project_imgs = retrieve_row_from_lmdb(
            self.envs[shard_id],
            'project_masks', np.uint8, local_idx,
            shape=(480, 832, 1)
        )
        # ToDO: img -> point_map -> condition
        # 通过lmdb读取的： 单个lmdb结构 "prompts_idx":得到第idx个字符 "latents"， "img"同
        return {
            "prompts": prompts,
            "project_imgs":project_imgs,
            "project_masks":np.ones(),
            # 感觉regression loss是为了缓解student模型没有见到过真实的数据
            # 既然我们拥有现成的数据集，可以直接对video 进行vae encode来构造这个ode latent，得到的latent比teacher模型构造的还要好
            #"ode_latent": torch.tensor(latents, dtype=torch.float32), # 在这个框架下没有用到，DMD1中应该是用来算regression loss的。据说影响不大。
            "ode_latent": 0, #占位
            "img": img # video的首帧
        }
    
        # 保留regression的接口的话就需要先进行一下vae encode video
        # 直接弃用regression loss就直接None就可以，self-forcing plus里面没有用到这个ode_latent

class TextImagePairDataset(Dataset):
    def __init__(
        self,
        data_dir,
        transform=None,
        eval_first_n=-1,
        pad_to_multiple_of=None
    ):
        """
        Args:
            data_dir (str): Path to the directory containing:
                - target_crop_info_*.json (metadata file)
                - */ (subdirectory containing images with matching aspect ratio)
            transform (callable, optional): Optional transform to be applied on the image
        """
        self.transform = transform
        data_dir = Path(data_dir)

        # Find the metadata JSON file
        metadata_files = list(data_dir.glob('target_crop_info_*.json'))
        if not metadata_files:
            raise FileNotFoundError(f"No metadata file found in {data_dir}")
        if len(metadata_files) > 1:
            raise ValueError(f"Multiple metadata files found in {data_dir}")

        metadata_path = metadata_files[0]
        # Extract aspect ratio from metadata filename (e.g. target_crop_info_26-15.json -> 26-15)
        aspect_ratio = metadata_path.stem.split('_')[-1]

        # Use aspect ratio subfolder for images
        self.image_dir = data_dir / aspect_ratio
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Load metadata
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        eval_first_n = eval_first_n if eval_first_n != -1 else len(self.metadata)
        self.metadata = self.metadata[:eval_first_n]

        # Verify all images exist
        for item in self.metadata:
            image_path = self.image_dir / item['file_name']
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

        self.dummy_prompt = "DUMMY PROMPT"
        self.pre_pad_len = len(self.metadata)
        if pad_to_multiple_of is not None and len(self.metadata) % pad_to_multiple_of != 0:
            # Duplicate the last entry
            self.metadata += [self.metadata[-1]] * (
                pad_to_multiple_of - len(self.metadata) % pad_to_multiple_of
            )

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        """
        Returns:
            dict: A dictionary containing:
                - image: PIL Image
                - caption: str
                - target_bbox: list of int [x1, y1, x2, y2]
                - target_ratio: str
                - type: str
                - origin_size: tuple of int (width, height)
        """
        item = self.metadata[idx]

        # Load image
        image_path = self.image_dir / item['file_name']
        image = Image.open(image_path).convert('RGB')

        # Apply transform if specified
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'prompts': item['caption'],
            'target_bbox': item['target_crop']['target_bbox'],
            'target_ratio': item['target_crop']['target_ratio'],
            'type': item['type'],
            'origin_size': (item['origin_width'], item['origin_height']),
            'idx': idx
        }

class OurCustomDataset_RE10K(Dataset):
    def __init__(self,data_path,device=torch.device("cuda:0"), dtype = torch.bfloat16,warp_op_size = [224, 384],target_frame_num = 81):
        self.data_path = data_path
        self.json_path = os.path.join(data_path,"annotations","train.json")
        # self.Pi3_model = Pi3_model(device=device,dtype=dtype,warp_op_size = warp_op_size)
        self.target_img_size = warp_op_size
        self.target_frame_num = target_frame_num
        self.warp_result = []
        self._json_load()
        # self._pre_compute_warp()

    def video_to_tensor(self, video_path):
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
        target_size = self.target_img_size
        target_frames = self.target_frame_num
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
            # return None
        elif frame_count > target_frames:
            # 随机丢弃多余帧
            selected_indices = sorted(random.sample(range(frame_count), target_frames))
            frames = [frames[i] for i in selected_indices]
        
        # 转换为张量
        frames_np = np.stack(frames, axis=0)  # (v, h, w, 3)
        frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
        # final_tensor = frames_tensor.unsqueeze(0)  # (1, v, 3, h, w)
        
        return frames_tensor

    def _json_load(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            self.meta_data = json.load(f)
    def _pre_compute_warp(self):
        for i in tqdm(range(len(self.meta_data)), desc="Precompute Warp Result"):
            video_name = self.meta_data[i]["clip_name"]
            video_path = os.path.join(self.data_path,self.meta_data[i]["clip_path"],video_name+".mp4")
            project_imgs, project_masks, first_frame = self.Pi3_model.forward(video_path)
            self.warp_result.append([project_imgs, project_masks, first_frame])         
    def __len__(self):
        return len(self.meta_data)
    def __getitem__(self, idx):
        prompts = self.meta_data[idx]["caption"]
        # video
        video_name = self.meta_data[idx]["clip_name"]
        video_path = os.path.join(self.data_path,self.meta_data[idx]["clip_path"],video_name+".mp4")
        video = self.video_to_tensor(video_path)

        return {
            "prompts": prompts,
            "video": video,
            # "project_imgs":project_imgs.squeeze(0).cpu(), # 3 81 224 384 tensor
            # "project_masks":project_masks.squeeze(0).cpu(), # 1 81 224 384 tensor
            "ode_latent": 0, # dummy
            #"img": first_frame.squeeze(0).permute(1, 2, 0).sub_(0.5).div_(0.5).cpu() # tensor: 224 384 3 【-1 - 1】
        }

        # ToDo(xwy): 检查所有的尺寸/类型，以及输入到pi3时是否-1 - 1以及最后的结果是否要求-1 - 1

class OurCustomDataset_RE10K_Valid(Dataset):
    def __init__(self,data_path,device=torch.device("cuda:0"), dtype = torch.bfloat16,warp_op_size = [224, 384],target_frame_num = 81):
        self.data_path = "/mnt/petrelfs/renchengwei/Self-Forcing-Plus/valid_data" #data_path
        self.data_path2 = data_path
        self.json_path = os.path.join(self.data_path,"annotations","train.json")
        self.json_path2 = os.path.join(self.data_path2,"annotations","train.json")
        # self.Pi3_model = Pi3_model(device=device,dtype=dtype,warp_op_size = warp_op_size)
        self.target_img_size = warp_op_size
        self.target_frame_num = target_frame_num
        self.warp_result = []
        self._json_load()
        # self._pre_compute_warp()

    def video_to_tensor(self, video_path):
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
        target_size = self.target_img_size
        target_frames = self.target_frame_num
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
            # return None
        elif frame_count > target_frames:
            # 随机丢弃多余帧
            selected_indices = sorted(random.sample(range(frame_count), target_frames))
            frames = [frames[i] for i in selected_indices]
        
        # 转换为张量
        frames_np = np.stack(frames, axis=0)  # (v, h, w, 3)
        frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
        # final_tensor = frames_tensor.unsqueeze(0)  # (1, v, 3, h, w)
        
        return frames_tensor

    def _json_load(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            self.meta_data1 = json.load(f)
        with open(self.json_path2,"r", encoding="utf-8") as f:
            self.meta_data2 = json.load(f)[-50:]
        self.meta_data = self.meta_data1+self.meta_data2
        # self.meta_data = self.meta_data
            # self.meta_data = self.meta_data[-10:]
            # print(len(self.meta_data))
    def _pre_compute_warp(self):
        for i in tqdm(range(len(self.meta_data)), desc="Precompute Warp Result"):
            video_name = self.meta_data[i]["clip_name"]
            video_path = os.path.join(self.data_path,self.meta_data[i]["clip_path"],video_name+".mp4")
            project_imgs, project_masks, first_frame = self.Pi3_model.forward(video_path)
            self.warp_result.append([project_imgs, project_masks, first_frame])
            
    def __len__(self):
        return len(self.meta_data)
    def __getitem__(self, idx):
        prompts = self.meta_data[idx]["caption"]
        # video
        video_name = self.meta_data[idx]["clip_name"]
        video_path = os.path.join(self.data_path,self.meta_data[idx]["clip_path"],video_name+".mp4")
        if not os.path.exists(video_path):
            video_path = os.path.join(self.data_path2,self.meta_data[idx]["clip_path"],video_name+".mp4")
        video = self.video_to_tensor(video_path)
        # 得到project_imgs project_masks first_frame
        # project_imgs, project_masks, first_frame = self.Pi3_model.forward(video_path)
        # project_imgs, project_masks, first_frame = self.warp_result[idx]

        return {
            "prompts": prompts,
            "video": video,
            "ode_latent": 0, # dummy
        }

class OurCustomDataset_DL10K_Valid(Dataset):
    def __init__(self,data_path = "/mnt/petrelfs/renchengwei/Self-Forcing-Plus/valid_data_DL10K",device=torch.device("cuda:0"), dtype = torch.bfloat16,warp_op_size = [224, 384],target_frame_num = 81):
        self.data_path = data_path #data_path
        self.json_path = os.path.join(self.data_path,"annotations","train.json")
        # self.Pi3_model = Pi3_model(device=device,dtype=dtype,warp_op_size = warp_op_size)
        self.target_img_size = warp_op_size
        self.target_frame_num = target_frame_num
        self.warp_result = []
        self._json_load()
        # self._pre_compute_warp()

    def video_to_tensor(self, video_path):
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
        target_size = self.target_img_size
        target_frames = self.target_frame_num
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
            # return None
        elif frame_count > target_frames:
            # 先选择前250帧
            frames = frames[:400]
            frame_count = len(frames)
            # 随机丢弃多余帧
            selected_indices = sorted(random.sample(range(frame_count), target_frames))
            frames = [frames[i] for i in selected_indices]
        
        # 转换为张量
        frames_np = np.stack(frames, axis=0)  # (v, h, w, 3)
        frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0
        # final_tensor = frames_tensor.unsqueeze(0)  # (1, v, 3, h, w)
        
        return frames_tensor

    def _json_load(self):
        with open(self.json_path, "r", encoding="utf-8") as f:
            self.meta_data = json.load(f)
        # self.meta_data = self.meta_data
            # self.meta_data = self.meta_data[-10:]
            # print(len(self.meta_data))
    def _pre_compute_warp(self):
        for i in tqdm(range(len(self.meta_data)), desc="Precompute Warp Result"):
            video_name = self.meta_data[i]["clip_name"]
            video_path = os.path.join(self.data_path,self.meta_data[i]["clip_path"],video_name+".mp4")
            project_imgs, project_masks, first_frame = self.Pi3_model.forward(video_path)
            self.warp_result.append([project_imgs, project_masks, first_frame])
            
    def __len__(self):
        return len(self.meta_data)
    def __getitem__(self, idx):
        prompts = self.meta_data[idx]["caption"]
        # video
        video_name = self.meta_data[idx]["clip_name"]
        video_path = os.path.join(self.data_path,self.meta_data[idx]["clip_path"],video_name+".mp4")
        if not os.path.exists(video_path):
            video_path = os.path.join(self.data_path2,self.meta_data[idx]["clip_path"],video_name+".mp4")
        video = self.video_to_tensor(video_path)
        # 得到project_imgs project_masks first_frame
        # project_imgs, project_masks, first_frame = self.Pi3_model.forward(video_path)
        # project_imgs, project_masks, first_frame = self.warp_result[idx]

        return {
            "prompts": prompts,
            "video": video,
            "ode_latent": 0, # dummy
        }



def cycle(dl):
    while True:
        for data in dl:
            yield data

def main():
    data_path = "/mnt/petrelfs/renchengwei/sftp-src/FLUX/data/RealEstate10K"
    Dataset = OurCustomDataset_RE10K(data_path,warp_op_size=[224, 384])
    print(len(Dataset))
    print(Dataset[1]["img"].shape,Dataset[1]["project_imgs"].shape)

if __name__ == "__main__":
    main() 