"""
python create_lmdb_14b_shards.py \
--data_path /mnt/localssd/wanx_14b_data \
--lmdb_path /mnt/localssd/wanx_14B_shift-3.0_cfg-5.0_lmdb
"""
from tqdm import tqdm
import numpy as np
import argparse
import torch
import lmdb
import glob
import os
import imageio
from PIL import Image

# from utils.lmdb import store_arrays_to_lmdb, process_data_dict

def store_arrays_to_lmdb(env, arrays_dict, start_index=0):
    """
    Store rows of multiple numpy arrays in a single LMDB.
    Each row is stored separately with a naming convention.
    """
    with env.begin(write=True) as txn:
        for array_name, array in arrays_dict.items():
            for i, row in enumerate(array):
                # Convert row to bytes
                if isinstance(row, str):
                    row_bytes = row.encode()
                else:
                    row_bytes = row.tobytes()

                data_key = f'{array_name}_{start_index + i}_data'.encode()

                txn.put(data_key, row_bytes)
def main():
    """
    Aggregate all ode pairs inside a folder into a lmdb dataset.
    Each pt file should contain a (key, value) pair representing a
    video's ODE trajectories.
    """
    parser = argparse.ArgumentParser()
    # parser.add_argument("--data_path", type=str,
    #                     required=True, help="path to ode pairs")
    parser.add_argument("--meta_path", type=str,
                        required=True, help="path to ode pairs")
    
    # parser.add_argument("--prompt_path", type=str,
    #                     required=True, help="path to prompt folder")
    parser.add_argument("--video_path", type=str,
                        required=True, help="path to video folder")
    parser.add_argument("--lmdb_path", type=str,
                        required=True, help="path to lmdb")
    parser.add_argument("--num_shards", type=int,
                        default=16, help="num_shards")

    args = parser.parse_args()

    # figure out the maximum map size needed
    map_size = int(1e12)  # adapt to your need, set to 1TB by default
    os.makedirs(args.lmdb_path, exist_ok=True)
    # 1) Open one LMDB env per shard
    envs = []
    num_shards = args.num_shards
    for shard_id in range(num_shards):
        print("shard_id ", shard_id)
        path = os.path.join(args.lmdb_path, f"shard_{shard_id}")
        env = lmdb.open(path,
                        map_size=map_size,
                        subdir=True,       # set to True if you want a directory per env
                        readonly=False,
                        metasync=True,
                        sync=True,
                        lock=True,
                        readahead=False,
                        meminit=False)
        envs.append(env)

    counters = [0] * num_shards
    seen_prompts = set()  # for deduplication
    neg_prompts = set()
    total_samples = 0

    # all_files = []
    # all_files += sorted(glob.glob(os.path.join(args.data_path, "*.pt")))
    # print(f"get {len(all_files)} .pt files.")
    # 读取meta_data的json文件
    import json
    with open(f"{args.meta_path}", "r", encoding="utf-8") as f:
        datas = json.load(f)
    # 构造datadict
    data_dict = dict()

    prompts2firstframe = dict{}
    for idx,meta_data in tqdm(enumerate(datas)):
        prompt = meta_data["cap"][0]
        video_path = os.path.join(args.video_path,meta_data["path"])
        reader = imageio.get_reader(video_path)
        frame = reader.get_data(0)
        reader.close()
        prompts2firstframe[prompt] = [Image.fromarray(frame)]
    

    for idx,meta_data in tqdm(enumerate(datas)):
        video_path = os.path.join(args.video_path,meta_data["path"])
        reader = imageio.get_reader(video_path)
        frame = reader.get_data(0)
        reader.close()
        data_dict["prompts"] = meta_data["cap"][0]
        data_dict["latents"] = torch.zeros((1, 21, 16, 60, 104))
        data_dict['img'] = [Image.fromarray(frame)]

        shard_id = idx % num_shards
        # write to lmdb file
        store_arrays_to_lmdb(envs[shard_id], data_dict, start_index=counters[shard_id])
        counters[shard_id] += len(data_dict['prompts'])
        data_shape = (1, 21, 16, 60, 104) #data_dict["latents"].shape
        total_samples += 1

        # save each entry's shape to lmdb
        for shard_id, env in enumerate(envs):
            with env.begin(write=True) as txn:
                for key, val in (data_dict.items()):
                    assert len(data_shape) == 5
                    array_shape = np.array(data_shape)  # val.shape)
                    array_shape[0] = counters[shard_id]
                    shape_key = f"{key}_shape".encode()
                    print(shape_key, array_shape)
                    shape_str = " ".join(map(str, array_shape))
                    txn.put(shape_key, shape_str.encode())

    # print(f"Total {len(all_files)} videos. Finished writing {total_samples} examples into {num_shards} shards under {args.lmdb_path}")


if __name__ == "__main__":
    main()
