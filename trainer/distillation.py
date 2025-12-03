import gc
import re
import logging
from utils.dataset import OurCustomDataset_RE10K,OurCustomDataset_RE10K_Valid, OurCustomDataset_DL10K_Valid
from utils.dataset import ShardingLMDBDataset, cycle
from utils.dataset import TextDataset, TextFolderDataset
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import (
    set_seed,
    merge_dict_list
)
from torchvision import transforms
import torch.distributed as dist
from omegaconf import OmegaConf
from model import CausVid, DMD, SiD
import torch
import wandb
import time
import os
from einops import rearrange
from modelPI3.PI3_cls import Pi3_model
import numpy as np
import imageio.v2 as imageio
from wan.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan.modules.model import WanModel, RegisterTokens, GanAttentionBlock
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, WanCLIPEncoder
import torchvision.io as io
class Valider:
    def __init__(self,config,generator,text_encoder,vae,teacher_generator):
        self.config = config
        # Step 1: Initialize all models
        self.generator = generator
        self.teacher_generator = generator
        self.teacher_generator = teacher_generator
        self.text_encoder = text_encoder
        self.vae = vae
        self.device  = next(generator.parameters()).device
        unconditional_dict = self.text_encoder(
            text_prompts=[self.config.negative_prompt] * self.config.batch_size)
        unconditional_dict = {k: v.detach()
                                for k, v in unconditional_dict.items()}
        self.unconditional_dict = unconditional_dict  # cache the unconditional_dict'
        
    def inference(self, noise, conditional_dict, clip_fea = None, y = None, project_imgs = None, project_masks = None):
            # TODO(xwy):for wan1.3B-distill, using unipc scheduler and it's inference pipeline
            # How to change it into the init//
            self.scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=self.config.timestep_shift, prediction_type="flow_prediction")
            self.scheduler.set_timesteps(int(self.config.student_step), device=self.device)
            self.timesteps = self.scheduler.timesteps
            noisy_image_or_video = noise
            start_time = time.time()
            for index, current_timestep in enumerate(self.timesteps):
                if self.config.infer_cfg:
                    pred_image_or_video_cond,_ = self.generator(
                        noisy_image_or_video = noisy_image_or_video,
                        conditional_dict=conditional_dict,
                        clip_fea=clip_fea,
                        y=y,
                        project_imgs = project_imgs, #None, # project_imgs,
                        project_masks = project_masks, #None, # project_masks,
                        timestep=torch.ones(
                            noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                    )  # [B, F, C, H, W]

                    # uncondition
                    pred_image_or_video_uncond,_ = self.generator(
                        noisy_image_or_video = noisy_image_or_video,
                        conditional_dict=self.unconditional_dict,
                        clip_fea=clip_fea,
                        y=y,
                        project_imgs = None,
                        project_masks = None,
                        timestep=torch.ones(
                            noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                    )  

                    # cfg
                    pred_image_or_video_cur = pred_image_or_video_uncond + (
                        pred_image_or_video_cond - pred_image_or_video_uncond
                    ) * self.config.guidance_scale
                else:
                    if self.config.ablation:
                        if self.config.train_cfg:
                            conditional_dict = self.unconditional_dict
                    pred_image_or_video_cur,_ = self.generator(
                        noisy_image_or_video = noisy_image_or_video,
                        conditional_dict=conditional_dict,
                        clip_fea=clip_fea,
                        y=y,
                        project_imgs = project_imgs, #None, # project_imgs,
                        project_masks = project_masks, #None, # project_masks,
                        timestep=torch.ones(
                            noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                    )  # [B, F, C, H, W]


                noisy_image_or_video = self.scheduler.step(
                    pred_image_or_video_cur,
                    current_timestep,
                    noisy_image_or_video,
                    return_dict=False)[0]
                # next_timestep = self.denoising_step_list[index + 1] * torch.ones(
                #     noise.shape[:2], dtype=torch.long, device=noise.device)

                # noisy_image_or_video = self.scheduler.add_noise(
                #     pred_image_or_video.flatten(0, 1),
                #     torch.randn_like(pred_image_or_video.flatten(0, 1)),
                #     next_timestep.flatten(0, 1)
                # ).unflatten(0, noise.shape[:2])
            end_time = time.time()
            rank = torch.distributed.get_rank()
            print(f"cuda:{rank}_generation_time:", end_time-start_time)
            video = self.vae.decode_to_pixel(noisy_image_or_video)
            video = (video * 0.5 + 0.5).clamp(0, 1)
            return video

    def inference_teacher(self,noise,conditional_dict, clip_fea = None, y = None, project_imgs = None, project_masks = None):
            # TODO(xwy):for wan1.3B, using unipc scheduler and it's inference pipeline
            self.scheduler_teacher = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=self.config.timestep_shift, prediction_type="flow_prediction")
            self.scheduler_teacher.set_timesteps(50, device=self.device)
            self.timesteps_teacher = self.scheduler_teacher.timesteps
            noisy_image_or_video = noise
            start_time = time.time()
            for index, current_timestep in enumerate(self.timesteps_teacher):
                # condition
                pred_image_or_video_cond,_ = self.teacher_generator(
                    noisy_image_or_video = noisy_image_or_video,
                    conditional_dict=conditional_dict,
                    clip_fea=clip_fea,
                    y=y,
                    project_imgs = project_imgs,
                    project_masks = project_masks,
                    timestep=torch.ones(
                        noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                )  # [B, F, C, H, W]

                # uncondition
                pred_image_or_video_uncond,_ = self.teacher_generator(
                    noisy_image_or_video = noisy_image_or_video,
                    conditional_dict=self.unconditional_dict,
                    clip_fea=clip_fea,
                    y=y,
                    project_imgs = None,
                    project_masks = None,
                    timestep=torch.ones(
                        noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                )  

                # cfg
                if self.config.ablation:
                    if self.config.train_cfg:
                        pred_image_or_video_cur = pred_image_or_video_uncond
                    else:
                        pred_image_or_video_cur = pred_image_or_video_cond
                else:
                    pred_image_or_video_cur = pred_image_or_video_uncond + (
                        pred_image_or_video_cond - pred_image_or_video_uncond
                    ) * self.config.guidance_scale                    

                noisy_image_or_video = self.scheduler_teacher.step(
                    pred_image_or_video_cur,
                    current_timestep,
                    noisy_image_or_video,
                    return_dict=False)[0] # ([1, 21, 16, 28, 48]) 
                # y[0] 20 21 28 48 - 16 21 28 48 - 16 1 28 48 - 1 16 28 48
                # first_latent = y[0][4:,:,:,:][:,:1,:,:].permute(1,0,2,3) 
                # noisy_image_or_video[0,:1,:,:,:] = noisy_image_or_video[0,1:2,:,:,:]              

            end_time = time.time()
            rank = torch.distributed.get_rank()
            print(f"cuda:{rank}_teacher_generation_time:", end_time-start_time)
            video = self.vae.decode_to_pixel(noisy_image_or_video)
            video = (video * 0.5 + 0.5).clamp(0, 1)
            # self.scheduler_teacher.reset_step_index() # 初始化step_index，以便下一条视频继续推理
            return video


class Trainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed training environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "causvid":
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device) 
            self.Pi3 = Pi3_model(device=torch.device(f"cuda:{self.device}"))
        elif config.distribution_loss == "sid":
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # Save pretrained model state_dicts to CPU
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()

        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )
        # if not self.config.debug:
        self.model.real_score = fsdp_wrap(
            self.model.real_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.real_score_fsdp_wrap_strategy
        )

        self.model.fake_score = fsdp_wrap(
            self.model.fake_score,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.fake_score_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        # TODO(xwy):valider
        self.Valider = Valider(config = config,
                               generator = self.model.generator,
                               text_encoder=self.model.text_encoder,
                               vae = self.model.vae,
                               teacher_generator=self.model.real_score)

        if self.config.i2v:
            self.model.image_encoder = fsdp_wrap(
                self.model.image_encoder,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=config.image_encoder_fsdp_wrap_strategy,
                min_num_params=int(5e6),
                cpu_offload=getattr(config, "image_encoder_cpu_offload", False)
            )
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16)

        elif not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)

        self.generator_optimizer = torch.optim.AdamW(
            [param for param in self.model.generator.parameters()
             if param.requires_grad],
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay
        )

        self.critic_optimizer = torch.optim.AdamW(
            [param for param in self.model.fake_score.parameters()
             if param.requires_grad],
            lr=config.lr_critic if hasattr(config, "lr_critic") else config.lr,
            betas=(config.beta1_critic, config.beta2_critic),
            weight_decay=config.weight_decay
        )

        # Step 3: Initialize the dataloader
        # Todo(dataset): 确定数据集的内容：img/prompt/latent，还需要添加warped_imgs
        if True:
            dataset = OurCustomDataset_RE10K(config.data_path,warp_op_size = [224, 384])  
            # TODO(xwy):valid_ds
            dataset_valid = OurCustomDataset_RE10K_Valid(config.data_path,warp_op_size = [224, 384])
        else:
            if self.config.i2v:
                dataset = ShardingLMDBDataset(config.data_path, max_pair=int(1e8))
            else:
                if self.config.data_type == "text_folder":
                    data_max_count = config.get("data_max_count", 30000)
                    dataset = TextFolderDataset(config.data_path, data_max_count)
                elif self.config.data_type == "text_file":
                    dataset = TextDataset(config.data_path)
                else:
                    raise ValueError("Invalid data type")
        # dataset = OurCustomDataset_RE10K(config.data_path,device=torch.device("cuda"),dtype=torch.bfloat16,warp_op_size = [224, 384])
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)
        sampler_valid = torch.utils.data.distributed.DistributedSampler(
            dataset_valid, shuffle=True, drop_last=True)
        dataloader_valid = torch.utils.data.DataLoader(
            dataset_valid,
            batch_size=config.batch_size,
            sampler=sampler_valid,
            num_workers=8)
        
        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)
        self.dataloader_valid = dataloader_valid

        ##############################################################################################################
        # 6. Set up EMA parameter containers
        rename_param = (
            lambda name: name.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
        )
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue

            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        self.ema_weight = config.get("ema_weight", -1.0)
        self.ema_start_step = config.get("ema_start_step", 0)
        self.generator_ema = None
        if (self.ema_weight > 0.0) and (self.step >= self.ema_start_step):
            print(f"Setting up EMA with weight {self.ema_weight}")
            self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

        ##############################################################################################################
        # 7. (If resuming) Load the model and optimizer, lr_scheduler, ema's statedicts
        if getattr(config, "resume_ckpt", False):
            print(f"Resuming training from {config.resume_ckpt}")
            
            # Set resume step
            if getattr(config, "resume_step", False):
                self.step = config.resume_step
                print(f"Resuming from step {self.step}")

            # Load generator_ema checkpoint (if exists)
            generator_ema_path = os.path.join(config.resume_ckpt, "generator_ema.pt")
            if os.path.exists(generator_ema_path):
                # Initialize EMA if not already initialized (needed for loading state)
                if self.generator_ema is None and self.ema_weight > 0.0:
                    print("Initializing EMA for resume...")
                    generator_state_dict = torch.load(generator_ema_path, map_location="cpu")
                    # FSDP will automatically handle dtype conversion
                    self.model.generator.load_state_dict(generator_state_dict, strict=True)
                    self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)
                    print("Generator EMA checkpoint loaded successfully")
            else:
                print(f"Info: Generator EMA checkpoint not found at {generator_ema_path}")
            
            # Load generator checkpoint
            generator_path = os.path.join(config.resume_ckpt, "generator.pt")
            if os.path.exists(generator_path):
                print(f"Loading generator from {generator_path}")
                generator_state_dict = torch.load(generator_path, map_location="cpu")
                print(generator_state_dict.keys())
                # FSDP will automatically handle dtype conversion
                self.model.generator.load_state_dict(generator_state_dict, strict=True)
                print("Generator checkpoint loaded successfully")
            else:
                print(f"Warning: Generator checkpoint not found at {generator_path}")
            
            # Load critic checkpoint
            critic_path = os.path.join(config.resume_ckpt, "critic.pt")
            if os.path.exists(critic_path):
                print(f"Loading critic from {critic_path}")
                critic_state_dict = torch.load(critic_path, map_location="cpu")
                # FSDP will automatically handle dtype conversion
                self.model.fake_score.load_state_dict(critic_state_dict, strict=True)
                print("Critic checkpoint loaded successfully")
            else:
                print(f"Warning: Critic checkpoint not found at {critic_path}")
        

        ##############################################################################################################

        # Let's delete EMA params for early steps to save some computes at training and inference
        # if self.step < config.ema_start_step:
        #     self.generator_ema = None

        self.max_grad_norm_generator = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_grad_norm_critic = getattr(config, "max_grad_norm_critic", 10.0)
        self.previous_time = None

    def save(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        critic_state_dict = fsdp_state_dict(
            self.model.fake_score)

        if (self.ema_weight > 0.0) and (self.ema_start_step < self.step):
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
                "generator_ema": self.generator_ema.state_dict(),
            }
        else:
            state_dict = {
                "generator": generator_state_dict,
                "critic": critic_state_dict,
            }

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "model.pt"))
    
    def save2(self):
        print("Start gathering distributed model states...")
        generator_state_dict = fsdp_state_dict(
            self.model.generator)
        state_dict = generator_state_dict
        
        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "generator.pt"))
            print("Model saved to", os.path.join(self.output_path,
                  f"checkpoint_model_{self.step:06d}", "generator.pt"))
    
    def custom_save(self):
        # 1️⃣ 解包：拿到真实模型
        generator = self.model.generator
        # 2️⃣ 调用你已有的预处理逻辑
        generator.transfer_for_save()

        # 4️⃣ 获取完整 state_dict（FSDP 合并后）
        generator_state_dict = fsdp_state_dict(generator)

        # 5️⃣ 保存（只 rank0）
        if dist.get_rank() == 0:
            generator.model.save_pretrained(
                "checkpoints/wan_model_3",
                state_dict=generator_state_dict,
                safe_serialization=True
            )
            # print("✅ 模型保存成功（FSDP 环境下已临时移除共享模块）")
   
    def valid_one_step(self,idx,batch,TEACHER = False):
        self.model.eval()  # prevent any randomness (e.g. dropout)
        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        video = batch["video"] # b v 3 h w
        Pir_result = self.Pi3.forward(video,spiral=True)
        project_imgs, project_masks, first_frame = Pir_result["project_imgs"], Pir_result["project_masks"],Pir_result["first_frame"]
        # check project_imgs
        first_frame = first_frame.sub_(0.5).div_(0.5).cpu() # tensor:1 3 224 384 【-1 - 1】
        batch["img"] = first_frame
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size
        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict
            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0) # 3 224 384 -1 - 1
                clip_fea = self.model.image_encoder(img)
                if self.config.change_video_first_frame_version1:
                    y = self.model.vae.run_vae_encoder(img) # torch.Size([16+4, 21, 28, 48])
                else:
                    video = 2*(video-0.5)
                    y_video = self.model.vae.encode(video.to(self.device).permute(0,2,1,3,4))[0] #[ torch.size(16 21 28 48) ]

                    y_first_frame = y_video[:,:1,:,:] # 16 1 28 48
                    y_zero = self.model.vae.encode(torch.zeros((1, 3, 81, 224, 384), device=self.device, dtype=torch.bfloat16))[0] #[ torch.size(16 21 28 48) ]
                    y_last_frames = y_zero[:,1:,:,:] # 16 20 28 48

                    y_ = torch.cat((y_first_frame,y_last_frames),dim=1) # 16 21 28 48
                    msk = torch.zeros((4,21,28,48),device = self.device,dtype=torch.bfloat16)
                    msk[:,:1,:,:] = 1
                    y = [torch.cat((msk,y_),dim=0)]

                # additional project condition
                if self.config.if_warp_condition:
                    project_imgs = torch.stack(self.model.vae.encode(project_imgs),dim = 0)
                    project_mask_latents = rearrange(project_masks[:, :, 1:], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=4, dh=8, dw=8)
                    project_mask_latents_first = rearrange(project_masks[:, :, :1], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=1, dh=8, dw=8)
                    project_mask_latents_first = project_mask_latents_first.repeat(1, 4, 1, 1, 1)
                    project_mask_latents = torch.cat([project_mask_latents_first, project_mask_latents], dim=2)
                    project_masks = project_mask_latents
                else:
                    project_masks = None
                    project_imgs = None
            else:
                clip_fea = None
                y = None
                project_imgs = None
                project_masks = None

            noise_shape = image_or_video_shape.copy()
            noise=torch.randn(noise_shape,device=self.device, dtype=self.dtype)
            if TEACHER:
                video_tensor = self.Valider.inference_teacher(noise, conditional_dict, clip_fea = clip_fea, y = y, project_imgs = project_imgs, project_masks = project_masks) 
            else:
                video_tensor = self.Valider.inference(noise, conditional_dict, clip_fea = clip_fea, y = y, project_imgs = project_imgs, project_masks = project_masks) 
            video = video_tensor.squeeze(0).permute(0, 2, 3, 1).cpu().numpy()
            video = (video - video.min()) / (video.max() - video.min()) * 255
            video = video.astype(np.uint8)
            # 保存为 mp4
            rank = torch.distributed.get_rank()
            if self.config.ablation:
                if self.config.train_cfg:
                    pre = "cfg_wo_depth"
                else:
                    pre = "depth_wo_cfg"
            else:
                pre = "ours"
            if TEACHER:
                # os.makedirs(f"logs/valid_videos_teacher_{pre}_gu3_re1", exist_ok=True)
                # imageio.mimsave(f'logs/valid_videos_teacher_{pre}_gu3_re1/output_{rank}_{self.step}_{idx}.mp4', video, fps=15)
                os.makedirs(f"logs_for_evaluate/teacher_{pre}", exist_ok=True)
                imageio.mimsave(f'logs_for_evaluate/teacher_{pre}/output_{rank}_{idx}.mp4', video, fps=15)
            else:
                os.makedirs(f"logs/valid_videos_{pre}_gu3_re1", exist_ok=True)
                imageio.mimsave(f'logs/valid_videos_{pre}_gu3_re1/output_{rank}_{self.step}_{idx}.mp4', video, fps=15)

    def fwdbwd_one_step(self, batch, train_generator):
        self.model.eval()  # prevent any randomness (e.g. dropout)

        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # Step 1: Get the next batch of text prompts
        text_prompts = batch["prompts"]
        video = batch["video"] # B 
        Pir_result = self.Pi3.forward(video,spiral=True)
        project_imgs, project_masks, first_frame = Pir_result["project_imgs"], Pir_result["project_masks"],Pir_result["first_frame"]
        first_frame = first_frame.sub_(0.5).div_(0.5).cpu() # tensor:1 3 224 384 【-1 - 1】
        batch["img"] = first_frame
        if self.config.i2v:
            clean_latent = None
            image_latent = None
        else:
            clean_latent = None
            image_latent = None

        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)

            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict

            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0) # 3 224 384
                clip_fea = self.model.image_encoder(img)
                # y = self.model.vae.run_vae_encoder(img)
                if self.config.change_video_first_frame_version1:
                    y = self.model.vae.run_vae_encoder(img) # torch.Size([16+4, 21, 28, 48])
                else:
                    video = 2*(video-0.5)
                    y_video = self.model.vae.encode(video.to(self.device).permute(0,2,1,3,4))[0] #[ torch.size(16 21 28 48) ]

                    y_first_frame = y_video[:,:1,:,:] # 16 1 28 48
                    y_zero = self.model.vae.encode(torch.zeros((1, 3, 81, 224, 384), device=self.device, dtype=torch.bfloat16))[0] #[ torch.size(16 21 28 48) ]
                    y_last_frames = y_zero[:,1:,:,:] # 16 20 28 48

                    y_ = torch.cat((y_first_frame,y_last_frames),dim=1) # 16 21 28 48
                    msk = torch.zeros((4,21,28,48),device = self.device,dtype=torch.bfloat16)
                    msk[:,:1,:,:] = 1
                    y = [torch.cat((msk,y_),dim=0)]
                # additional project condition
                if self.config.if_warp_condition:
                    project_imgs = torch.stack(self.model.vae.encode(project_imgs),dim = 0)
                    project_mask_latents = rearrange(project_masks[:, :, 1:], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=4, dh=8, dw=8)
                    project_mask_latents_first = rearrange(project_masks[:, :, :1], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=1, dh=8, dw=8)
                    project_mask_latents_first = project_mask_latents_first.repeat(1, 4, 1, 1, 1)
                    project_mask_latents = torch.cat([project_mask_latents_first, project_mask_latents], dim=2)
                    project_masks = project_mask_latents
                else:
                    project_masks = None
                    project_imgs = None

            else:
                clip_fea = None
                y = None
                project_imgs = None
                project_masks = None
            
            if self.config.regression:
                video = batch["video"] # [1, 81, 3, 226, 386]
                video = video.permute(0, 2, 1, 3, 4).to(self.device)
                clean_latent = torch.stack(self.model.vae.encode(video),dim = 0).permute(0,2,1,3,4)
            else:
                clean_latent = None

        # Step 3: Store gradients for the generator (if training the generator)
        if train_generator or self.config.regress_only:
            generator_loss, regression_loss, generator_log_dict = self.model.generator_loss(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict,
                clean_latent=clean_latent, 
                initial_latent=image_latent if self.config.i2v else None,
                clip_fea=clip_fea,
                y=y,
                project_imgs = project_imgs,
                project_masks = project_masks
            )

            torch.cuda.empty_cache()

            if self.config.regression:
                total_generator_loss = generator_loss + regression_loss
            else:
                total_generator_loss = generator_loss
            total_generator_loss.backward()
            # regression_loss.backward()
            generator_grad_norm = self.model.generator.clip_grad_norm_(
                self.max_grad_norm_generator)

            generator_log_dict.update({"generator_loss": generator_loss,
                                       "generator_grad_norm": generator_grad_norm})

            return generator_log_dict
        else:
            generator_log_dict = {}

        # Step 4: Store gradients for the critic (if training the critic)
        critic_loss, critic_log_dict = self.model.critic_loss(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            clean_latent=clean_latent,
            initial_latent=image_latent if self.config.i2v else None,
            clip_fea=clip_fea,
            y=y,
            project_imgs = project_imgs,
            project_masks = project_masks
        )

        critic_loss.backward()
        critic_grad_norm = self.model.fake_score.clip_grad_norm_(
            self.max_grad_norm_critic)

        critic_log_dict.update({"critic_loss": critic_loss,
                                "critic_grad_norm": critic_grad_norm})

        return critic_log_dict

    def generate_video(self, pipeline, prompts, image=None):
        batch_size = len(prompts)
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device="cuda", dtype=torch.bfloat16)

            # Encode the input image as the first latent
            initial_latent = pipeline.vae.encode_to_latent(image).to(device="cuda", dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames - 1, 16, 60, 104],
                device="cuda",
                dtype=self.dtype
            )
        else:
            initial_latent = None
            sampled_noise = torch.randn(
                [batch_size, self.model.num_training_frames, 16, 60, 104],
                device="cuda",
                dtype=self.dtype
            )

        video, _ = pipeline.inference(
            noise=sampled_noise,
            text_prompts=prompts,
            return_latents=True,
            initial_latent=initial_latent
        )
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        return current_video

    def train(self):
        start_step = self.step
        # if self.config.debug:
        #     self.custom_save()
        for idx,batch in enumerate(self.dataloader_valid):
            _ = self.valid_one_step(idx,batch,TEACHER=True)
        while True:
            if self.is_main_process:
                print(f"training step {self.step} ...")
            TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0
            VALID_GENERATOR = self.step % 50 == 0
            # Train the generator
            if TRAIN_GENERATOR or self.config.regress_only:
                self.generator_optimizer.zero_grad(set_to_none=True)
                extras_list = []
                batch = next(self.dataloader)
                extra = self.fwdbwd_one_step(batch, True)
                extras_list.append(extra)
                generator_log_dict = merge_dict_list(extras_list)
                self.generator_optimizer.step()
                if self.generator_ema is not None:
                    self.generator_ema.update(self.model.generator)
            if VALID_GENERATOR:
                for idx,batch in enumerate(self.dataloader_valid):
                    _ = self.valid_one_step(idx,batch)

            if self.config.regress_only:
                critic_log_dict = {}
            else:
                # Train the critic
                self.critic_optimizer.zero_grad(set_to_none=True)
                extras_list = []
                batch = next(self.dataloader)
                extra = self.fwdbwd_one_step(batch, False)
                extras_list.append(extra)
                critic_log_dict = merge_dict_list(extras_list)
                self.critic_optimizer.step()

            # Increment the step since we finished gradient update
            self.step += 1

            # Create EMA params (if not already created)
            if (self.step >= self.ema_start_step) and \
                    (self.generator_ema is None) and (self.ema_weight > 0):
                self.generator_ema = EMA_FSDP(self.model.generator, decay=self.ema_weight)

            # # Save the model
            # if self.step == 1500:
            #     self.custom_save()
            if (not self.config.no_save) and (self.step - start_step) > 0 and self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save2()
                torch.cuda.empty_cache()
            # else:
            #     torch.cuda.empty_cache()
            #     self.save2()
            #     torch.cuda.empty_cache()

            # Logging
            if self.is_main_process and not self.config.regress_only:
                wandb_loss_dict = {}
                if TRAIN_GENERATOR:
                    wandb_loss_dict.update(
                        {
                            "generator_loss": generator_log_dict["generator_loss"].mean().item(),
                            "generator_grad_norm": generator_log_dict["generator_grad_norm"].mean().item(),
                            "dmdtrain_gradient_norm": generator_log_dict["dmdtrain_gradient_norm"].mean().item()
                        }
                    )

                wandb_loss_dict.update(
                    {
                        "critic_loss": critic_log_dict["critic_loss"].mean().item(),
                        "critic_grad_norm": critic_log_dict["critic_grad_norm"].mean().item()
                    }
                )

                if not self.disable_wandb:
                    wandb.log(wandb_loss_dict, step=self.step)

            if self.step % self.config.gc_interval == 0:
                if dist.get_rank() == 0:
                    logging.info("DistGarbageCollector: Running GC.")
                gc.collect()
                torch.cuda.empty_cache()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is None:
                    self.previous_time = current_time
                else:
                    if not self.disable_wandb:
                        wandb.log({"per iteration time": current_time - self.previous_time}, step=self.step)
                    self.previous_time = current_time


class Tester:
    def __init__(self,config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed testing environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "causvid":
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device) 
            self.Pi3 = Pi3_model(device=torch.device(f"cuda:{self.device}"))
        elif config.distribution_loss == "sid":
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")

        # 先利用wan model之前的hg的check point初始化模型
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if self.config.i2v:
            self.model.image_encoder = fsdp_wrap(
                self.model.image_encoder,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=config.image_encoder_fsdp_wrap_strategy,
                min_num_params=int(5e6),
                cpu_offload=getattr(config, "image_encoder_cpu_offload", False)
            )
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16)

        elif not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)
        # 再load model
        if getattr(config, "resume_ckpt", False):
            print(f"Resuming training from {config.resume_ckpt}")
            
            # Load generator checkpoint
            generator_path = os.path.join(config.resume_ckpt, "generator.pt")
            if os.path.exists(generator_path):
                print(f"Loading generator from {generator_path}")
                generator_state_dict = torch.load(generator_path, map_location="cpu")
                # FSDP will automatically handle dtype conversion
                self.model.generator.load_state_dict(generator_state_dict, strict=True)
                print("Generator checkpoint loaded successfully")
                self.generator = self.model.generator
            else:
                print(f"Warning: Generator checkpoint not found at {generator_path}")
        
        ########################## Test dataset ##########################################
        dataset_valid = OurCustomDataset_RE10K_Valid(config.data_path,warp_op_size = [224, 384])
        # dataset_valid = OurCustomDataset_DL10K_Valid(warp_op_size = [224, 384])
        sampler_valid = torch.utils.data.distributed.DistributedSampler(
            dataset_valid, shuffle=True, drop_last=True)
        dataloader_valid = torch.utils.data.DataLoader(
            dataset_valid,
            batch_size=config.batch_size,
            sampler=sampler_valid,
            num_workers=8)
        self.dataloader_valid = dataloader_valid

    def inference_pipline(self, noise, conditional_dict, clip_fea = None, y = None, project_imgs = None, project_masks = None):
        self.scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=self.config.timestep_shift, prediction_type="flow_prediction")
        self.scheduler.set_timesteps(int(self.config.student_step), device=self.device)
        self.timesteps = self.scheduler.timesteps
        noisy_image_or_video = noise
        start_time = time.time()
        for index, current_timestep in enumerate(self.timesteps):
            if self.config.infer_cfg:
                # just for ablation, in student model we don't use cfg
                pred_image_or_video_cond,_ = self.generator(
                    noisy_image_or_video = noisy_image_or_video,
                    conditional_dict=conditional_dict,
                    clip_fea=clip_fea,
                    y=y,
                    project_imgs = project_imgs,
                    project_masks = project_masks,
                    timestep=torch.ones(
                        noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                )  # [B, F, C, H, W]

                # uncondition
                pred_image_or_video_uncond,_ = self.generator(
                    noisy_image_or_video = noisy_image_or_video,
                    conditional_dict=self.unconditional_dict,
                    clip_fea=clip_fea,
                    y=y,
                    project_imgs = None,
                    project_masks = None,
                    timestep=torch.ones(
                        noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                )  

                # cfg
                pred_image_or_video_cur = pred_image_or_video_uncond + (
                    pred_image_or_video_cond - pred_image_or_video_uncond
                ) * self.config.guidance_scale
            else:
                pred_image_or_video_cur,_ = self.generator(
                    noisy_image_or_video = noisy_image_or_video,
                    conditional_dict=conditional_dict,
                    clip_fea=clip_fea,
                    y=y,
                    project_imgs = project_imgs, 
                    project_masks = project_masks, 
                    timestep=torch.ones(
                        noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
                )  # [B, F, C, H, W]


            noisy_image_or_video = self.scheduler.step(
                pred_image_or_video_cur,
                current_timestep,
                noisy_image_or_video,
                return_dict=False)[0]
        end_time = time.time()
        rank = torch.distributed.get_rank()
        print(f"cuda:{rank}_generation_time:", end_time-start_time)
        video = self.model.vae.decode_to_pixel(noisy_image_or_video)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        return video   
    
    def infer_one_step(self,idx,batch):
        """
        batch作为输入，dict{}
        key1:"prompts" val1:str
        key2:"video" val2:tensor
        video目的是被用于：通过PI3提取第一帧img、点云、以及trajectory用于生成
        """

        self.model.eval()  # prevent any randomness (e.g. dropout)
        # Step 1: Get the next batch of text prompts
        ##################### batch作为输入
        text_prompts = batch["prompts"]
        video = batch["video"] # b v 3 h w
        video_tensor = (video[0].clamp(0, 1) * 255).byte()
        video_tensor = video_tensor.permute(0, 2, 3, 1).cpu()  # (V, H, W, 3)
        # 保存为 MP4（fps 可调整）
        # os.makedirs(f"logs_for_evaluate/gt_videos", exist_ok=True)
        rank = torch.distributed.get_rank()
        # io.write_video(f"logs_for_evaluate/gt_videos/output_{rank}_{idx}.mp4", video_tensor, fps=16, video_codec='h264')

        Pir_result = self.Pi3.forward(video,spiral=True)
        project_imgs, project_masks, first_frame = Pir_result["project_imgs"], Pir_result["project_masks"],Pir_result["first_frame"]
        # check project_imgs
        first_frame = first_frame.sub_(0.5).div_(0.5).cpu() # tensor:1 3 224 384 【-1 - 1】
        batch["img"] = first_frame
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size
        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict
            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0) # 3 224 384 -1 - 1
                clip_fea = self.model.image_encoder(img)
                if self.config.change_video_first_frame_version1:
                    # wrong version
                    y = self.model.vae.run_vae_encoder(img) # torch.Size([16+4, 21, 28, 48])
                else:
                    video = 2*(video-0.5)
                    y_video = self.model.vae.encode(video.to(self.device).permute(0,2,1,3,4))[0] #[ torch.size(16 21 28 48) ]

                    y_first_frame = y_video[:,:1,:,:] # 16 1 28 48
                    y_zero = self.model.vae.encode(torch.zeros((1, 3, 81, 224, 384), device=self.device, dtype=torch.bfloat16))[0] #[ torch.size(16 21 28 48) ]
                    y_last_frames = y_zero[:,1:,:,:] # 16 20 28 48

                    y_ = torch.cat((y_first_frame,y_last_frames),dim=1) # 16 21 28 48
                    msk = torch.zeros((4,21,28,48),device = self.device,dtype=torch.bfloat16)
                    msk[:,:1,:,:] = 1
                    y = [torch.cat((msk,y_),dim=0)]

                # additional project condition
                if self.config.if_warp_condition:
                    project_imgs = torch.stack(self.model.vae.encode(project_imgs),dim = 0)
                    project_mask_latents = rearrange(project_masks[:, :, 1:], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=4, dh=8, dw=8)
                    project_mask_latents_first = rearrange(project_masks[:, :, :1], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=1, dh=8, dw=8)
                    project_mask_latents_first = project_mask_latents_first.repeat(1, 4, 1, 1, 1)
                    project_mask_latents = torch.cat([project_mask_latents_first, project_mask_latents], dim=2)
                    project_masks = project_mask_latents
                else:
                    project_masks = None
                    project_imgs = None
            else:
                clip_fea = None
                y = None
                project_imgs = None
                project_masks = None

            noise_shape = image_or_video_shape.copy()
            noise=torch.randn(noise_shape,device=self.device, dtype=self.dtype)

            video_tensor = self.inference_pipline(noise, conditional_dict, clip_fea = clip_fea, y = y, project_imgs = project_imgs, project_masks = project_masks) 
            video = video_tensor.squeeze(0).permute(0, 2, 3, 1).cpu().numpy()
            video = (video - video.min()) / (video.max() - video.min()) * 255
            video = video.astype(np.uint8)
            # 保存为 mp4
            

            os.makedirs(f"logs_for_evaluate/ours", exist_ok=True)
            imageio.mimsave(f'logs_for_evaluate/ours/output_{rank}_{idx}.mp4', video, fps=15)
    
    def test(self):
        for idx,batch in enumerate(self.dataloader_valid):
            _ = self.infer_one_step(idx,batch)


class Tester_ablation:
    def __init__(self,config):
        self.config = config
        self.step = 0

        # Step 1: Initialize the distributed testing environment (rank, seed, dtype, logging etc.)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb

        # use a random seed for the training
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # Step 2: Initialize the model and optimizer
        if config.distribution_loss == "causvid":
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == "dmd":
            self.model = DMD(config, device=self.device) 
            self.Pi3 = Pi3_model(device=torch.device(f"cuda:{self.device}"))
        elif config.distribution_loss == "sid":
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError("Invalid distribution matching loss")
        # uncondition
        self.generator_2 = WanDiffusionWrapper(
            **getattr(config, "model_kwargs", {}),
            model_name="Wan2.1-Fun-V1.1-1.3B-InP",
            is_causal=False,
            if_warp_condition=False
        )   
        self.generator_2.requires_grad_(False)  
        # 先利用wan model之前的hg的check point初始化模型
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )
        self.generator_2 = fsdp_wrap(
            self.generator_2,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        if self.config.i2v:
            self.model.image_encoder = fsdp_wrap(
                self.model.image_encoder,
                sharding_strategy=config.sharding_strategy,
                mixed_precision=config.mixed_precision,
                wrap_strategy=config.image_encoder_fsdp_wrap_strategy,
                min_num_params=int(5e6),
                cpu_offload=getattr(config, "image_encoder_cpu_offload", False)
            )
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16)

        elif not config.no_visualize or config.load_raw_video:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)
        # 再load model
        if getattr(config, "resume_ckpt", False):
            print(f"Resuming training from {config.resume_ckpt}")
            
            # Load generator checkpoint
            generator_path = os.path.join(config.resume_ckpt, "generator.pt")
            if os.path.exists(generator_path):
                print(f"Loading generator from {generator_path}")
                generator_state_dict = torch.load(generator_path, map_location="cpu")
                # FSDP will automatically handle dtype conversion
                self.model.generator.load_state_dict(generator_state_dict, strict=True)
                print("Generator checkpoint loaded successfully")
                self.generator = self.model.generator
            else:
                print(f"Warning: Generator checkpoint not found at {generator_path}")

            # Load generator checkpoint
            generator_path = os.path.join(config.resume_ckpt2, "generator.pt")
            # generator_path_warp = os.path.join(config.resume_ckpt3, "generator.pt")
            if os.path.exists(generator_path):
                print(f"Loading generator from {generator_path}")
                generator_state_dict = torch.load(generator_path, map_location="cpu")
                # generator_state_dict_warp = torch.load(generator_path_warp, map_location="cpu")
                # # 预处理fenerator_state_dict
                # new_state_dict = {}
                # for k, v in generator_state_dict.items():
                #     if "warp_cond_embedder." in k:
                #         new_k = k.replace("warp_cond_embedder.", "")
                #     else:
                #         new_k = k
                #     new_state_dict[new_k] = v
                self.generator_2.load_state_dict(generator_state_dict, strict=True)
                print("Generator checkpoint loaded successfully")
                self.generator = self.model.generator
            else:
                print(f"Warning: Generator checkpoint not found at {generator_path}")     
        ########################## Test dataset ##########################################
        dataset_valid = OurCustomDataset_RE10K_Valid(config.data_path,warp_op_size = [224, 384])
        # dataset_valid = OurCustomDataset_DL10K_Valid(warp_op_size = [224, 384])
        sampler_valid = torch.utils.data.distributed.DistributedSampler(
            dataset_valid, shuffle=True, drop_last=True)
        dataloader_valid = torch.utils.data.DataLoader(
            dataset_valid,
            batch_size=config.batch_size,
            sampler=sampler_valid,
            num_workers=8)
        self.dataloader_valid = dataloader_valid

    def inference_pipline(self, noise, conditional_dict, clip_fea = None, y = None, project_imgs = None, project_masks = None):
        self.scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=self.config.timestep_shift, prediction_type="flow_prediction")
        self.scheduler.set_timesteps(int(self.config.student_step), device=self.device)
        self.timesteps = self.scheduler.timesteps
        noisy_image_or_video = noise
        start_time = time.time()
        for index, current_timestep in enumerate(self.timesteps):
            # if self.config.infer_cfg:
            # just for ablation, in student model we don't use cfg
            # self.generator是warp w/o cfg蒸过来的
            pred_image_or_video_cond,_ = self.generator(
                noisy_image_or_video = noisy_image_or_video,
                conditional_dict=conditional_dict,
                clip_fea=clip_fea,
                y=y,
                project_imgs = project_imgs,
                project_masks = project_masks,
                timestep=torch.ones(
                    noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
            )  # [B, F, C, H, W]

            # uncondition
            # # self.generator_2是negative condition蒸过来的
            pred_image_or_video_uncond,_ = self.generator_2(
                noisy_image_or_video = noisy_image_or_video,
                conditional_dict=self.unconditional_dict,
                clip_fea=clip_fea,
                y=y,
                project_imgs = None,
                project_masks = None,
                timestep=torch.ones(
                    noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
            )  

            # cfg
            pred_image_or_video_cur = pred_image_or_video_uncond + (
                pred_image_or_video_cond - pred_image_or_video_uncond
            ) * self.config.guidance_scale
            # else:
            #     pred_image_or_video_cur,_ = self.generator(
            #         noisy_image_or_video = noisy_image_or_video,
            #         conditional_dict=conditional_dict,
            #         clip_fea=clip_fea,
            #         y=y,
            #         project_imgs = project_imgs, 
            #         project_masks = project_masks, 
            #         timestep=torch.ones(
            #             noise.shape[:2], dtype=torch.long, device=noise.device) * current_timestep
            #     )  # [B, F, C, H, W]


            noisy_image_or_video = self.scheduler.step(
                pred_image_or_video_cur,
                current_timestep,
                noisy_image_or_video,
                return_dict=False)[0]
        end_time = time.time()
        rank = torch.distributed.get_rank()
        print(f"cuda:{rank}_generation_time:", end_time-start_time)
        video = self.model.vae.decode_to_pixel(noisy_image_or_video)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        return video   
    
    def infer_one_step(self,idx,batch):
        """
        batch作为输入，dict{}
        key1:"prompts" val1:str
        key2:"video" val2:tensor
        video目的是被用于：通过PI3提取第一帧img、点云、以及trajectory用于生成
        """

        self.model.eval()  # prevent any randomness (e.g. dropout)
        # Step 1: Get the next batch of text prompts
        ##################### batch作为输入
        text_prompts = batch["prompts"]
        video = batch["video"] # b v 3 h w

        Pir_result = self.Pi3.forward(video,spiral=True)
        project_imgs, project_masks, first_frame = Pir_result["project_imgs"], Pir_result["project_masks"],Pir_result["first_frame"]
        # check project_imgs
        first_frame = first_frame.sub_(0.5).div_(0.5).cpu() # tensor:1 3 224 384 【-1 - 1】
        batch["img"] = first_frame
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size
        # Step 2: Extract the conditional infos
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts)
            if not getattr(self, "unconditional_dict", None):
                unconditional_dict = self.model.text_encoder(
                    text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach()
                                      for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict  # cache the unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict
            if self.config.i2v:
                img = batch["img"].to(self.device).squeeze(0) # 3 224 384 -1 - 1
                clip_fea = self.model.image_encoder(img)
                if self.config.change_video_first_frame_version1:
                    # wrong version
                    y = self.model.vae.run_vae_encoder(img) # torch.Size([16+4, 21, 28, 48])
                else:
                    video = 2*(video-0.5)
                    y_video = self.model.vae.encode(video.to(self.device).permute(0,2,1,3,4))[0] #[ torch.size(16 21 28 48) ]

                    y_first_frame = y_video[:,:1,:,:] # 16 1 28 48
                    y_zero = self.model.vae.encode(torch.zeros((1, 3, 81, 224, 384), device=self.device, dtype=torch.bfloat16))[0] #[ torch.size(16 21 28 48) ]
                    y_last_frames = y_zero[:,1:,:,:] # 16 20 28 48

                    y_ = torch.cat((y_first_frame,y_last_frames),dim=1) # 16 21 28 48
                    msk = torch.zeros((4,21,28,48),device = self.device,dtype=torch.bfloat16)
                    msk[:,:1,:,:] = 1
                    y = [torch.cat((msk,y_),dim=0)]

                # additional project condition
                if self.config.if_warp_condition:
                    # print(11111111111111111111111111111111111111111111111111111111111111111)
                    project_imgs = torch.stack(self.model.vae.encode(project_imgs),dim = 0)
                    project_mask_latents = rearrange(project_masks[:, :, 1:], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=4, dh=8, dw=8)
                    project_mask_latents_first = rearrange(project_masks[:, :, :1], "b c (v dv) (h dh) (w dw) -> b (c dv dh dw) v h w", dv=1, dh=8, dw=8)
                    project_mask_latents_first = project_mask_latents_first.repeat(1, 4, 1, 1, 1)
                    project_mask_latents = torch.cat([project_mask_latents_first, project_mask_latents], dim=2)
                    project_masks = project_mask_latents
                else:
                    project_masks = None
                    project_imgs = None
            else:
                clip_fea = None
                y = None
                project_imgs = None
                project_masks = None

            noise_shape = image_or_video_shape.copy()
            noise=torch.randn(noise_shape,device=self.device, dtype=self.dtype)

            video_tensor = self.inference_pipline(noise, conditional_dict, clip_fea = clip_fea, y = y, project_imgs = project_imgs, project_masks = project_masks) 
            video = video_tensor.squeeze(0).permute(0, 2, 3, 1).cpu().numpy()
            video = (video - video.min()) / (video.max() - video.min()) * 255
            video = video.astype(np.uint8)
            # 保存为 mp4
            rank = torch.distributed.get_rank()

            os.makedirs(f"logs_for_evaluate/base", exist_ok=True)
            imageio.mimsave(f'logs_for_evaluate/base/output_{rank}_{idx}.mp4', video, fps=15)
    
    def test(self):
        for idx,batch in enumerate(self.dataloader_valid):
            _ = self.infer_one_step(idx,batch)