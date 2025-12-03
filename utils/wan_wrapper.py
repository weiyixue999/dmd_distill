import os
import types
from typing import List, Optional
import torch
from torch import nn
import copy
from utils.scheduler import SchedulerInterface, FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.model import WanModel, RegisterTokens, GanAttentionBlock,WarpCondEmbedder
from wan.modules.vae import _video_vae
from wan.modules.t5 import umt5_xxl
from wan.modules.clip import CLIPModel
from wan.modules.causal_model import CausalWanModel
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
import torch.distributed as dist

class WanTextEncoder(torch.nn.Module):
    def __init__(self, model_name="Wan2.1-T2V-14B") -> None:
        super().__init__()
        self.model_name = model_name

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)
        self.text_encoder.load_state_dict(
            torch.load(f"wan_models/{self.model_name}/models_t5_umt5-xxl-enc-bf16.pth",
                       map_location='cpu', weights_only=False)
        )

        self.tokenizer = HuggingfaceTokenizer(
            name=f"wan_models/{self.model_name}/google/umt5-xxl/", seq_len=512, clean='whitespace')

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(
            text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)

        for u, v in zip(context, seq_lens):
            u[v:] = 0.0  # set padding to 0.0
        # print("context_shape:", context.shape)
        return {
            "prompt_embeds": context
        }


class WanCLIPEncoder(torch.nn.Module):
    def __init__(self, model_name="Wan2.1-T2V-14B"):
        super().__init__()
        self.model_name = model_name
        self.image_encoder = CLIPModel(
            dtype=torch.float16,
            device=torch.device('cpu'),
            checkpoint_path=os.path.join(
                f"wan_models/{self.model_name}/",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
            )
        )

    @property
    def device(self):
        # Assume we are always on GPU
        return torch.cuda.current_device()

    def forward(self, img):
        # img = TF.to_tensor(img).sub_(0.5).div_(0.5).cuda()
        img = img[:, None, :, :].to(self.device)
        clip_encoder_out = self.image_encoder.visual([img]).squeeze(0)
        return clip_encoder_out


class WanVAEWrapper(torch.nn.Module):
    def __init__(self, model_name="Wan2.1-T2V-14B"):
        super().__init__()
        self.model_name = model_name
        mean = [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
            0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921
        ]
        std = [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
            3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        # init model
        self.model = _video_vae(
            pretrained_path=f"wan_models/{self.model_name}/Wan2.1_VAE.pth",
            z_dim=16,
        ).eval().requires_grad_(False)

        self.dtype = torch.bfloat16

        self.vae_stride = (4, 8, 8)
        self.target_video_length = 81

    def encode(self, pixel):
        # b c n h w
        device, dtype = pixel[0].device, self.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]
        output = [
            self.model.encode(u.to(self.dtype).unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        return output

    def run_vae_encoder(self, img):
        # img = TF.to_tensor(img).sub_(0.5).div_(0.5).cuda()
        # img = img.squeeze(0)
        img = img.to(torch.bfloat16).cuda()
        h, w = img.shape[1:] #224, 384 #
        lat_h = h // self.vae_stride[1]
        lat_w = w // self.vae_stride[2]

        msk = torch.ones(
            1,
            self.target_video_length, # 81
            lat_h,
            lat_w,
            device=torch.device("cuda"),
        )
        msk[:, 1:] = 0
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]
        vae_encode_out = self.encode(
            [
                torch.concat(
                    [
                        torch.nn.functional.interpolate(img[None].cpu(), size=(h, w), mode="bicubic").transpose(0, 1),
                        torch.zeros(3, self.target_video_length - 1, h, w),
                    ],
                    dim=1,
                ).cuda()
            ],
        )[0]
        # msk 4 21 28 48 
        # print(vae_encode_out.shape) # torch.Size([16, 21, 28, 48]) 
        vae_encode_out = torch.concat([msk, vae_encode_out]).to(torch.bfloat16)
        return [vae_encode_out]

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        # pixel: [batch_size, num_channels, num_frames, height, width]
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = [
            self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        # from [batch_size, num_frames, num_channels, height, width]
        # to [batch_size, num_channels, num_frames, height, width]
        zs = latent.permute(0, 2, 1, 3, 4)
        if use_cache:
            assert latent.shape[0] == 1, "Batch size must be 1 when using cache"

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        if use_cache:
            decode_function = self.model.cached_decode
        else:
            decode_function = self.model.decode

        output = []
        for u in zs:
            output.append(decode_function(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # from [batch_size, num_channels, num_frames, height, width]
        # to [batch_size, num_frames, num_channels, height, width]
        output = output.permute(0, 2, 1, 3, 4)
        return output


class WanDiffusionWrapper(torch.nn.Module):
    def __init__(
            self,
            model_name="Wan2.1-T2V-14B",
            seq_len = 7056,
            timestep_shift=8.0,
            is_causal=False,
            local_attn_size=-1,
            sink_size=0,
            if_warp_condition=True
    ):
        super().__init__()
        self.model_name = model_name
        self.dim = 5120 if "14B" in model_name else 1536 #1.3B 1536
        self.if_warp_condition = if_warp_condition

        if is_causal:
            self.model = CausalWanModel.from_pretrained(
                f"wan_models/{model_name}/", local_attn_size=local_attn_size, sink_size=sink_size)
        else:
            self.model = WanModel.from_pretrained(f"wan_models/{model_name}/")
            # HACK (rcw): WanModel init with torch.float32, here we force it to bfloat16 to avoid dtype mismatch. Should be fixed in the future.
            self.model.to(torch.bfloat16)
        self.model.eval()

        # For non-causal diffusion, all frames share the same timestep
        self.uniform_timestep = not is_causal

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)
        # TODO(rcw): the original size for 480P, dont forget to change the seq_len when using other size
        # self.seq_len = 32760  # [1, 21, 16, 60, 104]
        self.seq_len = seq_len
        self.post_init()

    def enable_gradient_checkpointing(self) -> None:
        self.model.enable_gradient_checkpointing()

    def adding_cls_branch(self, atten_dim=1536, num_class=4, time_embed_dim=0) -> None:
        # NOTE: This is hard coded for WAN2.1-T2V-1.3B for now!!!!!!!!!!!!!!!!!!!!
        self._cls_pred_branch = nn.Sequential(
            # Input: [B, 384, 21, 60, 104]
            nn.LayerNorm(atten_dim * 3 + time_embed_dim),
            # nn.Linear(atten_dim * 3 + time_embed_dim, 1536),
            nn.Linear(atten_dim * 3 + time_embed_dim, self.dim),
            nn.SiLU(),
            nn.Linear(atten_dim, num_class)
        )
        self._cls_pred_branch.requires_grad_(True)
        num_registers = 3
        self._register_tokens = RegisterTokens(num_registers=num_registers, dim=atten_dim)
        self._register_tokens.requires_grad_(True)

        gan_ca_blocks = []
        for _ in range(num_registers):
            block = GanAttentionBlock()
            gan_ca_blocks.append(block)
        self._gan_ca_blocks = nn.ModuleList(gan_ca_blocks)
        self._gan_ca_blocks.requires_grad_(True)
        # self.has_cls_branch = True

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert flow matching's prediction to x0 prediction.
        flow_pred: the prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = noise - x0
        x_t = (1-sigma_t) * x0 + sigma_t * noise
        we have x0 = x_t - sigma_t * pred
        see derivations https://chatgpt.com/share/67bf8589-3d04-8008-bc6e-4cf1a24e2d0e
        """
        # use higher precision for calculations
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device), [flow_pred, xt,
                                                        self.scheduler.sigmas,
                                                        self.scheduler.timesteps]
        )

        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred
        return x0_pred.to(original_dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """
        Convert x0 prediction to flow matching's prediction.
        x0_pred: the x0 prediction with shape [B, C, H, W]
        xt: the input noisy data with shape [B, C, H, W]
        timestep: the timestep with shape [B]

        pred = (x_t - x_0) / sigma_t
        """
        # use higher precision for calculations
        original_dtype = x0_pred.dtype
        x0_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(x0_pred.device), [x0_pred, xt,
                                                      scheduler.sigmas,
                                                      scheduler.timesteps]
        )
        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        flow_pred = (xt - x0_pred) / sigma_t
        return flow_pred.to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor, conditional_dict: dict,
        timestep: torch.Tensor, kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        classify_mode: Optional[bool] = False,
        concat_time_embeddings: Optional[bool] = False,
        clean_x: Optional[torch.Tensor] = None,
        aug_t: Optional[torch.Tensor] = None,
        cache_start: Optional[int] = None,
        clip_fea: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        project_imgs: Optional[torch.Tensor] = None,
        project_masks: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        prompt_embeds = conditional_dict["prompt_embeds"]

        # [B, F] -> [B]
        if self.uniform_timestep:
            input_timestep = timestep[:, 0]
        else:
            input_timestep = timestep
        logits = None
        # X0 prediction
        if kv_cache is not None:
            flow_pred = self.model(
                noisy_image_or_video.permute(0, 2, 1, 3, 4),
                t=input_timestep, context=prompt_embeds,
                seq_len=self.seq_len,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start=current_start,
                cache_start=cache_start,
                clip_fea=clip_fea,
                y=y,
                project_imgs = project_imgs,
                project_masks = project_masks
            ).permute(0, 2, 1, 3, 4)
        else:
            if clean_x is not None:
                # teacher forcing
                flow_pred = self.model(
                    noisy_image_or_video.permute(0, 2, 1, 3, 4),
                    t=input_timestep, context=prompt_embeds,
                    seq_len=self.seq_len,
                    clean_x=clean_x.permute(0, 2, 1, 3, 4),
                    aug_t=aug_t,
                    clip_fea=clip_fea,
                    y=y,
                    project_imgs = project_imgs,
                    project_masks = project_masks
                ).permute(0, 2, 1, 3, 4)
            else:
                if classify_mode:
                    flow_pred, logits = self.model(
                        noisy_image_or_video.permute(0, 2, 1, 3, 4),
                        t=input_timestep, context=prompt_embeds,
                        seq_len=self.seq_len,
                        classify_mode=True,
                        register_tokens=self._register_tokens,
                        cls_pred_branch=self._cls_pred_branch,
                        gan_ca_blocks=self._gan_ca_blocks,
                        concat_time_embeddings=concat_time_embeddings,
                        clip_fea=clip_fea,
                        y=y,
                        project_imgs = project_imgs,
                        project_masks = project_masks
                    )
                    flow_pred = flow_pred.permute(0, 2, 1, 3, 4)
                else:
                    flow_pred = self.model(
                        noisy_image_or_video.permute(0, 2, 1, 3, 4),
                        t=input_timestep, context=prompt_embeds,
                        seq_len=self.seq_len,
                        clip_fea=clip_fea,
                        y=y,
                        project_imgs = project_imgs,
                        project_masks = project_masks
                    ).permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])

        if logits is not None:
            return flow_pred, pred_x0, logits

        return flow_pred, pred_x0

    def get_scheduler(self) -> SchedulerInterface:
        """
        Update the current scheduler with the interface's static method
        """
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(
            SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(
            SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(
            SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        """
        A few custom initialization steps that should be called after the object is created.
        Currently, the only one we have is to bind a few methods to scheduler.
        We can gradually add more methods here if needed.
        """
        self.get_scheduler()

        # HACK (rcw): Due to FSDP parameter gathering strategy, we need to manually re-formulate the warp_cond_embedder to avoid accessing the submodules of it.
        # condition in patchify layer
        if self.if_warp_condition:
            self.model.projed_rgb_patch_embedding = self.model.warp_cond_embedder.projed_rgb_patch_embedding
            self.model.projed_mask_patch_embedding = self.model.warp_cond_embedder.projed_mask_patch_embedding

            # block-wise FiLM-like conditioning layer
            self.model.projed_rgb_fuser_list = self.model.warp_cond_embedder.projed_rgb_fuser_list
        else:
            self.model.projed_rgb_patch_embedding = None
            self.model.projed_mask_patch_embedding = None
            self.model.projed_rgb_fuser_list = None

        # del the original warp_cond_embedder
        if self.if_warp_condition:
            del self.model.warp_cond_embedder
    
    # I don't know the best strategy... for post_init have delete the self.model.warp_cond_embedder
    def transfer_for_save(self):
        model = self.model
        # if hasattr(model, "module"):
        #     model = model.module  # unwrap FSDP
        # merge projed_rgb_patch_embedding, projed_mask_patch_embedding, projed_rgb_fuser_list -> warp_cond_embedder.projed_rgb_patch_embedding, warp_cond_embedder....
        
        # 可以直接读，但是是在每个GPU上分别读，每个rank只能读取一部分参数，且是flatten的 
        # state_rgb = model.projed_rgb_patch_embedding.state_dict()
        # state_mask = model.projed_mask_patch_embedding.state_dict()
        # state_fuser_list = model.projed_rgb_fuser_list.state_dict()

        # 这个不行，submodule没有被fsdp直接包装
        # state_rgb = fsdp_state_dict(model.projed_rgb_patch_embedding)
        # state_mask = fsdp_state_dict(model.projed_mask_patch_embedding)
        # state_fuser_list = fsdp_state_dict(model.projed_rgb_fuser_list.state_dict())

        # 可能的一种方案，但遇到了直接读一样的问题
        full_state_dict = fsdp_state_dict(self)
        # 提取sub
        sub_module_name1 = "model.projed_rgb_patch_embedding"
        sub_module_name2 = "model.projed_mask_patch_embedding"
        sub_module_name3 = "model.projed_rgb_fuser_list"
        prefix1 = sub_module_name1 + "."
        prefix2 = sub_module_name2 + "."
        prefix3 = sub_module_name3 + "."  
        submodule1_state_dict = {k[len(prefix1):]: v for k, v in full_state_dict.items() if k.startswith(prefix1)}
        submodule2_state_dict = {k[len(prefix2):]: v for k, v in full_state_dict.items() if k.startswith(prefix2)}
        submodule3_state_dict = {k[len(prefix3):]: v for k, v in full_state_dict.items() if k.startswith(prefix3)}
        merged_state = {}
        # 给每个子模块加上对应的前缀，匹配 warp_cond_embedder() 的命名空间
        for k, v in submodule1_state_dict.items():
            merged_state[f'projed_rgb_patch_embedding.{k}'] = v.clone()

        for k, v in submodule2_state_dict.items():
            merged_state[f'projed_mask_patch_embedding.{k}'] = v.clone()

        for k, v in submodule3_state_dict.items():
            merged_state[f'projed_rgb_fuser_list.{k}'] = v.clone()
        print(merged_state)
        # warp_cond_embedder_state_dict = 
        # model.warp_cond_embedder = WarpCondEmbedder(transformer=model) # random init
        # model.warp_cond_embedder.load_state_dict(merged_state)

        # NOTE (rcw): Here seems have another way to avoid inject new model after FSDP init, which will cause the "Non-root FSDP instance's `_is_root`" error.
        # Since full_state_dict already contains all the parameters, we can manually modify the state_dict's keys (add warp_cond_embedder. prefix for submodules' keys) to three submodules.
        # Then save the this state_dict directly. Don't need to save the with save_pretrained outside this call.

    def post_save(self):
        model = self.model
        if hasattr(model, "module"):
            model = model.module
        del model.warp_cond_embedder