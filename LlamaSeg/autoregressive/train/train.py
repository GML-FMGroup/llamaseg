import sys
sys.path.append('.')
sys.path.append('..')
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
import time
import argparse
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from torchvision import transforms
from utils.distributed import init_distributed_mode
from utils.logger import create_logger
from dataset.dataset_train import build_train_dataset
from dataset.dataset_val_in_train import build_val_in_train_dataset
from tokenizer.tokenizer_image.vq_model import VQ_models
from autoregressive.models.llama import Llama_models
from autoregressive.models.io_model import IOModel
from transformers import get_scheduler

from datetime import datetime
import inspect
import numpy as np
from PIL import Image
from dataset.dataset_utils import show_mask, visualize_images, denormalize, calculate_iou


def creat_optimizer(model, weight_decay, learning_rate, betas, logger):
    # start with all of the candidate parameters
    param_dict = {pn: p for pn, p in model.named_parameters()}
    # filter out those that do not require grad
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    num_decay_params = sum(p.numel() for p in decay_params)
    num_nodecay_params = sum(p.numel() for p in nodecay_params)
    logger.info(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
    logger.info(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
    # Create AdamW optimizer and use the fused version if it is available
    fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    extra_args = dict(fused=True) if fused_available else dict()
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    logger.info(f"using fused AdamW: {fused_available}")
    return optimizer



def main(args):
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    # Setup DDP:
    init_distributed_mode(args)
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        time_record = datetime.now()
        time_record = time_record.strftime("%m%d-%H%M")

        model_string_name = args.llama_model.replace("/", "-") 
        model_name = args.clip_model_name
        experiment_dir = f"{args.results_dir}/{time_record}-{model_name}-{args.llama_type}-{model_string_name}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        show_output_masks_dir = f"{experiment_dir}/show_output_masks"
        os.makedirs(show_output_masks_dir, exist_ok=True)

        with open(f"{experiment_dir}/train_notes.log", 'w') as log_f:
            log_f.write(f'dataset: {args.selected_dataset}\n')
            log_f.write(args.train_log + '\n\n')
    else:
        logger = create_logger(None)

    logger.info(f"{args}")
    logger.info(f"Starting rank={rank}, seed={seed}, world_size={world_size}.")

    precision = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]

    IO_model = IOModel(args, device, precision)
    latent_size = args.image_size // args.downsample_size
    code_len = latent_size ** 2
    llama_model = Llama_models[args.llama_model](
        model_type=args.llama_type,
        vocab_size=args.codebook_size,

        text_token_num=args.text_token_num,
        text_feature_dim=args.text_feature_dim,

        image_token_num=code_len,
        image_patch_size=args.image_patch_size,
        image_feature_dim=args.image_feature_dim,

        resid_dropout_p=args.dropout_p,
        ffn_dropout_p=args.dropout_p,
    ).to(precision).to(device)
    logger.info(f"llama Parameters: {sum(p.numel() for p in llama_model.parameters()):,}")
    # assert 1==2

    optimizer = creat_optimizer(llama_model, args.weight_decay, args.lr, (args.beta1, args.beta2), logger)

    if args.lr_scheduler != '':
        num_training_steps = int(len(dataset) / args.batch_size / world_size * args.epochs)
        num_warmup_steps = int(0.02 * num_training_steps)  # warm-up

        lr_scheduler = get_scheduler(
            name=args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        logger.info(f"Use lr_scheduler: {args.lr_scheduler}, training_steps: {num_training_steps}, warmup_steps: {num_warmup_steps}")

    dataset = build_train_dataset(args)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Dataset contains {len(dataset):,} images")

    val_dataset = build_val_in_train_dataset(args)
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    val_data_num = val_dataset.__len__()
    val_batch_size = args.batch_size
    val_data_num_each_gpu = int(val_data_num // world_size)
    val_batch_num = int(val_data_num_each_gpu // val_batch_size)
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    val_data_num_each_gpu = val_batch_num * val_batch_size
    logger.info(f"validation data: {val_data_num}")
    logger.info(f"validation data each GPU: {val_data_num_each_gpu}")
    logger.info(f"validation batch zise: {val_batch_size}")
    logger.info(f"validation batch num: {val_batch_num}")

    if args.llama_ckpt_for_resume:
        checkpoint = torch.load(args.llama_ckpt_for_resume, map_location="cpu", weights_only=False)
        llama_model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint["scheduler"] != 0 and args.lr_scheduler != '':
            print('checkpoint["scheduler"]', checkpoint["scheduler"])
            lr_scheduler.load_state_dict(checkpoint["scheduler"])
        train_steps = checkpoint["steps"] if "steps" in checkpoint else int(args.llama_ckpt_for_resume.split('/')[-1].split('.')[0])
        start_epoch = checkpoint["epoch"]
        del checkpoint
        logger.info(f"Resume training from checkpoint: {args.llama_ckpt_for_resume}")
    elif args.sft_checkpoint_from_pretrain:
        checkpoint = torch.load(args.sft_checkpoint_from_pretrain, map_location="cpu", weights_only=False)
        llama_model.load_state_dict(checkpoint["model"], strict=True)
        train_steps = 0
        start_epoch = 0
        logger.info(f"Get resume model from {args.sft_checkpoint_from_pretrain} for finetune")
        del checkpoint
    else:
        train_steps = 0
        start_epoch = 0

    llama_model = DDP(llama_model.to(device), device_ids=[args.gpu])
    llama_model.train()

    # Variables for monitoring/logging purposes:
    log_steps = 0
    running_loss = 0
    running_token_correct_num = 0
    weight_decay_loss = 0
    start_time = time.time()

    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for output_masks, input_images, texts, valid, binary_gt_masks in loader:
            binary_gt_masks = binary_gt_masks.to(device, non_blocking=True)
            output_masks_codes, input_image_feature, input_text_feature, attn_masks = IO_model(
                output_masks=output_masks,
                input_images=input_images,
                texts=texts,
                valid=valid,
            )

            # print('output_masks', output_masks.shape)
            # print('input_images', input_images.shape)
            # print('output_masks_codes', output_masks_codes.shape, output_masks_codes)
            # print('input_image_feature', input_image_feature.shape)
            # print('input_text_feature', input_text_feature.shape)
            # print('attn_masks', attn_masks.shape)
            # print('binary_gt_masks', binary_gt_masks.shape)

            logits, loss = llama_model(
                input_token_idx = output_masks_codes[:,:-1],
                input_image_feature=input_image_feature, 
                input_text_feature=input_text_feature,
                targets=output_masks_codes, 
                mask=attn_masks[:, :, :-1,:-1], 
                valid=valid,
            )

            if torch.isnan(loss):
                print('NaN')
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            if args.max_grad_norm > 0:
                # print('clip grad')
                torch.nn.utils.clip_grad_norm_(llama_model.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if args.lr_scheduler != '':
                lr_scheduler.step()

            running_loss += loss.item()
            log_steps += 1
            train_steps += 1
            if train_steps % args.log_every == 0:

                # just for log and have a check
                with torch.no_grad():
                    bs = output_masks.shape[0]
                    predict_id = torch.argmax(logits.clone().detach(), dim=-1).reshape(bs, -1)
                    running_token_correct_num += (predict_id == output_masks_codes).sum()
                    if rank == 0:
                        train_output_res = IO_model.vq_model.decode_code(predict_id, [bs, args.codebook_embed_dim, latent_size, latent_size])
                        binary_output_masks = train_output_res
                        binary_output_masks[binary_output_masks <= 0] = 0
                        binary_output_masks[binary_output_masks > 0] = 1
                        mean_iou = calculate_iou(binary_output_masks[:, 0], binary_gt_masks).mean()
                        for i, mask in enumerate(train_output_res[:8]):
                            input_image_np = ((input_images[i]).cpu().numpy()).astype(np.uint8)
                            re_input_image = Image.fromarray(input_image_np)
                            gen_output_mask_np = (mask.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                            re_gen_output_mask = Image.fromarray(gen_output_mask_np)
                            stacked_gen_image = show_mask(input_image_np, gen_output_mask_np)
                            output_mask_np_o = ((binary_gt_masks[i]).unsqueeze(-1).repeat(1, 1, 3).cpu().numpy() * 255).astype(np.uint8)
                            re_gt_output_mask = Image.fromarray(output_mask_np_o)
                            stacked_image = show_mask(input_image_np, output_mask_np_o)
                            visualize_images(input_image_np, re_gt_output_mask, stacked_image, re_gen_output_mask, stacked_gen_image, texts[i], show_output_masks_dir, f'train_vis_{i}')
                    else:
                        mean_iou = 0

                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time.time()
                steps_per_sec = log_steps / (end_time - start_time)

                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / world_size

                avg_token_acc = torch.tensor(running_token_correct_num / code_len / output_masks.shape[0], device=device)
                dist.all_reduce(avg_token_acc, op=dist.ReduceOp.SUM)
                avg_token_acc = avg_token_acc.item() / world_size


                # validation, just for log and have a check
                with torch.no_grad():
                    val_loss = 0
                    val_correct_token_num = 0
                    val_iou = 0
                    for val_output_masks, val_input_images, val_texts, val_valid, val_binary_gt_masks in val_loader:
                        val_binary_gt_masks = val_binary_gt_masks.to(device, non_blocking=True)
                        val_output_masks_codes, val_input_image_feature, val_input_text_feature, val_attn_masks = IO_model(
                            output_masks=val_output_masks,
                            input_images=val_input_images,
                            texts=val_texts,
                            valid=val_valid,
                        )

                        val_logits, loss_ = llama_model(
                            input_token_idx = val_output_masks_codes[:,:-1],
                            input_image_feature=val_input_image_feature, 
                            input_text_feature=val_input_text_feature, 
                            targets=val_output_masks_codes, 
                            mask=val_attn_masks[:, :, :-1,:-1], 
                            valid=val_valid,
                        )

                        val_loss += loss_.item()
                        bs = val_output_masks.shape[0]
                        predict_id = torch.argmax(val_logits.clone().detach(), dim=-1).reshape(bs, -1)
                        val_correct_token_num += (predict_id == val_output_masks_codes).sum()

                    if rank == 0 and val_data_num_each_gpu > 0:
                        val_output_res = IO_model.vq_model.decode_code(predict_id, [bs, args.codebook_embed_dim, latent_size, latent_size])
                        binary_val_output_masks = val_output_res
                        binary_val_output_masks[binary_val_output_masks <= 0] = 0
                        binary_val_output_masks[binary_val_output_masks > 0] = 1
                        val_iou += calculate_iou(binary_val_output_masks[:, 0], val_binary_gt_masks).sum()
                        for i, mask in enumerate(val_output_res[:8]):
                            input_image_np = ((val_input_images[i]).cpu().numpy()).astype(np.uint8)
                            re_input_image = Image.fromarray(input_image_np)
                            gen_output_mask_np = (mask.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                            re_gen_output_mask = Image.fromarray(gen_output_mask_np)
                            stacked_gen_image = show_mask(input_image_np, gen_output_mask_np)
                            output_mask_np_o = ((val_binary_gt_masks[i]).unsqueeze(-1).repeat(1, 1, 3).cpu().numpy() * 255).astype(np.uint8)
                            re_gt_output_mask = Image.fromarray(output_mask_np_o)
                            stacked_image = show_mask(input_image_np, output_mask_np_o)
                            visualize_images(input_image_np, re_gt_output_mask, stacked_image, re_gen_output_mask, stacked_gen_image, val_texts[i], show_output_masks_dir, f'val_vis_{i}')
                    val_mean_iou = val_iou / val_batch_size if val_batch_size > 0 else 0

                    avg_val_token_acc = torch.tensor(val_correct_token_num / val_data_num_each_gpu / code_len if val_data_num_each_gpu > 0 else 0, device=device)
                    dist.all_reduce(avg_val_token_acc, op=dist.ReduceOp.SUM)
                    avg_val_token_acc = avg_val_token_acc.item() / world_size
                    avg_val_loss = torch.tensor(val_loss / val_batch_num, device=device)
                    dist.all_reduce(avg_val_loss, op=dist.ReduceOp.SUM)
                    avg_val_loss = avg_val_loss.item() / world_size

                if rank == 0 and args.weight_decay > 0:
                    weight_decay_loss = 0
                    # 手动计算权重衰减损失
                    for param_group in optimizer.param_groups:
                        if param_group['weight_decay'] > 0:
                            for param in param_group['params']:
                                weight_decay_loss += param_group['weight_decay'] * (param ** 2).sum()

                if args.lr_scheduler != "":
                    current_lr = optimizer.param_groups[0]['lr']
                else:
                    current_lr = args.lr

                logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Params L² Norm(Weight Decay): {weight_decay_loss:.1f}, Train Token Accuracy: {avg_token_acc:.4f}, Val Token Accuracy: {avg_val_token_acc:.4f}, Train Mean IoU: {mean_iou:.4f}, Val Mean IoU: {val_mean_iou:.4f}, LR: {current_lr:.8f}, Train Steps/Sec: {steps_per_sec:.2f}")
                # Reset monitoring variables:
                running_loss = 0
                running_token_correct_num = 0
                log_steps = 0
                start_time = time.time()

            if args.ckpt_every_step > 0 and train_steps % args.ckpt_every_step == 0:
                if rank == 0:
                    # if not args.no_compile:
                    #     model_weight = model.module._orig_mod.state_dict()
                    # else:
                    #     model_weight = model.module.state_dict()  
                    model_weight = llama_model.module.state_dict()  
                    scheduler_state_dict = lr_scheduler.state_dict() if args.lr_scheduler != "" else 0
                    checkpoint = {
                        "model": model_weight,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler_state_dict,
                        "epoch": epoch,
                        "steps": train_steps,
                        "args": args
                    }
                    checkpoint_path = f"{checkpoint_dir}/{epoch}_{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()

        if epoch % args.ckpt_every_epoch == 0:
            if rank == 0:
                # if not args.no_compile:
                #     model_weight = model.module._orig_mod.state_dict()
                # else:
                #     model_weight = model.module.state_dict()  
                model_weight = llama_model.module.state_dict()  
                scheduler_state_dict = lr_scheduler.state_dict() if args.lr_scheduler != "" else 0
                checkpoint = {
                    "model": model_weight,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler_state_dict,
                    "epoch": epoch,
                    "steps": train_steps,
                    "args": args
                }
                checkpoint_path = f"{checkpoint_dir}/{epoch}_{train_steps:07d}.pt"
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")
                
            dist.barrier()

    llama_model.eval()
    logger.info("Done!")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # data
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--val_data_path", type=str, default='')
    parser.add_argument("--selected_dataset", type=str, default='ade20k')
    # parser.add_argument("--resize_or_pad", type=str, choices=['', 'resize', 'pad'], default='')
    # CLIP model
    parser.add_argument("--image_patch_size", type=int, choices=[14, 16], default=16)
    parser.add_argument("--clip_model_name", type=str, default='SigLIP')
    parser.add_argument("--clip_model_path", type=str, default='google/siglip2-large-patch16-256')
    parser.add_argument("--image_feature_dim", type=int, default=1024)
    parser.add_argument("--text_feature_dim", type=int, default=1024)
    parser.add_argument("--text_token_num", type=int, default=80, help="max token number of text input")
    # VQVAE model
    parser.add_argument("--vq_model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq_ckpt", type=str, default=None, help="ckpt path for vq model")
    parser.add_argument("--codebook_size", type=int, default=16384, help="codebook size for vector quantization")
    parser.add_argument("--codebook_embed_dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--image_size", type=int, choices=[224, 256, 384], default=256)
    parser.add_argument("--downsample_size", type=int, choices=[16], default=16)
    # Llama model
    # parser.add_argument("--vocab_size", type=int, default=16384, help="vocabulary size of visual tokenizer")
    parser.add_argument("--llama_model", type=str, choices=list(Llama_models.keys()), default="Llama_L")
    parser.add_argument("--llama_ckpt_for_resume", type=str, default=None, help="ckpt path for resume training")
    parser.add_argument("--sft_checkpoint_from_pretrain", type=str, default=None, help="ckpt path for finetune")
    parser.add_argument("--llama_type", type=str, choices=['pretrain', 'sft'], default="pretrain")
    parser.add_argument("--dropout_p", type=float, default=0.1, help="dropout_p of resid_dropout_p and ffn_dropout_p")
    parser.add_argument("--drop_path", type=float, default=0.0, help="drop_path_rate of attention and ffn")
    # train
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-2, help="Weight decay to use.")
    parser.add_argument("--beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--beta2", type=float, default=0.95, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--lr_scheduler", default='', choices=['cosine', ''], type=str, help="")
    # parser.add_argument("--no_compile", action='store_true')
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--global_seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    # for output and log
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--ckpt_every_step", type=int, default=10000)
    parser.add_argument("--ckpt_every_epoch", type=int, default=1)
    parser.add_argument("--precision", type=str, default='bf16', choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--train_log", type=str, default='')

    args = parser.parse_args()
    assert args.image_patch_size == args.downsample_size
           
    main(args)
