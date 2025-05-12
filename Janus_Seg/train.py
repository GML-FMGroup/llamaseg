import argparse
import os
import sys
import random
from functools import partial
from typing import Any, Dict, List, Tuple
import time
from datetime import datetime
from utils.logger import create_logger
from PIL import Image
import numpy as np

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.nn import functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.distributed import init_distributed_mode
from utils.create_optimizer import create_optimizer
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import get_scheduler

from dataset.dataset_train import build_train_dataset, build_train_vqa_dataset
from dataset.dataset_train_val import build_train_val_dataset
from model.janus.models import MultiModalityCausalLM
from model.seg_processor import SegProcessor
from model.seg_model import train_forward
from dataset.dataset_utils import show_mask, visualize_images, denormalize, calculate_iou


def main(args):
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    # Setup DDP:
    init_distributed_mode(args)
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    world_size = dist.get_world_size()
    seed = args.global_seed * world_size + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(device)
    random.seed(seed)
    np.random.seed(seed)


    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        time_record = datetime.now()
        time_record = time_record.strftime("%m%d-%H%M")

        # ds_name = '_'.join([o[:2] for o in args.selected_dataset.split('|')])
        experiment_dir = f"{args.results_dir}/{time_record}-{args.pretrained_model.split('-')[-1]}-{args.model_type}"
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

    # Override the forward method of MultiModalityCausalLM
    MultiModalityCausalLM.forward = train_forward
    # Load processor and pretrained model
    logger.info(f"Loading pretrained model: {args.pretrained_model}")
    processor = SegProcessor.from_pretrained(args.pretrained_model)
    model = MultiModalityCausalLM.from_pretrained(args.pretrained_model, torch_dtype=precision)
    for p in model.parameters():
        p.requires_grad = False

    # Load dataset
    dataset = build_train_dataset(args, processor)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    train_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Dataset contains {dataset.seg_data_len:,} segmentation data.")
    steps_per_epoch = len(dataset) // world_size // args.batch_size
    logger.info(f"Steps per epoch: {steps_per_epoch}")

    if args.vqa_data_path == "":
        vqa_dataset = []
    else:
        vqa_batch_size = args.vqa_batch_size
        vqa_total_num = vqa_batch_size * steps_per_epoch * world_size // args.vqa_train_every_step
        vqa_dataset = build_train_vqa_dataset(args, processor, vqa_total_num)
        vqa_sampler = DistributedSampler(
            vqa_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.global_seed
        )
        vqa_train_loader = DataLoader(
            vqa_dataset,
            batch_size=vqa_batch_size,
            shuffle=False,
            sampler=vqa_sampler,
            num_workers=2,
            pin_memory=True,
            drop_last=True
        )
        logger.info(f"VQA batch size: {vqa_batch_size}")
        logger.info(f"Activate VQA data: {vqa_total_num}")
        logger.info(f"Dataset contains {vqa_dataset.vqa_data_len:,} VQA data.")
    logger.info(f"Dataset contains {len(dataset) + len(vqa_dataset):,} data.")
    
    val_dataset = build_train_val_dataset(args, processor)
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    val_data_num = val_dataset.__len__()
    val_batch_size = int(args.batch_size)
    val_data_num_each_gpu = int(val_data_num // world_size)
    val_batch_num = int(val_data_num_each_gpu // val_batch_size)
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=1,
        pin_memory=True,
        drop_last=True
    )
    # compute_again
    val_data_num_each_gpu = val_batch_num * val_batch_size
    logger.info(f"validation data: {val_dataset.__len__()}")
    logger.info(f"validation data each GPU: {val_data_num_each_gpu}")
    logger.info(f"validation batch zise: {val_batch_size}")
    logger.info(f"validation batch num: {val_batch_num}")

    optimizer = create_optimizer(model, args.weight_decay, args.lr, (args.beta1, args.beta2), logger)
    
    if args.lr_scheduler != "":
        num_training_steps = int(steps_per_epoch * args.epochs)
        num_warmup_steps = int(0.02 * num_training_steps)  # 2% warm-up
        lr_scheduler = get_scheduler(
            name="cosine",
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
 
    if args.resume_from_checkpoint != '':
        lora_config = LoraConfig.from_pretrained(args.resume_from_checkpoint)
        model = get_peft_model(model, lora_config).to(device)
        checkpoint = torch.load(os.path.join(args.resume_from_checkpoint, "checkpoint.pt"), map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint["scheduler_state_dict"] != 0 and args.lr_scheduler != '':
            print('checkpoint["scheduler_state_dict"]', checkpoint["scheduler_state_dict"])
            lr_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        train_steps = checkpoint["train_steps"]
        epoch = checkpoint["epoch"]
        if '_end' in args.resume_from_checkpoint:
            epoch += 1
        del checkpoint
        logger.info(f"resume_from_checkpoint: {args.resume_from_checkpoint}")
    elif args.sft_checkpoint_from_pretrain != '':
        lora_config = LoraConfig.from_pretrained(args.sft_checkpoint_from_pretrain)
        model = get_peft_model(model, lora_config).to(device)
        checkpoint = torch.load(os.path.join(args.sft_checkpoint_from_pretrain, "checkpoint.pt"), map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        train_steps = 0
        epoch = 0
        del checkpoint
        logger.info(f"sft_checkpoint_from_pretrain {args.resume_from_checkpoint}")
    else:
        if args.lora_rank > 0:
            def find_linear_layers(model, lora_target_modules):
                cls = torch.nn.Linear
                lora_module_names = set()
                for name, module in model.named_modules():
                    if (isinstance(module, cls) and 'language_model.model' in name and any([x in name for x in lora_target_modules])):
                        lora_module_names.add(name)
                return sorted(list(lora_module_names))

            lora_alpha = args.lora_alpha
            lora_dropout = args.lora_dropout
            lora_target_modules = find_linear_layers(
                model, args.lora_target_modules.split(",")
            )
            lora_config = LoraConfig(
                r=args.lora_rank,
                lora_alpha=lora_alpha,
                target_modules=lora_target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
        
        model = get_peft_model(model, lora_config).to(device)
        train_steps = 0
        epoch = 0
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable params: {trainable_params} / {total_params}  {trainable_params / total_params:.3f}")


    model = DDP(model, device_ids=[args.gpu])
    model.train()

    lm_log_steps = 0
    log_steps = 0
    running_vq_loss = 0
    running_lm_loss = 0
    # running_loss = 0
    running_token_correct_num = 0
    train_mean_iou = 0
    optimizer.zero_grad()
    for epoch in range(epoch, args.epochs):
        logger.info(f"Beginning epoch {epoch}...")
        sampler.set_epoch(epoch)
        seg_iter = iter(train_loader)
        if args.vqa_data_path != "":
            vqa_sampler.set_epoch(epoch)
            vqa_dataset.shuffle()
            vqa_iter = iter(vqa_train_loader)
        while True:
            try:
                seg_batch = next(seg_iter)
                seg_batch['input_ids'] = seg_batch['input_ids'].to(device) 
                seg_batch['attention_mask'] = seg_batch['attention_mask'].to(device)
                seg_batch['images_seq_mask'] = seg_batch['images_seq_mask'].to(device)
                seg_batch['images_emb_mask'] = seg_batch['images_emb_mask'].to(device)
                seg_batch['pixel_values'] = seg_batch['pixel_values'].to(precision).to(device)
                output_mask_image = seg_batch.pop('output_mask_image').to(precision).to(device)
                binary_gt_mask = seg_batch.pop('binary_gt_mask').to(device)

                with torch.no_grad():
                    _, _, [_, _, output_mask_ids] = model.module.gen_vision_model.encode(output_mask_image)
                    output_mask_ids = output_mask_ids.reshape(args.batch_size, -1)


                vq_outputs = model(
                    seg_input_ids=seg_batch['input_ids'],
                    seg_attention_mask=seg_batch['attention_mask'],
                    seg_pixel_values=seg_batch['pixel_values'],
                    seg_images_seq_mask=seg_batch['images_seq_mask'],
                    seg_images_emb_mask=seg_batch['images_emb_mask'],
                    seg_output_mask_ids=output_mask_ids,
                )

                if torch.isnan(vq_outputs['gen_loss']):
                    print('NaN')
                    optimizer.zero_grad()
                    continue
                loss = vq_outputs['gen_loss'] + vq_outputs['loss']
                loss.backward()

                train_steps += 1
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                if train_steps % args.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if args.lr_scheduler != '':
                        lr_scheduler.step()

                if args.vqa_data_path != "" and train_steps % args.vqa_train_every_step == 0:
                    try:
                        vqa_batch = next(vqa_iter)
                        vqa_batch['input_ids'] = vqa_batch['input_ids'].to(device) 
                        vqa_batch['attention_mask'] = vqa_batch['attention_mask'].to(device)
                        vqa_batch['images_seq_mask'] = vqa_batch['images_seq_mask'].to(device)
                        vqa_batch['images_emb_mask'] = vqa_batch['images_emb_mask'].to(device)
                        vqa_batch['pixel_values'] = vqa_batch['pixel_values'].to(precision).to(device)
                        vqa_batch['labels'] = vqa_batch['labels'].to(device)
                        lm_outputs = model(
                            lm_input_ids=vqa_batch['input_ids'],
                            lm_attention_mask=vqa_batch['attention_mask'],
                            lm_pixel_values=vqa_batch['pixel_values'],
                            lm_images_seq_mask=vqa_batch['images_seq_mask'],
                            lm_images_emb_mask=vqa_batch['images_emb_mask'],
                            lm_labels=vqa_batch['labels'],
                        )

                        if torch.isnan(lm_outputs['loss']):
                            print('NaN')
                            optimizer.zero_grad()
                        else:
                            loss = lm_outputs['loss'] + lm_outputs['gen_loss']
                            loss.backward()
                            if args.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)

                    except StopIteration:
                        pass

                # for log and visualization
                with torch.no_grad():
                    if args.vqa_data_path != "" and train_steps % args.vqa_train_every_step == 0:
                        running_lm_loss += lm_outputs['loss'].item()
                        lm_log_steps += 1
                    running_vq_loss += vq_outputs['gen_loss'].item()
                    predict_id = torch.argmax(vq_outputs['gen_logits'].clone().detach(), dim=-1)
                    running_token_correct_num += (predict_id.reshape(args.batch_size, -1) == output_mask_ids).sum()
                    log_steps += 1

                    # for log and output result occasionally
                    if train_steps % args.log_every == 0:
                        if rank == 0:
                            if args.vqa_data_path != "" and train_steps % args.vqa_train_every_step == 0:
                                input_text = processor.tokenizer.decode(vqa_batch['input_ids'][0].cpu().tolist(), skip_special_tokens=False)
                                predict_text_id = torch.cat((torch.tensor([processor.ignore_id], dtype=torch.long, device=device), torch.argmax(lm_outputs['logits'][0].clone().detach(), dim=-1)[:-1]))
                                predict_text_id[vqa_batch['labels'][0] == -100] = 0
                                predict_text = processor.tokenizer.decode(predict_text_id.cpu().tolist(), skip_special_tokens=False)
                                label_id = vqa_batch['labels'][0]
                                label_id[label_id == -100] = 0
                                label_text = processor.tokenizer.decode(label_id.cpu().tolist(), skip_special_tokens=False)
                                with open(f"{experiment_dir}/train_notes.log", 'a') as log_f:
                                    log_f.write(f'--------------------------------------------------------------------\nepoch: {epoch}, train_step: {train_steps}\n')
                                    log_f.write(f"input_text:\n {input_text.replace(processor.image_tag, '').replace(processor.pad_tag, '')}\n\n")
                                    log_f.write(f'----------------------------------------------\n')
                                    log_f.write(f"predict_text:\n {predict_text.replace('!', '')}\n\n")
                                    log_f.write(f'----------------------------------------------\n')
                                    log_f.write(f"label_text:\n {label_text.replace('!', '')}\n\n")
                                    log_f.write(f'--------------------------------------------------------------------\n')


                            train_output_masks = model.module.gen_vision_model.decode_code(predict_id, [args.batch_size, 8, 24, 24])
                            bin_gen_masks = train_output_masks.clone()[:, 0].float()
                            bin_gen_masks[bin_gen_masks <= 0] = 0
                            bin_gen_masks[bin_gen_masks > 0] = 1
                            train_mean_iou = calculate_iou(bin_gen_masks, binary_gt_mask).mean()

                            input_images = (denormalize(seg_batch['pixel_values'].squeeze(1).float()).cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
                            masks = (denormalize(train_output_masks.float()).cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
                            gt_mask_image = (binary_gt_mask.unsqueeze(-1).expand(-1, -1, -1, 3).cpu().numpy() * 255).astype(np.uint8)
                            texts = seg_batch['input_ids'].cpu().tolist()
                            for i in range(args.batch_size):
                                input_image_np = input_images[i]
                                gen_output_mask_np = masks[i]
                                re_gen_output_mask = Image.fromarray(gen_output_mask_np)
                                stacked_gen_image = show_mask(input_image_np, gen_output_mask_np)
                                output_mask_np_o = gt_mask_image[i]
                                re_gt_output_mask = Image.fromarray(output_mask_np_o)
                                stacked_image = show_mask(input_image_np, output_mask_np_o)
                                text = processor.tokenizer.decode(texts[i], skip_special_tokens=True).replace('\n', '').replace('$', '')[2:-1]
                                visualize_images(input_image_np, re_gt_output_mask, stacked_image, re_gen_output_mask, stacked_gen_image, text, show_output_masks_dir, f'train_vis_{i}')      


                        # avg_loss = torch.tensor(running_loss / log_steps, device=device)
                        # dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                        # avg_loss = avg_loss.item() / world_size
                        # avg_loss = 0
        
                        avg_vq_loss = torch.tensor(running_vq_loss / log_steps, device=device) if log_steps > 0 else torch.tensor(0, device=device)
                        dist.all_reduce(avg_vq_loss, op=dist.ReduceOp.SUM)
                        avg_vq_loss = avg_vq_loss.item() / world_size

                        avg_lm_loss = torch.tensor(running_lm_loss / lm_log_steps, device=device) if lm_log_steps > 0 else torch.tensor(0, device=device)
                        dist.all_reduce(avg_lm_loss, op=dist.ReduceOp.SUM)
                        avg_lm_loss = avg_lm_loss.item() / world_size

                        if processor.num_image_tokens == 0 or args.batch_size == 0 or log_steps == 0:
                            avg_token_acc = torch.tensor(0, device=device)
                        else:
                            avg_token_acc = torch.tensor(running_token_correct_num / processor.num_image_tokens / args.batch_size / log_steps, device=device)
                        dist.all_reduce(avg_token_acc, op=dist.ReduceOp.SUM)
                        avg_token_acc = avg_token_acc.item() / world_size


                        val_loss = 0
                        val_correct_token_num = 0
                        iou = 0
                        for val_input_dict in val_loader:
                            val_input_dict['input_ids'] = val_input_dict['input_ids'].to(device) 
                            val_input_dict['attention_mask'] = val_input_dict['attention_mask'].to(device) 
                            val_input_dict['images_seq_mask'] = val_input_dict['images_seq_mask'].to(device) 
                            val_input_dict['images_emb_mask'] = val_input_dict['images_emb_mask'].to(device) 
                            val_input_dict['pixel_values'] = val_input_dict['pixel_values'].to(precision).to(device) 
                            output_mask_image = val_input_dict.pop('output_mask_image').to(precision).to(device) 
                            binary_gt_mask = val_input_dict.pop('binary_gt_mask').to(device) 

                            _, _, [_, _, output_mask_ids] = model.module.gen_vision_model.encode(output_mask_image)
                            output_mask_ids = output_mask_ids.reshape(val_batch_size, -1)

                            outputs = model(
                                seg_input_ids=val_input_dict['input_ids'],
                                seg_attention_mask=val_input_dict['attention_mask'],
                                seg_pixel_values=val_input_dict['pixel_values'],
                                seg_images_seq_mask=val_input_dict['images_seq_mask'],
                                seg_images_emb_mask=val_input_dict['images_emb_mask'],
                                seg_output_mask_ids=output_mask_ids,
                            )
                            val_loss += outputs['gen_loss'].item()
                            predict_id = torch.argmax(outputs['gen_logits'].clone().detach(), dim=-1)
                            val_correct_token_num += (predict_id.reshape(val_batch_size, -1) == output_mask_ids).sum()

                            val_output_masks = model.module.gen_vision_model.decode_code(predict_id, [val_batch_size, 8, 24, 24])
                            bin_gen_masks = val_output_masks.clone()[:, 0].float()
                            bin_gen_masks[bin_gen_masks <= 0] = 0
                            bin_gen_masks[bin_gen_masks > 0] = 1
                            iou += calculate_iou(bin_gen_masks, binary_gt_mask).sum()

                        if rank == 0:
                            input_images = (denormalize(val_input_dict['pixel_values'].squeeze(1).float()).cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
                            masks = (denormalize(val_output_masks.float()).cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
                            gt_mask_image = (binary_gt_mask.unsqueeze(-1).expand(-1, -1, -1, 3).cpu().numpy() * 255).astype(np.uint8)
                            texts = val_input_dict['input_ids'].cpu().tolist()
                            for i in range(min(10, val_input_dict['input_ids'].shape[0])):
                                input_image_np = input_images[i]
                                gen_output_mask_np = masks[i]
                                re_gen_output_mask = Image.fromarray(gen_output_mask_np)
                                stacked_gen_image = show_mask(input_image_np, gen_output_mask_np)
                                output_mask_np_o = gt_mask_image[i]
                                re_gt_output_mask = Image.fromarray(output_mask_np_o)
                                stacked_image = show_mask(input_image_np, output_mask_np_o)
                                text = processor.tokenizer.decode(texts[i], skip_special_tokens=True).replace('\n', '').replace('$', '')[2:-1]
                                visualize_images(input_image_np, re_gt_output_mask, stacked_image, re_gen_output_mask, stacked_gen_image, text, show_output_masks_dir, f'val_vis_{i}')

                        if processor.num_image_tokens == 0 or val_data_num_each_gpu == 0:
                            avg_val_token_acc = torch.tensor(0, device=device)
                        else:
                            avg_val_token_acc = torch.tensor(val_correct_token_num / val_data_num_each_gpu / processor.num_image_tokens, device=device)
                        dist.all_reduce(avg_val_token_acc, op=dist.ReduceOp.SUM)
                        avg_val_token_acc = avg_val_token_acc.item() / world_size

                        if val_batch_num == 0:
                            avg_val_loss = torch.tensor(0, device=device)
                        else:
                            avg_val_loss = torch.tensor(val_loss / val_batch_num, device=device)
                        dist.all_reduce(avg_val_loss, op=dist.ReduceOp.SUM)
                        avg_val_loss = avg_val_loss.item() / world_size

                        if val_data_num_each_gpu == 0:
                            avg_val_iou = torch.tensor(0, device=device)
                        else:
                            avg_val_iou = torch.tensor(iou / val_data_num_each_gpu, device=device)
                        dist.all_reduce(avg_val_iou, op=dist.ReduceOp.SUM)
                        avg_val_iou = avg_val_iou.item() / world_size

                        if args.lr_scheduler != "":
                            current_lr = optimizer.param_groups[0]['lr']
                        else:
                            current_lr = args.lr
                        #     # logger.info(f"current_lr: current_lr}")
                        #     logger.info(f"(step={train_steps:07d}) VQ_Loss: {avg_vq_loss:.6f}, Train_Token_ACC: {avg_token_acc:.4f}, Train_IoU: {train_mean_iou:.4f}, LM_Loss: {avg_lm_loss:.6f}, Total_Loss: {avg_loss:.4f}, Val_Loss: {avg_val_loss:.6f}, Val_Token_ACC: {avg_val_token_acc:.4f}, Val_IoU: {avg_val_iou:.4f}, LR: {current_lr:.6f}")
                        # else:
                        logger.info(f"(step={train_steps:07d}) VQ_Loss: {avg_vq_loss:.6f}, Train_Token_ACC: {avg_token_acc:.4f}, Train_IoU: {train_mean_iou:.4f}, LM_Loss: {avg_lm_loss:.6f}, Val_Loss: {avg_val_loss:.6f}, Val_Token_ACC: {avg_val_token_acc:.4f}, Val_IoU: {avg_val_iou:.4f}, LR: {current_lr:.8f}")

                        log_steps = 0
                        lm_log_steps = 0
                        running_vq_loss = 0
                        running_lm_loss = 0
                        running_token_correct_num = 0
                # torch.cuda.empty_cache()

                if train_steps % args.ckpt_every_step == 0:
                    if rank == 0:
                        save_dir = f"{checkpoint_dir}/epoch_{epoch}_step_{train_steps}"
                        os.makedirs(save_dir, exist_ok=True)
                        scheduler_state_dict = lr_scheduler.state_dict() if args.lr_scheduler != "" else 0
                        torch.save({
                            "model_state_dict": model.module.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler_state_dict,
                            "train_steps": train_steps,
                            "epoch": epoch,
                        }, f"{save_dir}/checkpoint.pt")
                        lora_config.save_pretrained(save_dir)
                        logger.info(f"Saved checkpoint to {save_dir}")
                    dist.barrier()
            
            except StopIteration:
                break

        if epoch % args.ckpt_every_epoch == 0:
            if rank == 0:
                save_dir = f"{checkpoint_dir}/epoch_{epoch}_step_{train_steps}_end"
                os.makedirs(save_dir, exist_ok=True)
                scheduler_state_dict = lr_scheduler.state_dict() if args.lr_scheduler != "" else 0
                torch.save({
                    "model_state_dict": model.module.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler_state_dict,
                    "train_steps": train_steps,
                    "epoch": epoch,
                }, f"{save_dir}/checkpoint.pt")
                lora_config.save_pretrained(save_dir)
                logger.info(f"Saved checkpoint to {save_dir}")
            dist.barrier()

    model.eval()
    logger.info("Done!")
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-modal fine-tuning training script")
    # data
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--val_data_path", type=str, default="")
    parser.add_argument("--selected_dataset", type=str, default="refcoco|refcoco+|refcocog")
    parser.add_argument("--vqa_data_path", type=str, default="")
    # model and LoRA
    parser.add_argument("--model_type", type=str, choices=['pretrain', 'sft'], default="pretrain")
    parser.add_argument("--pretrained_model", type=str, default="", help="Pretrained model identifier")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", default=0, type=float)
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,v_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--resume_from_checkpoint", type=str, default="")
    parser.add_argument("--sft_checkpoint_from_pretrain", type=str, default="")
    # train
    parser.add_argument("--batch_size", type=int, default=6, help="Batch size per device for training")
    parser.add_argument("--vqa_batch_size", type=int, default=0, help="Batch size per device for training")
    parser.add_argument("--vqa_train_every_step", type=int, default=4, help="Batch size per device for training")
    parser.add_argument("--results_dir", type=str, default="./results", help="Output directory for fine-tuned model")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lr_scheduler", default='', choices=['cosine', ''], type=str, help="")
    parser.add_argument("--global_seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--precision", type=str, default='bf16', choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--ckpt_every_epoch", type=int, default=1)
    parser.add_argument("--ckpt_every_step", type=int, default=10000)
    parser.add_argument("--log_every", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0, help="Weight decay to use.")
    parser.add_argument("--beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--beta2", type=float, default=0.99, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--train_log", type=str, default='')
    args = parser.parse_args()
    main(args)




