import argparse
import os
from datetime import datetime
from utils.logger import create_logger
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.distributed import init_distributed_mode
from utils.create_optimizer import create_optimizer
from peft import LoraConfig, get_peft_model
from transformers import get_scheduler
from dataset.dataset_train import build_train_dataset, build_train_vqa_dataset
from model.janus.models import MultiModalityCausalLM
from model.seg_processor import SegProcessor
from model.seg_model import train_forward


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

    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        time_record = datetime.now()
        time_record = time_record.strftime("%m%d-%H%M")

        experiment_dir = f"{args.results_dir}/{time_record}"
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        with open(f"{experiment_dir}/train_notes.log", "w") as log_f:
            log_f.write(f"dataset: {args.selected_dataset}\n")
            log_f.write(args.train_log + "\n\n")
    else:
        logger = create_logger(None)

    logger.info(f"{args}")
    logger.info(f"Starting rank={rank}, seed={seed}, world_size={world_size}.")

    precision = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]

    # Override the forward method of MultiModalityCausalLM
    MultiModalityCausalLM.forward = train_forward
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
            num_workers=1,
            pin_memory=True,
            drop_last=True
        )
        logger.info(f"VQA batch size: {vqa_batch_size}")
        logger.info(f"Activate VQA data: {vqa_total_num}")
        logger.info(f"Dataset contains {vqa_dataset.vqa_data_len:,} VQA data.")
    logger.info(f"Dataset contains {len(dataset) + len(vqa_dataset):,} data.")
     
    # Load checkpoint
    if args.resume_from_checkpoint != "":
        lora_config = LoraConfig.from_pretrained(args.resume_from_checkpoint)
        model = get_peft_model(model, lora_config).to(device)
        checkpoint = torch.load(os.path.join(args.resume_from_checkpoint, "checkpoint.pt"), map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer = create_optimizer(model, args.weight_decay, args.lr, (args.beta1, args.beta2), logger)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint["scheduler"]:
            print("scheduler in checkpoint:", checkpoint["scheduler"])
            num_training_steps = int(steps_per_epoch * args.epochs)
            num_warmup_steps = int(0.01 * num_training_steps)  # 1% warm-up
            lr_scheduler = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
            )
            lr_scheduler.load_state_dict(checkpoint["scheduler"])
        train_steps = checkpoint["train_steps"]
        epoch = checkpoint["epoch"]
        if "_end" in args.resume_from_checkpoint:
            epoch += 1
        del checkpoint
        logger.info(f"resume from checkpoint: {args.resume_from_checkpoint}")
    elif args.sft_checkpoint_from_pretrain != "":
        lora_config = LoraConfig.from_pretrained(args.sft_checkpoint_from_pretrain)
        model = get_peft_model(model, lora_config).to(device)
        checkpoint = torch.load(os.path.join(args.sft_checkpoint_from_pretrain, "checkpoint.pt"), map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        train_steps = 0
        epoch = 0
        del checkpoint
        logger.info(f"sft checkpoint from pretrain {args.sft_checkpoint_from_pretrain}")
        optimizer = create_optimizer(model, args.weight_decay, args.lr, (args.beta1, args.beta2), logger)

        if args.lr_scheduler != "":
            num_training_steps = int(steps_per_epoch * args.epochs)
            num_warmup_steps = int(0.01 * num_training_steps)  # 1% warm-up
            lr_scheduler = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
            )
    else:
        if args.lora_rank > 0:
            def find_linear_layers(model, lora_target_modules):
                cls = torch.nn.Linear
                lora_module_names = set()
                for name, module in model.named_modules():
                    if (isinstance(module, cls) and "language_model.model" in name and any([x in name for x in lora_target_modules])):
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
        optimizer = create_optimizer(model, args.weight_decay, args.lr, (args.beta1, args.beta2), logger)
        
        if args.lr_scheduler != "":
            num_training_steps = int(steps_per_epoch * args.epochs)
            num_warmup_steps = int(0.01 * num_training_steps)  # 1% warm-up
            lr_scheduler = get_scheduler(
                name="cosine",
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
            )
            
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
    running_token_correct_num = 0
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
                seg_batch["input_ids"] = seg_batch["input_ids"].to(device) 
                seg_batch["attention_mask"] = seg_batch["attention_mask"].to(device)
                seg_batch["images_seq_mask"] = seg_batch["images_seq_mask"].to(device)
                seg_batch["images_emb_mask"] = seg_batch["images_emb_mask"].to(device)
                seg_batch["pixel_values"] = seg_batch["pixel_values"].to(precision).to(device)
                output_mask_image = seg_batch.pop("output_mask_image").to(precision).to(device)
                binary_gt_mask = seg_batch.pop("binary_gt_mask").to(device)

                with torch.no_grad():
                    _, _, [_, _, output_mask_ids] = model.module.gen_vision_model.encode(output_mask_image)
                    output_mask_ids = output_mask_ids.reshape(args.batch_size, -1)

                vq_outputs = model(
                    seg_input_ids=seg_batch["input_ids"],
                    seg_attention_mask=seg_batch["attention_mask"],
                    seg_pixel_values=seg_batch["pixel_values"],
                    seg_images_seq_mask=seg_batch["images_seq_mask"],
                    seg_images_emb_mask=seg_batch["images_emb_mask"],
                    seg_output_mask_ids=output_mask_ids,
                )

                if torch.isnan(vq_outputs["gen_loss"]):
                    optimizer.zero_grad()
                    continue
                loss = vq_outputs["gen_loss"] + vq_outputs["loss"]
                loss.backward()

                train_steps += 1
                if args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                if train_steps % args.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if args.lr_scheduler != "":
                        lr_scheduler.step()

                if args.vqa_data_path != "" and train_steps % args.vqa_train_every_step == 0:
                    try:
                        vqa_batch = next(vqa_iter)
                        vqa_batch["input_ids"] = vqa_batch["input_ids"].to(device) 
                        vqa_batch["attention_mask"] = vqa_batch["attention_mask"].to(device)
                        vqa_batch["images_seq_mask"] = vqa_batch["images_seq_mask"].to(device)
                        vqa_batch["images_emb_mask"] = vqa_batch["images_emb_mask"].to(device)
                        vqa_batch["pixel_values"] = vqa_batch["pixel_values"].to(precision).to(device)
                        vqa_batch["labels"] = vqa_batch["labels"].to(device)
                        lm_outputs = model(
                            lm_input_ids=vqa_batch["input_ids"],
                            lm_attention_mask=vqa_batch["attention_mask"],
                            lm_pixel_values=vqa_batch["pixel_values"],
                            lm_images_seq_mask=vqa_batch["images_seq_mask"],
                            lm_images_emb_mask=vqa_batch["images_emb_mask"],
                            lm_labels=vqa_batch["labels"],
                        )

                        if torch.isnan(lm_outputs["loss"]):
                            optimizer.zero_grad()
                        else:
                            loss = lm_outputs["loss"] + lm_outputs["gen_loss"]
                            loss.backward()
                            if args.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)

                    except StopIteration:
                        pass

                with torch.no_grad():
                    if args.vqa_data_path != "" and train_steps % args.vqa_train_every_step == 0:
                        running_lm_loss += lm_outputs["loss"].item()
                        lm_log_steps += 1
                    running_vq_loss += vq_outputs["gen_loss"].item()
                    predict_id = torch.argmax(vq_outputs["gen_logits"].clone().detach(), dim=-1)
                    running_token_correct_num += (predict_id.reshape(args.batch_size, -1) == output_mask_ids).sum()
                    log_steps += 1

                    if train_steps % args.log_every == 0:
                        avg_vq_loss = torch.tensor(running_vq_loss / log_steps, device=device)
                        dist.all_reduce(avg_vq_loss, op=dist.ReduceOp.SUM)
                        avg_vq_loss = avg_vq_loss.item() / world_size

                        avg_lm_loss = torch.tensor(running_lm_loss / lm_log_steps, device=device) if lm_log_steps > 0 else torch.tensor(0, device=device)
                        dist.all_reduce(avg_lm_loss, op=dist.ReduceOp.SUM)
                        avg_lm_loss = avg_lm_loss.item() / world_size

                        avg_token_acc = torch.tensor(running_token_correct_num / processor.num_image_tokens / args.batch_size / log_steps, device=device)
                        dist.all_reduce(avg_token_acc, op=dist.ReduceOp.SUM)
                        avg_token_acc = avg_token_acc.item() / world_size

                        logger.info(f"(step={train_steps:07d}) VQ_Loss: {avg_vq_loss:.6f}, Train_Token_ACC: {avg_token_acc:.4f}, LM_Loss: {avg_lm_loss:.6f}")

                        log_steps = 0
                        lm_log_steps = 0
                        running_vq_loss = 0
                        running_lm_loss = 0
                        running_token_correct_num = 0
                # torch.cuda.empty_cache()

                if args.ckpt_every_step > 0 and train_steps % args.ckpt_every_step == 0:
                    if rank == 0:
                        save_dir = f"{checkpoint_dir}/epoch_{epoch}_step_{train_steps}"
                        os.makedirs(save_dir, exist_ok=True)
                        torch.save({
                            "model": model.module.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": lr_scheduler.state_dict() if args.lr_scheduler != "" else None,
                            "train_steps": train_steps,
                            "epoch": epoch,
                        }, f"{save_dir}/checkpoint.pt")
                        lora_config.save_pretrained(save_dir)
                        logger.info(f"Saved checkpoint to {save_dir}")
                    dist.barrier()
            
            except StopIteration:
                break

        if args.ckpt_every_epoch > 0 and epoch % args.ckpt_every_epoch == 0:
            if rank == 0:
                save_dir = f"{checkpoint_dir}/epoch_{epoch}_step_{train_steps}_end"
                os.makedirs(save_dir, exist_ok=True)
                torch.save({
                    "model": model.module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": lr_scheduler.state_dict() if args.lr_scheduler != "" else None,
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
    parser.add_argument("--data_path", type=str, required=True, help="Path to the training data directory")
    parser.add_argument("--selected_dataset", type=str, default="refcoco|refcoco+|refcocog", help="Selected datasets for training, separated by '|'. Available options include ade20k, cocostuff, refcoco, refcoco+, refcocog, refclef, and sa.")
    parser.add_argument("--vqa_data_path", type=str, default="", help="Path to the VQA training data directory, if empty, no VQA data will be used")
    # model and LoRA
    parser.add_argument("--model_type", type=str, choices=['pretrain', 'sft'], default="pretrain", help="Model type, 'pretrain' for pre-training, 'sft' for fine-tuning")
    parser.add_argument("--pretrained_model", type=str, default="deepseek-ai/Janus-Pro-1B", help="Pretrained model identifier")
    parser.add_argument("--lora_rank", type=int, default=32, help="LoRA rank, default is 32")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha value, default is 16")
    parser.add_argument("--lora_dropout", default=0, type=float, help="LoRA dropout rate, default is 0 (no dropout)")
    parser.add_argument("--lora_target_modules", type=str, default="q_proj,v_proj,gate_proj,up_proj,down_proj", help="Target modules for LoRA, separated by commas")
    parser.add_argument("--resume_from_checkpoint", type=str, default="", help="Path to the checkpoint to resume from")
    parser.add_argument("--sft_checkpoint_from_pretrain", type=str, default="", help="Path to the SFT checkpoint from pretraining")
    # train
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per device for training")
    parser.add_argument("--vqa_batch_size", type=int, default=4, help="Batch size per device for training")
    parser.add_argument("--vqa_train_every_step", type=int, default=4, help="Batch size per device for training")
    parser.add_argument("--results_dir", type=str, default="./results", help="Output directory for fine-tuned model")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of workers for data loading")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of updates steps to accumulate before performing a backward/update pass")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--epochs", type=int, default=4, help="Maximum number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--lr_scheduler", default="", choices=["cosine", ""], type=str, help="Learning rate scheduler type. Use an empty string for no scheduler, or 'cosine' for cosine decay.")
    parser.add_argument("--global_seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "fp16", "bf16"], help="Precision to use for training")
    parser.add_argument("--ckpt_every_epoch", type=int, default=1, help="Save checkpoint every X epochs, 0 means not save every epoch")
    parser.add_argument("--ckpt_every_step", type=int, default=0, help="Save checkpoint every X steps, 0 means not save every step")
    parser.add_argument("--log_every", type=int, default=200, help="Log every X steps")
    parser.add_argument("--weight_decay", type=float, default=0, help="Weight decay to use.")
    parser.add_argument("--beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--beta2", type=float, default=0.99, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--train_log", type=str, default="", help="Training notes, will be written to the log file")
    args = parser.parse_args()
    main(args)


