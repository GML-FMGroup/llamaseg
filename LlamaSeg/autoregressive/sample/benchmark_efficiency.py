# Efficiency benchmark for LlamaSeg inference.
import sys
sys.path.append(".")
sys.path.append("..")
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import json
import time

import numpy as np
from PIL import Image
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")
setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

from tokenizer.tokenizer_image.vq_model import VQ_models
from autoregressive.models.llama import Llama_models
from autoregressive.models.generate import generate
from dataset.dataset_utils import clean_text
from autoregressive.models.io_model import IOModel as IO_Model


DATASET_IMAGE_ROOTS = {
    "ade20k": "/nfsdata2/djr/data/LISA_dataset/ade20k/images/validation",
    "refcoco": "/nfsdata2/djr/data/LISA_dataset/refer_seg/images/mscoco/images/train2014",
    "refcoco+_testA": "/nfsdata2/djr/data/LISA_dataset/refer_seg/images/mscoco/images/train2014",
    "refcoco+_testB": "/nfsdata2/djr/data/LISA_dataset/refer_seg/images/mscoco/images/train2014",
}


def build_image_path(record, image_root, image_ext):
    image_name = record["image_id"]
    if not os.path.splitext(image_name)[1]:
        image_name = image_name + image_ext
    return os.path.join(image_root, image_name)


def build_prompt(record, prompt_template):
    return prompt_template.format(object_name=record.get("object_name", "").strip())


def load_records(args):
    image_root = args.image_root or DATASET_IMAGE_ROOTS[args.dataset]
    records = []
    with open(args.jsonl_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx < args.skip:
                continue
            if len(records) >= args.num_samples:
                break
            record = json.loads(line)
            records.append({
                "image_path": build_image_path(record, image_root, args.image_ext),
                "input_text": build_prompt(record, args.prompt_template),
            })
    if not records:
        raise ValueError("No records loaded. Check jsonl_path/skip/num_samples.")
    return records


def load_llama_model(args, device, precision, code_len):
    llama_model = Llama_models[args.llama_model](
        model_type=args.llama_type,
        vocab_size=args.codebook_size,
        text_token_num=args.text_token_num,
        text_feature_dim=args.text_feature_dim,
        image_token_num=code_len,
        image_patch_size=args.image_patch_size,
        image_feature_dim=args.image_feature_dim,
    ).to(device=device, dtype=precision)

    checkpoint = torch.load(args.llama_ckpt, map_location="cpu")
    if "model" in checkpoint:
        model_weight = checkpoint["model"]
    elif "module" in checkpoint:
        model_weight = checkpoint["module"]
    elif "state_dict" in checkpoint:
        model_weight = checkpoint["state_dict"]
    else:
        raise Exception("please check model weight")

    llama_model.load_state_dict(model_weight, strict=True)
    llama_model.eval()
    del checkpoint
    return llama_model


def make_batch(records, start, batch_size, image_size):
    batch_records = [records[(start + idx) % len(records)] for idx in range(batch_size)]
    images = []
    texts = []
    for record in batch_records:
        image = Image.open(record["image_path"]).convert("RGB").resize((image_size, image_size))
        images.append(torch.from_numpy(np.array(image)))
        texts.append(clean_text(record["input_text"]))
    return torch.stack(images, dim=0), texts


@torch.no_grad()
def infer_once(args, io_model, llama_model, input_images, texts, device, latent_size, code_len):
    batch_size = input_images.shape[0]
    _, input_image_feature, input_text_feature, attn_masks = io_model(
        output_masks=torch.zeros(
            (batch_size, 3, args.image_size, args.image_size),
            dtype=torch.float32,
            device=device,
        ),
        input_images=input_images,
        texts=texts,
        valid=torch.ones(batch_size),
        training=False,
    )

    code_generate, _ = generate(
        llama_model,
        input_image_feature,
        input_text_feature,
        attn_masks,
        code_len,
        args.codebook_size,
    )

    _ = io_model.vq_model.decode_code(
        code_generate,
        [batch_size, args.codebook_embed_dim, latent_size, latent_size],
    )


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_one_resolution(args, records, image_size):
    args.image_size = image_size
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.precision]

    latent_size = args.image_size // args.downsample_size
    code_len = latent_size ** 2
    generated_tokens_per_sample = code_len
    generated_tokens_per_batch = code_len * args.batch_size

    io_model = IO_Model(args, device, precision)
    llama_model = load_llama_model(args, device, precision, code_len)

    batches = [
        make_batch(records, idx * args.batch_size, args.batch_size, args.image_size)
        for idx in range(args.warmup_iters + args.benchmark_iters)
    ]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    for idx in range(args.warmup_iters):
        input_images, texts = batches[idx]
        infer_once(args, io_model, llama_model, input_images, texts, device, latent_size, code_len)
    synchronize()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    latencies = []
    start_total = time.perf_counter()
    for idx in range(args.warmup_iters, args.warmup_iters + args.benchmark_iters):
        input_images, texts = batches[idx]
        synchronize()
        start = time.perf_counter()
        infer_once(args, io_model, llama_model, input_images, texts, device, latent_size, code_len)
        synchronize()
        latencies.append(time.perf_counter() - start)
    total_time = time.perf_counter() - start_total

    total_images = args.batch_size * args.benchmark_iters
    peak_memory_mb = 0.0
    if torch.cuda.is_available():
        peak_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    summary = {
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "resolution": image_size,
        "batch_size": args.batch_size,
        "generated_tokens_per_sample": generated_tokens_per_sample,
        "generated_tokens_per_batch": generated_tokens_per_batch,
        "benchmark_iters": args.benchmark_iters,
        "latency_ms_per_batch_mean": float(np.mean(latencies) * 1000),
        "latency_ms_per_batch_p50": float(np.percentile(latencies, 50) * 1000),
        "latency_ms_per_batch_p90": float(np.percentile(latencies, 90) * 1000),
        "latency_ms_per_sample_mean": float(np.mean(latencies) * 1000 / args.batch_size),
        "fps": float(total_images / total_time),
        "tokens_per_second": float(total_images * generated_tokens_per_sample / total_time),
        "peak_gpu_memory_mb": float(peak_memory_mb),
    }

    del io_model
    del llama_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def print_table(rows):
    headers = [
        "hardware",
        "resolution",
        "batch_size",
        "generated_tokens_per_sample",
        "latency_ms_per_batch_mean",
        "latency_ms_per_sample_mean",
        "fps",
        "tokens_per_second",
        "peak_gpu_memory_mb",
    ]
    print("\t".join(headers))
    for row in rows:
        values = []
        for header in headers:
            value = row[header]
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        print("\t".join(values))


def main(args):
    records = load_records(args)
    summaries = []
    for image_size in args.resolutions:
        print(f"\n===== benchmark resolution={image_size}, batch_size={args.batch_size} =====")
        summary = benchmark_one_resolution(args, records, image_size)
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n===== efficiency table =====")
    print_table(summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, choices=list(DATASET_IMAGE_ROOTS.keys()), required=True)
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument("--image_ext", type=str, default=".jpg")
    parser.add_argument("--prompt_template", type=str, default="Segment the {object_name} in the image.")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--warmup_iters", type=int, default=5)
    parser.add_argument("--benchmark_iters", type=int, default=20)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[224, 256, 384])

    parser.add_argument("--resize_or_pad", type=str, choices=["resize", "pad"], default="resize")
    parser.add_argument("--image_patch_size", type=int, choices=[16], default=16)
    parser.add_argument("--clip_model_name", type=str, default="SigLIP", choices=["SigLIP", "CLIP"])
    parser.add_argument("--clip_model_path", type=str, default="google/siglip2-large-patch16-256")
    parser.add_argument("--image_feature_dim", type=int, default=1024)
    parser.add_argument("--text_feature_dim", type=int, default=1024)
    parser.add_argument("--text_token_num", type=int, default=80)

    parser.add_argument("--vq_model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq_ckpt", type=str, default="./vq_ds16_t2i.pt")
    parser.add_argument("--codebook_size", type=int, default=16384)
    parser.add_argument("--codebook_embed_dim", type=int, default=8)

    parser.add_argument("--llama_model", type=str, choices=list(Llama_models.keys()), default="Llama_B")
    parser.add_argument("--llama_type", type=str, choices=["pretrain", "sft"], default="sft")
    parser.add_argument("--llama_ckpt", type=str, required=True)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--downsample_size", type=int, default=16)
    args = parser.parse_args()
    main(args)
