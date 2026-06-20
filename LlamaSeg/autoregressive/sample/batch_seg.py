# Modified from seg.py for batch jsonl inference.
import sys
sys.path.append('.')
sys.path.append('..')
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import argparse

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)

from PIL import Image
import numpy as np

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
    object_name = record.get("object_name", "").strip()
    return prompt_template.format(object_name=object_name)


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
    print("llama model is loaded")
    return llama_model


def get_dist_info():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def infer_batch(args, io_model, llama_model, samples, device, latent_size, code_len):
    origin_images = []
    input_images = []
    texts = []

    for sample in samples:
        origin_image = Image.open(sample["image_path"]).convert("RGB")
        image = origin_image.resize((args.image_size, args.image_size))
        origin_images.append(origin_image)
        input_images.append(torch.from_numpy(np.array(image)))
        texts.append(clean_text(sample["input_text"]))

    input_images = torch.stack(input_images, dim=0)
    batch_size = input_images.shape[0]

    _, input_image_feature, input_text_feature, attn_masks = io_model(
        output_masks=torch.zeros(
            (batch_size, 3, args.image_size, args.image_size),
            dtype=torch.float32,
            device=device
        ),
        input_images=input_images,
        texts=texts,
        valid=torch.ones(batch_size),
        training=False
    )

    code_generate, _ = generate(
        llama_model,
        input_image_feature,
        input_text_feature,
        attn_masks,
        code_len,
        args.codebook_size
    )

    masks = io_model.vq_model.decode_code(
        code_generate,
        [batch_size, args.codebook_embed_dim, latent_size, latent_size]
    ).cpu()

    output_mask_images = []
    for idx in range(batch_size):
        output_mask_np = ((masks[idx, 0] > 0).to(torch.uint8) * 255).numpy()
        output_mask_image = Image.fromarray(output_mask_np)
        if args.save_original_size:
            output_mask_image = output_mask_image.resize(origin_images[idx].size, Image.NEAREST)
        output_mask_images.append(output_mask_image)
    return output_mask_images


def write_result(fout, sample, status, error=None):
    result = dict(sample["record"])
    result.update({
        "image_path": sample["image_path"],
        "input_text": sample["input_text"],
        "pred_mask_path": sample["output_path"],
        "status": status,
    })
    if error is not None:
        result["error"] = repr(error)
    fout.write(json.dumps(result, ensure_ascii=False) + "\n")


def run_pending(args, io_model, llama_model, pending, device, latent_size, code_len, fout, done, rank):
    try:
        output_mask_images = infer_batch(
            args,
            io_model,
            llama_model,
            pending,
            device,
            latent_size,
            code_len
        )
        for sample, output_mask_image in zip(pending, output_mask_images):
            output_mask_image.save(sample["output_path"])
            write_result(fout, sample, "ok")
            done += 1
            if done % args.log_every == 0:
                print(f"rank {rank}: processed {done} samples")
    except Exception as exc:
        if not args.continue_on_error:
            for sample in pending:
                write_result(fout, sample, "error", exc)
            fout.flush()
            raise
        print(f"rank {rank}: batch failed with {repr(exc)}")
        for sample in pending:
            try:
                output_mask_image = infer_batch(
                    args,
                    io_model,
                    llama_model,
                    [sample],
                    device,
                    latent_size,
                    code_len
                )[0]
                output_mask_image.save(sample["output_path"])
                write_result(fout, sample, "ok")
                done += 1
            except Exception as sample_exc:
                write_result(fout, sample, "error", sample_exc)

    fout.flush()
    return done


def should_skip_output(output_path):
    return os.path.exists(output_path) and os.path.getsize(output_path) > 0


def main(args):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

    if args.image_root is None:
        args.image_root = DATASET_IMAGE_ROOTS[args.dataset]

    rank, local_rank, world_size = get_dist_info()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"
    precision = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.precision]

    io_model = IO_Model(args, device, precision)
    latent_size = args.image_size // args.downsample_size
    code_len = latent_size ** 2
    llama_model = load_llama_model(args, device, precision, code_len)

    os.makedirs(args.output_dir, exist_ok=True)
    if args.results_path:
        if world_size > 1:
            base, ext = os.path.splitext(args.results_path)
            results_path = f"{base}_rank{rank}{ext or '.jsonl'}"
        else:
            results_path = args.results_path
    elif world_size > 1:
        results_path = os.path.join(args.output_dir, f"results_rank{rank}.jsonl")
    else:
        results_path = os.path.join(args.output_dir, "results.jsonl")
    done = 0
    pending = []

    with open(args.jsonl_path, "r", encoding="utf-8") as fin, open(results_path, "w", encoding="utf-8") as fout:
        for line_idx, line in enumerate(fin):
            if line_idx < args.skip:
                continue
            if args.limit is not None and (line_idx - args.skip) >= args.limit:
                break
            if (line_idx - args.skip) % world_size != rank:
                continue

            record = json.loads(line)
            image_path = build_image_path(record, args.image_root, args.image_ext)
            input_text = build_prompt(record, args.prompt_template)

            output_path = os.path.join(args.output_dir, record["mask_name"])

            sample = {
                "record": record,
                "image_path": image_path,
                "input_text": input_text,
                "output_path": output_path,
            }

            if args.skip_existing and should_skip_output(output_path):
                write_result(fout, sample, "skipped")
                done += 1
                if done % args.log_every == 0:
                    print(f"rank {rank}: processed {done} samples")
                continue

            pending.append(sample)

            if len(pending) >= args.batch_size:
                done = run_pending(args, io_model, llama_model, pending, device, latent_size, code_len, fout, done, rank)
                pending = []

        if pending:
            done = run_pending(args, io_model, llama_model, pending, device, latent_size, code_len, fout, done, rank)

    print(f"rank {rank}/{world_size}: finished {done} samples, results saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # batch data
    parser.add_argument("--jsonl_path", type=str, required=True, help="path to input jsonl")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_IMAGE_ROOTS.keys()), required=True)
    parser.add_argument("--image_root", type=str, default=None, help="override dataset image root")
    parser.add_argument("--image_ext", type=str, default=".jpg", help="image extension appended to image_id")
    parser.add_argument("--prompt_template", type=str, default="Segment the {object_name} in the image.")
    parser.add_argument("--results_path", type=str, default=None, help="output jsonl metadata path")
    parser.add_argument("--skip", type=int, default=0, help="skip first N jsonl rows")
    parser.add_argument("--limit", type=int, default=None, help="only process N rows after skip")
    parser.add_argument("--batch_size", type=int, default=16, help="per-process batch size")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="skip samples whose output mask already exists")
    parser.add_argument("--save_original_size", action="store_true", help="resize predicted mask back to original image size")

    # data
    parser.add_argument("--resize_or_pad", type=str, choices=['resize', 'pad'], default='resize')
    # CLIP model
    parser.add_argument("--image_patch_size", type=int, choices=[16], default=16)
    parser.add_argument("--clip_model_name", type=str, default='SigLIP', choices=['SigLIP', 'CLIP'])
    parser.add_argument("--clip_model_path", type=str, default='google/siglip2-large-patch16-256')
    parser.add_argument("--image_feature_dim", type=int, default=1024)
    parser.add_argument("--text_feature_dim", type=int, default=1024)
    parser.add_argument("--text_token_num", type=int, default=80)
    # VQVAE model
    parser.add_argument("--vq_model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq_ckpt", type=str, default="./vq_ds16_t2i.pt")
    parser.add_argument("--codebook_size", type=int, default=16384)
    parser.add_argument("--codebook_embed_dim", type=int, default=8)
    parser.add_argument("--image_size", type=int, choices=[224, 256, 384], default=256)
    # Llama model
    parser.add_argument("--llama_model", type=str, choices=list(Llama_models.keys()), default="Llama_B")
    parser.add_argument("--llama_type", type=str, choices=["pretrain", "sft"], default="sft")
    parser.add_argument("--llama_ckpt", type=str, required=True)
    # other
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=str, default='fp32', choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--output_dir", type=str, default='./vis_output_batch')
    parser.add_argument("--downsample_size", type=int, default=16)
    args = parser.parse_args()
    main(args)
