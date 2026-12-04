"""Run a frozen pretrained model over every photo once and save the embeddings.

The image model runs over the 25,000 training and 12,500 test photos, in bfloat16 on a GPU and float32 on the CPU. The
embeddings go to embeddings/MODEL.pt, together with the embeddings of the "cat" and "dog" prompts used for zero-shot.

    uv run --group rocm python embed.py siglip2-so400m
"""
import argparse
import time

import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import DATA, EMBEDDINGS, RESULTS, default_device, labelled_names, provenance, test_names, write_json

BACKBONES = {
    # Google's SigLIP 2 So400m, 428M parameters in the image model, at 384 pixels
    "siglip2-so400m": "hf-hub:timm/ViT-SO400M-16-SigLIP2-384",
    # Meta's Perception Encoder bigG, 1.88B parameters in the image model, at 448 pixels
    "pe-core": "hf-hub:timm/PE-Core-bigG-14-448",
}
PROMPTS = (("cat", "a photo of a cat."), ("dog", "a photo of a dog."))


class Images(Dataset):
    def __init__(self, names, preprocess, data=DATA):
        self.names = names
        self.preprocess = preprocess
        self.data = data

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        with Image.open(self.data / self.names[index]) as image:
            return self.preprocess(image.convert("RGB"))


@torch.inference_mode()
def embed(backbone, device, batch_size, workers):
    hub = BACKBONES[backbone]
    model, preprocess = open_clip.create_model_from_pretrained(hub)
    model = model.eval().to(device)
    # bfloat16 halves the time on a GPU
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast(device_type="cpu", enabled=False)

    names = labelled_names() + test_names()
    loader = DataLoader(Images(names, preprocess), batch_size=batch_size, num_workers=workers, pin_memory=device == "cuda")
    batches = []
    start = time.perf_counter()
    for number, images in enumerate(loader):
        with autocast:
            batches.append(model.encode_image(images.to(device, non_blocking=True)).float().cpu())
        if number % 50 == 0:
            done = min((number + 1) * batch_size, len(names))
            print(f"{backbone}: {done} of {len(names)} images, {done / (time.perf_counter() - start):.1f} images/s", flush=True)
    seconds = time.perf_counter() - start
    with autocast:
        text = model.encode_text(open_clip.get_tokenizer(hub)([prompt for _, prompt in PROMPTS]).to(device)).float().cpu()

    cache = {"backbone": backbone, "hub": hub, "names": names, "image": torch.cat(batches), "text": text,
             "classes": [name for name, _ in PROMPTS], "prompts": [prompt for _, prompt in PROMPTS], "logit_scale": model.logit_scale.exp().item()}
    return cache, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("backbone", choices=list(BACKBONES))
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8, help="processes that decode and resize the photos")
    options = parser.parse_args()

    cache, seconds = embed(options.backbone, options.device, options.batch_size, options.workers)
    EMBEDDINGS.mkdir(exist_ok=True)
    torch.save(cache, EMBEDDINGS / f"{options.backbone}.pt")
    count = len(cache["names"])
    write_json(RESULTS / f"embed-{options.backbone}.json", provenance(
        backbone=options.backbone, hub=cache["hub"], device=options.device, batch_size=options.batch_size, images=count,
        dimensions=cache["image"].shape[1], seconds=round(seconds, 1), images_per_second=round(count / seconds, 1)))
    print(f"{options.backbone}: {count} images in {seconds:.0f} s ({count / seconds:.1f} images/s)")


if __name__ == "__main__":
    main()
