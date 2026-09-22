"""Mean CLIP image-text logit, preserving the original evaluator's score scale."""
import argparse
import csv
import json
from pathlib import Path


def image_prompt_pairs(image_dir, csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "prompt" not in (reader.fieldnames or []):
            raise ValueError("CLIP evaluation requires a prompt column")
        rows = list(reader)
    pairs = []
    seen = set()
    for image in image_dir.iterdir():
        if image.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        if not image.stem.isdigit():
            raise ValueError(f"Expected numeric CSV row filenames, got {image.name}")
        index = int(image.stem)
        if index in seen or index >= len(rows):
            raise ValueError(f"Duplicate or out-of-range CSV row ID: {image.name}")
        seen.add(index)
        pairs.append((index, image, rows[index]["prompt"]))
    if not pairs:
        raise ValueError(f"No images found in {image_dir}")
    return sorted(pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image_folder_path", type=Path, required=True)
    p.add_argument("--csv_file_path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="openai/clip-vit-base-patch32")
    a = p.parse_args()
    pairs = image_prompt_pairs(a.image_folder_path, a.csv_file_path)
    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import CLIPModel, CLIPProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(a.model, use_safetensors=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(a.model)
    results = []
    for index, image_path, prompt in tqdm(pairs):
        with Image.open(image_path) as image:
            text_inputs = processor.tokenizer([prompt], return_tensors="pt", padding=True).to(device)
            image_inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
        with torch.no_grad():
            score = model(**text_inputs, **image_inputs).logits_per_image[0][0].item()
        results.append({"id": index, "file_name": image_path.name, "prompt": prompt, "clip_logit": score})
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "clip_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    summary = {"model": a.model, "total_images": len(results),
               "mean_clip_logit": sum(r["clip_logit"] for r in results) / len(results)}
    (a.output / "clip_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Mean CLIP score: {summary['mean_clip_logit']:.4f}")


if __name__ == "__main__":
    main()
