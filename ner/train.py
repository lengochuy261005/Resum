"""Train / evaluate Transformer(-CRF) NER on a Label Studio export.

    python -m ner.train --export labelstudio/ner_export.json --model vinai/phobert-base-v2 --out experiments/ner/phobert_crf
    python -m ner.train --export labelstudio/ner_export.json --model xlm-roberta-base     --out experiments/ner/xlmr_crf
    python -m ner.train ... --no-crf        # softmax ablation
    python -m ner.train ... --no-section    # without the section prefix

Pre-split dataset (ner/build_dataset.py output, split by template so test has no template leakage):
    python -m ner.train --train data/processed/ner/v1/train.json --test data/processed/ner/v1/test.json \
        --test-real data/processed/ner/v1/test_real.json --model vinai/phobert-base --out experiments/ner/phobert_crf_merged
The dev set is carved from --train by whole template groups (data["template_group"]).

Writes to --out: best.pt (state_dict + config), log.jsonl (one line per epoch), test_metrics.json
(+ test_real_metrics.json with --test-real).
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .data import NerDataset, expand, label_list, load_ls_export, make_collate, split_by_cv, task_examples
from .metrics import prf
from .model import TransformerCRF

log = logging.getLogger("ner")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class NerTrainer:
    """Owns model, optimizer, scheduler and AMP scaler; keeps the best dev-F1 checkpoint in `out`."""

    def __init__(self, model: TransformerCRF, loaders: dict[str, DataLoader], labels: list[str],
                 device: torch.device, out: Path, config: dict, epochs: int,
                 lr: float, head_lr: float) -> None:
        self.model, self.loaders, self.labels, self.device = model, loaders, labels, device
        self.out, self.config = out, config
        head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
        self.optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": lr},
                                            {"params": head, "lr": head_lr}], weight_decay=0.01)
        steps = epochs * len(loaders["train"])
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, int(0.1 * steps), steps)
        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def train_epoch(self) -> float:
        self.model.train()
        total = 0.0
        for batch in self.loaders["train"]:
            batch = self._to_device(batch)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                loss = self.model.loss(batch)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            total += loss.item()
        return total / len(self.loaders["train"])

    @torch.no_grad()
    def evaluate(self, split: str) -> dict:
        self.model.eval()
        gold, pred = [], []
        items, k = self.loaders[split].dataset.items, 0  # eval loaders are not shuffled
        for batch in self.loaders[split]:
            batch = self._to_device(batch)
            for p, t, m in zip(self.model.decode(batch), batch["tags"], batch["word_mask"], strict=True):
                g, pr = [self.labels[i] for i in t[m].tolist()], [self.labels[i] for i in p]
                if "groups" in items[k]:  # word segmentation: score on the syllable words
                    g, pr = items[k]["word_tags"], expand(pr, items[k]["groups"])
                gold.append(g)
                pred.append(pr)
                k += 1
        return prf(gold, pred)

    def fit(self, epochs: int, patience: int) -> None:
        """Train with early stopping on dev micro F1; one log.jsonl line per epoch."""
        best_f1, bad_epochs = -1.0, 0
        with open(self.out / "log.jsonl", "w", encoding="utf-8") as log_file:
            for epoch in range(1, epochs + 1):
                train_loss = self.train_epoch()
                dev = self.evaluate("dev")["micro"]
                row = {"epoch": epoch, "train_loss": train_loss, "dev": dev}
                log_file.write(json.dumps(row) + "\n")
                log_file.flush()
                log.info("epoch %d loss %.4f dev F1 %.4f", epoch, train_loss, dev["f1"])

                if dev["f1"] > best_f1:
                    best_f1, bad_epochs = dev["f1"], 0
                    torch.save({"model_state_dict": self.model.state_dict(), "config": self.config, "epoch": epoch},
                               self.out / "best.pt")
                else:
                    bad_epochs += 1
                    if bad_epochs >= patience:
                        log.info("early stop at epoch %d", epoch)
                        break

    def test(self, split: str = "test") -> dict:
        """Reload best.pt and score one held-out split -> <split>_metrics.json."""
        ckpt = torch.load(self.out / "best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        test = self.evaluate(split)
        (self.out / f"{split}_metrics.json").write_text(json.dumps({"best_epoch": ckpt["epoch"], **test}, indent=2))
        log.info("[%s] best epoch %d, micro F1 %.4f", split, ckpt["epoch"], test["micro"]["f1"])
        for typ, s in test.items():
            log.info("  %-15s P %.3f R %.3f F1 %.3f (n=%d)", typ, s["precision"], s["recall"], s["f1"], s["support"])
        return test


def load_tasks(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def split_dev_by_template(tasks: list[dict], seed: int, dev: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Move whole template groups from train to dev until dev holds ~`dev` of the CVs."""
    groups: dict[str, list[dict]] = {}
    for t in tasks:
        groups.setdefault(str(t["data"].get("template_group", t["data"].get("cv"))), []).append(t)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    dev_keys, n = set(), 0
    for k in keys:
        if n >= dev * len(tasks):
            break
        dev_keys.add(k)
        n += len(groups[k])
    return ([t for k in keys if k not in dev_keys for t in groups[k]],
            [t for k in keys if k in dev_keys for t in groups[k]])


def to_examples(tasks: list[dict]):
    return [ex for t in tasks for ex in task_examples(t)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, help="one Label Studio NER export, split randomly by CV")
    ap.add_argument("--train", type=Path, help="pre-split train tasks (dev carved by template group)")
    ap.add_argument("--test", type=Path, help="pre-split test tasks")
    ap.add_argument("--test-real", type=Path, help="extra held-out set of real CVs")
    ap.add_argument("--dev-share", type=float, default=0.1, help="share of train CVs moved to dev")
    ap.add_argument("--model", default="vinai/phobert-base-v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5, help="encoder LR (PAP_NER)")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="emission + CRF LR (PAP_NER)")
    ap.add_argument("--max-len", type=int, default=256, help="PhoBERT max is 256")
    ap.add_argument("--patience", type=int, default=5, help="stop after N epochs without dev F1 gain")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-crf", action="store_true")
    ap.add_argument("--no-section", action="store_true")
    ap.add_argument("--wseg", action="store_true", help="feed VnCoreNLP-segmented words to the encoder (ner/wseg.py)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "train.log", "w", "utf-8")])
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits: dict[str, list] = {}
    if args.train:
        if not args.test:
            ap.error("--train needs --test")
        train_tasks, dev_tasks = split_dev_by_template(load_tasks(args.train), args.seed, args.dev_share)
        log.info("CVs train/dev = %d/%d; dev CVs: %s", len(train_tasks), len(dev_tasks),
                 sorted(t["data"]["cv"] for t in dev_tasks))
        splits = {"train": to_examples(train_tasks), "dev": to_examples(dev_tasks),
                  "test": to_examples(load_tasks(args.test))}
        if args.test_real:
            splits["test_real"] = to_examples(load_tasks(args.test_real))
    elif args.export:
        examples = load_ls_export(args.export)
        splits = dict(zip(("train", "dev", "test"), split_by_cv(examples, args.seed), strict=True))
    else:
        ap.error("give --export or --train/--test")
    if args.wseg:  # PhoBERT input = segmented words; labels/metrics stay on syllables
        from .wseg import Segmenter
        seg, n_units, n_words = Segmenter(), 0, 0
        for ex in (e for exs in splits.values() for e in exs):
            ex.units, ex.groups = seg.group(ex.words, ex.breaks)
            n_units, n_words = n_units + len(ex.units), n_words + len(ex.words)
        log.info("word segmentation: %d syllable tokens -> %d units", n_words, n_units)
    labels = label_list([e for ex in splits.values() for e in ex])
    label2id = {t: i for i, t in enumerate(labels)}
    log.info("sections %s, tags = %s", {k: len(v) for k, v in splits.items()}, labels)

    tok = AutoTokenizer.from_pretrained(args.model)
    collate = make_collate(tok.pad_token_id)
    loaders = {name: DataLoader(NerDataset(ex, tok, label2id, args.max_len, use_section=not args.no_section),
                                batch_size=args.batch, shuffle=name == "train", collate_fn=collate,
                                pin_memory=device.type == "cuda")
               for name, ex in splits.items()}

    model = TransformerCRF(args.model, len(labels), use_crf=not args.no_crf).to(device)
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "labels": labels}
    trainer = NerTrainer(model, loaders, labels, device, args.out, config,
                         epochs=args.epochs, lr=args.lr, head_lr=args.head_lr)
    trainer.fit(args.epochs, args.patience)
    for split in splits:
        if split.startswith("test"):
            trainer.test(split)


if __name__ == "__main__":
    main()
