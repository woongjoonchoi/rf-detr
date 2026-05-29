from __future__ import annotations

from pathlib import Path

import click
import torch
from loguru import logger

from .rfdetr_script import RFDETREndToEnd


def _load_model() -> tuple[object, torch.nn.Module | object, int]:
    try:
        from rfdetr import RFDETRNano
    except Exception as e:
        raise RuntimeError(f"Failed to import rfdetr: {e}")
    model_obj = RFDETRNano()
    model = getattr(model_obj, "model", model_obj)
    if hasattr(model, "eval"):
        model.eval()

    model_config = model_obj.get_model_config()
    resolution = model_config.resolution
    return model_obj, model, resolution


def _load_weights_if_any(load_targets: list[object], weights: str | None, unsafe_load: bool = False) -> None:
    if not weights:
        return
    wp = Path(weights)
    if not wp.exists():
        logger.warning("weights not found: {}", wp)
        return
    try:
        if not unsafe_load:
            try:
                import argparse as _argparse  # noqa: F401
                try:
                    from torch.serialization import add_safe_globals
                    add_safe_globals([_argparse.Namespace])  # allowlist common type in older ckpts
                except Exception:
                    pass
                ckpt = torch.load(str(wp), map_location="cpu")  # weights_only=True default (2.6+)
            except Exception as safe_err:
                logger.warning("Safe load failed ({}). Retrying unsafely (weights_only=False).", safe_err)
                ckpt = torch.load(str(wp), map_location="cpu", weights_only=False)
        else:
            ckpt = torch.load(str(wp), map_location="cpu", weights_only=False)
        # Find a target that supports load_state_dict
        def _try_load(target: object, state: dict) -> bool:
            lsd = getattr(target, "load_state_dict", None)
            if callable(lsd):
                try:
                    lsd(state, strict=False)
                    return True
                except Exception:
                    return False
            return False

        loaded = False
        if isinstance(ckpt, dict):
            if "model" in ckpt and isinstance(ckpt["model"], dict):
                for tgt in load_targets:
                    if _try_load(tgt, ckpt["model"]):
                        loaded = True
                        break
            if (not loaded) and ("state_dict" in ckpt) and isinstance(ckpt["state_dict"], dict):
                for tgt in load_targets:
                    if _try_load(tgt, ckpt["state_dict"]):
                        loaded = True
                        break
        if not loaded:
            # try raw dict as state_dict
            for tgt in load_targets:
                if isinstance(ckpt, dict) and _try_load(tgt, ckpt):
                    loaded = True
                    break
        if not loaded:
            raise RuntimeError("No suitable load_state_dict target found for checkpoint")
    except Exception as e:
        logger.warning("Failed to load weights (ignored): {}", e)


@click.command(help="Export RF-DETR (preprocess+inference) as TorchScript")
@click.option("--output", required=True, type=click.Path(dir_okay=False, path_type=Path), help="Output .torchscript path")
@click.option("--weights", required=False, type=click.Path(exists=False, dir_okay=False, path_type=Path), help="Optional checkpoint to load")
@click.option("--normalize", is_flag=True, help="Apply ImageNet normalization")
@click.option("--device", type=click.Choice(["cpu", "cuda"]), default="cpu", show_default=True)
@click.option("--topk", default=300, show_default=True, type=int, help="Top-K used in embedded postprocess when return-type=post")
@click.option("--antialias/--no-antialias", default=True, show_default=True, help="Use antialias in resize")
@click.option("--unsafe-load/--safe-load", default=False, help="Allow unsafe checkpoint load (weights_only=False). Use only if you trust the source.")
def cli(output: Path, weights: Path | None, normalize: bool, device: str, topk: int, antialias: bool, unsafe_load: bool) -> None:
    # Enforce .torchscript extension
    if output.suffix != ".torchscript":
        output = output.with_suffix(".torchscript")

    torch_device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")

    model_obj, inner, resolution = _load_model()
    load_targets: list[object] = [inner, model_obj]
    # also probe common attributes for nested modules
    for name in ("model", "module", "net"):
        try:
            cand = getattr(model_obj, name)
            load_targets.append(cand)
        except Exception:
            pass

    _load_weights_if_any(load_targets, str(weights) if weights else None, unsafe_load=unsafe_load)

    img_h, img_w = resolution, resolution
    wrapper = RFDETREndToEnd(inner, target_hw=(img_h, img_w), normalize=normalize, num_select=topk, antialias=antialias).to(torch_device)

    example = torch.zeros(1, 3, img_h, img_w, dtype=torch.uint8, device=torch_device)
    example_sizes = torch.tensor([[img_h, img_w]], dtype=torch.float32, device=torch_device)

    ts = torch.jit.trace(wrapper, (example, example_sizes), strict=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(output))
    logger.success("Saved TorchScript to {}", output)


if __name__ == "__main__":
    cli()
