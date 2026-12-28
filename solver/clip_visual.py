"""Local CLIP visual tower shared by icon matching adapters."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load_visual():
    import torch
    from config import CPU_THREADS, ROOT
    from open_clip.factory import get_model_config
    from open_clip.model import _build_vision_tower
    from open_clip.transform import PreprocessCfg, image_transform_v2
    from solver.modelio import ensure
    torch.set_num_threads(CPU_THREADS)
    cfg = get_model_config('ViT-B-32')
    with torch.device('meta'):
        visual = _build_vision_tower(cfg['embed_dim'], cfg['vision_cfg'])
    snapshots = ROOT / '__cache/hf/hub/models--timm--vit_base_patch32_clip_224.openai/snapshots'
    weights = next(snapshots.glob('*/open_clip_model.safetensors'), None)
    if weights is not None:
        from safetensors.torch import load_file
        state = {key[len('visual.'):]: value for key, value in load_file(str(weights)).items()
                 if key.startswith('visual.')}
    else:
        state = torch.load(ensure(ROOT / 'cnn/rot1009_clip_visual_fp16.pt'),
                           map_location='cpu', mmap=True, weights_only=True)
    visual.load_state_dict({key: value.float() for key, value in state.items()}, strict=True, assign=True)
    visual.eval()
    return visual, image_transform_v2(PreprocessCfg(size=224), is_train=False)
