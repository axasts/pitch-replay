"""Per-track appearance embeddings for re-joining fragments of one player.

Shirts within a team are alike, so colour alone cannot tell two team-mates
apart; a general image model also sees build, skin, hair, socks and shirt
numbers. Each track gets the mean of a few unit-normalised crop embeddings.
The model is optional: without ``transformers`` nothing is returned and
stitching falls back to positions only.
"""

import numpy as np
import pandas as pd

MODEL = "google/siglip-base-patch16-224"


def track_embeddings(
    boxes: pd.DataFrame, read_source, samples: int = 8, model_name: str = MODEL
) -> dict[int, np.ndarray]:
    """Embed ``samples`` upper-body crops per track from source-frame boxes.

    ``boxes`` has frame, track_id, x1, y1, x2, y2 in source-image pixels;
    ``read_source(frame)`` returns that BGR frame.
    """
    try:
        import cv2
        import torch
        from transformers import AutoModel, AutoProcessor
    except ImportError:
        return {}
    want: dict[int, list] = {}
    for tid, g in boxes.groupby("track_id"):
        g = g.sort_values("frame")
        idx = np.unique(np.linspace(0, len(g) - 1, min(samples, len(g))).astype(int))
        for r in g.iloc[idx].itertuples():
            want.setdefault(int(r.frame), []).append((int(tid), r.x1, r.y1, r.x2, r.y2))
    crops: dict[int, list] = {}
    for f in sorted(want):
        im = read_source(f)
        h, w = im.shape[:2]
        for tid, x1, y1, x2, y2 in want[f]:
            bh = y2 - y1
            c = im[max(0, int(y1)) : min(h, int(y1 + 0.75 * bh)), max(0, int(x1)) : min(w, int(np.ceil(x2)))]
            if c.size:
                crops.setdefault(tid, []).append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
    if not crops:
        return {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    out = {}
    with torch.no_grad():
        for tid, cs in crops.items():
            e = model.get_image_features(**proc(images=cs, return_tensors="pt").to(device))
            e = getattr(e, "pooler_output", e)
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            out[tid] = torch.nn.functional.normalize(e, dim=0).cpu().numpy()
    return out
