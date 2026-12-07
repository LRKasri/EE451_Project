"""vLLM worker extension: the MiniLM-L6 cross-encoder runs inside the engine's own worker process.

Loaded through AsyncEngineArgs(worker_extension_cls="ce_ext.CEWorkerExt") and called with
AsyncLLM.collective_rpc("ce_score", args=(input_ids, token_type_ids)). It then shares the model's CUDA context
(no time-slicing against a second process) and runs between engine iterations, so its GPU time is paid by the
engine exactly as it would be in a deployment. Pairs are sorted by length and run in chunks of <= 256 padded to
the chunk's own maximum, so padding stays small.
"""
from pathlib import Path

import numpy as np

CE_DIR = Path(__file__).resolve().parent / "models_dl/ms-marco-MiniLM-L6-v2"
CHUNK = 256


class CEWorkerExt:
    def ce_score(self, input_ids, token_type_ids):
        import torch
        model = getattr(self, "_ce_model_obj", None)
        if model is None:
            from transformers import AutoModelForSequenceClassification
            dev = getattr(self, "device", None) or torch.device("cuda")
            model = AutoModelForSequenceClassification.from_pretrained(
                str(CE_DIR), local_files_only=True).half().to(dev).eval()
            self._ce_model_obj = model
        dev = next(model.parameters()).device
        lens = np.fromiter((len(x) for x in input_ids), dtype=np.int64, count=len(input_ids))
        order = np.argsort(lens, kind="stable")
        out = np.empty(len(input_ids), dtype=np.float32)
        with torch.inference_mode():
            for b in range(0, len(order), CHUNK):
                idx = order[b:b + CHUNK]
                length = int(lens[idx].max())
                ids = np.zeros((len(idx), length), dtype=np.int64)
                types = np.zeros((len(idx), length), dtype=np.int64)
                mask = np.zeros((len(idx), length), dtype=np.int64)
                for k, i in enumerate(idx):
                    n = lens[i]
                    ids[k, :n] = input_ids[i]
                    types[k, :n] = token_type_ids[i]
                    mask[k, :n] = 1
                logits = model(input_ids=torch.from_numpy(ids).to(dev), token_type_ids=torch.from_numpy(types).to(dev),
                               attention_mask=torch.from_numpy(mask).to(dev)).logits[:, 0]
                out[idx] = logits.float().cpu().numpy()
        return out.tolist()


# Diagnostics for prof_ce.py: an empty RPC and ce_score with worker-side timings.
def _ce_ping(self):
    return 0


def _ce_score_timed(self, input_ids, token_type_ids):
    import time
    import torch
    t0 = time.perf_counter()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    scores = CEWorkerExt.ce_score(self, input_ids, token_type_ids)
    t2 = time.perf_counter()
    return dict(scores=scores, t=dict(wait_gpu_ms=1e3 * (t1 - t0), score_ms=1e3 * (t2 - t1)))


CEWorkerExt.ce_ping = _ce_ping
CEWorkerExt.ce_score_timed = _ce_score_timed
