"""Sentence-budget context in the project's serving harness, without modifying the harness.

BudgetServer subclasses paraqa.serve.Server (continuous vLLM only).

Policy (shared memory, can change between runs without a restart):
    [theta, hi_budget, hi_selector, lo_budget, lo_selector]
    load < theta -> (hi_budget, hi_selector), else (lo_budget, lo_selector)
    selector 0 = whole top-4 passages (the baseline prompt; budget ignored),
             1 = precomputed bi-encoder sentence scores,
             2 = MiniLM-L6 cross-encoder sentence scores, run inside the vLLM worker (ce_ext.py).
    load = requests inside the engine (submitted, not finished) + prepared requests waiting for admission.

Work placement:
    CPU prep workers: question embedding, passage search, sentence candidates (top-16 passages);
        selectors 0/1 also fill the budget and tokenise the prompt there;
        selector 2 tokenises the (question, sentence) pairs for the cross-encoder and stops.
    GPU owner (main process), selector 2 only: one collective_rpc to score the pairs in the engine process,
        then fill + render + tokenise the prompt (about 1 ms of CPU), then submit.
Each record carries budget, selector and the load the worker saw; main-process timings for selector 2 are
kept in BudgetServer.ce_log (req_id -> dict) and merged by the runner.
"""
from __future__ import annotations

import os

# One native thread per process, set before numpy is imported. Spawned prep workers import this module
# before they run, so without this each worker's BLAS pool would size itself to every core of the machine
# (180 on the second machine) and the workers would oversubscribe the CPU under load.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = Path(os.environ.get("PARAQA_REPO", str(ROOT)))   # the repository root (paraqa/, data/)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from paraqa import config  # noqa: E402
from paraqa.serve import SPLITS, Server  # noqa: E402

M_PASSAGES, LAM = 16, 0.5          # passages scored per question, weight of the passage score
CE_DIR = HERE / "models_dl/ms-marco-MiniLM-L6-v2"


class Assembler:
    """Sentence index + prompt rendering; used by the prep workers and by the GPU owner."""

    def __init__(self, model_name: str):
        from transformers import AutoTokenizer
        idx = np.load(HERE / "artifacts/sent_index.npz")
        self.svec, self.ntok, self.start = idx["vec"].astype(np.float32), idx["ntok"], idx["start"]
        self.texts = json.loads((HERE / "artifacts/sent_texts.json").read_text())
        _, self.user_t = config.PROMPTS["sentence_user"]
        self.tokenizer = AutoTokenizer.from_pretrained(str(config.model_path(model_name)), local_files_only=True)

    def fill_render(self, question, top, rows, scores, budget):
        chosen, used = set(), 0
        for r in rows[np.argsort(-np.asarray(scores), kind="stable")]:
            if used + self.ntok[r] <= budget:
                chosen.add(int(r))
                used += int(self.ntok[r])
        blocks = [" ".join(self.texts[r] for r in range(self.start[i], self.start[i + 1]) if r in chosen)
                  for i in top]
        blocks = [x for x in blocks if x]
        passages = "\n\n".join(f"[{k + 1}] {x}" for k, x in enumerate(blocks))
        msgs = [{"role": "user", "content": self.user_t.format(passages=passages, question=question)}]
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"], used



class BudgetPreparer:
    def __init__(self, model_name: str):
        from transformers import AutoTokenizer
        from paraqa.prep import Preparer
        self.base = Preparer(model_name, prompt="sentence_user", threads=1)
        self.asm = Assembler(model_name)
        self.ce_tok = AutoTokenizer.from_pretrained(str(CE_DIR), local_files_only=True)

    def prepare(self, question: str, budget: int, selector: int) -> dict:
        if selector == 0:
            return dict(self.base.prepare(question), budget=0, selector=0)
        b, a = self.base, self.asm
        t0 = time.perf_counter()
        v = b.embed(question)
        t1 = time.perf_counter()
        s = b.vectors @ v
        top = np.argpartition(-s, M_PASSAGES - 1)[:M_PASSAGES]
        top = sorted(top.tolist(), key=lambda i: (-float(s[i]), i))
        rows = np.concatenate([np.arange(a.start[i], a.start[i + 1]) for i in top])
        out = dict(passage_ids=[b.corpus[i]["id"] for i in top], embed_s=t1 - t0, budget=budget, selector=selector)
        if selector == 1:
            prior = np.concatenate([np.full(a.start[i + 1] - a.start[i], float(s[i])) for i in top])
            score = a.svec[rows] @ v + LAM * prior
            t2 = time.perf_counter()
            ids, used = a.fill_render(question, top, rows, score, budget)
            t3 = time.perf_counter()
            out.update(prompt_ids=ids, prompt_tokens=len(ids), search_s=t2 - t1, tokenize_s=t3 - t2,
                       context_tokens=used)
            return out
        # selector 2: tokenise (question, sentence) pairs for the cross-encoder; scoring happens in the engine
        enc = self.ce_tok([question] * len(rows), [a.texts[r] for r in rows], truncation=True, max_length=256)
        t2 = time.perf_counter()
        payload = dict(kind="ce", question=question, top=top, rows=rows.tolist(), ids=enc["input_ids"],
                       types=enc["token_type_ids"], budget=budget)
        out.update(prompt_ids=payload, prompt_tokens=-1, search_s=t2 - t1, tokenize_s=0.0, context_tokens=-1)
        return out


def budget_prep_worker(worker_id, incoming, ready, gate, gate_lock, inflight, overlap, started,
                       model_name, policy, load):
    from paraqa.data import load_questions
    from paraqa.prep import limit_native_threads
    limit_native_threads(1)
    prep = BudgetPreparer(model_name)
    questions = {split: load_questions(split) for split in SPLITS}
    for sel in (0, 1, 2):
        prep.prepare(questions["dev"][0]["question"], 192, sel)
    started.put(worker_id)
    while True:
        msg = incoming.get()
        if msg is None:
            return
        req_id, split, qidx, sched_ns, arrive_ns = msg
        start_ns = time.monotonic_ns()
        out = dict(req_id=req_id, split=split, qidx=qidx, sched_ns=sched_ns, arrive_ns=arrive_ns,
                   prep_start_ns=start_ns, worker=worker_id)
        try:
            seen = load.value + ready.qsize()
            theta = policy[0]
            budget, selector = (policy[1], policy[2]) if seen < theta else (policy[3], policy[4])
            p = prep.prepare(questions[split][qidx]["question"], budget, selector)
            out.update(ok=True, prompt_ids=p["prompt_ids"], prompt_tokens=p["prompt_tokens"],
                       passage_ids=p["passage_ids"], embed_s=p["embed_s"], search_s=p["search_s"],
                       tokenize_s=p["tokenize_s"], budget=p["budget"], selector=p["selector"], load_seen=seen)
        except Exception as exc:                             # visible failure, never a lost request
            out.update(ok=False, error=repr(exc))
        out["prep_end_ns"] = time.monotonic_ns()
        ready.put(out)


def make_engine(model_name, eager=False, mem=0.7, max_num_seqs=256, max_model_len=4096):
    """paraqa.engines.vllm_engine.VLLMEngine with the cross-encoder worker extension (same settings otherwise)."""
    import os
    from paraqa.engines import vllm_engine as ve
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    eng = ve.VLLMEngine.__new__(ve.VLLMEngine)
    mem = float(os.environ.get("PARAQA_VLLM_MEM", mem))
    kwargs = dict(model=str(config.model_path(model_name)), dtype="float16", gpu_memory_utilization=mem,
                  enforce_eager=eager, max_model_len=max_model_len, enable_prefix_caching=False,
                  max_num_seqs=max_num_seqs, seed=0, disable_log_stats=False,
                  enable_logging_iteration_details=True, worker_extension_cls="ce_ext.CEWorkerExt")
    eng.settings = dict(kwargs, eager=eager)
    ve.ITERATIONS.clear()
    eng.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs), stat_loggers=[ve._logger_factory()])
    sched = eng.llm.vllm_config.scheduler_config
    eng.settings.update(max_num_batched_tokens=sched.max_num_batched_tokens, async_scheduling=sched.async_scheduling)
    eng._stops = None
    return eng


class BudgetServer(Server):
    """Continuous vLLM serving with sentence-budget preparation (overlap always on)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("prompt", "sentence_user")
        super().__init__(*args, **kwargs)
        assert self.engine_name in ("vllm", "vllm_eager") and self.discipline == "continuous"
        self.ce_log: dict = {}

    def set_policy(self, theta, hi_budget, hi_selector, lo_budget, lo_selector) -> None:
        for k, x in enumerate((theta, hi_budget, hi_selector, lo_budget, lo_selector)):
            self.policy_arr[k] = int(x)

    def start(self) -> None:
        ctx = self.ctx
        self.incoming = ctx.Queue(self.caps["incoming"])
        self.ready = ctx.Queue(self.caps["ready"])
        self.events = ctx.Queue()
        self.gate, self.gate_lock = ctx.Event(), ctx.Lock()
        self.gate.set()
        self.inflight = ctx.Value("i", 0)
        self.overlap = ctx.Value("b", 1)
        self.policy_arr = ctx.Array("i", [10**9, 0, 0, 0, 0])
        self.load = ctx.Value("i", 0)
        started = ctx.Queue()
        for wid in range(self.n_workers):
            proc = ctx.Process(target=budget_prep_worker, daemon=True, args=(
                wid, self.incoming, self.ready, self.gate, self.gate_lock, self.inflight,
                self.overlap, started, self.model_name, self.policy_arr, self.load))
            proc.start()
            self.workers.append(proc)
        self.engine = make_engine(self.model_name, eager=(self.engine_name == "vllm_eager"), **self.engine_kwargs)
        self.settings = {k: v for k, v in self.engine.settings.items() if k != "model"}
        self.asm = Assembler(self.model_name)
        orig, load, llm, asm, log = self.engine.generate, self.load, self.engine.llm, self.asm, self.ce_log
        import asyncio
        pending: list = []                                   # (future, ids, types) waiting for the next RPC
        state = dict(busy=False)

        async def flush():
            """Natural batching: one RPC carries every request that arrived while the previous one ran."""
            state["busy"] = True
            try:
                while pending:
                    batch = pending[:]
                    pending.clear()
                    ids = [x for _, i, _ in batch for x in i]
                    types = [x for _, _, t in batch for x in t]
                    try:
                        scores = (await llm.collective_rpc("ce_score", args=(ids, types)))[0]
                    except Exception as exc:                 # noqa: BLE001 - surface to every waiter
                        for fut, _, _ in batch:
                            fut.set_exception(exc)
                        continue
                    k = 0
                    for fut, i, _ in batch:
                        fut.set_result((scores[k:k + len(i)], len(batch)))
                        k += len(i)
            finally:
                state["busy"] = False

        async def ce_scores(ids, types):
            fut = asyncio.get_running_loop().create_future()
            pending.append((fut, ids, types))
            if not state["busy"]:
                asyncio.get_running_loop().create_task(flush())
            return await fut

        async def generate(request_id, prompt_ids, max_new_tokens, ignore_eos=False):
            with load.get_lock():
                load.value += 1
            try:
                if isinstance(prompt_ids, dict):             # selector 2: score in the engine, then assemble
                    p = prompt_ids
                    t0 = time.monotonic_ns()
                    scores, batch_n = await ce_scores(p["ids"], p["types"])
                    t1 = time.monotonic_ns()
                    ids, used = asm.fill_render(p["question"], p["top"], np.asarray(p["rows"]), scores, p["budget"])
                    t2 = time.monotonic_ns()
                    log[request_id] = dict(ce_rpc_ms=(t1 - t0) / 1e6, assemble_ms=(t2 - t1) / 1e6,
                                           prompt_tokens=len(ids), context_tokens=used, pairs=len(p["ids"]),
                                           ce_batch=batch_n)
                    prompt_ids = ids
                return await orig(request_id, prompt_ids, max_new_tokens, ignore_eos)
            finally:
                with load.get_lock():
                    load.value -= 1

        self.engine.generate = generate
        for _ in range(self.n_workers):
            started.get(timeout=300)
