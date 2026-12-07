"""Online serving harness: open-loop arrivals -> CPU preparation processes -> one GPU owner.

    load generator (process) --incoming (bounded)--> prep workers (processes)
        --ready (bounded)--> GPU owner (this process): scheduler + engine --> records

Disciplines on the GPU side:
    static      Hugging Face `generate()` on left-padded run-to-completion batches (FIFO / length)
    gated       run-to-completion batches submitted to a continuous engine (same kernels as
                `continuous`; isolates the admission gate from padding and kernel differences)
    continuous  every prepared request is handed to the engine immediately

Backpressure: the GPU owner pulls from `ready` only while its pool (static/gated) or in-flight set
(continuous) is below a cap; a full `ready` queue blocks the workers; a full `incoming` queue makes
the open-loop generator record a rejection instead of silently slowing the offered load.
All timestamps are CLOCK_MONOTONIC nanoseconds, comparable across processes on Linux.
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import config
from .batching import Item, Policy, padding_fraction, select
from .metrics import strip_stop

SPLITS = ("dev", "eval")


# ----------------------------------------------------------------------------- child processes
def prep_worker(worker_id, incoming, ready, gate, gate_lock, inflight, overlap, started,
                model_name, prompt_name):
    from .prep import limit_native_threads
    limit_native_threads(1)
    from .data import load_questions
    from .prep import Preparer

    prep = Preparer(model_name, prompt=prompt_name)
    questions = {split: load_questions(split) for split in SPLITS}
    prep.prepare(questions["dev"][0]["question"])            # warm the encoder and tokenizer
    started.put(worker_id)
    while True:
        msg = incoming.get()
        if msg is None:
            return
        req_id, split, qidx, sched_ns, arrive_ns = msg
        serial = not overlap.value
        if serial:                                           # no CPU work while the GPU runs
            while True:
                gate.wait()
                with gate_lock:
                    if gate.is_set():
                        inflight.value += 1
                        break
        start_ns = time.monotonic_ns()
        out = dict(req_id=req_id, split=split, qidx=qidx, sched_ns=sched_ns, arrive_ns=arrive_ns,
                   prep_start_ns=start_ns, worker=worker_id)
        try:
            p = prep.prepare(questions[split][qidx]["question"])
            out.update(ok=True, prompt_ids=p["prompt_ids"], prompt_tokens=p["prompt_tokens"],
                       passage_ids=p["passage_ids"], embed_s=p["embed_s"], search_s=p["search_s"],
                       tokenize_s=p["tokenize_s"])
        except Exception as exc:                             # visible failure, never a lost request
            out.update(ok=False, error=repr(exc))
        out["prep_end_ns"] = time.monotonic_ns()
        if serial:
            with gate_lock:
                inflight.value -= 1
        ready.put(out)                                       # blocks when full: backpressure


def load_generator(trace, target, events, t0_ns, block, payloads):
    """Open loop: submit at the scheduled time whether or not earlier requests have finished."""
    sent = rejected = 0
    for req_id, split, qidx, offset_ns in trace:
        target_ns = t0_ns + offset_ns
        while True:
            remaining = target_ns - time.monotonic_ns()
            if remaining <= 0:
                break
            if remaining > 2_000_000:
                time.sleep((remaining - 1_000_000) / 1e9)    # then spin for the last millisecond
        arrive_ns = time.monotonic_ns()
        if payloads is None:
            msg = (req_id, split, qidx, target_ns, arrive_ns)
        else:                                                # generation-only replay
            msg = dict(payloads[(split, qidx)], req_id=req_id, split=split, qidx=qidx, ok=True,
                       sched_ns=target_ns, arrive_ns=arrive_ns, prep_start_ns=arrive_ns,
                       prep_end_ns=arrive_ns, worker=-1)
        if block:
            target.put(msg)
            sent += 1
        else:
            try:
                target.put_nowait(msg)
                sent += 1
            except queue.Full:
                rejected += 1
                events.put(("rejected", req_id, split, qidx, target_ns, arrive_ns))
    events.put(("done", sent, rejected))


def make_trace(rate: float, duration_s: float, seed: int, split: str = "dev",
               n_questions: int = 100, label: str = "r") -> list[tuple]:
    """Seeded Poisson arrivals; questions cycle through seeded permutations (no answer cache)."""
    rng = random.Random(seed)
    order, trace, t, i = [], [], 0.0, 0
    while True:
        t += rng.expovariate(rate)
        if t >= duration_s:
            return trace
        if not order:
            order = list(range(n_questions))
            rng.shuffle(order)
        trace.append((f"{label}{i}", split, order.pop(), int(t * 1e9)))
        i += 1


def backlog_trace(n: int, seed: int, split: str = "dev", n_questions: int = 100,
                  label: str = "b") -> list[tuple]:
    rng = random.Random(seed)
    order, trace = [], []
    for i in range(n):
        if not order:
            order = list(range(n_questions))
            rng.shuffle(order)
        trace.append((f"{label}{i}", split, order.pop(), 0))
    return trace


# --------------------------------------------------------------------------------- GPU owner
class Server:
    def __init__(self, engine: str = "hf", model: str = "qwen3-0.6b",
                 discipline: str = "static", policy: Policy | None = None, prep_workers: int = 1,
                 incoming_cap: int = 256, ready_cap: int = 64, pool_cap: int = 64,
                 inflight_cap: int = 256, max_new_tokens: int = config.MAX_NEW_TOKENS,
                 prompt: str | None = None, engine_kwargs: dict | None = None):
        assert engine in ("hf", "hf_cb", "vllm", "vllm_eager")
        assert discipline in ("static", "gated", "continuous")
        assert (discipline == "static") == (engine == "hf"), "static <=> padded HF generate()"
        self.engine_name, self.model_name, self.discipline = engine, model, discipline
        self.policy = policy or Policy(max_new_tokens=max_new_tokens)
        self.max_new_tokens, self.prompt = max_new_tokens, prompt or config.PROMPT
        self.n_workers = prep_workers
        self.caps = dict(incoming=incoming_cap, ready=ready_cap, pool=pool_cap,
                         inflight=inflight_cap)
        self.engine_kwargs = engine_kwargs or {}
        import json
        eos = json.loads((config.model_path(model) / "generation_config.json").read_text())[
            "eos_token_id"]
        self.stops = list(eos) if isinstance(eos, list) else [eos]
        self.ctx = mp.get_context("spawn")
        self.loop = asyncio.new_event_loop()
        self.workers: list = []
        self.batch_counter = 0

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self) -> None:
        ctx = self.ctx
        self.incoming = ctx.Queue(self.caps["incoming"])
        self.ready = ctx.Queue(self.caps["ready"])
        self.events = ctx.Queue()
        self.gate, self.gate_lock = ctx.Event(), ctx.Lock()
        self.gate.set()
        self.inflight = ctx.Value("i", 0)
        self.overlap = ctx.Value("b", 1)
        started = ctx.Queue()
        for wid in range(self.n_workers):
            proc = ctx.Process(target=prep_worker, daemon=True, args=(
                wid, self.incoming, self.ready, self.gate, self.gate_lock, self.inflight,
                self.overlap, started, self.model_name, self.prompt))
            proc.start()
            self.workers.append(proc)
        if self.engine_name == "hf":
            import torch
            from .hf_exec import load_model
            torch.cuda.set_per_process_memory_fraction(0.85)
            self.model, self.tokenizer = load_model(self.model_name)
            self.gpu_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")
            self.engine = None
            self.settings = dict(executor="generate", attn="sdpa")
        elif self.engine_name == "hf_cb":
            from .engines.hf_cb import HFCBEngine
            self.engine = HFCBEngine(self.model_name, max_new_tokens=self.max_new_tokens,
                                     **self.engine_kwargs)
            self.settings = self.engine.settings
        else:
            from .engines.vllm_engine import VLLMEngine
            self.engine = VLLMEngine(self.model_name, eager=(self.engine_name == "vllm_eager"),
                                     **self.engine_kwargs)
            self.settings = {k: v for k, v in self.engine.settings.items() if k != "model"}
        for _ in range(self.n_workers):
            started.get(timeout=300)

    def close(self) -> None:
        for _ in self.workers:
            self.incoming.put(None)
        for proc in self.workers:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
        if self.engine is not None:
            async def stop():
                self.engine.shutdown()
                await asyncio.sleep(0.2)
            self.loop.run_until_complete(stop())
        self.loop.close()

    def prepare_all(self, split: str, qidxs) -> dict:
        """Prepared prompts for generation-only replay (prepared once, outside timed runs)."""
        from .data import load_questions
        from .prep import Preparer

        if not hasattr(self, "_prep"):
            self._prep = Preparer(self.model_name, prompt=self.prompt)
        questions = load_questions(split)
        out = {}
        for qidx in sorted(set(qidxs)):
            p = self._prep.prepare(questions[qidx]["question"])
            out[(split, qidx)] = dict(prompt_ids=p["prompt_ids"], prompt_tokens=p["prompt_tokens"],
                                      passage_ids=p["passage_ids"])
        return out

    # ---- one measured run ------------------------------------------------------------------
    def run(self, trace, mode: str = "full", payloads: dict | None = None, overlap: bool = True,
            block: bool = False, timeout_s: float = 900.0) -> dict:
        return self.loop.run_until_complete(
            asyncio.wait_for(self._run(trace, mode, payloads, overlap, block), timeout_s))

    async def _run(self, trace, mode, payloads, overlap, block) -> dict:
        assert mode in ("full", "replay")
        assert mode == "replay" or self.n_workers > 0, "full pipeline needs prep workers"
        loop = asyncio.get_running_loop()
        records: dict[str, dict] = {}
        batches: list[dict] = []
        pool: list[Item] = []
        state = dict(sent=None, received=0, finalized=0)
        wake, all_done = asyncio.Event(), asyncio.Event()
        stop = threading.Event()
        static_like = self.discipline in ("static", "gated")
        sem = threading.Semaphore(self.caps["pool" if static_like else "inflight"])
        self.overlap.value = 1 if overlap else 0
        if self.engine is not None:
            self.engine.clear_iterations()
        tasks: set = set()

        def check_done():
            if state["sent"] is not None and state["finalized"] >= state["sent"]:
                all_done.set()
                wake.set()

        def finalize(msg, **fields):
            rec = {k: v for k, v in msg.items() if k != "prompt_ids"}
            rec.update(fields)
            records[msg["req_id"]] = rec
            state["finalized"] += 1
            check_done()

        async def serve_one(msg):
            dispatch_ns = time.monotonic_ns()
            try:
                out = await self.engine.generate(msg["req_id"], msg["prompt_ids"],
                                                 self.max_new_tokens)
                finalize(msg, status="ok", dispatch_ns=dispatch_ns, gen_start_ns=out["submit_ns"],
                         done_ns=out["done_ns"],
                         output_ids=strip_stop(out["token_ids"], self.stops),
                         generated_tokens=len(out["token_ids"]), batch_id=None, batch_size=None)
            except Exception as exc:
                finalize(msg, status="failed", error=repr(exc), dispatch_ns=dispatch_ns,
                         done_ns=time.monotonic_ns())
            finally:
                sem.release()

        def on_ready(msg):
            state["received"] += 1
            if not msg["ok"]:
                sem.release()
                finalize(msg, status="failed", done_ns=time.monotonic_ns())
            elif static_like:
                pool.append(Item(msg["req_id"], msg["prompt_tokens"], msg["ready_ns"], msg))
                wake.set()
            else:
                task = loop.create_task(serve_one(msg))
                tasks.add(task)
                task.add_done_callback(tasks.discard)

        def on_event(event):
            if event[0] == "rejected":
                _, req_id, split, qidx, sched_ns, arrive_ns = event
                records[req_id] = dict(req_id=req_id, split=split, qidx=qidx, sched_ns=sched_ns,
                                       arrive_ns=arrive_ns, status="rejected_queue")
            else:
                state["sent"] = event[1]
                check_done()

        def ready_reader():
            while not stop.is_set():
                if not sem.acquire(timeout=0.05):
                    continue
                while True:
                    if stop.is_set():
                        sem.release()
                        return
                    try:
                        msg = self.ready.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    msg["ready_ns"] = time.monotonic_ns()
                    loop.call_soon_threadsafe(on_ready, msg)
                    break

        def event_reader():
            while not stop.is_set():
                try:
                    event = self.events.get(timeout=0.05)
                except queue.Empty:
                    continue
                loop.call_soon_threadsafe(on_event, event)

        async def close_gate():
            if overlap:
                return
            with self.gate_lock:
                self.gate.clear()
            while self.inflight.value > 0:               # let in-flight preparation finish first
                await asyncio.sleep(0.0002)

        async def run_batch(batch: list[Item]):
            self.batch_counter += 1
            batch_id = self.batch_counter
            dispatch_ns = time.monotonic_ns()
            await close_gate()
            start_ns = time.monotonic_ns()
            lengths = [item.prompt_tokens for item in batch]
            info = dict(batch_id=batch_id, size=len(batch), dispatch_ns=dispatch_ns,
                        gen_start_ns=start_ns, longest=max(lengths),
                        padding_fraction=padding_fraction(lengths), req_ids=[i.req_id for i in batch])
            try:
                if self.discipline == "static":
                    import torch
                    from .hf_exec import generate_batch
                    torch.cuda.reset_peak_memory_stats()
                    out = await loop.run_in_executor(
                        self.gpu_thread, generate_batch, self.model, self.tokenizer,
                        [item.payload["prompt_ids"] for item in batch], self.max_new_tokens)
                    end_ns = time.monotonic_ns()
                    info.update(steps=out["steps"], wall_s=out["wall_s"],
                                peak_mib=torch.cuda.max_memory_allocated() / 2**20)
                    for item, row in zip(batch, out["rows"]):
                        finalize(item.payload, status="ok", dispatch_ns=dispatch_ns,
                                 gen_start_ns=start_ns, done_ns=end_ns, output_ids=row["token_ids"],
                                 generated_tokens=row["generated_tokens"], batch_id=batch_id,
                                 batch_size=len(batch))
                else:
                    outs = await asyncio.gather(*[
                        self.engine.generate(item.req_id, item.payload["prompt_ids"],
                                             self.max_new_tokens) for item in batch])
                    end_ns = time.monotonic_ns()
                    for item, out in zip(batch, outs):
                        finalize(item.payload, status="ok", dispatch_ns=dispatch_ns,
                                 gen_start_ns=out["submit_ns"], done_ns=out["done_ns"],
                                 output_ids=strip_stop(out["token_ids"], self.stops),
                                 generated_tokens=len(out["token_ids"]), batch_id=batch_id,
                                 batch_size=len(batch))
            except Exception as exc:
                end_ns = time.monotonic_ns()
                info["error"] = repr(exc)
                for item in batch:
                    if item.req_id not in records:
                        finalize(item.payload, status="failed", error=repr(exc),
                                 dispatch_ns=dispatch_ns, done_ns=end_ns, batch_id=batch_id)
            finally:
                if not overlap:
                    self.gate.set()
            info["gen_end_ns"] = end_ns
            batches.append(info)

        async def scheduler():
            while not all_done.is_set():
                now = time.monotonic_ns()
                draining = state["sent"] is not None and state["received"] >= state["sent"]
                decision = select(self.policy, pool, now, draining)
                if decision.reject:
                    for item in decision.reject:
                        pool.remove(item)
                        sem.release()
                        finalize(item.payload, status="rejected_budget", done_ns=now)
                    continue
                if decision.batch:
                    for item in decision.batch:
                        pool.remove(item)
                        sem.release()
                    await run_batch(decision.batch)
                    continue
                wake.clear()
                if pool and decision.wake_ns is None:
                    continue
                timeout = None if decision.wake_ns is None else max(
                    0.0, (decision.wake_ns - time.monotonic_ns()) / 1e9)
                try:
                    await asyncio.wait_for(wake.wait(), timeout)
                except asyncio.TimeoutError:
                    pass

        readers = [threading.Thread(target=ready_reader, daemon=True),
                   threading.Thread(target=event_reader, daemon=True)]
        for thread in readers:
            thread.start()
        t0_ns = time.monotonic_ns() + int(1.5e9)             # generator start-up margin
        generator = self.ctx.Process(target=load_generator, daemon=True, args=(
            trace, self.incoming if mode == "full" else self.ready, self.events, t0_ns, block,
            payloads if mode == "replay" else None))
        generator.start()
        try:
            if static_like:
                await scheduler()
            await all_done.wait()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            stop.set()
            for thread in readers:
                thread.join(timeout=2)
            generator.join(timeout=5)
            if generator.is_alive():
                generator.terminate()
            self.gate.set()
        end_ns = time.monotonic_ns()
        return dict(
            t0_ns=t0_ns, end_ns=end_ns, records=[records[r[0]] for r in trace if r[0] in records],
            missing=[r[0] for r in trace if r[0] not in records], batches=batches,
            iterations=self.engine.iterations() if self.engine is not None else [],
            config=dict(engine=self.engine_name, model=self.model_name, discipline=self.discipline,
                        policy=vars(self.policy), prep_workers=self.n_workers, caps=self.caps,
                        max_new_tokens=self.max_new_tokens, prompt=self.prompt, mode=mode,
                        overlap=overlap, block=block, settings=dict(self.settings)))
