"""并行运行一组任务；每个任务一个 JSON（结果）+ 可选 NPZ；已完成的任务自动跳过（可断点续跑）。"""
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def single_thread():
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "NUMBA_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def _jsonable(x):
    if hasattr(x, "item"):
        return x.item()
    return str(x)


def _one(func, job, out_dir):
    t0 = time.time()
    out_dir = Path(out_dir)
    try:
        row = func(job, out_dir)
        row = {**{k: v for k, v in job.items() if isinstance(v, (str, int, float, bool))}, **row,
               "wall_s": round(time.time() - t0, 2)}
        (out_dir / f"{job['name']}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=1, default=_jsonable), encoding="utf-8")
        return job["name"], None
    except Exception as exc:  # noqa: BLE001
        (out_dir / f"{job['name']}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return job["name"], repr(exc)


def run_jobs(jobs, func, out_dir, workers=1):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (out_dir / f"{j['name']}.json").exists()]
    print(f"共 {len(jobs)} 个任务：已完成 {len(jobs) - len(todo)}，待运行 {len(todo)}，进程 {workers}", flush=True)
    failed = []
    if workers <= 1:
        for k, job in enumerate(todo, 1):
            name, err = _one(func, job, out_dir)
            if err:
                failed.append(name)
            print(f"[{k}/{len(todo)}] {name}{'  失败：' + err if err else ''}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_one, func, job, out_dir) for job in todo]
            for k, fut in enumerate(as_completed(futures), 1):
                name, err = fut.result()
                if err:
                    failed.append(name)
                print(f"[{k}/{len(todo)}] {name}{'  失败：' + err if err else ''}", flush=True)
    if failed:
        print(f"{len(failed)} 个任务失败，详见 *.error.txt：{', '.join(failed[:10])}", flush=True)
    return failed


def collect(out_dir):
    import pandas as pd
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(out_dir).glob("*.json"))]
    return pd.DataFrame(rows)
