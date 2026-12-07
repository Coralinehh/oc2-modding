"""多进程流式构建 World Model Memmap 只读数据集（支持直接读取 .zip 或录像目录）。

用法示例：
    python scripts/build_wm_dataset.py --input /path/to/recordings.zip --out /path/to/oc2_wm_memmap --workers 32
    python scripts/build_wm_dataset.py --input recordings runs/20261203/recordings --out data/oc2_wm_memmap --workers 8
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any
import zipfile

from oc2rl.recording import find_episodes, load_episode, load_episode_from_bytes
from oc2rl.wm_data import MemmapWriter, encode_episode_compact


@dataclass(frozen=True)
class EpisodeTask:
    kind: str                   # "dir" | "zip"
    source_path: str            # 目录路径或 zip 文件路径
    name: str                   # 对局名
    steps_member: str = ""      # zip 内 steps.jsonl(.gz) 路径
    meta_member: str = ""       # zip 内 meta.json 路径（可为空）


# 每个 worker 进程复用只读 ZipFile 句柄，避免反复解析中央目录
_WORKER_ZIPS: dict[str, zipfile.ZipFile] = {}


def _get_zip(path: str) -> zipfile.ZipFile:
    zf = _WORKER_ZIPS.get(path)
    if zf is None:
        zf = zipfile.ZipFile(path, "r")
        _WORKER_ZIPS[path] = zf
    return zf


def discover_zip_tasks(zip_path: Path) -> list[EpisodeTask]:
    """扫描 zip 压缩包内的所有对局（按对局目录分组，无需解压到磁盘）。"""
    by_dir: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member = info.filename
            if "/" in member:
                parent, fname = member.rsplit("/", 1)
            else:
                parent, fname = "", member
            if fname in ("steps.jsonl.gz", "steps.jsonl", "meta.json"):
                by_dir.setdefault(parent, {})[fname] = member

    tasks: list[EpisodeTask] = []
    for parent in sorted(by_dir):
        files = by_dir[parent]
        steps_m = files.get("steps.jsonl.gz") or files.get("steps.jsonl")
        if not steps_m:
            continue
        name = parent.rsplit("/", 1)[-1] if parent else zip_path.stem
        tasks.append(EpisodeTask(
            kind="zip",
            source_path=str(zip_path),
            name=name,
            steps_member=steps_m,
            meta_member=files.get("meta.json", ""),
        ))
    return tasks


def discover_tasks(inputs: list[Path]) -> list[EpisodeTask]:
    tasks: list[EpisodeTask] = []
    seen_dirs: set[Path] = set()
    for p in inputs:
        if p.is_file() and p.suffix.lower() == ".zip":
            tasks.extend(discover_zip_tasks(p))
        elif p.is_dir():
            # 支持直接指向对局目录、对局父目录或包含多层子目录的根
            direct = find_episodes(p)
            if direct:
                for ep_dir in direct:
                    rp = ep_dir.resolve()
                    if rp not in seen_dirs:
                        seen_dirs.add(rp)
                        tasks.append(EpisodeTask(kind="dir", source_path=str(ep_dir), name=ep_dir.name))
            else:
                for sub in sorted(p.rglob("steps.jsonl*")):
                    ep_dir = sub.parent
                    rp = ep_dir.resolve()
                    if rp not in seen_dirs:
                        seen_dirs.add(rp)
                        tasks.append(EpisodeTask(kind="dir", source_path=str(ep_dir), name=ep_dir.name))
        else:
            raise FileNotFoundError(f"输入路径不存在或格式不支持：{p}")
    return tasks


def _process_one(task: EpisodeTask) -> tuple[str, dict[str, Any] | None, str]:
    """Worker 函数：加载并编码单局录像，返回 (name, compact_or_None, error_msg)。"""
    try:
        if task.kind == "zip":
            zf = _get_zip(task.source_path)
            steps_bytes = zf.read(task.steps_member)
            meta_bytes = zf.read(task.meta_member) if task.meta_member else None
            ep = load_episode_from_bytes(
                task.name,
                steps_bytes,
                is_gz=task.steps_member.endswith(".gz"),
                meta_bytes=meta_bytes,
            )
        else:
            ep = load_episode(task.source_path)
        if ep.n_steps <= 0:
            return task.name, None, "empty (0 steps)"
        return task.name, encode_episode_compact(ep), ""
    except Exception as exc:
        return task.name, None, f"{type(exc).__name__}: {exc}"


def build_dataset(
    inputs: list[Path],
    out_dir: Path,
    *,
    workers: int = 8,
    max_episodes: int | None = None,
    log_every: int = 200,
) -> Path:
    t0 = time.perf_counter()
    tasks = discover_tasks(inputs)
    if max_episodes is not None:
        tasks = tasks[:max_episodes]
    if not tasks:
        raise ValueError(f"未在输入路径中找到任何录像：{inputs}")

    print(f"Discovered {len(tasks)} episodes from {[str(p) for p in inputs]} | workers={workers}", flush=True)

    level_cnt: Counter[str] = Counter()
    source_cnt: Counter[str] = Counter()
    skipped = 0
    warn_eps = 0

    with MemmapWriter(out_dir) as writer:
        if workers <= 1:
            results = (_process_one(t) for t in tasks)
            for idx, (name, compact, err) in enumerate(results, start=1):
                if compact is None:
                    skipped += 1
                    print(f"[skip] {name}: {err}", flush=True)
                    continue
                if compact["warnings"]:
                    warn_eps += 1
                writer.append(compact)
                level_cnt[compact["level"]] += 1
                source_cnt[compact["source"]] += 1
                if idx % log_every == 0 or idx == len(tasks):
                    dt = time.perf_counter() - t0
                    print(
                        f"[{idx:5d}/{len(tasks)}] {writer.n_steps:,} steps "
                        f"({writer.n_steps / max(dt, 1e-6):,.0f} steps/s, {dt:.1f}s)",
                        flush=True,
                    )
        else:
            # 限制 inflight 数量，防止主进程写盘跟不上时内存积压
            max_inflight = max(workers * 2, 16)
            with ProcessPoolExecutor(max_workers=workers) as ex:
                it = iter(tasks)
                pending = []
                for _ in range(min(max_inflight, len(tasks))):
                    pending.append(ex.submit(_process_one, next(it)))
                done = 0
                while pending:
                    fut = pending.pop(0)
                    try:
                        nxt = next(it)
                        pending.append(ex.submit(_process_one, nxt))
                    except StopIteration:
                        pass
                    done += 1
                    name, compact, err = fut.result()
                    if compact is None:
                        skipped += 1
                        print(f"[skip] {name}: {err}", flush=True)
                        continue
                    if compact["warnings"]:
                        warn_eps += 1
                    writer.append(compact)
                    level_cnt[compact["level"]] += 1
                    source_cnt[compact["source"]] += 1
                    if done % log_every == 0 or done == len(tasks):
                        dt = time.perf_counter() - t0
                        print(
                            f"[{done:5d}/{len(tasks)}] {writer.n_steps:,} steps "
                            f"({writer.n_steps / max(dt, 1e-6):,.0f} steps/s, {dt:.1f}s)",
                            flush=True,
                        )

    dt = time.perf_counter() - t0
    total_gb = sum(f.stat().st_size for f in out_dir.glob("*.bin")) / (1024 ** 3)
    print(
        f"Done in {dt:.1f}s -> {out_dir} ({total_gb:.2f} GB) | "
        f"kept={len(writer.episodes)} eps, skipped={skipped}, warn_eps={warn_eps}, "
        f"steps={writer.n_steps:,}, frames={writer.n_frames:,}",
        flush=True,
    )
    print(f"By level : {dict(level_cnt)}", flush=True)
    print(f"By source: {dict(source_cnt)}", flush=True)
    return out_dir / "meta.json"


def main() -> None:
    p = argparse.ArgumentParser(description="多进程流式构建 OC2 World Model Memmap 数据集")
    p.add_argument("--input", type=Path, nargs="+", required=True, help="录像 .zip 文件或目录路径列表")
    p.add_argument("--out", type=Path, required=True, help="输出 Memmap 数据集目录")
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 32), help="并行编码进程数")
    p.add_argument("--max-episodes", type=int, help="最多处理前 N 局（测试用）")
    p.add_argument("--log-every", type=int, default=200, help="每处理 N 局打印一次进度")
    args = p.parse_args()
    build_dataset(
        args.input,
        args.out,
        workers=args.workers,
        max_episodes=args.max_episodes,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
