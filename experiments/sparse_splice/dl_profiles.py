#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分段并发下载 Pokec 画像文件。

SNAP 单连接只有约 0.3 MB/s，用 8 个 curl Range 请求分块下载后按字节拼接。
（本次实验实际就是这样下载的；关系文件较小，可直接 curl 单连接。）
"""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

URL = "https://snap.stanford.edu/data/soc-pokec-profiles.txt.gz"
TOTAL = 435_512_787
PARTS = 8
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "pokec", "soc-pokec-profiles.txt.gz")
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def fetch(idx: int) -> None:
    step = TOTAL // PARTS
    start = idx * step
    end = TOTAL - 1 if idx == PARTS - 1 else (idx + 1) * step - 1
    part = f"{OUT}.part{idx}"
    if os.path.exists(part) and os.path.getsize(part) == end - start + 1:
        print(f"part {idx} already done", flush=True)
        return
    subprocess.run(["curl.exe", "-s", "-L", "--retry", "5", "--retry-delay", "3",
                    "-r", f"{start}-{end}", "-o", part, URL], check=True)
    print(f"part {idx} done {os.path.getsize(part)}", flush=True)


def main():
    with ThreadPoolExecutor(max_workers=PARTS) as pool:
        list(pool.map(fetch, range(PARTS)))
    with open(OUT, "wb") as out:
        for i in range(PARTS):
            with open(f"{OUT}.part{i}", "rb") as f:
                while True:
                    chunk = f.read(1 << 22)
                    if not chunk:
                        break
                    out.write(chunk)
    size = os.path.getsize(OUT)
    print("size", size, "expected", TOTAL, flush=True)
    assert size == TOTAL
    for i in range(PARTS):
        os.remove(f"{OUT}.part{i}")


if __name__ == "__main__":
    main()
