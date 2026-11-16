"""运行全部测试并写日志。python tests/run_all.py [--fast]（--fast 跳过 job 级测试）"""
import datetime as _dt
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["test_pretraining.py", "test_gates.py", "test_traj_stats_template.py", "test_supp_analyze.py",
         "test_kernel_tf.py", "test_supp_job.py"]
if "--fast" in sys.argv:
    FILES = FILES[:4]
log = [f"# tests {_dt.datetime.now().isoformat(timespec='seconds')}  python {sys.version.split()[0]}"]
ok = True
for f in FILES:
    # 统一让子进程以 UTF-8 输出并解码，避免跨平台终端编码差异。
    r = subprocess.run([sys.executable, str(HERE / f)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    lines = [l for l in r.stdout.splitlines() if l.startswith(("PASS", "FAIL", "numba"))]
    log += [f"## {f} (exit {r.returncode})"] + lines
    if r.returncode != 0:
        ok = False
        log.append(r.stderr[-2000:])
    print("\n".join(log[-len(lines) - 1:]), flush=True)
print(f"\n{'全部通过' if ok else '有失败'}")
sys.exit(0 if ok else 1)
