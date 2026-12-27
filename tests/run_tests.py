# -*- coding: utf-8 -*-
"""极简测试运行器（无 pytest 环境时使用）：python tests/run_tests.py

- 收集 tests/test_*.py 里所有 test_* 函数，逐个执行；
- 断言失败/异常记为 FAIL 并打印堆栈尾部；
- 全部通过退出码 0，否则 1（CI 门禁复用）。

有 pytest 的环境直接 `pytest tests -q`（用例完全兼容）。
"""
import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent


def main():
    mods = sorted(HERE.glob("test_*.py"))
    passed = failed = 0
    failures = []
    for m in mods:
        mod = importlib.import_module(f"tests.{m.stem}")
        names = [n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n))]
        for name in sorted(names):
            label = f"{m.stem}::{name}"
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS {label}")
            except Exception as e:
                failed += 1
                failures.append(label)
                print(f"FAIL {label}: {type(e).__name__}: {e}")
                for line in traceback.format_exc().splitlines()[-6:]:
                    print(f"     {line}")
    print(f"\n{'=' * 52}\n共 {passed + failed} 个用例：通过 {passed}，失败 {failed}")
    if failures:
        print("失败用例：" + " | ".join(failures))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
