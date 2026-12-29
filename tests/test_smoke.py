"""Quick check without participant data: every module imports, and every TEEM configuration runs on random input.

Run from the project root:  python tests/test_smoke.py
"""
import importlib
import pkgutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

import cdfn_v14_3_posture as model_pkg  # noqa: E402
import cdfn_v9 as data_pkg  # noqa: E402
import teem  # noqa: E402
from cdfn_v14_3_posture import run_final as F  # noqa: E402


def test_imports():
    n = 0
    for pkg in (data_pkg, model_pkg):
        for m in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
            importlib.import_module(m.name)
            n += 1
    for s in teem.STAGES:
        assert importlib.util.find_spec(s.module), s.module
    print(f"imports ok ({n} modules, {len(teem.STAGES)} stages)")


def test_model():
    torch.manual_seed(0)
    n, parts, n_ctx, n_mark, n_act, n_workers = 12, 5, 10, 12, 7, 25
    base = F.FULL
    seq = (torch.arange(n)[None], torch.tensor([[-1.0] + [2.0] * (n - 1)]))
    for name, change in F.ABL.items():
        var = {**base, **change}
        k = len(var["scales"])
        net = F.build(n_act, n_ctx, n_mark, n_workers, F.CFG, var)
        out, act, subj = net(torch.randn(n, k, parts, 10, 16), torch.ones(n, k, parts, 10, dtype=torch.bool),
                             torch.randn(n, k, parts, 14, 28), torch.ones(n, k, parts, 14, dtype=torch.bool),
                             torch.randn(n, n_ctx), torch.randn(n, n_mark), seq)
        assert out.shape == (n, 3) and torch.isfinite(out).all(), name       # mental, physical, time on task
        assert act.shape == (n, n_act) and subj.shape == (n, n_workers), name
        out.sum().backward()
        print(f"  {name:15s} ok  ({sum(p.numel() for p in net.parameters()):,} parameters)")


if __name__ == "__main__":
    test_imports()
    test_model()
    print("all checks passed")
