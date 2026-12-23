"""Separate, immutable phases for V9. Run only on the designated host."""

import sys, json, os, platform, subprocess
from pathlib import Path
from importlib.metadata import version
from tools.v9_null import require_server, freeze, save, stamp, verify, digest

ROOT = Path("outputs/v9")


def checked(name, src):
    p = ROOT / name
    m = json.loads((p / "manifest.json").read_bytes())
    if m["status"] != "complete" or any(
        m["freeze"][k] != src[k] for k in ("inputs", "host", "python", "numpy")
    ):
        raise ValueError("Prior run missing or changed")
    for f, h in m["freeze"]["source"].items():
        verify(Path(f), h)
    for f, h in m["artifacts"].items():
        verify(p / f, h)
    return p


def main(mode, name):
    require_server()
    if not name.isalnum():
        raise ValueError("Invalid ID")
    d = ROOT / name
    d.mkdir(parents=True, exist_ok=False)
    m = dict(
        status="started",
        start=stamp(),
        command=sys.argv,
        freeze=freeze(),
        deps={
            k: version(k) for k in ["numpy", "scipy", "torch", "scikit-learn", "pandas", "pytest"]
        },
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        os=platform.platform(),
    )
    save(d / "manifest.json", m)
    try:
        n = checked("N1", m["freeze"])
        m["prior"] = digest(n / "manifest.json")
        if mode == "ablation":
            import torch

            if torch.cuda.device_count() != 1:
                raise ValueError("Need one GPU")
            m["device"] = torch.cuda.get_device_name(0)
            from tools.v9_ablation import ablate

            ablate(d)
        elif mode == "screen":
            from tools.v9_screen import report

            report(d, n)
        else:
            raise ValueError("Invalid mode")
        if (
            freeze() != m["freeze"]
            or sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) > 5 * 1024**3
        ):
            raise RuntimeError("Input or size guard")
        m.update(
            status="complete",
            artifacts={p.name: digest(p) for p in d.iterdir() if p.name != "manifest.json"},
        )
    except BaseException as e:
        m.update(status="failed", error=str(e))
        raise
    finally:
        save(d / "manifest.json", dict(m, end=stamp()))


if __name__ == "__main__":
    main(*sys.argv[1:])
