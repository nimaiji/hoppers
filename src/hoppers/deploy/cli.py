"""``hoppers deploy`` command line."""

from __future__ import annotations

import argparse
import sys

from hoppers.deploy import TARGETS, DeployError


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hoppers deploy")
    p.add_argument("action", choices=["up", "plan", "render", "status", "destroy"])
    p.add_argument("target", choices=sorted(TARGETS))
    p.add_argument("app", help="module:attr of your Hoppers App")
    p.add_argument("--name", default="hoppers")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--replicas", type=int, default=1)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--secret", action="append", default=[], metavar="NAME")
    p.add_argument("--cpu", default="1")
    p.add_argument("--memory", default="1Gi")
    p.add_argument("--context", default=".")
    p.add_argument("--out-dir", default="deploy")
    p.add_argument("--namespace", default="default", help="kubernetes only")
    p.add_argument("--registry", default="", help="kubernetes only")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    cls = TARGETS[a.target]
    kw = dict(app=a.app, name=a.name, port=a.port, replicas=a.replicas,
              env=dict(e.split("=", 1) for e in a.env), secrets=tuple(a.secret), cpu=a.cpu,
              memory=a.memory, context=a.context, out_dir=a.out_dir)
    if a.target in ("kubernetes", "k8s"):
        kw.update(namespace=a.namespace, registry=a.registry)
    try:
        t = cls(**kw)
        if a.action == "plan":
            print(t.plan())
        elif a.action == "render":
            print("\n".join(str(p) for p in t.render()))
        elif a.action == "up":
            print("\n".join(t.deploy(yes=a.yes)))
        elif a.action == "status":
            print("\n".join(t.status()))
        else:
            print("\n".join(t.destroy()))
    except DeployError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
