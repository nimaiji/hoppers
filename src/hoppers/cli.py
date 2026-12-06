"""The ``hoppers`` command: ``deploy``, ``serve``, ``snapshot``, ``restore``, ``swarm run``, ``install skills``, ``integrate`` and ``add``."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["deploy"]:
        from hoppers.deploy.cli import main as deploy_main

        return deploy_main(argv[1:])
    if argv[:1] == ["serve"]:
        from hoppers.serve import main as serve_main

        return serve_main(argv[1:])
    if argv[:2] == ["swarm", "run"]:
        from hoppers.swarm_cli import main as swarm_main

        return swarm_main(argv[2:])
    if argv[:1] == ["snapshot"]:
        from hoppers.snapshot_cli import snapshot_main

        return snapshot_main(argv[1:])
    if argv[:1] == ["restore"]:
        from hoppers.snapshot_cli import restore_main

        return restore_main(argv[1:])
    if argv[:1] in (["integrate"], ["add"]):
        from hoppers.integrate.cli import main as integrate_main

        return integrate_main(argv[1:], prog=f"hoppers {argv[0]}")
    if argv[:2] == ["install", "skills"]:
        from hoppers.installer import main as install_main

        return install_main(argv[2:])
    print("usage: hoppers integrate | hoppers add <connector> | hoppers install skills | hoppers serve module:attr | hoppers swarm run \"goal\" | hoppers snapshot|restore | hoppers deploy {up,plan,render,status,destroy} {docker,compose,kubernetes} module:attr", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
