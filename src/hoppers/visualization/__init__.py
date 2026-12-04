"""Hoppers live visualization dashboard.

Start a local dashboard while running an :class:`~hoppers.core.app.App`::

    from hoppers.visualization import serve

    async with hop.App(...) as app:
        async with serve(app, port=8765) as url:
            print(f"Dashboard → {url}")
            # submit sessions here

The dashboard shows the queue graph, live session positions, worker
occupancy, and rolling latency statistics.  It refreshes at ~10 Hz via
Server-Sent Events and requires no network access beyond ``localhost``.
"""

from hoppers.visualization.server import serve

__all__ = ["serve"]
