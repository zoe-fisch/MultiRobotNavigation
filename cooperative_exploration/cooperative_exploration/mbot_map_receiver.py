"""Run the read-only physical map receiver on the fusion host."""

from .mbot_readonly_bridge import MapReceiver, spin


def main(args=None):
    spin(MapReceiver, args)
