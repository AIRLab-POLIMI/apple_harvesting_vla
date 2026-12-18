"""AgileX Piper 6-DOF with end-effector control (xyz+rpy → IK → joints).

Reuses :class:`PiperFullSDK` from ``piper_full`` for hardware I/O, but exposes
a Cartesian action space and runs a Damped-Least-Squares inverse-kinematics
solver against a Pinocchio-built reduced model of the Piper URDF.

Importing this module does **not** import Pinocchio — the kinematics module
is loaded lazily inside :meth:`PiperEE.__init__`.
"""

from .config_piper_ee import PiperEEConfig
from .piper_ee import PiperEE

__all__ = ["PiperEE", "PiperEEConfig"]
