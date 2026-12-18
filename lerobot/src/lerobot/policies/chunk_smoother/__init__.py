"""QP-based chunk smoother for action chunks predicted by a policy.

Public surface:

- ``QPSmoother``: stateful, OSQP-backed solver that enforces velocity caps and
  penalises acceleration/jerk on each joint independently.
"""

from .qp_smoother import QPSmoother

__all__ = ["QPSmoother"]
