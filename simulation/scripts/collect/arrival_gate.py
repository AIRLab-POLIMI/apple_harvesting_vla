"""The vertical half of the pre-close arrival gate, and the words of its abort line.

Pure functions, no Isaac: the collector calls them, and they run without Isaac too.

The gate compares the realized TCP height with the planned grasp height
(``z_short`` = planned minus realized, positive when the arm ended below the plan).
Two caps apply:

* ``max_drop_m`` when GRASP_SYNC converged (all joints within ``sync_tol`` of the
  command) -- 20 mm by default;
* ``max_drop_sync_m`` when it did not -- 15 mm by default. The arm is then holding a
  static joint offset against its command, for instance with the open fingers
  already loading the fruit. The PD has no integrator, so waiting longer does not
  remove the offset, and 0.015 rad at stiffness 400 is a 6 Nm torque threshold in
  disguise.

The two caps are independent knobs: neither is derived from the other.
"""

from __future__ import annotations

# Fruit-envelope constant the off-fruit branch is written on: the TCP may sit at most
# this far above the fruit centre (metres). The collector's literal, mirrored here so
# the abort line can quote it.
OFF_FRUIT_VZ_MAX_M = 0.012


def drop_verdict(z_short_m, sync_err, max_drop_m, max_drop_sync_m, sync_tol):
    """Vertical verdict. Returns ``(fail, why)``; ``why`` is the comparison that
    rejected, in millimetres and radians, or ``None`` when the arrival passes.

    ``max_drop_sync_m`` is meant to be the tighter of the two caps; when a caller
    sets it above ``max_drop_m`` the plain cap simply wins, as the order below makes
    explicit.
    """
    z_short_m = float(z_short_m)
    sync_err = float(sync_err)
    if z_short_m > float(max_drop_m):
        return True, f"drop z_short={z_short_m * 1000:.0f}mm>{float(max_drop_m) * 1000:.0f}mm"
    if sync_err > float(sync_tol) and z_short_m > float(max_drop_sync_m):
        return True, (f"drop+sync z_short={z_short_m * 1000:.0f}mm"
                      f">{float(max_drop_sync_m) * 1000:.0f}mm "
                      f"with sync_err={sync_err:.3f}>{float(sync_tol):.3f}")
    return False, None


def off_fruit_why(vz_m, lat_gate_on, lat_judged_m, lat_tol_m):
    """Words for the off-fruit branch: which of its two tests failed (both, if both)."""
    parts = []
    if float(vz_m) > OFF_FRUIT_VZ_MAX_M:
        parts.append(f"vz={float(vz_m) * 1000:+.0f}mm>{OFF_FRUIT_VZ_MAX_M * 1000:.0f}mm")
    if lat_gate_on and float(lat_judged_m) > float(lat_tol_m):
        parts.append(f"lateral={float(lat_judged_m) * 1000:.0f}mm>{float(lat_tol_m) * 1000:.0f}mm")
    if not parts:   # defensive: the caller only asks after its own test failed
        parts.append("off_fruit")
    return "off_fruit " + " ".join(parts)


def lateral_why(track_m, lat_tol_m, after_retry=False):
    """Words for the lateral predicate the shortfall retry re-tests."""
    tag = "lateral_after_retry" if after_retry else "lateral"
    return f"{tag} track={float(track_m) * 1000:.0f}mm>{float(lat_tol_m) * 1000:.0f}mm"


def abort_reason(why, z_short_m, sync_err, ee_z, plan_z, roll_deg):
    """The abort line. ``why`` is one of the strings above and carries the comparison
    that actually rejected; the raw numbers follow without an inequality attached."""
    branch, _, comparison = (why or "unknown").partition(" ")
    fields = [comparison] if comparison else []
    # The raw numbers, unless the comparison already carries them.
    if "z_short=" not in comparison:
        fields.append(f"z_short={float(z_short_m) * 1000:.0f}mm")
    if "sync_err=" not in comparison:
        fields.append(f"sync_err={float(sync_err):.3f}")
    fields += [f"ee_z={float(ee_z):.3f}", f"plan_z={float(plan_z):.3f}",
               f"roll={float(roll_deg):+.0f}deg"]
    return f"grasp_not_arrived[{branch}] " + " ".join(fields)
