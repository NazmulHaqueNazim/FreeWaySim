"""
Your own ramp controllers.  Anything registered here appears in
Edit > On-ramp controllers.  This example is a simple occupancy-threshold
controller; delete it or replace it with your own.
"""
from freewaysim.controllers import mainline_controller


@mainline_controller("Threshold", TS=1 / 120, Cmin=240.0, Cmax=1500.0, ratio=0.9)
def controller_threshold(densities, flows, cells, ts, idx, ctx):
    """Meter at Cmin when the cell is above ratio * critical density."""
    new = flows.copy()
    c, p = cells[idx], cells[idx].ORmlcontroller
    new[idx] = p["Cmin"] if densities[idx] > p["ratio"] * c.FDrhocrit else p["Cmax"]
    return new
