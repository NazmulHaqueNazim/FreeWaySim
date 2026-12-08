% Standard triangular-FD free-flow speed, used to test the original (uncalibrated) model.
function v = FreeFlow(rho, link)
global REF_CD;
c = REF_CD(link-1);
v = c.FDfmax / c.FDrhocrit;
end
