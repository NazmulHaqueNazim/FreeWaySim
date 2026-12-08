% Standard triangular-FD wave speed, used to test the original (uncalibrated) model.
function w = BackWave(rho, link)
global REF_CD;
c = REF_CD(link-1);
w = c.FDfmax / (c.FDrhojam - c.FDrhocrit);
end
