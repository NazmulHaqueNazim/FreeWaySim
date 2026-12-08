function ref_run(cfgfile, outfile, nsteps, flags)
% Test harness for tests/parity_vs_matlab.py: mirrors the main loop of ctmGUI.m
% (startButton_Callback) and records every time step.  Needs your CTMSIM folder on the path.
% Mirrors the main loop of ctmGUI.m startButton_Callback, recording every step.
global REF_CD;
load(cfgfile);
cd_ = celldata; REF_CD = celldata;
NC = size(cd_, 2);
minl = min(abs([cd_.PMend] - [cd_.PMstart])); maxv = max(get_ff_speeds(cd_));
TSe = min([TS ((minl / maxv) - eps)]);
demandPeriod = round(demandTS/TS); betaPeriod = round(betaTS/TS); frflowPeriod = round(frflowTS/TS);
demandIndex = 0; demandCount = 0; betaIndex = 0; betaCount = 0; frflowIndex = 0; frflowCount = 0;
densities = initialDensities(:); orflows = get_or_fmax(cd_)'; orqueues = zeros(NC,1);
counts = zeros(NC,1); timeStep = -1; flows = zeros(NC,1); frflows = zeros(NC,1);
periods = get_controller_periods(cd_, TSe);
orflows_prev = orflows;
R.dens=[]; R.flows=[]; R.speeds=[]; R.orflows=[]; R.orqueues=[]; R.frflows=[]; R.frbetas=[];
R.vht=[]; R.vmt=[]; R.ploss=[]; R.tt=[]; R.demands=[];
for step = 1:nsteps
  if flags(1)
    if demandCount == 0
      demandIndex = demandIndex + 1;
      if demandIndex > size(demandProfile, 1), demandIndex = 1; end
    end
    if (demandCount + 1) == demandPeriod, demandCount = -1; end
    demandCount = demandCount + 1;
    demands = demandProfile(demandIndex, :);
    inflow = ifKnob * demands(1); outflow = ofKnob * demands(end);
    demands = adjust_or_demands(demands(2:(NC+1))', cd_);
    if flags(2)
      [orflows, counts] = auto_control(densities, [demands orflows orqueues], counts, periods, cd_, TSe, flags(3));
    else
      orflows = adjust_or_flow_limits(densities, cd_, TSe);
    end
  else
    demands = get_or_flows(cd_)'; orflows = demands;
  end
  orflows = adjust_or_flows(densities, orflows, cd_, TSe);
  [orflows, orqueues] = adjust_or_data(demands, orflows, orqueues, TSe);
  cd_ = set_or_flows(cd_, orflows);
  if timeStep == -1, orflows_prev = orflows; end
  if flags(4)
    if betaCount == 0
      betaIndex = betaIndex + 1;
      if betaIndex > size(betaProfile, 1), betaIndex = 1; end
    end
    if (betaCount + 1) == betaPeriod, betaCount = -1; end
    betaCount = betaCount + 1;
    frbetas = betaProfile(betaIndex, :);
    frbetas = adjust_fr_split_ratios(frbetas', cd_);
    cd_ = set_fr_split_ratios(cd_, frbetas);
  else
    frbetas = get_fr_splitratios(cd_)'; cd_ = set_fr_split_ratios(cd_, frbetas);
  end
  if flags(5)
    if frflowCount == 0
      frflowIndex = frflowIndex + 1;
      if frflowIndex > size(frflowProfile, 1), frflowIndex = 1; end
    end
    if (frflowCount + 1) == frflowPeriod, frflowCount = -1; end
    frflowCount = frflowCount + 1;
    frflows = frflowProfile(frflowIndex, :);
    frflows = adjust_fr_flows(densities, frflows', cd_, TSe);
    [simdata, tt] = simulation_step_2(cd_, densities, orflows_prev, orqueues, flows, frflows, inflow, outflow, TSe, timeStep);
    frbetas = simdata(:, 3);
    cd_ = set_fr_split_ratios(cd_, frbetas);
  else
    [simdata, tt] = simulation_step(cd_, densities, orflows_prev, orqueues, flows, frflows, inflow, outflow, TSe, timeStep);
    frflows = simdata(:, 3);
    frbetas = get_fr_splitratios(cd_)';
  end
  densities = simdata(:, 1); flows = simdata(:, 2); speeds = simdata(:, 4); orflows_prev = orflows;
  timeStep = timeStep + 1;
  R.dens=[R.dens densities]; R.flows=[R.flows flows]; R.speeds=[R.speeds speeds];
  R.orflows=[R.orflows orflows]; R.orqueues=[R.orqueues orqueues]; R.frflows=[R.frflows frflows];
  R.frbetas=[R.frbetas frbetas]; R.vht=[R.vht simdata(:,5)]; R.vmt=[R.vmt simdata(:,6)];
  R.ploss=[R.ploss simdata(:,7)]; R.tt=[R.tt tt]; R.demands=[R.demands demands];
end
save('-v6', outfile, '-struct', 'R');
