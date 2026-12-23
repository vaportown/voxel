// Freeze the envelope and the oscillator. Only the excitation presented
// to the main spectral projection changes between these conditions.
import { glottal, flowCarrier } from "./flow-source.mjs";
import { residuals, residualCarrier } from "./flow-residual.mjs";
import { transitions, transitionCarrier } from "./flow-transition.mjs";

const single = (kind, grid) => Object.fromEntries(
  Object.entries(grid).map(([id, value]) => [id, { [kind]: value }]));
export const flow = {
  ...single("source", glottal),
  ...single("transition", transitions),
  ...single("residual", residuals),
  ft0: { source: glottal.fs0, transition: transitions.tr2 },
  ft1: { source: glottal.fs2, transition: transitions.tr2 },
  ft2: { residual: residuals.lp0, transition: transitions.tr2 },
};

export function excite(state, { source, transition, residual }) {
  let carrier = state.carrier;
  if (source) carrier = flowCarrier(state, source);
  if (residual) carrier = residualCarrier(state, residual);
  if (transition) carrier = transitionCarrier({ ...state, carrier }, transition);
  return carrier;
}
