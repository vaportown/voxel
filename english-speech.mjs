import contacts from "./contacts-profile.mjs";
import { prepareEnsemble } from "./cpu/ensemble.mjs";
import { packed, output, joint } from "./cpu/weights.mjs";

// The English speech predictor shares its two hidden layers with Contacts.
const prior = { version: 4, layers: [...contacts.layers.slice(0, 2), output] };
export default { prior, packed, joint };

// Only the bundled English model lives as long as this module. Voice packs
// own their compiled weights and can release them with the renderer.
let create;
export function englishEnsemble(amount) {
  create ??= prepareEnsemble(packed);
  return create(amount);
}
