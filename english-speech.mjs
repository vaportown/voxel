import contacts from "./contacts-profile.mjs";
import { packed, output, joint } from "./cpu/weights.mjs";

// The English speech predictor shares its two hidden layers with Contacts.
const prior = { version: 4, layers: [...contacts.layers.slice(0, 2), output] };
export default { prior, packed, joint };
