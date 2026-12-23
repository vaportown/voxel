// Only the loader and the trusted bundled voice issue handles. Keep mutable
// model arrays out of the public interface and out of per-take options.
const handles = new WeakMap();

export function registerPack(handle, model) {
  handles.set(handle, model);
  return Object.freeze(handle);
}

export function weightsFor(handle, mode) {
  if (handle === undefined) return null;
  if (!handles.has(handle)) throw TypeError("Use a Voxel voice pack.");
  const model = handles.get(handle);
  if (model === null) return null;
  if (!model[mode]) throw Error("Voice pack does not support " + mode + ".");
  return model[mode];
}
