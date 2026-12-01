// Nightmare prompt generator + per-frame prompt schedule.
// DALL·E Mini likes short, concrete, photographic prompts, so the grammar
// stays simple: [medium] [subject] [detail] [place].

const MEDIA = [
  'an old polaroid of', 'a grainy 1970s photo of', 'a daguerreotype of', 'a found footage still of',
  'a vhs screenshot of', 'a cctv image of', 'a faded family photo of', 'a trail cam photo of',
  'a black and white photo of', 'a blurry photo of', 'a medieval painting of', 'a silent film still of',
  'a 1950s advertisement of', 'a security camera still of', 'a flash photo of', 'a stained glass window of',
  'an infrared photo of', 'a victorian photograph of', 'a renaissance painting of', 'a school photo of',
];

const SUBJECTS = [
  'a smiling man with too many teeth', 'a tall pale figure', 'a woman with no face', 'a giant human eye',
  'a melting clown', 'a goat with human hands', 'a child with a mannequin head', 'a deer with human legs',
  'a rotting birthday cake', 'a nun with black eyes', 'a family with identical faces', 'a ballerina made of wax',
  'a dog with a human face', 'a priest made of moths', 'a grandmother with spider legs', 'a teddy bear with real teeth',
  'a man made of hair', 'a doll with cracked porcelain skin', 'a choir of faceless children', 'a horse with a human smile',
  'a skeleton wearing a wedding dress', 'a television with a mouth', 'a crowd of identical men', 'a giant hand',
  'a mascot costume with human eyes', 'a sheep standing like a man', 'a tooth fairy', 'a scarecrow',
  'a dentist', 'a butcher', 'an astronaut', 'a clown', 'a ventriloquist dummy', 'a plague doctor',
  'a crying statue', 'an old woman', 'a little girl', 'a long hallway of doors', 'a house with eyes',
];

const DETAILS = [
  'staring at the camera', 'crawling on the ceiling', 'smiling', 'screaming', 'melting', 'made of meat',
  'covered in moths', 'with hollow eyes', 'with very long fingers', 'upside down', 'levitating', 'twisted',
  'covered in mouths', 'with too many eyes', 'without a face', 'with an impossibly long neck', 'in the shadows',
  'covered in candle wax', 'wrapped in plastic', 'with a forced smile', 'bleeding black ink', 'made of teeth',
  'peeking around a corner', 'standing perfectly still', 'dissolving into static',
];

const PLACES = [
  'in an empty hallway', 'in a flooded basement', 'at the end of a dark corridor', 'in an abandoned mall',
  'in a foggy cornfield', 'in a hospital at night', 'under the bed', 'in a 1950s kitchen', 'in the woods at night',
  'in an empty swimming pool', 'on a staircase', 'in a dollhouse', 'outside the window', 'in a motel room',
  'in a church', 'in a nursery', 'in a subway tunnel', 'in a waiting room', 'on a playground at dusk',
  'in a supermarket at 3am', 'in a dark attic', 'at a birthday party', 'in an operating room', 'in the backrooms',
];

// Escalation tiers: modifiers that get progressively worse along the clip.
const TIERS = [
  ['', 'at night', 'in an empty room', 'black and white photo', 'grainy', 'in the fog'],
  ['staring at the camera', 'smiling too wide', 'with long fingers', 'with too many eyes', 'upside down',
    'standing perfectly still', 'with black eyes', 'twisted'],
  ['melting', 'screaming', 'covered in teeth', 'made of meat', 'with no face', 'covered in mouths',
    'dissolving', 'crawling', 'covered in eyes', 'inside out'],
];

export function makeRng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const pick = (r, arr) => arr[Math.floor(r() * arr.length)];

/** One random surreal-horror prompt. */
export function nightmarePrompt(r = Math.random) {
  const parts = [];
  if (r() < 0.8) parts.push(pick(r, MEDIA));
  parts.push(pick(r, SUBJECTS));
  if (r() < 0.6) parts.push(pick(r, DETAILS));
  if (r() < 0.75) parts.push(pick(r, PLACES));
  return parts.join(' ');
}

/** Several scenes that share a subject, for a multi-line "story". */
export function nightmareStory(r = Math.random, scenes = 3) {
  const subject = pick(r, SUBJECTS);
  const medium = pick(r, MEDIA);
  const lines = [];
  for (let i = 0; i < scenes; i++) {
    const tier = TIERS[Math.min(TIERS.length - 1, Math.floor((i / Math.max(1, scenes - 1)) * TIERS.length))];
    const d = i === 0 ? pick(r, PLACES) : `${pick(r, tier)} ${pick(r, PLACES)}`;
    lines.push(`${medium} ${subject} ${d}`.replace(/\s+/g, ' ').trim());
  }
  return lines.join('\n');
}

/**
 * Turn the prompt box + settings into one prompt spec per frame:
 *   { a: text, b: text|null, t: 0..1, seed }
 * Each non-empty line is a scene (keyframe). With `blend`, frames between two
 * scenes interpolate the text encoder's output from one to the next.
 * `drift`: 'none' | 'mutate' | 'escalate' adds evolving modifiers.
 */
export function scheduleFrames({ text, frames, blend, drift, seed, driftEvery = 8 }) {
  const r = makeRng(seed ^ 0x9e3779b9);
  let keys = text.split('\n').map((s) => s.trim()).filter(Boolean);
  if (!keys.length) keys = [nightmarePrompt(r)];

  if (drift !== 'none') {
    // expand every scene into several keyframes with modifiers
    const total = Math.max(2, Math.ceil(frames / driftEvery));
    const expanded = [];
    for (let k = 0; k < total; k++) {
      const pos = k / Math.max(1, total - 1);
      const base = keys[Math.min(keys.length - 1, Math.floor(pos * keys.length))];
      let mod;
      if (drift === 'escalate') {
        const tier = TIERS[Math.min(TIERS.length - 1, Math.floor(pos * TIERS.length))];
        mod = k === 0 ? '' : pick(r, tier);
      } else {
        mod = r() < 0.25 ? '' : pick(r, r() < 0.5 ? DETAILS : TIERS[1 + Math.floor(r() * 2)]);
      }
      expanded.push(mod ? `${base} ${mod}` : base);
    }
    keys = expanded;
  }

  const out = [];
  const fr = makeRng(seed);
  for (let f = 0; f < frames; f++) {
    const pos = frames === 1 ? 0 : (f / (frames - 1)) * (keys.length - 1);
    const i = Math.min(keys.length - 1, Math.floor(pos));
    const t = pos - i;
    let spec;
    if (keys.length === 1) spec = { a: keys[0], b: null, t: 0 };
    else if (blend && i < keys.length - 1 && t > 0.001) spec = { a: keys[i], b: keys[i + 1], t };
    else spec = { a: keys[Math.round(pos)], b: null, t: 0 };
    spec.seed = Math.floor(fr() * 4294967296) >>> 0;
    out.push(spec);
  }
  return out;
}
