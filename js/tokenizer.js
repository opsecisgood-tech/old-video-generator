// BPE tokenizer for DALL·E Mini's BART text encoder.
// A direct port of min-dalle's TextTokenizer: lower-case, ASCII only, every
// word is prefixed with "Ġ" (chr(ord(" ") + 256)) and merged by rank.

export class TextTokenizer {
  constructor(vocab, mergesText) {
    this.vocab = vocab;
    this.rank = new Map();
    const lines = mergesText.split('\n');
    let r = 0;
    for (let i = 1; i < lines.length; i++) {     // line 0 is the "#version" header
      const line = lines[i];
      if (!line) continue;
      this.rank.set(line, r++);                   // key "a b"
    }
    this.cache = new Map();
  }

  bpe(word) {
    const hit = this.cache.get(word);
    if (hit) return hit;
    let sub = ['Ġ', ...word];
    while (sub.length > 1) {
      let best = -1, bestRank = Infinity;
      for (let i = 0; i < sub.length - 1; i++) {
        const rk = this.rank.get(sub[i] + ' ' + sub[i + 1]);
        if (rk !== undefined && rk < bestRank) { bestRank = rk; best = i; }
      }
      if (best < 0) break;
      sub = [...sub.slice(0, best), sub[best] + sub[best + 1], ...sub.slice(best + 2)];
    }
    this.cache.set(word, sub);
    return sub;
  }

  /** text -> token ids, including <s> ... </s>, truncated to maxLen. */
  tokenize(text, maxLen = 64) {
    const unk = this.vocab['<unk>'];
    const clean = text.toLowerCase().normalize('NFKD').replace(/[^\x00-\x7f]/g, '');
    const ids = [this.vocab['<s>']];
    for (const word of clean.split(' ')) {
      if (!word) continue;
      for (const s of this.bpe(word)) ids.push(this.vocab[s] ?? unk);
    }
    ids.push(this.vocab['</s>']);
    if (ids.length > maxLen) ids.length = maxLen;
    return ids;
  }
}
