import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8')
const sections = read('README.md').split('\n### ')
const benchmarks = {
  'english-2026-12-23': { voxelSdk: /SDK/i, hybridOriginal: /original/i, hybridRevised: /revised/i, kokoro: /bf_emma/ },
  'english-us-2026-12-23': { base: /timing control/i, adapted: /adapted/i, kokoro: /af_heart/ }
}

for (const [name, labels] of Object.entries(benchmarks)) {
  const path = 'benchmarks/' + name + '.json'
  const { voices, panels, combined } = JSON.parse(read(path))
  const keys = Object.keys(labels)

  test(name + ' pools edits and averages predicted ratings by sentence', () => {
    const sum = fn => panels.reduce((n, panel) => n + fn(panel), 0)
    assert.deepEqual(Object.keys(voices), keys)
    assert.deepEqual(panels.map(p => p.sentences), [48, 48])
    assert.equal(sum(p => p.words), combined.words)
    assert.equal(sum(p => p.sentences), combined.sentences)
    for (const voice of keys) {
      const scores = combined.scores[voice]
      for (const metric of ['whisperEdits', 'wav2vec2Edits'])
        assert.equal(sum(p => p.scores[voice][metric]), scores[metric])
      const mean = sum(p => p.scores[voice].meanUtmos * p.sentences) / combined.sentences
      assert.ok(Math.abs(mean - scores.meanUtmos) < 1.01e-6)
    }
  })

  test(name + ' README edit counts, error rates, and quality match the aggregates', () => {
    const table = sections.find(part => part.includes(path))?.split('\n## ')[0]
    assert.ok(table?.includes(combined.sentences + ' sentences') && table.includes(combined.words + ' words'))
    const rows = table.split('\n').filter(line => /^\| .*? \| \d/.test(line))
    const edits = count => count + ' (' + (100 * count / combined.words).toFixed(2) + '%)'
    assert.equal(rows.length, keys.length)
    keys.forEach((key, i) => {
      const [label, ...cells] = rows[i].split('|').slice(1, -1).map(cell => cell.trim())
      assert.match(label, labels[key])
      const s = combined.scores[key]
      assert.deepEqual(cells, [edits(s.whisperEdits), edits(s.wav2vec2Edits), s.meanUtmos.toFixed(3)])
    })
  })
}

test('American English intervals use native Kokoro as the reference', () => {
  const { combined, bootstrap } = JSON.parse(read('benchmarks/english-us-2026-12-23.json'))
  assert.equal(bootstrap.confidence, 0.95)
  assert.equal(bootstrap.draws, 5000)
  for (const key of ['base', 'adapted']) {
    for (const metric of ['whisperEdits', 'wav2vec2Edits', 'meanUtmos']) {
      const { delta, low, high } = combined.paired[key][metric]
      const difference = combined.scores[key][metric] - combined.scores.kokoro[metric]
      assert.ok(Math.abs(difference - delta) < 1.01e-6)
      assert.ok(low <= delta && delta <= high)
      if (key === 'adapted') assert.ok(low <= 0 && high >= 0)
    }
  }
})

test('the US word-ending follow-up is separate from the two held-out panels', () => {
  const { combined, followUp } = JSON.parse(read('benchmarks/english-us-2026-12-23.json'))
  const section = sections.find(part => part.includes('benchmarks/english-us-2026-12-23.json'))
  assert.equal(combined.sentences, 96)
  assert.ok(section.includes('separate follow-up on ' + followUp.sentences + ' sentences (' + followUp.words + ' words)'))
  const { adapted: a, kokoro: k } = followUp.scores
  assert.ok(section.includes(a.whisperEdits + ' Whisper edits, ' + a.wav2vec2Edits + ' Wav2Vec2 edits, and ' + a.meanUtmos.toFixed(3)))
  assert.ok(section.includes('Kokoro had ' + k.whisperEdits + ', ' + k.wav2vec2Edits + ', and ' + k.meanUtmos.toFixed(3)))
})
