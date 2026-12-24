import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8')
const { voices, panels, combined } = JSON.parse(read('benchmarks/english-2026-12-23.json'))

test('the English benchmark pools edits and averages predicted ratings by sentence', () => {
  const sum = fn => panels.reduce((n, panel) => n + fn(panel), 0)
  assert.equal(sum(p => p.words), combined.words)
  assert.equal(sum(p => p.sentences), combined.sentences)
  for (const voice of Object.keys(voices)) {
    const scores = combined.scores[voice]
    for (const metric of ['whisperEdits', 'wav2vec2Edits'])
      assert.equal(sum(p => p.scores[voice][metric]), scores[metric])
    const mean = sum(p => p.scores[voice].meanUtmos * p.sentences) / combined.sentences
    assert.ok(Math.abs(mean - scores.meanUtmos) < 1.01e-6)
  }
})

test('README edit counts, error rates, and quality scores match the published aggregates', () => {
  const table = read('README.md').split('\n## ').find(part => part.includes('benchmarks/english-2026-12-23.json'))
  assert.ok(table?.includes(combined.sentences + ' sentences') && table.includes(combined.words + ' words'))
  const rows = table.split('\n').filter(line => /^\| .*? \| \d/.test(line))
  const edits = count => count + ' (' + (100 * count / combined.words).toFixed(2) + '%)'
  const labels = [/SDK/i, /original/i, /revised/i, /Kokoro/i]
  assert.equal(rows.length, labels.length)
  rows.forEach((line, i) => assert.match(line.split('|')[1], labels[i]))
  assert.deepEqual(rows.map(line => line.split('|').slice(2, -1).map(cell => cell.trim())),
    Object.values(combined.scores).map(s => [edits(s.whisperEdits), edits(s.wav2vec2Edits), s.meanUtmos.toFixed(3)]))
})
