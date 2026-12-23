import test from 'node:test';
import assert from 'node:assert/strict';
import { locateSparkle, restoreSparkle, estimateSparkleScale, sparkleOpacity } from '../src/lib/sparkle.ts';

const frame = () => new Uint8ClampedArray(80*80*4).fill(64);
test('flat backgrounds and single hard edges do not trigger removal', () => {
  const data = frame();
  assert.equal(locateSparkle(data,80,80,[48]), null);
  data.fill(200,40*80*4);
  assert.equal(locateSparkle(data,80,80,[48]), null);
});
test('white overlay inversion preserves a flat interior and outside pixels', () => {
  const data = frame();
  for (let y=32;y<48;y++) for (let x=32;x<48;x++) {
    const p = 4*(y*80+x);
    data.fill(121,p,p+3);
  }
  restoreSparkle(data,80,16,16,48,48,1);
  assert.ok(Math.abs(data[4*(40*80+40)]-64)<=1);
  for (let i=0;i<data.length;i++) {
    const x=(i>>2)%80, y=Math.floor(i/320);
    if (i%4===3 || x<16 || x>=64 || y<16 || y>=64) assert.equal(data[i],64);
  }
});

test('removes the overlay on every background from black to white at 30%, 50% and 75% opacity', () => {
  for (const strength of [1, 1.7, 2.5])
    for (let g = 0; g <= 255; g += 15) {
      const N = 80, data = new Uint8ClampedArray(N * N * 4), ref = new Uint8ClampedArray(N * N * 4);
      for (let y = 0; y < N; y++)
        for (let x = 0; x < N; x++) {
          const p = 4 * (y * N + x);
          const bg = Math.min(255, g + ((x + y) % 5)); // light texture
          const a = sparkleOpacity(x - 16, y - 16, 48, 48) * strength;
          const v = Math.round(bg * (1 - a) + 255 * a);
          for (let c = 0; c < 3; c++) { data[p + c] = v; ref[p + c] = bg; }
          data[p + 3] = ref[p + 3] = 255;
        }
      const s = estimateSparkleScale(data, N, 16, 16, 48, 48);
      restoreSparkle(data, N, 16, 16, 48, 48, s);
      let err = 0, max = 0;
      for (let i = 0; i < N * N; i++) { const e = Math.abs(data[4 * i + 1] - ref[4 * i + 1]); err += e; if (e > max) max = e; }
      assert.ok(err / (N * N) < 1.2, `mean error ${err / (N * N)} at gray ${g}, strength ${strength}`);
      assert.ok(max < 14, `max error ${max} at gray ${g}, strength ${strength}`);
    }
});
