# Logo Remover

Use Node.js 24 and a recent Chrome or Edge browser. Extract the ZIP and open a terminal in the folder containing package.json.

```sh
npm ci
npm run dev
```

Open http://localhost:3000 and choose a video. For a recognized fixed bottom-right Gemini sparkle, the app selects Gemini Sparkle automatically and hides the mask outline. Check the cleaned preview, choose High and click Render & Export. Click Download once the render finishes.

If the opening frame is too bright or blank, pause on a darker scene and choose **Scan this frame for a sparkle** under Removal. Use **Mask** to inspect alignment. The four tips should touch the box edges. For other shapes, use Content-Aware Fill.

The new mode reverses a roughly 30% white overlay using a measured opacity profile. It keeps one position throughout the clip, including cuts. It is intended for a continuous stationary badge. A moving, disappearing, resized or differently blended logo can leave artifacts. Automatic scanning checks the bottom-right area for 48, 64, 96 and short-side/15 pixel sizes. Compression may leave faint traces. Other modes and manual controls remain available.

## Verification

Run `npm run typecheck` and `node --test tests/sparkle.test.mjs`. The supplied 720 × 1280 video was tested in Chromium at High. The detected 48 × 48 box starts at (576, 1136). The browser exported all 480 frames. The separately supplied sample uses the browser's video stream with the source AAC track. Browser audio codecs depend on local support.

This source package omits dependency folders, build caches, Git history and uploaded media. The supplied Next.js version printed a security advisory during local testing. Review and update dependencies before public deployment.
