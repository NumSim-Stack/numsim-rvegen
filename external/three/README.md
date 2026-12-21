# three.js r160

These files are used by the three.js viewer (`three_js` post-process) when it writes a page with `"three_js": "embed"`, so that the page works offline.

| File | Taken from the npm package `three@0.160.0` |
|---|---|
| `three.module.min.js` | `build/three.module.min.js` |
| `OrbitControls.js` | `examples/jsm/controls/OrbitControls.js` |
| `LICENSE` | `LICENSE` (MIT) |

Package tarball: https://registry.npmjs.org/three/-/three-0.160.0.tgz, sha1 `cd1e4dbd01aee0719280a9086d75545db52b7a8f`.

Pages written with the default `"three_js": "cdn"` import the same version from unpkg.com.

Standalone `three_js` (`embed`) and `geometry_view` HTML exports retain the complete
accompanying `LICENSE` in a `three-js-license` template in the page source.
A custom `three_js_dir` must contain the license accompanying its JavaScript;
export fails if that file is missing or empty.
