# jot — Liquid Glass window

A small Rust/wgpu window with an Apple-style **Liquid Glass** pane: G2 squircle
corners, real bevel refraction (Snell's law), per-channel dispersion, frost,
and directional rim light over an animated backdrop.

Optical model ported from [al1h3n/liquid-rust](https://github.com/al1h3n/liquid-rust)
and its [shader-math reference](https://github.com/al1h3n/apple-skills/blob/main/skills/liquid-glass/references/shader-math.md),
which is calibrated pixel-profile-for-pixel-profile against Apple's iOS 26/27
Figma kit. This crate keeps the maths and drops the library: one backdrop pass
+ one composite pass per frame, no blur pyramid (5-tap frost in the flat
centre; the bevel stays sharp, as Apple's does), dispersion evaluated only
inside the bevel band.

## Corners (G2 squircles)

Corners are superellipses fitted to Figma's smoothing geometry
(`s = 0.6`, what every element in Apple's kit uses):

```
extent = r * (1 + 0.42s + 0.18s²)   // = 1.317 r
n      = 2 + 0.95s + 0.6s²          // = 2.79  (s = 0 → circle, n = 2)
```

Distance is `(‖q‖ₙ − extent) / |∇|`, so the field is unit-gradient at the edge
(correct antialiasing: `coverage = clamp(0.5 − d)`), and curvature is
continuous where the corner meets the straight edges — no crease, no kink.

## Refraction

Bevel profile `h(t) = (1 − (1−t)ⁿ)^(1/n)` with `t = clamp(−d / depth)`;
slope taken through `atan` (the `asin(slope/√(1+slope²))` form NaNs at the
rim), then Snell with η = 1.5 travelling one glass depth. R/G/B get η shifted
by ±dispersion inside the bevel only, so the flat centre stays colour-clean.

## Run

```sh
cargo run --release            # on this machine: --target x86_64-pc-windows-gnullvm
cargo run --release -- --shot out.ppm   # headless render, for eyeballing
```

| Key | Action |
|---|---|
| `1` / `2` / `3` | Clear / Regular / Tinted material (morphs smoothly) |
| mouse | move the small lens — watch the backdrop bend through it |
| `L` | rotate the light 45° |
| `Space` | pause backdrop motion |
| `Esc` | quit |

Presets (kit values): Clear = profile n 2, depth 16pt, refraction 0.70,
frost 3pt, lift 0.063 · Regular = n 4, depth 20pt, refraction 0.55,
frost 7pt, luminance-compressed face · Tinted = Regular + stained-glass tint
(never a solid fill).

Layout: `src/main.rs` (winit/wgpu host, material presets, lens smoothing),
`src/shaders.wgsl` (backdrop, squircle SDF, bevel optics, rim light).
Pinned on purpose: `wgpu =30.0.1` (the version liquid-rust targets),
`winit =0.30.13`.
