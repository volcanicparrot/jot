# jot — Liquid Glass window

A small Rust/wgpu app where **the OS window itself is the Liquid Glass shape**:
G2 squircle corners cut into the window silhouette, real bevel refraction
(Snell's law) along the window's own edges, per-channel dispersion, frost,
and directional rim light. The backdrop is your **actual screen**: the app
hides itself, captures the screen region under the window (GDI BitBlt), and
shows again — re-captured whenever the window settles after a move, with
screen-space UVs so refraction stays registered to the desktop while you
drag. Until the first capture lands, a procedural backdrop is used. The
window is undecorated — drag the glass body to move it, `Esc` quits.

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
| mouse | the light follows your cursor around the window centre |
| drag | move the window by its glass body |
| `L` | rotate the light 45° (added to the cursor direction) |
| `Space` | pause backdrop motion |
| `Esc` | quit |

Presets (kit values): Clear = profile n 2, depth 26pt, refraction 0.85,
frost 1.2pt, lift 0.063 · Regular = n 4, depth 22pt, refraction 0.65,
frost 4.5pt, luminance-compressed face · Tinted = Regular + stained-glass tint
(never a solid fill).

Window shape: this iGPU's DX12/GL surfaces only offer opaque alpha, so on
Windows the squircle silhouette is applied as a Win32 polygon region
(`SetWindowRgn`, 128 samples per corner along the same superellipse,
reapplied on resize; region edges are aliased, the shader's edge blend
toward the backdrop hides most of it). The shader additionally outputs
coverage so `--shot` renders show the shape.
Screen capture: hide → 120ms DWM settle → BitBlt → show, throttled to when
the window has moved; the captured region is expanded 96px past the window
and sampled in screen space, so dragging doesn't smear the refraction.

Layout: `src/main.rs` (winit/wgpu host, material presets, window region),
`src/shaders.wgsl` (backdrop, squircle SDF, bevel optics, rim light).
Pinned on purpose: `wgpu =30.0.1` (the version liquid-rust targets),
`winit =0.30.13`.
