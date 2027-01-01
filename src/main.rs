//! jot — the OS window itself is an Apple-style Liquid Glass shape with G2
//! (superellipse / squircle) corners: transparent corner cutouts, and the
//! glass bevel bending the backdrop along the window's own edges.
//!
//! Optics ported from `al1h3n/liquid-rust` (wgpu, calibrated against Apple's
//! iOS 26/27 Figma kit): Snell refraction through a squircle bevel (eta = 1.5),
//! per-channel dispersion, directional rim light, kit tone fills. See
//! `src/shaders.wgsl` for the maths and the optimisations (2 passes/frame,
//! dispersion only in the bevel, no blur pyramid).
//!
//! Keys: `1` Clear · `2` Regular · `3` Tinted · `L` rotate light · `Space` pause
//! backdrop motion · `Esc` quit. Drag the glass body to move the window; the
//! light follows your cursor.
//!
//! Verify headless: `cargo run --release -- --shot out.ppm`

use std::sync::Arc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

const WGSL: &str = include_str!("shaders.wgsl");
const SMOOTHING: f32 = 0.6; // Figma "smoothing" used by every element in Apple's kit
const CORNER_N: f32 = 2.0 + 0.95 * SMOOTHING + 0.6 * SMOOTHING * SMOOTHING; // 2.79
const CORNER_EXTENT_MUL: f32 = 1.0 + 0.42 * SMOOTHING + 0.18 * SMOOTHING * SMOOTHING; // 1.317

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    res: [f32; 4],
    panel_c: [f32; 4],
    params: [f32; 4], // depth px, profile n, refraction, dispersion
    tone: [f32; 4],   // frost px, lift, white-mix, luminance-mix
    tint: [f32; 4],   // rgb, amount
    light: [f32; 4],  // angle rad, intensity, splay, shadow
    corner: [f32; 4], // panel extent px, exponent n, lens extent px, unused
    lens_c: [f32; 4],
    misc: [f32; 4], // time, saturation, rim scale, unused
}

/// Material presets, in points / fractions (kit values, reference §5-6).
#[derive(Clone, Copy)]
struct Material {
    profile_n: f32,
    depth_pt: f32,
    refraction: f32,
    dispersion: f32,
    frost_pt: f32,
    lift: f32,
    white: f32,
    lum_mix: f32,
    tint_amount: f32,
}

const CLEAR: Material = Material {
    profile_n: 2.0,
    depth_pt: 26.0,
    refraction: 0.85,
    dispersion: 0.25,
    frost_pt: 1.2,
    lift: 0.063,
    white: 0.0,
    lum_mix: 0.04,
    tint_amount: 0.0,
};
const REGULAR: Material = Material {
    profile_n: 4.0,
    depth_pt: 22.0,
    refraction: 0.65,
    dispersion: 0.18,
    frost_pt: 4.5,
    lift: 0.0,
    white: 0.22,
    lum_mix: 0.30,
    tint_amount: 0.0,
};
const TINTED: Material = Material {
    profile_n: 4.0,
    depth_pt: 22.0,
    refraction: 0.65,
    dispersion: 0.18,
    frost_pt: 6.0,
    lift: 0.0,
    white: 0.14,
    lum_mix: 0.22,
    tint_amount: 0.38,
};

impl Material {
    fn lerp_towards(&mut self, target: &Material, k: f32) {
        let f = |a: &mut f32, b: f32| *a += (b - *a) * k;
        f(&mut self.profile_n, target.profile_n);
        f(&mut self.depth_pt, target.depth_pt);
        f(&mut self.refraction, target.refraction);
        f(&mut self.dispersion, target.dispersion);
        f(&mut self.frost_pt, target.frost_pt);
        f(&mut self.lift, target.lift);
        f(&mut self.white, target.white);
        f(&mut self.lum_mix, target.lum_mix);
        f(&mut self.tint_amount, target.tint_amount);
    }
}

struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    backdrop_pipe: wgpu::RenderPipeline,
    glass_pipe: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    _pl_layout: wgpu::PipelineLayout,
    backdrop_bg: wgpu::BindGroup,
    glass_bg: wgpu::BindGroup,
    sampler: wgpu::Sampler,
    uniforms: wgpu::Buffer,
    content: wgpu::Texture,
}

struct App {
    gpu: Option<Gpu>,
    material: Material,
    target: Material,
    preset_name: &'static str,
    cursor: [f32; 2], // physical px; the light follows it
    light_angle: f32, // manual offset added by the L key
    paused: bool,
    time: f32,
    last: Instant,
    frames: u32,
    fps_clock: Instant,
    size: (u32, u32),
    scale: f32,
    region_size: (u32, u32),
    win_pos: (i32, i32),
    last_pos: (i32, i32),
    captured_pos: (i32, i32),
    pos_changed_at: Option<Instant>,
    cap_origin: (i32, i32),
    captured: bool,
    last_cap_attempt: Option<Instant>,
    start: Instant,
}

type Pipes = (
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
    wgpu::BindGroupLayout,
    wgpu::PipelineLayout,
);

fn make_pipelines(device: &wgpu::Device, format: wgpu::TextureFormat) -> Pipes {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("liquid glass"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    // One explicit layout shared by both passes (auto layouts differ: backdrop_fs
    // does not sample binding 1/2, so wgpu would derive a 1-binding layout).
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("glass bg layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("glass pipeline layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let backdrop = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("backdrop"),
        layout: Some(&pl_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("backdrop_fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    });
    let glass_d = wgpu::RenderPipelineDescriptor {
        label: Some("glass"),
        layout: Some(&pl_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("glass_fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: None,
    };
    (
        backdrop,
        device.create_render_pipeline(&glass_d),
        bgl,
        pl_layout,
    )
}

fn dummy_texture(device: &wgpu::Device) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("dummy"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&Default::default())
}

fn make_bind_groups(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    uniforms: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    content_view: &wgpu::TextureView,
    dummy_view: &wgpu::TextureView,
) -> (wgpu::BindGroup, wgpu::BindGroup) {
    fn entries<'a>(
        uniforms: &'a wgpu::Buffer,
        sampler: &'a wgpu::Sampler,
        view: &'a wgpu::TextureView,
    ) -> Vec<wgpu::BindGroupEntry<'a>> {
        vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(view),
            },
        ]
    }
    let backdrop_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("backdrop bg"),
        layout: bgl,
        entries: &entries(uniforms, sampler, dummy_view),
    });
    let glass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glass bg"),
        layout: bgl,
        entries: &entries(uniforms, sampler, content_view),
    });
    (backdrop_bg, glass_bg)
}

fn content_texture(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("backdrop content"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn build_uniforms(app: &App, w: u32, h: u32, scale: f32) -> Uniforms {
    let (w, h) = (w as f32, h as f32);
    let m = &app.material;
    // The glass shape IS the window: half-extents reach the surface edges.
    let panel_half = [w * 0.5, h * 0.5];
    let panel_extent = 64.0 * CORNER_EXTENT_MUL * scale;
    // Light direction points from window centre toward the cursor (+ L offset).
    let light_ang = (app.cursor[0] - w * 0.5).atan2(-(app.cursor[1] - h * 0.5)) + app.light_angle;
    Uniforms {
        res: [w, h, 1.0 / w, 1.0 / h],
        panel_c: [w * 0.5, h * 0.5, panel_half[0], panel_half[1]],
        params: [m.depth_pt * scale, m.profile_n, m.refraction, m.dispersion],
        tone: [m.frost_pt * scale, m.lift, m.white, m.lum_mix],
        tint: [0.22, 0.42, 1.0, m.tint_amount],
        light: [light_ang, 1.0, 0.20, 1.0],
        corner: [panel_extent, CORNER_N, 0.0, 0.0],
        // lens_c repurposed: xy = window screen pos, zw = capture origin (screen px)
        lens_c: [
            app.win_pos.0 as f32,
            app.win_pos.1 as f32,
            app.cap_origin.0 as f32,
            app.cap_origin.1 as f32,
        ],
        misc: [app.time, 1.06, 1.0, app.captured as u32 as f32],
    }
}

fn draw_frame(
    encoder: &mut wgpu::CommandEncoder,
    backdrop_pipe: &wgpu::RenderPipeline,
    glass_pipe: &wgpu::RenderPipeline,
    backdrop_bg: &wgpu::BindGroup,
    glass_bg: &wgpu::BindGroup,
    content_view: &wgpu::TextureView,
    target_view: &wgpu::TextureView,
    captured: bool,
) {
    if !captured {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("backdrop"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: content_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(backdrop_pipe);
        pass.set_bind_group(0, backdrop_bg, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
    }

    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("glass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(glass_pipe);
    pass.set_bind_group(0, glass_bg, &[]);
    pass.draw(0..3, 0..1);
}

impl App {
    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f32().clamp(0.0, 0.1);
        self.last = now;
        if !self.paused {
            self.time += dt;
        }
        // material morph: frame-rate independent exponential
        self.material
            .lerp_towards(&self.target, 1.0 - (-dt * 10.0).exp());

        // Self-heal the Win32 region: DWM resizes this window several times during
        // creation, sometimes without a matching Resized event reaching us.
        if let Some(gpu) = &self.gpu {
            let sz = gpu.window.inner_size();
            if (sz.width, sz.height) != self.region_size {
                self.region_size = (sz.width, sz.height);
                apply_squircle_region(
                    &gpu.window,
                    sz.width,
                    sz.height,
                    64.0 * CORNER_EXTENT_MUL * self.scale,
                );
            }
        }
        // Poll the window's screen position; once it has settled for 200ms at a
        // position we haven't captured yet, grab the real screen behind it.
        if let Some(gpu) = &self.gpu {
            if let Ok(pos) = gpu.window.outer_position() {
                let p = (pos.x, pos.y);
                if p != self.last_pos {
                    self.last_pos = p;
                    self.pos_changed_at = Some(now);
                }
                self.win_pos = p;
            }
        }
        let settled = self
            .pos_changed_at
            .map(|t| now.duration_since(t).as_millis() > 200)
            .unwrap_or(true);
        // Hide+BitBlt+Show inside one frame handler doesn't composite a visible
        // flicker, so throttled retries beat settle-only (startup resize flapping
        // keeps resetting the settle timer on this machine).
        let retry_due = self
            .last_cap_attempt
            .map(|t| now.duration_since(t).as_millis() > 300)
            .unwrap_or(true);
        let aged = now.duration_since(self.start).as_millis() > 800;
        if aged && (!self.captured || self.captured_pos != self.win_pos) && (settled || retry_due) {
            self.last_cap_attempt = Some(now);
            if let Some(gpu) = &mut self.gpu {
                let rect = capture_rect(self.win_pos, self.size, 96);
                if let Some((mut bgra, cw, ch)) = capture_screen(&gpu.window, rect) {
                    if gpu.config.format != wgpu::TextureFormat::Bgra8UnormSrgb {
                        for px in bgra.chunks_exact_mut(4) {
                            px.swap(0, 2);
                        }
                    }
                    let rgba = bgra;
                    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("screen capture"),
                        size: wgpu::Extent3d {
                            width: cw,
                            height: ch,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: gpu.config.format,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    });
                    gpu.queue.write_texture(
                        tex.as_image_copy(),
                        &rgba,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(cw * 4),
                            rows_per_image: Some(ch),
                        },
                        tex.size(),
                    );
                    gpu.content = tex;
                    let cv = gpu.content.create_view(&Default::default());
                    let dummy = dummy_texture(&gpu.device);
                    let sampler = gpu.sampler.clone();
                    let (_, gbg) = make_bind_groups(
                        &gpu.device,
                        &gpu.bgl.clone(),
                        &gpu.uniforms,
                        &sampler,
                        &cv,
                        &dummy,
                    );
                    gpu.glass_bg = gbg;
                    self.cap_origin = (rect.0, rect.1);
                    self.captured_pos = self.win_pos;
                    self.captured = true;
                }
            }
        }

        let u = build_uniforms(self, self.size.0, self.size.1, self.scale);
        let captured = self.captured;
        let Some(gpu) = &mut self.gpu else { return };
        let frame = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                gpu.window.request_redraw();
                return;
            }
            _ => return,
        };
        gpu.queue
            .write_buffer(&gpu.uniforms, 0, bytemuck::bytes_of(&u));
        let target = frame.texture.create_view(&Default::default());
        let content_view = gpu.content.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        draw_frame(
            &mut encoder,
            &gpu.backdrop_pipe,
            &gpu.glass_pipe,
            &gpu.backdrop_bg,
            &gpu.glass_bg,
            &content_view,
            &target,
            captured,
        );
        gpu.queue.submit([encoder.finish()]);
        gpu.window.pre_present_notify();
        gpu.queue.present(frame);

        self.frames += 1;
        let elapsed = self.fps_clock.elapsed().as_secs_f32();
        if elapsed > 0.5 {
            gpu.window.set_title(&format!(
                "jot — Liquid Glass ({}) · {:.0} fps · 1/2/3 material · L light · Space pause",
                self.preset_name,
                self.frames as f32 / elapsed
            ));
            self.frames = 0;
            self.fps_clock = Instant::now();
        }
        gpu.window.request_redraw();
    }

    fn key(&mut self, key: &Key) {
        match key.as_ref() {
            Key::Character("1") => {
                self.target = CLEAR;
                self.preset_name = "Clear";
            }
            Key::Character("2") => {
                self.target = REGULAR;
                self.preset_name = "Regular";
            }
            Key::Character("3") => {
                self.target = TINTED;
                self.preset_name = "Tinted";
            }
            Key::Character("l") => self.light_angle += std::f32::consts::FRAC_PI_4,
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            _ => {}
        }
    }
}

/// Capture the screen pixels that lie under the (expanded) window rect.
/// The window is hidden for the BitBlt so it doesn't capture itself; callers
/// only do this once the window has settled after a move, so no flicker shows.
#[cfg(windows)]
fn capture_screen(window: &Window, rect: (i32, i32, u32, u32)) -> Option<(Vec<u8>, u32, u32)> {
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::UI::WindowsAndMessaging::ShowWindow;
    use winit::raw_window_handle::HasWindowHandle;
    let (x, y, w, h) = rect;
    if w == 0 || h == 0 {
        return None;
    }
    let handle = window.window_handle().ok()?;
    let winit::raw_window_handle::RawWindowHandle::Win32(win32) = handle.as_raw() else {
        return None;
    };
    let hwnd = win32.hwnd.get() as windows_sys::Win32::Foundation::HWND;
    unsafe {
        ShowWindow(hwnd, 0); // SW_HIDE
                             // DWM drops the hidden window from the composition asynchronously;
                             // without this delay BitBlt captures our own (stale/blank) surface.
        std::thread::sleep(std::time::Duration::from_millis(120));
        let screen_dc = GetDC(0);
        let mem_dc = CreateCompatibleDC(screen_dc);
        let bmp = CreateCompatibleBitmap(screen_dc, w as i32, h as i32);
        let old = SelectObject(mem_dc, bmp as HGDIOBJ);
        let ok = BitBlt(mem_dc, 0, 0, w as i32, h as i32, screen_dc, x, y, SRCCOPY);
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        let mut info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w as i32,
                biHeight: -(h as i32),
                biPlanes: 1,
                biBitCount: 32,
                biCompression: 0,
                biSizeImage: 0,
                biXPelsPerMeter: 0,
                biYPelsPerMeter: 0,
                biClrUsed: 0,
                biClrImportant: 0,
            },
            bmiColors: [RGBQUAD {
                rgbBlue: 0,
                rgbGreen: 0,
                rgbRed: 0,
                rgbReserved: 0,
            }],
        };
        let lines = GetDIBits(
            screen_dc,
            bmp,
            0,
            h,
            bgra.as_mut_ptr() as *mut _,
            &mut info,
            0,
        );
        SelectObject(mem_dc, old);
        DeleteObject(bmp as HGDIOBJ);
        DeleteDC(mem_dc);
        ReleaseDC(0, screen_dc);
        ShowWindow(hwnd, 5); // SW_SHOW
        if ok == 0 || lines == 0 {
            return None;
        }
        // DIB bits are BGRA; caller swaps to the target texture format if needed.
        Some((bgra, w, h))
    }
}

/// Screen rect to capture: window rect expanded by `margin`, clamped to the virtual screen.
#[cfg(windows)]
fn capture_rect(pos: (i32, i32), size: (u32, u32), margin: i32) -> (i32, i32, u32, u32) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
    };
    unsafe {
        let (vx, vy) = (
            GetSystemMetrics(SM_XVIRTUALSCREEN),
            GetSystemMetrics(SM_YVIRTUALSCREEN),
        );
        let (vw, vh) = (
            GetSystemMetrics(SM_CXVIRTUALSCREEN),
            GetSystemMetrics(SM_CYVIRTUALSCREEN),
        );
        let x0 = (pos.0 - margin).max(vx);
        let y0 = (pos.1 - margin).max(vy);
        let x1 = (pos.0 + size.0 as i32 + margin).min(vx + vw);
        let y1 = (pos.1 + size.1 as i32 + margin).min(vy + vh);
        (x0, y0, (x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32)
    }
}

#[cfg(not(windows))]
fn capture_screen(_window: &Window, _rect: (i32, i32, u32, u32)) -> Option<(Vec<u8>, u32, u32)> {
    None
}
#[cfg(not(windows))]
fn capture_rect(pos: (i32, i32), size: (u32, u32), _margin: i32) -> (i32, i32, u32, u32) {
    (pos.0, pos.1, size.0, size.1)
}

/// Clip the OS window to the squircle silhouette with a Win32 polygon region
/// sampled along the superellipse corners (same extent/exponent as the shader).
#[cfg(windows)]
fn apply_squircle_region(window: &Window, w: u32, h: u32, extent: f32) {
    use winit::raw_window_handle::HasWindowHandle;
    let Ok(handle) = window.window_handle() else {
        return;
    };
    let winit::raw_window_handle::RawWindowHandle::Win32(win32) = handle.as_raw() else {
        return;
    };
    let hwnd = win32.hwnd.get() as windows_sys::Win32::Foundation::HWND;
    let (w, h) = (w as f32, h as f32);
    let e = extent.min(w.min(h) * 0.49);
    let n = CORNER_N;
    let mut pts: Vec<windows_sys::Win32::Foundation::POINT> = Vec::with_capacity(128);
    let mut push = |x: f32, y: f32| {
        pts.push(windows_sys::Win32::Foundation::POINT {
            x: x.round() as i32,
            y: y.round() as i32,
        })
    };
    // Clockwise perimeter walk (y down): top edge, then TR/BR/BL/TL superellipse
    // arcs (centre, quadrant signs, theta direction) joined by straight edges.
    push(e, 0.0);
    push(w - e, 0.0);
    let corners: [((f32, f32), f32, f32, bool); 4] = [
        ((w - e, e), 1.0, -1.0, false),
        ((w - e, h - e), 1.0, 1.0, true),
        ((e, h - e), -1.0, 1.0, false),
        ((e, e), -1.0, -1.0, true),
    ];
    for (i, &((cx, cy), sx, sy, forward)) in corners.iter().enumerate() {
        for s in 0..=128 {
            let t = s as f32 / 128.0;
            let a = if forward { t } else { 1.0 - t } * std::f32::consts::FRAC_PI_2;
            push(
                cx + sx * e * a.cos().abs().powf(2.0 / n),
                cy + sy * e * a.sin().abs().powf(2.0 / n),
            );
        }
        match i {
            0 => push(w, h - e),
            1 => push(e, h),
            2 => push(0.0, e),
            _ => {}
        }
    }
    use windows_sys::Win32::Graphics::Gdi::{CreatePolygonRgn, SetWindowRgn, WINDING};
    unsafe {
        let rgn = CreatePolygonRgn(pts.as_ptr(), pts.len() as i32, WINDING);
        if rgn != 0 {
            SetWindowRgn(hwnd, rgn, 1);
        }
    }
}

#[cfg(not(windows))]
fn apply_squircle_region(_window: &Window, _w: u32, _h: u32, _extent: f32) {}

fn init_gpu(window: Arc<Window>) -> Gpu {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    // Intel UHD 630: Vulkan crashes in request_device here. DX12 surface alpha is
    // Opaque-only on this driver, so the squircle window shape is applied as a
    // Win32 region instead (see apply_squircle_region).
    #[cfg(windows)]
    {
        desc.backends = wgpu::Backends::DX12;
    }
    let instance = wgpu::Instance::new(desc);
    let surface = instance.create_surface(window.clone()).expect("surface");
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        ..Default::default()
    }))
    .expect("GPU adapter");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("GPU device");
    let size = window.inner_size();
    let mut config = surface
        .get_default_config(&adapter, size.width.max(1), size.height.max(1))
        .expect("surface config");
    config.format = config.format.add_srgb_suffix();
    config.present_mode = wgpu::PresentMode::AutoVsync;
    config.alpha_mode = wgpu::CompositeAlphaMode::Auto;
    surface.configure(&device, &config);

    let (backdrop_pipe, glass_pipe, bgl, pl_layout) = make_pipelines(&device, config.format);
    let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let content = content_texture(&device, config.width, config.height, config.format);
    let content_view = content.create_view(&Default::default());
    let dummy = dummy_texture(&device);
    let (backdrop_bg, glass_bg) =
        make_bind_groups(&device, &bgl, &uniforms, &sampler, &content_view, &dummy);
    Gpu {
        window,
        surface,
        device,
        queue,
        config,
        backdrop_pipe,
        glass_pipe,
        bgl,
        _pl_layout: pl_layout,
        backdrop_bg,
        glass_bg,
        sampler,
        uniforms,
        content,
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("jot — Liquid Glass")
            .with_inner_size(LogicalSize::new(820.0, 560.0))
            .with_transparent(true)
            .with_decorations(false);
        let window = Arc::new(event_loop.create_window(attrs).expect("window"));
        let size = window.inner_size();
        self.size = (size.width.max(1), size.height.max(1));
        self.scale = window.scale_factor() as f32;
        self.cursor = [size.width as f32 * 0.5, size.height as f32 * 0.62];
        apply_squircle_region(
            &window,
            size.width,
            size.height,
            64.0 * CORNER_EXTENT_MUL * self.scale,
        );
        self.gpu = Some(init_gpu(window.clone()));
        self.last = Instant::now();
        window.request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if matches!(event.logical_key.as_ref(), Key::Named(NamedKey::Escape)) {
                    event_loop.exit();
                    return;
                }
                self.key(&event.logical_key);
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = [position.x as f32, position.y as f32];
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: winit::event::MouseButton::Left,
                ..
            } => {
                // undecorated window: drag by its glass body
                if let Some(gpu) = &self.gpu {
                    let _ = gpu.window.drag_window();
                }
            }
            WindowEvent::Resized(size) => {
                self.captured = false;
                self.size = (size.width.max(1), size.height.max(1));
                if let Some(gpu) = &mut self.gpu {
                    self.scale = gpu.window.scale_factor() as f32;
                    gpu.config.width = size.width.max(1);
                    gpu.config.height = size.height.max(1);
                    gpu.surface.configure(&gpu.device, &gpu.config);
                    apply_squircle_region(
                        &gpu.window,
                        size.width,
                        size.height,
                        64.0 * CORNER_EXTENT_MUL * self.scale,
                    );
                    gpu.content = content_texture(
                        &gpu.device,
                        gpu.config.width,
                        gpu.config.height,
                        gpu.config.format,
                    );
                    // rebuild glass bind group against the new content view
                    let dummy = dummy_texture(&gpu.device);
                    let cv = gpu.content.create_view(&Default::default());
                    let (bg, gbg) = make_bind_groups(
                        &gpu.device,
                        &gpu.bgl,
                        &gpu.uniforms,
                        &gpu.sampler.clone(),
                        &cv,
                        &dummy,
                    );
                    gpu.backdrop_bg = bg;
                    gpu.glass_bg = gbg;
                }
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
                return;
            }
            _ => return,
        }
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

/// Headless render to a PPM so the glass can be verified without a display.
fn screenshot(path: &str) {
    let (w, h, scale) = (900u32, 640u32, 1.25f32);
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    desc.backends = wgpu::Backends::DX12; // headless: avoid the Intel Vulkan device-creation crash on this iGPU
    let instance = wgpu::Instance::new(desc);
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("adapter");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("device");
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let (backdrop_pipe, glass_pipe, bgl, _pl) = make_pipelines(&device, format);
    let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let content = content_texture(&device, w, h, format);
    let content_view = content.create_view(&Default::default());
    let dummy = dummy_texture(&device);
    let (backdrop_bg, glass_bg) =
        make_bind_groups(&device, &bgl, &uniforms, &sampler, &content_view, &dummy);
    let out = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("out"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out.create_view(&Default::default());

    let app = App {
        gpu: None,
        material: CLEAR,
        target: CLEAR,
        preset_name: "Clear",
        cursor: [w as f32 * 0.62, h as f32 * 0.45],
        light_angle: -0.6,
        paused: false,
        time: 1.25,
        last: Instant::now(),
        frames: 0,
        fps_clock: Instant::now(),
        size: (w, h),
        region_size: (0, 0),
        win_pos: (0, 0),
        last_pos: (0, 0),
        captured_pos: (0, 0),
        pos_changed_at: None,
        cap_origin: (0, 0),
        captured: false,
        last_cap_attempt: None,
        start: Instant::now(),
        scale,
    };
    let u = build_uniforms(&app, w, h, scale);
    queue.write_buffer(&uniforms, 0, bytemuck::bytes_of(&u));
    let mut encoder = device.create_command_encoder(&Default::default());
    draw_frame(
        &mut encoder,
        &backdrop_pipe,
        &glass_pipe,
        &backdrop_bg,
        &glass_bg,
        &content_view,
        &out_view,
        false,
    );

    let row_bytes = (w * 4) as usize;
    let aligned = row_bytes.div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (aligned * h as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        out.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(aligned as u32),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    for _ in 0..200 {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_millis(50)),
        });
        if rx.try_recv().is_ok() {
            break;
        }
    }
    let data = slice.get_mapped_range().expect("buffer mapped");
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h as usize {
        let row = &data[y * aligned..y * aligned + row_bytes];
        for px in row.chunks_exact(4) {
            // premultiplied output: composite over magenta so transparency is visible
            let a = px[3] as u32;
            let inv = 255 - a;
            ppm.push(((px[0] as u32 * 255 + inv * 255) / 255) as u8);
            ppm.push(((px[1] as u32 * 255) / 255) as u8);
            ppm.push(((px[2] as u32 * 255 + inv * 255) / 255) as u8);
        }
    }
    std::fs::write(path, ppm).expect("write ppm");
    println!("wrote {path} ({w}x{h})");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--shot") {
        let path = args.get(i + 1).map(String::as_str).unwrap_or("shot.ppm");
        screenshot(path);
        return;
    }
    println!("jot — Liquid Glass window. Drag to move. Keys: 1 Clear · 2 Regular · 3 Tinted · L light · Space pause · Esc quit. The light follows your cursor.");
    let mut app = App {
        gpu: None,
        material: CLEAR,
        target: CLEAR,
        preset_name: "Clear",
        cursor: [410.0, 340.0],
        light_angle: -0.6,
        paused: false,
        time: 0.0,
        last: Instant::now(),
        frames: 0,
        fps_clock: Instant::now(),
        size: (820, 560),
        region_size: (0, 0),
        win_pos: (0, 0),
        last_pos: (0, 0),
        captured_pos: (0, 0),
        pos_changed_at: None,
        cap_origin: (0, 0),
        captured: false,
        last_cap_attempt: None,
        start: Instant::now(),
        scale: 1.0,
    };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("run");
}
