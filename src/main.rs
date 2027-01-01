//! jot — a small window whose centrepiece is an Apple-style Liquid Glass pane
//! with G2 (superellipse / squircle) corners.
//!
//! Optics ported from `al1h3n/liquid-rust` (wgpu, calibrated against Apple's
//! iOS 26/27 Figma kit): Snell refraction through a squircle bevel (eta = 1.5),
//! per-channel dispersion, directional rim light, kit tone fills. See
//! `src/shaders.wgsl` for the maths and the optimisations (2 passes/frame,
//! dispersion only in the bevel, no blur pyramid).
//!
//! Keys: `1` Clear · `2` Regular · `3` Tinted · `L` rotate light · `Space` pause
//! backdrop motion · `Esc` quit. Move the mouse: the small lens follows and
//! bends the backdrop (and the pane's rim) as it passes.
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
    cursor: [f32; 2], // physical px
    lens: [f32; 2],   // physical px, smoothed
    lens_init: bool,
    light_angle: f32,
    paused: bool,
    time: f32,
    last: Instant,
    frames: u32,
    fps_clock: Instant,
    size: (u32, u32),
    scale: f32,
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
    let panel_half = [
        (w * 0.5 - 30.0 * scale).max(1.0),
        (h * 0.5 - 30.0 * scale).max(1.0),
    ];
    let lens_half = [110.0 * scale, 40.0 * scale];
    let panel_extent = 36.0 * CORNER_EXTENT_MUL * scale;
    let lens_extent = (30.0 * CORNER_EXTENT_MUL * scale).min(lens_half[1] * 0.95);
    Uniforms {
        res: [w, h, 1.0 / w, 1.0 / h],
        panel_c: [w * 0.5, h * 0.5, panel_half[0], panel_half[1]],
        params: [m.depth_pt * scale, m.profile_n, m.refraction, m.dispersion],
        tone: [m.frost_pt * scale, m.lift, m.white, m.lum_mix],
        tint: [0.22, 0.42, 1.0, m.tint_amount],
        light: [app.light_angle, 1.0, 0.20, 1.0],
        corner: [panel_extent, CORNER_N, lens_extent, 0.0],
        lens_c: [app.lens[0], app.lens[1], lens_half[0], lens_half[1]],
        misc: [app.time, 1.06, 1.0, 0.0],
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
) {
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
        // material morph + lens smoothing: frame-rate independent exponentials
        self.material
            .lerp_towards(&self.target, 1.0 - (-dt * 10.0).exp());
        if !self.lens_init {
            self.lens = self.cursor;
            self.lens_init = true;
        }
        let k = 1.0 - (-dt * 16.0).exp();
        self.lens[0] += (self.cursor[0] - self.lens[0]) * k;
        self.lens[1] += (self.cursor[1] - self.lens[1]) * k;

        let u = build_uniforms(self, self.size.0, self.size.1, self.scale);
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

fn init_gpu(window: Arc<Window>) -> Gpu {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    // Intel UHD 630 + Vulkan crashes in request_device on this machine; DX12 is stable.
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
            .with_inner_size(LogicalSize::new(820.0, 560.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("window"));
        let size = window.inner_size();
        self.size = (size.width.max(1), size.height.max(1));
        self.scale = window.scale_factor() as f32;
        self.cursor = [size.width as f32 * 0.5, size.height as f32 * 0.62];
        self.lens = self.cursor;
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
            WindowEvent::Resized(size) => {
                self.size = (size.width.max(1), size.height.max(1));
                if let Some(gpu) = &mut self.gpu {
                    self.scale = gpu.window.scale_factor() as f32;
                    gpu.config.width = size.width.max(1);
                    gpu.config.height = size.height.max(1);
                    gpu.surface.configure(&gpu.device, &gpu.config);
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
        lens: [w as f32 * 0.62, h as f32 * 0.45],
        lens_init: true,
        light_angle: -0.6,
        paused: false,
        time: 1.25,
        last: Instant::now(),
        frames: 0,
        fps_clock: Instant::now(),
        size: (w, h),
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
            ppm.extend_from_slice(&px[..3]);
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
    println!("jot — Liquid Glass. Keys: 1 Clear · 2 Regular · 3 Tinted · L light · Space pause · Esc quit. Move the mouse to move the lens.");
    let mut app = App {
        gpu: None,
        material: CLEAR,
        target: CLEAR,
        preset_name: "Clear",
        cursor: [410.0, 340.0],
        lens: [410.0, 340.0],
        lens_init: false,
        light_angle: -0.6,
        paused: false,
        time: 0.0,
        last: Instant::now(),
        frames: 0,
        fps_clock: Instant::now(),
        size: (820, 560),
        scale: 1.0,
    };
    EventLoop::new()
        .expect("event loop")
        .run_app(&mut app)
        .expect("run");
}
