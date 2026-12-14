//! Legacy module, code should be either removed or moved to different modules

use miniquad::*;

pub use miniquad::{FilterMode, TextureId as MiniquadTexture, UniformDesc};

use crate::{color::Color, logging::warn, telemetry, texture::Texture2D, tobytes::ToBytes, Error};

use std::collections::BTreeMap;

pub(crate) use crate::models::Vertex;
mod textured_quad;
pub use textured_quad::{quad_vertices, QuadStreams, TexturedQuad};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DrawMode {
    Triangles,
    Lines,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlPipeline(usize);

struct DrawCall {
    vertices_count: usize,
    indices_count: usize,
    vertices_start: usize,
    indices_start: usize,

    clip: Option<(i32, i32, i32, i32)>,
    viewport: Option<(i32, i32, i32, i32)>,
    texture: Option<miniquad::TextureId>,

    model: glam::Mat4,

    draw_mode: DrawMode,
    pipeline: GlPipeline,
    uniforms: Option<Vec<u8>>,
    render_pass: Option<RenderPass>,
    capture: bool,
    standard_quads: bool,
}

struct MagicSnapshotter {
    pipeline: Pipeline,
    bindings: Bindings,
    pass: Option<RenderPass>,

    screen_texture: Option<miniquad::TextureId>,
}

mod snapshotter_shader {
    use miniquad::{ShaderMeta, UniformBlockLayout};

    pub const VERTEX: &str = r#"#version 100
    attribute vec2 position;
    attribute vec2 texcoord;

    varying lowp vec2 uv;

    void main() {
        gl_Position = vec4(position, 0, 1);
        uv = texcoord;
    }"#;

    pub const FRAGMENT: &str = r#"#version 100
    varying lowp vec2 uv;

    uniform sampler2D Texture;

    void main() {
        gl_FragColor = texture2D(Texture, uv);
    }"#;

    pub const METAL: &str = r#"#include <metal_stdlib>
    using namespace metal;

    struct Vertex
    {
        float2 position    [[attribute(0)]];
        float2 texcoord    [[attribute(1)]];
    };

    struct RasterizerData
    {
        float4 position [[position]];
        float2 uv [[user(locn1)]];
    };

    vertex RasterizerData vertexShader(Vertex v [[stage_in]])
    {
        RasterizerData out;

        out.position = float4(v.position, 0, 1);
        out.uv = v.texcoord;

        return out;
    }

    fragment float4 fragmentShader(RasterizerData in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler texSmplr [[sampler(0)]])
    {
        return tex.sample(texSmplr, in.uv);
    }"#;

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec!["Texture".to_string()],
            uniforms: UniformBlockLayout { uniforms: vec![] },
        }
    }
}

impl MagicSnapshotter {
    fn new(ctx: &mut dyn RenderingBackend) -> MagicSnapshotter {
        let shader = ctx
            .new_shader(
                match ctx.info().backend {
                    Backend::Metal => ShaderSource::Msl {
                        program: snapshotter_shader::METAL,
                    },
                    _ => ShaderSource::Glsl {
                        vertex: snapshotter_shader::VERTEX,
                        fragment: snapshotter_shader::FRAGMENT,
                    },
                },
                snapshotter_shader::meta(),
            )
            .unwrap_or_else(|e| panic!("Failed to load shader: {e}"));

        let pipeline = ctx.new_pipeline(
            &[BufferLayout::default()],
            &[
                VertexAttribute::new("position", VertexFormat::Float2),
                VertexAttribute::new("texcoord", VertexFormat::Float2),
            ],
            shader,
            PipelineParams::default(),
        );

        #[rustfmt::skip]
        let vertices: [f32; 16] = [
             -1.0, -1.0, 0., 0.,
             1.0, -1.0, 1., 0. ,
             1.0,  1.0, 1., 1. ,
            -1.0,  1.0, 0., 1. ,
        ];
        let vertex_buffer = ctx.new_buffer(
            BufferType::VertexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&vertices),
        );

        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let index_buffer = ctx.new_buffer(
            BufferType::IndexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&indices),
        );

        let bindings = Bindings {
            vertex_buffers: vec![vertex_buffer],
            index_buffer,
            images: vec![],
        };

        MagicSnapshotter {
            pipeline,
            bindings,
            pass: None,
            screen_texture: None,
        }
    }

    fn snapshot(&mut self, ctx: &mut dyn RenderingBackend, camera_render_pass: Option<RenderPass>) {
        let source = camera_render_pass.map(|pass| {
            ctx.render_pass_resolve_texture(pass)
                .unwrap_or_else(|| ctx.render_pass_texture(pass))
        });
        let (width, height, format) = source
            .map(|texture| {
                let p = ctx.texture_params(texture);
                (p.width, p.height, p.format)
            })
            .unwrap_or_else(|| {
                let (w, h) = miniquad::window::screen_size();
                (w as u32, h as u32, miniquad::TextureFormat::RGBA8)
            });
        if self
            .screen_texture
            .map(|texture| {
                let p = ctx.texture_params(texture);
                (p.width, p.height, p.format) != (width, height, format)
            })
            .unwrap_or(true)
        {
            if let Some(pass) = self.pass.take() {
                ctx.delete_render_pass(pass);
            }
            if let Some(texture) = self.screen_texture.take() {
                ctx.delete_texture(texture);
            }
            self.screen_texture = Some(ctx.new_render_texture(TextureParams {
                width,
                height,
                format,
                ..Default::default()
            }));
        }
        if let Some(texture) = source {
            if self.pass.is_none() {
                self.pass = Some(ctx.new_render_pass(self.screen_texture.unwrap(), None));
            }
            if self.bindings.images.len() == 0 {
                self.bindings.images.push(texture);
            } else {
                self.bindings.images[0] = texture;
            }
            ctx.begin_pass(
                Some(self.pass.unwrap()),
                PassAction::clear_color(1.0, 0.0, 1.0, 1.),
            );
            ctx.apply_pipeline(&self.pipeline);
            ctx.apply_bindings(&self.bindings);
            ctx.draw(0, 6, 1);
            ctx.end_render_pass();
        } else {
            let texture = self.screen_texture.unwrap();
            Texture2D::unmanaged(texture).grab_screen();
        }
    }
}

struct GlState {
    texture: Option<miniquad::TextureId>,
    draw_mode: DrawMode,
    clip: Option<(i32, i32, i32, i32)>,
    viewport: Option<(i32, i32, i32, i32)>,
    model_stack: Vec<glam::Mat4>,
    pipeline: Option<GlPipeline>,
    depth_test_enable: bool,

    break_batching: bool,
    snapshotter: MagicSnapshotter,

    render_pass: Option<RenderPass>,
    capture: bool,
}

impl GlState {
    fn model(&self) -> glam::Mat4 {
        *self.model_stack.last().unwrap()
    }
}

#[derive(Clone, Debug)]
struct Uniform {
    name: String,
    uniform_type: UniformType,
    byte_offset: usize,
    byte_size: usize,
}

#[derive(Clone)]
struct PipelineExt {
    pipeline: miniquad::Pipeline,
    shader: miniquad::ShaderId,
    wants_screen_texture: bool,
    builtin: bool,
    image_slots: usize,
    uniforms: Vec<Uniform>,
    uniforms_data: Vec<u8>,
    textures: Vec<String>,
    textures_data: BTreeMap<String, Texture2D>,
}

impl PipelineExt {
    fn set_uniform<T>(&mut self, name: &str, uniform: T) {
        let uniform_meta = self.uniforms.iter().find(
            |Uniform {
                 name: uniform_name, ..
             }| uniform_name == name,
        );
        if uniform_meta.is_none() {
            warn!("Trying to set non-existing uniform: {}", name);
            return;
        }
        let uniform_meta = uniform_meta.unwrap();
        let uniform_format = uniform_meta.uniform_type;
        let uniform_byte_size = uniform_format.size();
        let uniform_byte_offset = uniform_meta.byte_offset;

        if size_of::<T>() != uniform_byte_size {
            warn!(
                "Trying to set uniform {} sized {} bytes value of {} bytes",
                name,
                uniform_byte_size,
                size_of::<T>()
            );
            return;
        }
        if uniform_byte_size != uniform_meta.byte_size {
            warn!("set_uniform do not support uniform arrays");
            return;
        }
        macro_rules! transmute_uniform {
            ($uniform_size:expr, $byte_offset:expr, $n:expr) => {
                if $uniform_size == $n {
                    let data: [u8; $n] = unsafe { std::mem::transmute_copy(&uniform) };

                    for i in 0..$uniform_size {
                        self.uniforms_data[$byte_offset + i] = data[i];
                    }
                }
            };
        }
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 4);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 8);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 12);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 16);
        transmute_uniform!(uniform_byte_size, uniform_byte_offset, 64);
    }

    fn set_uniform_array<T: ToBytes>(&mut self, name: &str, uniform: &[T]) {
        let uniform_meta = self.uniforms.iter().find(
            |Uniform {
                 name: uniform_name, ..
             }| uniform_name == name,
        );
        if uniform_meta.is_none() {
            warn!("Trying to set non-existing uniform: {}", name);
            return;
        }
        let uniform_meta = uniform_meta.unwrap();
        let uniform_byte_size = uniform_meta.byte_size;
        let uniform_byte_offset = uniform_meta.byte_offset;

        let data = uniform.to_bytes();
        if data.len() != uniform_byte_size {
            warn!(
                "Trying to set uniform {} sized {} bytes value of {} bytes",
                name,
                uniform_byte_size,
                size_of::<T>()
            );
            return;
        }
        for i in 0..uniform_byte_size {
            self.uniforms_data[uniform_byte_offset + i] = data[i];
        }
    }
}

struct PipelinesStorage {
    pipelines: Vec<Option<PipelineExt>>,
    first_hole: usize,
    removed: Vec<GlPipeline>,
}

impl PipelinesStorage {
    const TRIANGLES_PIPELINE: GlPipeline = GlPipeline(0);
    const LINES_PIPELINE: GlPipeline = GlPipeline(1);
    const TRIANGLES_DEPTH_PIPELINE: GlPipeline = GlPipeline(2);
    const LINES_DEPTH_PIPELINE: GlPipeline = GlPipeline(3);
    const OPAQUE_TRIANGLES_PIPELINE: GlPipeline = GlPipeline(4);

    fn new(ctx: &mut dyn RenderingBackend) -> PipelinesStorage {
        let shader = ctx
            .new_shader(
                match ctx.info().backend {
                    Backend::Metal => ShaderSource::Msl {
                        program: shader::METAL,
                    },
                    _ => ShaderSource::Glsl {
                        vertex: shader::VERTEX,
                        fragment: shader::FRAGMENT,
                    },
                },
                shader::builtin_meta(),
            )
            .unwrap_or_else(|e| panic!("Failed to load shader: {e}"));

        let params = PipelineParams {
            color_blend: Some(BlendState::new(
                Equation::Add,
                BlendFactor::Value(BlendValue::SourceAlpha),
                BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
            )),
            ..Default::default()
        };

        let mut storage = PipelinesStorage {
            pipelines: Default::default(),
            first_hole: 0,
            removed: Vec::new(),
        };

        let triangles_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                primitive_type: PrimitiveType::Triangles,
                ..params
            },
            false,
            vec![],
            vec![],
            true,
        );
        assert_eq!(triangles_pipeline, Self::TRIANGLES_PIPELINE);

        let lines_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                primitive_type: PrimitiveType::Lines,
                ..params
            },
            false,
            vec![],
            vec![],
            true,
        );
        assert_eq!(lines_pipeline, Self::LINES_PIPELINE);

        let triangles_depth_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                depth_write: true,
                depth_test: Comparison::LessOrEqual,
                primitive_type: PrimitiveType::Triangles,
                ..params
            },
            false,
            vec![],
            vec![],
            true,
        );
        assert_eq!(triangles_depth_pipeline, Self::TRIANGLES_DEPTH_PIPELINE);

        let lines_depth_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams {
                depth_write: true,
                depth_test: Comparison::LessOrEqual,
                primitive_type: PrimitiveType::Lines,
                ..params
            },
            false,
            vec![],
            vec![],
            true,
        );
        assert_eq!(lines_depth_pipeline, Self::LINES_DEPTH_PIPELINE);

        let opaque_triangles_pipeline = storage.make_pipeline(
            ctx,
            shader,
            PipelineParams::default(),
            false,
            vec![],
            vec![],
            true,
        );
        assert_eq!(opaque_triangles_pipeline, Self::OPAQUE_TRIANGLES_PIPELINE);

        storage
    }

    fn make_pipeline(
        &mut self,
        ctx: &mut dyn RenderingBackend,
        shader: ShaderId,
        params: PipelineParams,
        wants_screen_texture: bool,
        mut uniforms: Vec<UniformDesc>,
        textures: Vec<String>,
        builtin: bool,
    ) -> GlPipeline {
        let pipeline = if builtin {
            ctx.new_pipeline(
                &[BufferLayout {
                    stride: std::mem::size_of::<Vertex>() as i32,
                    ..Default::default()
                }],
                &[
                    VertexAttribute::new("position", VertexFormat::Float3),
                    VertexAttribute::new("texcoord", VertexFormat::Float2),
                    VertexAttribute::new("color0", VertexFormat::Byte4),
                ],
                shader,
                params,
            )
        } else {
            ctx.new_pipeline(
                &[BufferLayout::default()],
                &[
                    VertexAttribute::new("position", VertexFormat::Float3),
                    VertexAttribute::new("texcoord", VertexFormat::Float2),
                    VertexAttribute::new("color0", VertexFormat::Byte4),
                    VertexAttribute::new("normal", VertexFormat::Float4),
                ],
                shader,
                params,
            )
        };

        while self
            .pipelines
            .get(self.first_hole)
            .map_or(false, |it| it.is_some())
        {
            self.first_hole += 1;
        }
        if self.first_hole == self.pipelines.len() {
            self.pipelines.push(None);
        }
        let id = self.first_hole;

        let mut max_offset = 0;

        let builtin_uniforms = if builtin {
            shader::builtin_uniforms()
        } else {
            shader::uniforms()
        };
        for (name, kind) in builtin_uniforms.into_iter().rev() {
            uniforms.insert(0, UniformDesc::new(name, kind));
        }

        let uniforms = uniforms
            .iter()
            .scan(0, |offset, uniform| {
                let byte_size = uniform.uniform_type.size() * uniform.array_count;
                let uniform = Uniform {
                    name: uniform.name.clone(),
                    uniform_type: uniform.uniform_type,
                    byte_size,
                    byte_offset: *offset,
                };
                *offset += byte_size;
                max_offset = *offset;

                Some(uniform)
            })
            .collect();

        self.pipelines[id] = Some(PipelineExt {
            pipeline,
            shader,
            wants_screen_texture,
            builtin,
            image_slots: if builtin { 1 } else { 2 + textures.len() },
            uniforms,
            uniforms_data: vec![0; max_offset],
            textures,
            textures_data: BTreeMap::new(),
        });

        GlPipeline(id)
    }

    const fn get(&self, draw_mode: DrawMode, depth_enabled: bool) -> GlPipeline {
        match (draw_mode, depth_enabled) {
            (DrawMode::Triangles, false) => Self::TRIANGLES_PIPELINE,
            (DrawMode::Triangles, true) => Self::TRIANGLES_DEPTH_PIPELINE,
            (DrawMode::Lines, false) => Self::LINES_PIPELINE,
            (DrawMode::Lines, true) => Self::LINES_DEPTH_PIPELINE,
        }
    }

    fn get_quad_pipeline_mut(&mut self, pip: GlPipeline) -> &mut PipelineExt {
        self.pipelines[pip.0].as_mut().unwrap()
    }

    fn delete_pipeline(&mut self, pip: GlPipeline) {
        self.removed.push(pip);
    }

    fn garbage_collect(&mut self, ctx: &mut dyn miniquad::RenderingBackend) {
        for pip in self.removed.drain(..) {
            if let Some(pipeline) = self.pipelines[pip.0].take() {
                ctx.delete_pipeline(pipeline.pipeline);
                ctx.delete_shader(pipeline.shader);
                self.first_hole = self.first_hole.min(pip.0);
            }
        }
    }
}

pub struct QuadGl {
    pipelines: PipelinesStorage,

    draw_calls: Vec<DrawCall>,
    draw_calls_bindings: Vec<Bindings>,
    draw_calls_count: usize,
    state: GlState,
    start_time: f64,

    pub(crate) white_texture: miniquad::TextureId,
    max_vertices: usize,
    max_indices: usize,

    batch_vertex_buffer: Vec<Vertex>,
    batch_index_buffer: Vec<u16>,

    standard_quad_indices: Option<miniquad::BufferId>,
    standard_quad_count: usize,
    #[cfg(all(
        feature = "vulkan",
        any(windows, all(target_os = "linux", not(target_env = "ohos")))
    ))]
    textured_quad_pipeline: Option<Result<Pipeline, ShaderError>>,
    #[cfg(all(
        feature = "vulkan",
        any(windows, all(target_os = "linux", not(target_env = "ohos")))
    ))]
    quad_stream_commands: Vec<textured_quad::vulkan::QuadCommand>,
}

fn standard_quad_capacity(max_vertices: usize, max_indices: usize) -> usize {
    (max_vertices / 4)
        .min(max_indices / 6)
        .min(u16::MAX as usize / 4 + 1)
}

fn create_standard_quad_buffer(
    ctx: &mut dyn miniquad::RenderingBackend,
    quads: usize,
) -> Option<miniquad::BufferId> {
    (quads > 0).then(|| {
        let mut indices = Vec::with_capacity(quads * 6);
        push_standard_quads(&mut indices, quads, 0);
        ctx.new_buffer(
            BufferType::IndexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(&indices),
        )
    })
}

fn push_standard_quads(buffer: &mut Vec<u16>, quads: usize, base: u16) {
    for quad in 0..quads {
        let index = base + (quad * 4) as u16;
        buffer.extend_from_slice(&[index, index + 1, index + 2, index, index + 2, index + 3]);
    }
}

fn apply_viewport_and_clip(
    ctx: &mut dyn RenderingBackend,
    (width, height): (i32, i32),
    viewport: Option<(i32, i32, i32, i32)>,
    clip: Option<(i32, i32, i32, i32)>,
) {
    let (x, y, w, h) = viewport.unwrap_or((0, 0, width, height));
    ctx.apply_viewport(x, y, w, h);
    let (x, y, w, h) = clip.map_or((0, 0, width, height), |(x, y, w, h)| {
        (x, height - (y + h), w, h)
    });
    ctx.apply_scissor_rect(x, y, w, h);
}

impl QuadGl {
    pub fn new(
        ctx: &mut dyn miniquad::RenderingBackend,
        max_vertices: usize,
        max_indices: usize,
    ) -> QuadGl {
        let white_texture = ctx.new_texture_from_rgba8(1, 1, &[255, 255, 255, 255]);
        let standard_quad_count = standard_quad_capacity(max_vertices, max_indices);
        let standard_quad_indices = create_standard_quad_buffer(ctx, standard_quad_count);

        QuadGl {
            pipelines: PipelinesStorage::new(ctx),
            state: GlState {
                clip: None,
                viewport: None,
                texture: None,
                model_stack: vec![glam::Mat4::IDENTITY],
                draw_mode: DrawMode::Triangles,
                pipeline: None,
                break_batching: false,
                depth_test_enable: false,
                snapshotter: MagicSnapshotter::new(ctx),
                render_pass: None,
                capture: false,
            },
            draw_calls: Vec::with_capacity(200),
            draw_calls_bindings: Vec::with_capacity(200),
            draw_calls_count: 0,
            start_time: miniquad::date::now(),

            white_texture,
            batch_vertex_buffer: Vec::with_capacity(max_vertices),
            batch_index_buffer: Vec::with_capacity(max_indices),
            max_vertices,
            max_indices,
            standard_quad_indices,
            standard_quad_count,
            #[cfg(all(
                feature = "vulkan",
                any(windows, all(target_os = "linux", not(target_env = "ohos")))
            ))]
            textured_quad_pipeline: None,
            #[cfg(all(
                feature = "vulkan",
                any(windows, all(target_os = "linux", not(target_env = "ohos")))
            ))]
            quad_stream_commands: Vec::new(),
        }
    }

    pub fn make_pipeline(
        &mut self,
        ctx: &mut dyn miniquad::RenderingBackend,
        shader: miniquad::ShaderSource,
        params: PipelineParams,
        uniforms: Vec<UniformDesc>,
        textures: Vec<String>,
    ) -> Result<GlPipeline, Error> {
        let mut shader_meta: ShaderMeta = shader::meta();

        for uniform in &uniforms {
            shader_meta.uniforms.uniforms.push(uniform.clone());
        }

        for texture in &textures {
            if texture == "Texture" {
                panic!(
                    "you can't use name `Texture` for your texture. This name is reserved for the texture that will be drawn with that material"
                );
            }
            if texture == "_ScreenTexture" {
                panic!(
                    "you can't use name `_ScreenTexture` for your texture in shaders. This name is reserved for screen texture"
                );
            }
            shader_meta.images.push(texture.clone());
        }

        let source = match shader {
            ShaderSource::Glsl { fragment, .. } => fragment,
            ShaderSource::Msl { program } => program,
        };
        let wants_screen_texture = source.contains("_ScreenTexture");
        let shader = ctx.new_shader(shader, shader_meta)?;
        Ok(self.pipelines.make_pipeline(
            ctx,
            shader,
            params,
            wants_screen_texture,
            uniforms,
            textures,
            false,
        ))
    }

    pub(crate) fn clear(&mut self, ctx: &mut dyn miniquad::RenderingBackend, color: Color) {
        crate::retained::end_pass_if_active(ctx);
        let clear = PassAction::clear_color(color.r, color.g, color.b, color.a);

        if let Some(current_pass) = self.state.render_pass {
            ctx.begin_pass(Some(current_pass), clear);
        } else {
            ctx.begin_default_pass(clear);
        }
        ctx.end_render_pass();

        self.clear_draw_calls();
    }

    /// Reset only draw calls state
    pub fn clear_draw_calls(&mut self) {
        self.draw_calls_count = 0;
    }

    /// Reset internal state to known default
    pub fn reset(&mut self) {
        self.state.clip = None;
        self.state.texture = None;
        self.state.model_stack = vec![glam::Mat4::IDENTITY];

        self.draw_calls_count = 0;
    }

    pub fn draw(&mut self, ctx: &mut dyn miniquad::RenderingBackend, projection: glam::Mat4) {
        if self.draw_pending(ctx, projection).is_some() {
            ctx.end_render_pass();
        }
        self.pipelines.garbage_collect(ctx);
    }

    fn draw_pending(
        &mut self,
        ctx: &mut dyn miniquad::RenderingBackend,
        projection: glam::Mat4,
    ) -> Option<Option<RenderPass>> {
        // Immediate geometry must not inherit a retained render pass.
        crate::retained::end_pass_if_active(ctx);

        let white_texture = self.white_texture;

        for _ in 0..self.draw_calls.len() - self.draw_calls_bindings.len() {
            let vertex_buffer = ctx.new_buffer(
                BufferType::VertexBuffer,
                BufferUsage::Stream,
                BufferSource::empty::<Vertex>(self.max_vertices),
            );
            let index_buffer = ctx.new_buffer(
                BufferType::IndexBuffer,
                BufferUsage::Stream,
                BufferSource::empty::<u16>(self.max_indices),
            );
            let bindings = Bindings {
                vertex_buffers: vec![vertex_buffer],
                index_buffer,
                images: vec![white_texture, white_texture],
            };

            self.draw_calls_bindings.push(bindings);
        }
        assert_eq!(self.draw_calls_bindings.len(), self.draw_calls.len());

        let (screen_width, screen_height) = miniquad::window::screen_size();
        let time = (miniquad::date::now() - self.start_time) as f32;
        let mut time_uniform = None;

        let mut current_pass: Option<Option<RenderPass>> = None;

        for (dc, bindings) in self.draw_calls[0..self.draw_calls_count]
            .iter_mut()
            .zip(self.draw_calls_bindings.iter_mut())
        {
            let pipeline = self.pipelines.get_quad_pipeline_mut(dc.pipeline);

            let (width, height) = if let Some(render_pass) = dc.render_pass {
                let render_texture = ctx.render_pass_texture(render_pass);
                let (width, height) = ctx.texture_size(render_texture);
                (width, height)
            } else {
                (screen_width as u32, screen_height as u32)
            };

            if pipeline.wants_screen_texture {
                if current_pass.is_some() {
                    ctx.end_render_pass();
                    current_pass = None;
                }
                self.state.snapshotter.snapshot(ctx, dc.render_pass);
            }

            if current_pass != Some(dc.render_pass) {
                if current_pass.is_some() {
                    ctx.end_render_pass();
                }
                if let Some(render_pass) = dc.render_pass {
                    ctx.begin_pass(Some(render_pass), PassAction::Nothing);
                } else {
                    ctx.begin_default_pass(PassAction::Nothing);
                }
                current_pass = Some(dc.render_pass);
            }

            ctx.buffer_update(
                bindings.vertex_buffers[0],
                BufferSource::slice(
                    &self.batch_vertex_buffer
                        [dc.vertices_start..(dc.vertices_start + dc.vertices_count)],
                ),
            );
            let stream_index_buffer = bindings.index_buffer;
            if dc.standard_quads {
                bindings.index_buffer = self.standard_quad_indices.unwrap();
            } else {
                ctx.buffer_update(
                    bindings.index_buffer,
                    BufferSource::slice(
                        &self.batch_index_buffer
                            [dc.indices_start..(dc.indices_start + dc.indices_count)],
                    ),
                );
            }

            bindings.images.resize(pipeline.image_slots, white_texture);
            bindings.images[0] = dc.texture.unwrap_or(white_texture);
            if pipeline.image_slots > 1 {
                bindings.images[1] = self
                    .state
                    .snapshotter
                    .screen_texture
                    .unwrap_or(white_texture);
            }

            for (pos, name) in pipeline.textures.iter().enumerate() {
                if let Some(texture) = pipeline.textures_data.get(name) {
                    bindings.images[2 + pos] = texture.raw_miniquad_id();
                }
            }

            ctx.apply_pipeline(&pipeline.pipeline);
            apply_viewport_and_clip(ctx, (width as i32, height as i32), dc.viewport, dc.clip);
            ctx.apply_bindings(bindings);

            if let Some(uniforms) = dc.uniforms.as_mut() {
                std::mem::swap(&mut pipeline.uniforms_data, uniforms);
            }
            pipeline.set_uniform("Projection", projection);
            pipeline.set_uniform("Model", dc.model);
            if !pipeline.builtin {
                let time_uniform = *time_uniform
                    .get_or_insert_with(|| glam::vec4(time, time.sin(), time.cos(), 0.));
                pipeline.set_uniform("_Time", time_uniform);
            }
            ctx.apply_uniforms_from_bytes(
                pipeline.uniforms_data.as_ptr(),
                pipeline.uniforms_data.len(),
            );
            ctx.draw(0, dc.indices_count as i32, 1);

            if dc.capture {
                ctx.end_render_pass();
                current_pass = None;
                telemetry::track_drawcall(&pipeline.pipeline, bindings, dc.indices_count);
            }

            // Drawing an earlier snapshot must preserve values set since it
            // was queued, including values used after an explicit flush.
            if let Some(uniforms) = dc.uniforms.as_mut() {
                std::mem::swap(&mut pipeline.uniforms_data, uniforms);
            }

            dc.vertices_count = 0;
            dc.indices_count = 0;
            dc.vertices_start = 0;
            dc.indices_start = 0;
            dc.standard_quads = false;
            bindings.index_buffer = stream_index_buffer;
        }

        self.draw_calls_count = 0;
        self.batch_index_buffer.clear();
        self.batch_vertex_buffer.clear();
        current_pass
    }

    pub(crate) fn capture(&mut self, capture: bool) {
        self.state.capture = capture;
    }

    pub fn get_projection_matrix(&self) -> glam::Mat4 {
        // get_projection_matrix is a way plugins used to get macroquad's current projection
        // back in the days when projection was a part of static batcher
        // now it is not, so here we go with this hack

        crate::get_context().projection_matrix()
    }

    pub const fn get_active_render_pass(&self) -> Option<RenderPass> {
        self.state.render_pass
    }

    pub const fn is_depth_test_enabled(&self) -> bool {
        self.state.depth_test_enable
    }

    pub fn render_pass(&mut self, render_pass: Option<RenderPass>) {
        self.state.render_pass = render_pass;
    }

    pub fn depth_test(&mut self, enable: bool) {
        self.state.depth_test_enable = enable;
    }

    pub fn texture(&mut self, texture: Option<&Texture2D>) {
        let ctx = crate::get_context();
        self.state.texture = texture.map(|t| ctx.raw_miniquad_id(&t.texture));
    }

    pub fn get_scissor(&mut self) -> Option<(i32, i32, i32, i32)> {
        self.state.clip
    }

    /// Whether any immediate geometry is waiting to be submitted.
    pub(crate) fn has_pending_draw_calls(&self) -> bool {
        self.draw_calls_count > 0
    }

    pub(crate) fn skips_zero_alpha_geometry(&self) -> bool {
        if self.state.pipeline.is_some()
            || self.state.depth_test_enable
            || self.state.capture
            || self.state.break_batching
            || self.state.render_pass.is_some()
            || self.max_vertices <= 4
            || self.max_indices <= 6
        {
            return false;
        }
        if !self
            .state
            .model()
            .to_cols_array()
            .iter()
            .all(|value| value.is_finite())
        {
            return false;
        }
        let Some(index) = self.draw_calls_count.checked_sub(1) else {
            return false;
        };
        let draw_call = &self.draw_calls[index];
        draw_call.render_pass == self.state.render_pass && draw_call.vertices_count != 0
    }

    pub fn scissor(&mut self, clip: Option<(i32, i32, i32, i32)>) {
        self.state.clip = clip;
    }

    pub fn viewport(&mut self, viewport: Option<(i32, i32, i32, i32)>) {
        self.state.viewport = viewport;
    }

    pub fn get_viewport(&self) -> (i32, i32, i32, i32) {
        self.state.viewport.unwrap_or((
            0,
            0,
            crate::window::screen_width() as _,
            crate::window::screen_height() as _,
        ))
    }

    /// The raw viewport override, if one was set.
    ///
    /// Unlike Self::get_viewport, this does not substitute the screen size,
    /// so callers can save and restore the exact state.
    pub fn get_viewport_raw(&self) -> Option<(i32, i32, i32, i32)> {
        self.state.viewport
    }

    pub fn push_model_matrix(&mut self, matrix: glam::Mat4) {
        self.state.model_stack.push(self.state.model() * matrix);
    }

    pub fn pop_model_matrix(&mut self) {
        if self.state.model_stack.len() > 1 {
            self.state.model_stack.pop();
        }
    }

    pub fn pipeline(&mut self, pipeline: Option<GlPipeline>) {
        if self.state.pipeline == pipeline {
            return;
        }

        self.state.break_batching = true;
        self.state.pipeline = pipeline;
    }

    pub fn use_opaque_triangles_pipeline(&mut self) {
        self.pipeline(Some(PipelinesStorage::OPAQUE_TRIANGLES_PIPELINE));
    }

    /// The material pipeline currently selected, if any.
    pub fn get_pipeline(&self) -> Option<GlPipeline> {
        self.state.pipeline
    }

    pub fn draw_mode(&mut self, mode: DrawMode) {
        self.state.draw_mode = mode;
    }

    /// The current primitive draw mode.
    pub fn get_draw_mode(&self) -> DrawMode {
        self.state.draw_mode
    }

    pub fn geometry(&mut self, vertices: &[Vertex], indices: &[u16]) {
        self.geometry_inner(vertices, Some(indices));
    }

    pub fn geometry_standard_quads(&mut self, vertices: &[Vertex]) {
        self.geometry_inner(vertices, None);
    }

    fn geometry_inner(&mut self, vertices: &[Vertex], indices: Option<&[u16]>) {
        let standard = indices.is_none();
        let requested_indices = indices.map_or(vertices.len() / 4 * 6, |indices| indices.len());
        if vertices.len() >= self.max_vertices || requested_indices >= self.max_indices {
            warn!("geometry() exceeded max drawcall size, clamping");
        }

        let (vertices, indices, index_count) = match indices {
            Some(indices) => {
                let vertices = &vertices[..self.max_vertices.min(vertices.len())];
                let indices = &indices[..self.max_indices.min(indices.len())];
                (vertices, Some(indices), indices.len())
            }
            None => {
                let quads = (vertices.len() / 4).min(self.standard_quad_count);
                if quads == 0 {
                    return;
                }
                (&vertices[..quads * 4], None, quads * 6)
            }
        };

        let pip = self.state.pipeline.unwrap_or(
            self.pipelines
                .get(self.state.draw_mode, self.state.depth_test_enable),
        );

        let previous_dc = self
            .draw_calls_count
            .checked_sub(1)
            .and_then(|ix| self.draw_calls.get(ix));

        if previous_dc.map_or(true, |draw_call| {
            draw_call.texture != self.state.texture
                || draw_call.clip != self.state.clip
                || draw_call.viewport != self.state.viewport
                || draw_call.model != self.state.model()
                || draw_call.pipeline != pip
                || draw_call.render_pass != self.state.render_pass
                || draw_call.draw_mode != self.state.draw_mode
                || draw_call.vertices_count >= self.max_vertices - vertices.len()
                || draw_call.indices_count >= self.max_indices - index_count
                || draw_call.vertices_count > u16::MAX as usize
                || draw_call.vertices_count + vertices.len() > u16::MAX as usize + 1
                || draw_call.capture != self.state.capture
                || self.state.break_batching
        }) {
            let uniforms = self.state.pipeline.map(|pipeline| {
                self.pipelines
                    .get_quad_pipeline_mut(pipeline)
                    .uniforms_data
                    .clone()
            });
            let draw_call = DrawCall {
                texture: self.state.texture,
                uniforms,
                vertices_count: 0,
                indices_count: 0,
                clip: self.state.clip,
                viewport: self.state.viewport,
                model: self.state.model(),
                draw_mode: self.state.draw_mode,
                pipeline: pip,
                render_pass: self.state.render_pass,
                capture: self.state.capture,
                standard_quads: standard,
                indices_start: self.batch_index_buffer.len(),
                vertices_start: self.batch_vertex_buffer.len(),
            };
            if self.draw_calls_count >= self.draw_calls.len() {
                self.draw_calls.push(draw_call);
            } else {
                self.draw_calls[self.draw_calls_count] = draw_call;
            }

            self.draw_calls_count += 1;
            self.state.break_batching = false;
        };
        let dc = &mut self.draw_calls[self.draw_calls_count - 1];
        let base = dc.vertices_count as u16;

        self.batch_vertex_buffer.extend(vertices);
        match indices {
            Some(indices) => {
                if dc.standard_quads {
                    push_standard_quads(&mut self.batch_index_buffer, dc.vertices_count / 4, 0);
                    dc.standard_quads = false;
                }
                self.batch_index_buffer
                    .extend(indices.iter().map(|index| *index + base));
            }
            None if !dc.standard_quads => {
                push_standard_quads(&mut self.batch_index_buffer, vertices.len() / 4, base);
            }
            None => {}
        }

        dc.vertices_count += vertices.len();
        dc.indices_count += index_count;
    }

    pub fn delete_pipeline(&mut self, pipeline: GlPipeline) {
        // Keep queued draw calls valid until the next flush.
        if self.state.pipeline == Some(pipeline) {
            self.state.pipeline = None;
            self.state.break_batching = true;
        }
        self.pipelines.delete_pipeline(pipeline);
    }

    pub fn set_uniform<T>(&mut self, pipeline: GlPipeline, name: &str, uniform: T) {
        self.state.break_batching = true;

        self.pipelines
            .get_quad_pipeline_mut(pipeline)
            .set_uniform(name, uniform);
    }
    pub fn set_uniform_array<T: ToBytes>(
        &mut self,
        pipeline: GlPipeline,
        name: &str,
        uniform: &[T],
    ) {
        self.state.break_batching = true;

        self.pipelines
            .get_quad_pipeline_mut(pipeline)
            .set_uniform_array(name, uniform);
    }

    pub fn set_texture(&mut self, pipeline: GlPipeline, name: &str, texture: Texture2D) {
        // Previous draws must retain the texture that was bound when queued.
        if self.has_pending_draw_calls() {
            let projection = crate::get_context().projection_matrix();
            self.draw(crate::get_quad_context(), projection);
        }
        let pipeline = self.pipelines.get_quad_pipeline_mut(pipeline);
        pipeline
            .textures
            .iter()
            .find(|x| *x == name)
            .unwrap_or_else(|| {
                panic!(
                    "can't find texture with name '{}', there is only this names: {:?}",
                    name, pipeline.textures
                )
            });
        pipeline.textures_data.insert(name.to_owned(), texture);
    }

    pub(crate) fn update_drawcall_capacity(
        &mut self,
        ctx: &mut dyn miniquad::RenderingBackend,
        max_vertices: usize,
        max_indices: usize,
    ) {
        self.max_vertices = max_vertices;
        self.max_indices = max_indices;
        self.draw_calls_count = 0;

        if let Some(buffer) = self.standard_quad_indices.take() {
            ctx.delete_buffer(buffer);
        }
        self.standard_quad_count = standard_quad_capacity(max_vertices, max_indices);
        self.standard_quad_indices = create_standard_quad_buffer(ctx, self.standard_quad_count);

        for draw_call in &mut self.draw_calls {
            draw_call.indices_start = 0;
            draw_call.vertices_start = 0;
        }
        for binding in &mut self.draw_calls_bindings {
            ctx.delete_buffer(binding.index_buffer);
            for vertex_buffer in &binding.vertex_buffers {
                ctx.delete_buffer(*vertex_buffer);
            }
            let vertex_buffer = ctx.new_buffer(
                BufferType::VertexBuffer,
                BufferUsage::Stream,
                BufferSource::empty::<Vertex>(self.max_vertices),
            );
            let index_buffer = ctx.new_buffer(
                BufferType::IndexBuffer,
                BufferUsage::Stream,
                BufferSource::empty::<u16>(self.max_indices),
            );
            *binding = Bindings {
                vertex_buffers: vec![vertex_buffer],
                index_buffer,
                images: vec![self.white_texture, self.white_texture],
            };
        }
    }
}

mod shader {
    use miniquad::{ShaderMeta, UniformBlockLayout, UniformDesc, UniformType};

    pub const VERTEX: &str = r#"#version 100
    attribute vec3 position;
    attribute vec2 texcoord;
    attribute vec4 color0;

    varying lowp vec2 uv;
    varying lowp vec4 color;

    uniform mat4 Model;
    uniform mat4 Projection;

    void main() {
        gl_Position = Projection * Model * vec4(position, 1);
        color = color0 / 255.0;
        uv = texcoord;
    }"#;

    pub const FRAGMENT: &str = r#"#version 100
    varying lowp vec4 color;
    varying lowp vec2 uv;

    uniform sampler2D Texture;

    void main() {
        gl_FragColor = color * texture2D(Texture, uv) ;
    }"#;

    pub const METAL: &str = r#"
#include <metal_stdlib>
    using namespace metal;

    struct Uniforms
    {
        float4x4 Model;
        float4x4 Projection;
    };

    struct Vertex
    {
        float3 position    [[attribute(0)]];
        float2 texcoord    [[attribute(1)]];
        float4 color0      [[attribute(2)]];
    };

    struct RasterizerData
    {
        float4 position [[position]];
        float4 color [[user(locn0)]];
        float2 uv [[user(locn1)]];
    };

    vertex RasterizerData vertexShader(Vertex v [[stage_in]], constant Uniforms& uniforms [[buffer(0)]])
    {
        RasterizerData out;

        out.position = uniforms.Model * uniforms.Projection * float4(v.position, 1);
        out.color = v.color0 / 255.0;
        out.uv = v.texcoord;

        return out;
    }

    fragment float4 fragmentShader(RasterizerData in [[stage_in]], texture2d<float> tex [[texture(0)]], sampler texSmplr [[sampler(0)]])
    {
        return in.color * tex.sample(texSmplr, in.uv);
    }
    "#;
    pub fn uniforms() -> Vec<(&'static str, UniformType)> {
        vec![
            ("Projection", UniformType::Mat4),
            ("Model", UniformType::Mat4),
            ("_Time", UniformType::Float4),
        ]
    }

    pub fn builtin_uniforms() -> Vec<(&'static str, UniformType)> {
        vec![
            ("Projection", UniformType::Mat4),
            ("Model", UniformType::Mat4),
        ]
    }

    pub fn builtin_meta() -> ShaderMeta {
        ShaderMeta {
            images: vec!["Texture".to_string()],
            uniforms: UniformBlockLayout {
                uniforms: builtin_uniforms()
                    .into_iter()
                    .map(|(name, kind)| UniformDesc::new(name, kind))
                    .collect(),
            },
        }
    }

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: vec!["Texture".to_string(), "_ScreenTexture".to_string()],
            uniforms: UniformBlockLayout {
                uniforms: uniforms()
                    .into_iter()
                    .map(|(name, kind)| UniformDesc::new(name, kind))
                    .collect(),
            },
        }
    }
}
