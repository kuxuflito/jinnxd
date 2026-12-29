use super::{
    BlendMode, ClipOperation, Command, Draw, Error, Filter, Frame, Mesh, Result, Texture, Vertex,
};
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char},
    marker::PhantomData,
    path::Path,
    ptr::NonNull,
    rc::Rc,
    sync::{Arc, Weak},
};

#[repr(C)]
struct NativeSession {
    _private: [u8; 0],
}
#[repr(C)]
struct NativeDraw {
    mesh_id: u64,
    texture_id: u64,
    vertices: *const Vertex,
    vertex_count: usize,
    indices: *const u32,
    index_count: usize,
    rgba: *const u8,
    rgba_count: usize,
    width: u32,
    height: u32,
    translation: [f32; 2],
    transform: [f32; 16],
    scissor: [i32; 4],
    has_scissor: u8,
}
#[repr(C)]
struct NativeCommand {
    tag: u32,
    source: u32,
    destination: u32,
    operation: u32,
    draw: usize,
    sigmas: *const f32,
    filter_count: usize,
    scissor: [i32; 4],
    has_scissor: u8,
}
/// The focus-group element under a point, from `Session::pick`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pick {
    /// The element's index in the group, in `Session::focus` order.
    pub index: i64,
    /// Number of controls in this hit's focus group.
    pub count: usize,
    /// Where it lies from the group's selected element: -1 above, 1 below,
    /// 0 overlapping it vertically or with no selected element.
    pub vertical: i8,
    /// -1 left of the selected element, 1 right of it, 0 overlapping it.
    pub horizontal: i8,
}
/// Whether changing selection also brings its scrolling row into view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusScroll {
    /// Keeps the viewport stationary while pointer focus moves towards its target.
    Preserve,
    /// Brings a selected scrolling row into view at the nearest edge.
    Reveal,
}
/// Window pixels of a laid-out element.
#[cfg(feature = "inspect")]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ElementBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub scroll_top: f32,
    pub client_height: f32,
}
#[repr(C)]
struct Decoded {
    pixels: *mut u8,
    count: usize,
    width: u32,
    height: u32,
}
/// The bridge's image decoder callback.
///
/// # Safety
/// The bridge passes `count` readable bytes at `data` and a writable `output`.
unsafe extern "C" fn decode(data: *const u8, count: usize, output: *mut Decoded) -> i32 {
    // No unwind may cross the C ABI, even for an unexpected decoder panic.
    // SAFETY: `data` holds `count` readable bytes for the call (contract above).
    match std::panic::catch_unwind(|| Texture::decode(unsafe { native_slice(data, count) })) {
        Ok(Ok(texture)) => {
            let pixels = texture.rgba.into_boxed_slice();
            let count = pixels.len();
            let pointer = Box::into_raw(pixels).cast::<u8>();
            // SAFETY: `output` is writable for the call (contract above).
            unsafe {
                output.write(Decoded {
                    pixels: pointer,
                    count,
                    width: texture.width,
                    height: texture.height,
                });
            }
            0
        }
        _ => 1,
    }
}
/// Frees pixels that `decode` handed to the bridge.
///
/// # Safety
/// `pixels` and `count` are a pair that `decode` wrote, released once.
unsafe extern "C" fn release_decoded(pixels: *mut u8, count: usize) {
    // SAFETY: the pair is the boxed slice `decode` leaked (contract above).
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            pixels, count,
        )));
    }
}
unsafe extern "C" {
    fn jr_create(
        assets: *const c_char,
        documents: *const *const c_char,
        count: usize,
        decode: unsafe extern "C" fn(*const u8, usize, *mut Decoded) -> i32,
        release: unsafe extern "C" fn(*mut u8, usize),
        out: *mut *mut NativeSession,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_content(
        session: *mut NativeSession,
        document: usize,
        id: *const c_char,
        markup: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_class(
        session: *mut NativeSession,
        document: usize,
        id: *const c_char,
        name: *const c_char,
        enabled: u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_property(
        session: *mut NativeSession,
        document: usize,
        id: *const c_char,
        name: *const c_char,
        value: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_show(
        session: *mut NativeSession,
        document: usize,
        visible: u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_focus(
        session: *mut NativeSession,
        document: usize,
        container: *const c_char,
        name: *const c_char,
        index: i64,
        reveal: u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_pick(
        session: *mut NativeSession,
        document: usize,
        container: *const c_char,
        name: *const c_char,
        x: f32,
        y: f32,
        out: *mut Pick,
        found: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_scroll(
        session: *mut NativeSession,
        document: usize,
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        handled: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    #[cfg(feature = "inspect")]
    fn jr_box(
        session: *mut NativeSession,
        document: usize,
        id: *const c_char,
        selected: u8,
        out: *mut ElementBox,
        found: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_render(
        session: *mut NativeSession,
        width: u32,
        height: u32,
        dp: f32,
        elapsed: f64,
        draws: *mut *const NativeDraw,
        count: *mut usize,
        commands: *mut *const NativeCommand,
        command_count: *mut usize,
        motion: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_texture(
        session: *mut NativeSession,
        name: *const c_char,
        rgba: *const u8,
        count: usize,
        width: u32,
        height: u32,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_release_texture(
        session: *mut NativeSession,
        name: *const c_char,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn jr_destroy(session: *mut NativeSession);
    fn jr_rasterize_svg(
        svg: *const c_char,
        length: usize,
        size: u32,
        out: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}
/// The largest edge [`rasterize_svg`] renders.
const MAX_RASTER_SIZE: u32 = 4096;
/// Renders `svg` into a `size` × `size` square with LunaSVG, the renderer of
/// inline `<svg>` elements: the document's intrinsic box fitted and centred,
/// straight-alpha RGBA. Needs no session and runs on any thread.
pub fn rasterize_svg(svg: &str, size: u32) -> Result<Vec<u8>> {
    if size == 0 || size > MAX_RASTER_SIZE {
        return Err(Error("SVG raster size outside 1..4096".into()));
    }
    let mut rgba = vec![0; size as usize * size as usize * 4];
    // SAFETY: the bridge reads `length` bytes of `svg` and writes exactly
    // `size * size * 4` bytes to `out`, which `rgba` holds; it keeps neither.
    native_call(|error, capacity| unsafe {
        jr_rasterize_svg(
            svg.as_ptr().cast(),
            svg.len(),
            size,
            rgba.as_mut_ptr(),
            error,
            capacity,
        )
    })?;
    Ok(rgba)
}
fn string(text: &str) -> Result<CString> {
    CString::new(text).map_err(|_| Error("RmlUi strings must not contain NUL bytes".into()))
}
fn native_call(function: impl FnOnce(*mut c_char, usize) -> i32) -> Result<()> {
    let mut error = [0 as c_char; 2048];
    if function(error.as_mut_ptr(), error.len()) == 0 {
        return Ok(());
    }
    // SAFETY: every native entry point terminates the bounded error buffer,
    // including unknown C++ exceptions. The initialized buffer also covers an
    // empty error.
    let message = unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Err(Error(if message.is_empty() {
        "native RmlUi operation failed".into()
    } else {
        message
    }))
}

/// Owns the sole process-global RmlUi instance. A second live session fails.
///
/// The `Rc` marker confines construction, mutation, and destruction to the
/// creating thread. Frames contain no native pointers and may cross threads.
/// ```compile_fail
/// fn require_send<T: Send>() {}
/// require_send::<jinnxd_rmlui::Session>();
/// ```
/// ```compile_fail
/// fn require_sync<T: Sync>() {}
/// require_sync::<jinnxd_rmlui::Session>();
/// ```
///
/// The assets directory must contain `font.ttf`, `font-bold.ttf`, `cinzel.ttf`, `emoji.ttf`,
/// and `cjk.otf`.
/// Documents are relative UTF-8 paths within that directory, loaded in
/// stacking order (later documents draw above earlier ones) and addressed by
/// their index in that list.
///
/// # Native invariant
/// `native` is the live bridge session that `jr_create` returned; only `Drop`
/// destroys it. The `Rc` marker and `&mut self` keep every bridge call on the
/// creating thread, one at a time. The bridge checks document indices, copies
/// what it keeps from caller pointers, and terminates the error buffer that
/// `native_call` passes. The draw and command arrays of a render stay valid
/// until the next render or destruction.
pub struct Session {
    native: NonNull<NativeSession>,
    resources: FrameResources,
    /// The elapsed time at which a marquee next moves, as of the last render.
    marquee_motion: f64,
    _thread: PhantomData<Rc<()>>,
}
impl Session {
    pub fn new(assets: &Path, documents: &[&str]) -> Result<Self> {
        let assets = string(
            assets
                .to_str()
                .ok_or_else(|| Error("asset path must be UTF-8".into()))?,
        )?;
        let documents = documents
            .iter()
            .map(|document| string(document))
            .collect::<Result<Vec<_>>>()?;
        let pointers: Vec<_> = documents.iter().map(|document| document.as_ptr()).collect();
        let mut native = std::ptr::null_mut();
        // SAFETY: the strings and the pointer array outlive the call, the
        // callbacks meet their documented contracts, and `native` is written
        // only on success.
        native_call(|error, capacity| unsafe {
            jr_create(
                assets.as_ptr(),
                pointers.as_ptr(),
                pointers.len(),
                decode,
                release_decoded,
                &mut native,
                error,
                capacity,
            )
        })?;
        let native = NonNull::new(native)
            .ok_or_else(|| Error("native RmlUi creation returned no session".into()))?;
        Ok(Self {
            native,
            resources: FrameResources::default(),
            marquee_motion: f64::INFINITY,
            _thread: PhantomData,
        })
    }
    /// Publish immutable catalog pixels before setting markup that names them.
    /// Use a new name for changed pixels: RmlUi caches loaded file textures.
    pub fn register_texture(&mut self, name: &str, texture: &Texture) -> Result<()> {
        let name = string(name)?;
        // SAFETY: the native invariant on `Session`; the name and the pixels
        // outlive the call.
        native_call(|error, capacity| unsafe {
            jr_texture(
                self.native.as_ptr(),
                name.as_ptr(),
                texture.rgba.as_ptr(),
                texture.rgba.len(),
                texture.width,
                texture.height,
                error,
                capacity,
            )
        })
    }
    /// Remove obsolete image markup first, then release its registered pixels and
    /// RmlUi's file-texture cache entry. Existing owned frames keep their pixels.
    pub fn unregister_texture(&mut self, name: &str) -> Result<()> {
        let name = string(name)?;
        // SAFETY: the native invariant on `Session`; the name outlives the call.
        native_call(|error, capacity| unsafe {
            jr_release_texture(self.native.as_ptr(), name.as_ptr(), error, capacity)
        })
    }
    pub fn set_content(&mut self, document: usize, id: &str, markup: &str) -> Result<()> {
        let id = string(id)?;
        let markup = string(markup)?;
        // SAFETY: the native invariant on `Session`; the C strings outlive the call.
        native_call(|error, capacity| unsafe {
            jr_content(
                self.native.as_ptr(),
                document,
                id.as_ptr(),
                markup.as_ptr(),
                error,
                capacity,
            )
        })
    }
    pub fn set_class(
        &mut self,
        document: usize,
        id: &str,
        class: &str,
        enabled: bool,
    ) -> Result<()> {
        let id = string(id)?;
        let class = string(class)?;
        // SAFETY: the native invariant on `Session`; the C strings outlive the call.
        native_call(|error, capacity| unsafe {
            jr_class(
                self.native.as_ptr(),
                document,
                id.as_ptr(),
                class.as_ptr(),
                enabled.into(),
                error,
                capacity,
            )
        })
    }
    /// Sets an element's own property declaration; `None` removes it.
    pub fn set_property(
        &mut self,
        document: usize,
        id: &str,
        name: &str,
        value: Option<&str>,
    ) -> Result<()> {
        let id = string(id)?;
        let name = string(name)?;
        let value = value.map(string).transpose()?;
        // SAFETY: the native invariant on `Session`; the C strings outlive the
        // call, and a null value is the bridge's removal request.
        native_call(|error, capacity| unsafe {
            jr_property(
                self.native.as_ptr(),
                document,
                id.as_ptr(),
                name.as_ptr(),
                value
                    .as_ref()
                    .map_or(std::ptr::null(), |value| value.as_ptr()),
                error,
                capacity,
            )
        })
    }
    pub fn show(&mut self, document: usize, visible: bool) -> Result<()> {
        // SAFETY: the native invariant on `Session`.
        native_call(|error, capacity| unsafe {
            jr_show(
                self.native.as_ptr(),
                document,
                visible.into(),
                error,
                capacity,
            )
        })
    }
    /// Gives the `selected` class to element `index` of the elements with
    /// class `class` inside `#container`, in document order, and removes it
    /// from the rest. `None` clears the group. A selected `setting-row` or
    /// `scroll-row` scrolls into view at the nearest edge in the next render
    /// when `scroll` is `Reveal`. `Preserve` keeps pointer targets stationary.
    pub fn focus(
        &mut self,
        document: usize,
        container: &str,
        class: &str,
        index: Option<usize>,
        scroll: FocusScroll,
    ) -> Result<()> {
        let container = string(container)?;
        let class = string(class)?;
        let index = index.map_or(-1, |index| i64::try_from(index).unwrap_or(i64::MAX));
        // SAFETY: the native invariant on `Session`; the C strings outlive the call.
        native_call(|error, capacity| unsafe {
            jr_focus(
                self.native.as_ptr(),
                document,
                container.as_ptr(),
                class.as_ptr(),
                index,
                u8::from(scroll == FocusScroll::Reveal),
                error,
                capacity,
            )
        })
    }
    /// Lays out the shown documents and returns the element of the focus
    /// group (as `focus` names it) under pixel `point`, when the topmost
    /// element there is it or lies inside it.
    pub fn pick(
        &mut self,
        document: usize,
        container: &str,
        class: &str,
        point: [f32; 2],
    ) -> Result<Option<Pick>> {
        let container = string(container)?;
        let class = string(class)?;
        let mut out = Pick::default();
        let mut found = 0;
        // SAFETY: the native invariant on `Session`; the C strings, `out` and
        // `found` outlive the call.
        native_call(|error, capacity| unsafe {
            jr_pick(
                self.native.as_ptr(),
                document,
                container.as_ptr(),
                class.as_ptr(),
                point[0],
                point[1],
                &mut out,
                &mut found,
                error,
                capacity,
            )
        })?;
        Ok((found != 0).then_some(out))
    }
    /// Scrolls the nearest scroll container under `point` by pixel `delta`,
    /// only when the topmost hit belongs to `document`. Returns true for a
    /// scroll container, including at its edge. Focus and form values stay intact.
    pub fn scroll(&mut self, document: usize, point: [f32; 2], delta: [f32; 2]) -> Result<bool> {
        let mut handled = 0;
        // SAFETY: the native invariant on `Session`; `handled` outlives the call.
        native_call(|error, capacity| unsafe {
            jr_scroll(
                self.native.as_ptr(),
                document,
                point[0],
                point[1],
                delta[0],
                delta[1],
                &mut handled,
                error,
                capacity,
            )
        })?;
        Ok(handled != 0)
    }
    /// The border box of `#id` (or of the first selected element inside it
    /// when `selected` is set) as laid out by the last render.
    #[cfg(feature = "inspect")]
    pub fn element_box(
        &mut self,
        document: usize,
        id: &str,
        selected: bool,
    ) -> Result<Option<ElementBox>> {
        let id = string(id)?;
        let mut out = ElementBox::default();
        let mut found = 0;
        // SAFETY: the native invariant on `Session`; the C string, `out` and
        // `found` outlive the call.
        native_call(|error, capacity| unsafe {
            jr_box(
                self.native.as_ptr(),
                document,
                id.as_ptr(),
                selected.into(),
                &mut out,
                &mut found,
                error,
                capacity,
            )
        })?;
        Ok((found != 0).then_some(out))
    }
    /// The elapsed time, on the clock `render` takes, at which a `.marquee`
    /// element next moves; `None` when none will until the documents change.
    /// Until then, a frame shows the marquees as the last one did.
    pub fn marquee_motion(&self) -> Option<f64> {
        self.marquee_motion
            .is_finite()
            .then_some(self.marquee_motion)
    }
    /// Lays out and draws the shown documents at `elapsed_seconds`. A
    /// `.marquee` element wider than its parent scrolls inside it on this
    /// clock (see `marquee_motion`).
    pub fn render(
        &mut self,
        width: u32,
        height: u32,
        dp_ratio: f32,
        elapsed_seconds: f64,
    ) -> Result<Frame> {
        let frame = render_native(
            &mut self.native,
            width,
            height,
            dp_ratio,
            elapsed_seconds,
            &mut self.marquee_motion,
        )?;
        self.resources.retain_live();
        let draws = frame
            .draws
            .iter()
            .map(|draw| self.resources.draw(draw))
            .collect();
        let mut commands = frame
            .commands
            .iter()
            .map(owned_command)
            .collect::<Result<Vec<_>>>()?;
        // Avoid requiring offscreen resources for ordinary geometry and disabled clips.
        if commands
            .iter()
            .all(|c| matches!(c, Command::Draw(_) | Command::EnableClip(false)))
        {
            commands.clear();
        }
        Ok(Frame { draws, commands })
    }
}
/// Most draws or commands one native frame may hold.
const FRAME_OPERATION_LIMIT: usize = 65536;
/// Most filters one composite command may hold.
const COMPOSITE_FILTER_LIMIT: usize = 16;
/// The draw and command arrays of one native render. They borrow the session
/// handle because the next render or destruction invalidates them.
struct NativeFrame<'session> {
    draws: &'session [NativeDraw],
    commands: &'session [NativeCommand],
}
/// Renders one native frame and stores when a marquee next moves in
/// `marquee_motion`.
fn render_native<'session>(
    native: &'session mut NonNull<NativeSession>,
    width: u32,
    height: u32,
    dp_ratio: f32,
    elapsed_seconds: f64,
    marquee_motion: &mut f64,
) -> Result<NativeFrame<'session>> {
    let mut draws = std::ptr::null();
    let mut count = 0;
    let mut commands = std::ptr::null();
    let mut command_count = 0;
    // SAFETY: the native invariant on `Session`; the out-pointers outlive the call.
    native_call(|error, capacity| unsafe {
        jr_render(
            native.as_ptr(),
            width,
            height,
            dp_ratio,
            elapsed_seconds,
            &mut draws,
            &mut count,
            &mut commands,
            &mut command_count,
            marquee_motion,
            error,
            capacity,
        )
    })?;
    if count > FRAME_OPERATION_LIMIT || command_count > FRAME_OPERATION_LIMIT {
        return Err(Error("native frame operation limit exceeded".into()));
    }
    // SAFETY: the native invariant on `Session`: the arrays stay valid until
    // the next render or destruction, and both need the borrowed handle.
    Ok(unsafe {
        NativeFrame {
            draws: native_slice(draws, count),
            commands: native_slice(commands, command_count),
        }
    })
}
/// Owned copies of native meshes and textures, shared by id while any frame
/// still holds them.
#[derive(Default)]
struct FrameResources {
    meshes: HashMap<u64, Weak<Mesh>>,
    textures: HashMap<u64, Weak<Texture>>,
}
impl FrameResources {
    fn retain_live(&mut self) {
        self.meshes.retain(|_, value| value.strong_count() > 0);
        self.textures.retain(|_, value| value.strong_count() > 0);
    }
    /// Copies one draw of a native frame; its arrays are frame arrays too.
    fn draw(&mut self, draw: &NativeDraw) -> Draw {
        Draw {
            mesh: self.mesh(draw),
            texture: self.texture(draw),
            translation: draw.translation,
            transform: draw.transform,
            scissor: (draw.has_scissor != 0).then_some(draw.scissor),
        }
    }
    fn mesh(&mut self, draw: &NativeDraw) -> Arc<Mesh> {
        if let Some(mesh) = self.meshes.get(&draw.mesh_id).and_then(Weak::upgrade) {
            return mesh;
        }
        // SAFETY: the native invariant on `Session`: the draw belongs to the
        // current frame, whose arrays are still valid.
        let mesh = Arc::new(unsafe {
            Mesh {
                vertices: native_slice(draw.vertices, draw.vertex_count).to_vec(),
                indices: native_slice(draw.indices, draw.index_count).to_vec(),
            }
        });
        self.meshes.insert(draw.mesh_id, Arc::downgrade(&mesh));
        mesh
    }
    fn texture(&mut self, draw: &NativeDraw) -> Option<Arc<Texture>> {
        if draw.texture_id == 0 {
            return None;
        }
        if let Some(texture) = self.textures.get(&draw.texture_id).and_then(Weak::upgrade) {
            return Some(texture);
        }
        let texture = Arc::new(Texture {
            width: draw.width,
            height: draw.height,
            // SAFETY: the native invariant on `Session`: the draw belongs to
            // the current frame, whose arrays are still valid.
            rgba: unsafe { native_slice(draw.rgba, draw.rgba_count) }.to_vec(),
        });
        self.textures
            .insert(draw.texture_id, Arc::downgrade(&texture));
        Some(texture)
    }
}
/// Copies one command of a native frame; its filter array is a frame array too.
fn owned_command(c: &NativeCommand) -> Result<Command> {
    let scissor = (c.has_scissor != 0).then_some(c.scissor);
    Ok(match c.tag {
        0 => Command::Draw(c.draw),
        1 => Command::PushLayer {
            id: c.source,
            scissor,
        },
        2 => Command::PopLayer,
        3 => {
            if c.filter_count > COMPOSITE_FILTER_LIMIT {
                return Err(Error("filter count exceeds limit".into()));
            }
            // SAFETY: the native invariant on `Session`: the command belongs
            // to the current frame, whose arrays are still valid.
            let filters = unsafe { native_slice(c.sigmas, c.filter_count) }
                .iter()
                .map(|&sigma| Filter::Blur { sigma })
                .collect();
            Command::Composite {
                source: c.source,
                destination: c.destination,
                blend: match c.operation {
                    0 => BlendMode::Blend,
                    1 => BlendMode::Replace,
                    _ => return Err(Error("unknown blend operation".into())),
                },
                filters,
                scissor,
            }
        }
        4 => Command::EnableClip(match c.operation {
            0 => false,
            1 => true,
            _ => return Err(Error("unknown clip enable value".into())),
        }),
        5 => Command::Clip {
            draw: c.draw,
            operation: match c.operation {
                0 => ClipOperation::Set,
                1 => ClipOperation::SetInverse,
                2 => ClipOperation::Intersect,
                _ => return Err(Error("unknown clip operation".into())),
            },
        },
        _ => return Err(Error("unknown native frame command".into())),
    })
}
/// C++ empty vectors may have null data pointers; Rust slices may not.
///
/// # Safety
/// When `count` is not zero, `pointer` addresses `count` initialized values
/// that stay valid and unmodified for `'a`.
unsafe fn native_slice<'a, T>(pointer: *const T, count: usize) -> &'a [T] {
    if count == 0 {
        &[]
    } else {
        // SAFETY: the caller's contract above; `count` is not zero.
        unsafe { std::slice::from_raw_parts(pointer, count) }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: the native invariant on `Session`: this is the only destruction.
        unsafe { jr_destroy(self.native.as_ptr()) };
    }
}
