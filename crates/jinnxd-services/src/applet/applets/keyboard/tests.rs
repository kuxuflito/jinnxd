//! Software keyboard against the recorded wire behaviour
//! (`tests/fixtures/applet-keyboard.jsonl`, recorded from a reference
//! implementation) and through the AM proxy, creator, accessor and storages.
use super::{responses, types};
use crate::applet::{
    am::{AmEnvironment, ProxyRoot, ProxyRootKind},
    configured::{AppletAnswers, ConfiguredProvider, KeyboardAnswer},
    context::AppletContext,
    library::AppletId,
    seams::Seams,
    state::AppletState,
    storage::StorageService,
};
use crate::application::AccountStore;
use crate::system::{power::PerformanceState, settings::SettingsState};
use jinnxd_ipc::{Message, Protocol, RequestContext, Service, ServiceObject, ServiceReply};
use jinnxd_memory::GuestMemory;
use serde_json::Value;
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicUsize, Ordering},
};

// The native receiving process fixture; its BSD/TLS conveniences are unused here.
#[expect(
    dead_code,
    reason = "these unit tests use native receiving memory without the shared BSD request helpers"
)]
mod receiver_fixture {
    use crate as jinnxd_services;
    include!("../../../../tests/support/network_receiver.rs");
}
use receiver_fixture::Receiver;

fn records(kind: &str) -> impl Iterator<Item = Value> + '_ {
    include_str!("../../../../../../tests/fixtures/applet-keyboard.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(move |record| record["kind"] == kind)
}
/// UTF-16 code units recorded as `[unit, repeat]` runs; `None` for a null string.
fn units(runs: &Value) -> Option<Vec<u16>> {
    let runs = runs.as_array()?;
    Some(
        runs.iter()
            .flat_map(|run| {
                std::iter::repeat_n(
                    run[0].as_u64().unwrap() as u16,
                    run[1].as_u64().unwrap() as usize,
                )
            })
            .collect(),
    )
}
/// Bytes recorded as their size and non-zero `[offset, hex]` chunks, or as a
/// SplitMix64 seed.
fn bytes(record: &Value) -> Vec<u8> {
    let mut data = vec![0; record["size"].as_u64().unwrap() as usize];
    if let Some(seed) = record["seed"].as_u64() {
        let mut state = seed;
        for chunk in data.chunks_mut(8) {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            chunk.copy_from_slice(&z.to_le_bytes()[..chunk.len()]);
        }
        return data;
    }
    for chunk in record["chunks"].as_array().unwrap() {
        let offset = chunk[0].as_u64().unwrap() as usize;
        let hex = chunk[1].as_str().unwrap();
        for (index, pair) in hex.as_bytes().chunks(2).enumerate() {
            data[offset + index] =
                u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
    }
    data
}

#[test]
fn guest_structures_parse_as_recorded() {
    let layout = |name: &str| {
        records("layout")
            .find(|record| record["struct"] == name)
            .unwrap()
    };
    let offset = |record: &Value, field: &str| record["offsets"][field].as_u64().unwrap() as usize;
    let config = layout("SoftwareKeyboardConfig");
    assert_eq!(config["size"], types::CONFIG_SIZE);
    for (field, expected) in [
        ("SubmitText", 4),
        ("InvalidCharFlag", 28),
        ("HeaderText", 36),
        ("SubtitleText", 166),
        ("GuideText", 424),
        ("StringLengthMax", 940),
        ("UseUtf8", 957),
        ("InitialStringLength", 964),
        ("CheckText", 976),
    ] {
        assert_eq!(offset(&config, field), expected, "{field}");
    }
    for (name, size, appear) in [
        (
            "SoftwareKeyboardCalc",
            types::CALC_SIZE,
            "SoftwareKeyboardAppear",
        ),
        (
            "SoftwareKeyboardCalcEx",
            types::CALC_EX_SIZE,
            "SoftwareKeyboardAppearEx",
        ),
    ] {
        let calc = layout(name);
        let appear = layout(appear);
        assert_eq!(calc["size"], size);
        assert_eq!(
            (offset(&calc, "InputText"), offset(&calc, "UseUtf8")),
            (32 + appear["size"].as_u64().unwrap() as usize, size - 68)
        );
        assert_eq!(offset(&appear, "CancelButtonDisabled"), 27);
        assert_eq!(offset(&appear, "InvalidChars"), 28);
        assert_eq!(offset(&appear, "UseNewLine"), 40);
    }
    let sizes = records("sizes").next().unwrap();
    assert_eq!(sizes["SoftwareKeyboardInitialize"], types::INITIALIZE_SIZE);
    assert_eq!(sizes["SoftwareKeyboardUserWord"], types::USER_WORD_SIZE);
    assert_eq!(
        sizes["SoftwareKeyboardCustomizeDic"],
        types::CUSTOMIZE_DIC_SIZE
    );
    assert_eq!(sizes["SoftwareKeyboardDictSet"], types::DICT_SET_SIZE);
    assert_eq!(
        sizes["CalcExAlternativeSize"],
        types::CALC_EX_ALTERNATIVE_SIZE
    );

    let int = |value: &Value| value.as_i64().unwrap();
    for record in records("config") {
        let parsed = types::KeyboardConfig::parse(&bytes(&record["input"]));
        let fields = &record["fields"];
        let name = &record["name"];
        assert_eq!(i64::from(parsed.mode), int(&fields["Mode"]), "{name}");
        assert_eq!(parsed.submit_text, units(&fields["SubmitText"]), "{name}");
        assert_eq!(
            i64::from(parsed.invalid_char_flag),
            int(&fields["InvalidCharFlag"])
        );
        assert_eq!(parsed.header_text, units(&fields["HeaderText"]), "{name}");
        assert_eq!(
            parsed.subtitle_text,
            units(&fields["SubtitleText"]),
            "{name}"
        );
        assert_eq!(parsed.guide_text, units(&fields["GuideText"]), "{name}");
        assert_eq!(
            i64::from(parsed.string_length_max),
            int(&fields["StringLengthMax"])
        );
        assert_eq!(
            i64::from(parsed.string_length_min),
            int(&fields["StringLengthMin"])
        );
        assert_eq!(
            i64::from(parsed.password_mode),
            int(&fields["PasswordMode"])
        );
        assert_eq!(parsed.use_utf8, fields["UseUtf8"] == true, "{name}");
        assert_eq!(
            i64::from(parsed.initial_string_offset),
            int(&fields["InitialStringOffset"])
        );
        assert_eq!(
            i64::from(parsed.initial_string_length),
            int(&fields["InitialStringLength"])
        );
        assert_eq!(parsed.check_text, fields["CheckText"] == true, "{name}");
    }
    for record in records("calc") {
        let parsed = types::Calc::parse(&bytes(&record["input"])).unwrap();
        let fields = &record["fields"];
        let appear = &fields["Appear"];
        let name = &record["name"];
        assert_eq!(parsed.flags, fields["Flags"].as_u64().unwrap(), "{name}");
        assert_eq!(
            i64::from(parsed.cursor_pos),
            int(&fields["CursorPos"]),
            "{name}"
        );
        assert_eq!(
            Some(parsed.input_text),
            units(&fields["InputText"]),
            "{name}"
        );
        assert_eq!(parsed.use_utf8, fields["UseUtf8"] == true, "{name}");
        assert_eq!(
            i64::from(parsed.appear.keyboard_mode),
            int(&appear["KeyboardMode"])
        );
        assert_eq!(
            Some(parsed.appear.ok_text),
            units(&appear["OkText"]),
            "{name}"
        );
        assert_eq!(
            parsed.appear.cancel_button_disabled,
            appear["CancelButtonDisabled"] == true
        );
        assert_eq!(
            i64::from(parsed.appear.invalid_chars),
            int(&appear["InvalidChars"])
        );
        assert_eq!(
            i64::from(parsed.appear.text_max_length),
            int(&appear["TextMaxLength"])
        );
        assert_eq!(
            i64::from(parsed.appear.text_min_length),
            int(&appear["TextMinLength"])
        );
        assert_eq!(
            parsed.appear.use_new_line,
            appear["UseNewLine"] == true,
            "{name}"
        );
    }
    for record in records("strip") {
        assert_eq!(
            Some(types::strip_control_codes(
                &units(&record["input"]).unwrap()
            )),
            units(&record["output"])
        );
    }
}

#[test]
fn responses_and_encodings_match_the_recording() {
    let mut cases = 0;
    for record in records("inline") {
        let text = units(&record["text"]).unwrap();
        let cursor = record["cursor"].as_u64().unwrap() as u32;
        let state = [
            responses::InlineState::Uninitialized,
            responses::InlineState::Initialized,
            responses::InlineState::Appearing,
            responses::InlineState::Shown,
            responses::InlineState::Disappearing,
        ][record["state"].as_u64().unwrap() as usize];
        for (builder, expected) in record["responses"].as_object().unwrap() {
            let actual = match builder.as_str() {
                "ChangedString" => responses::changed_string(&text, cursor, state, false),
                "ChangedStringUtf8" => responses::changed_string(&text, cursor, state, true),
                "DecidedEnter" => responses::decided_enter(&text, state, false),
                "DecidedEnterUtf8" => responses::decided_enter(&text, state, true),
                "FinishedInitialize" => responses::finished_initialize(state),
                "Default" => responses::default(state),
                "DecidedCancel" => responses::decided_cancel(state),
                "ReleasedUserWordInfo" => responses::released_user_word_info(state),
                other => panic!("unexpected builder {other}"),
            };
            assert_eq!(actual, bytes(expected), "{builder} {record}");
            cases += 1;
        }
    }
    assert_eq!(cases, 36);
    for record in records("foreground") {
        let actual = responses::foreground(
            &units(&record["text"]).unwrap(),
            record["utf8"] == true,
            record["accept"] == true,
            record["interactive"] == true,
        );
        match &record["output"] {
            Value::Null => assert!(actual.is_err(), "{}", record["message"]),
            output => assert_eq!(actual.unwrap(), bytes(output)),
        }
    }
    let encoding = records("encoding").next().unwrap();
    // Turning UTF-8 off selects the UTF-16 responses.
    assert_eq!(encoding["utf8_mode_off_selects_utf8"], false);
    assert_eq!(encoding["utf8_mode_on_selects_utf8"], true);
    // The initial text decode replaces a lone surrogate.
    assert_eq!(
        types::lossy(&[0xD83D, 0x41])
            .encode_utf16()
            .collect::<Vec<_>>(),
        units(&encoding["initial_text_lone_surrogate"]).unwrap()
    );
}

/// A receiving process, the AM environment and a library applet creator
/// obtained through `appletOE` and the application proxy.
struct Guest {
    receiver: Receiver,
    env: Arc<AmEnvironment>,
    creator: ServiceObject,
    root: std::path::PathBuf,
}
impl Drop for Guest {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
impl Guest {
    fn new(answers: AppletAnswers) -> Self {
        Self::with_provider(|accounts| Arc::new(ConfiguredProvider::new(answers, accounts)))
    }
    fn with_provider(
        make: impl FnOnce(Arc<AccountStore>) -> Arc<dyn crate::applet::provider::AppletProvider>,
    ) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "applet-keyboard-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let receiver = Receiver::new();
        let state = Arc::new(AppletState::boot(&crate::tests::fixture_wake()));
        let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
        let provider = make(accounts.clone());
        let env = Arc::new(AmEnvironment {
            applets: AppletContext::new(&receiver.server, provider, accounts, state.clone()),
            programs: crate::application::tests::programs(),
            state,
            settings: Arc::new(RwLock::new(SettingsState::default())),
            performance: Arc::new(Mutex::new(PerformanceState::default())),
            seams: Seams::default(),
            application_functions: None,
            target: jinnxd_content::GuestTarget::Nx1,
            graphics: None,
        });
        let mut guest = Self {
            receiver,
            env: env.clone(),
            creator: Arc::new(crate::application::empty::EmptyService),
            root,
        };
        let root_service = ProxyRoot::new(env, ProxyRootKind::Application);
        let proxy = guest.object(&root_service, 0, &[], vec![]);
        guest.creator = guest.object(&*proxy, 11, &[], vec![]);
        guest
    }
    /// One CMIF request with a handle descriptor (PID 0x51) and an optional
    /// send (`true`) or receive buffer.
    fn call(
        &mut self,
        service: &dyn Service,
        id: u32,
        data: &[u8],
        objects: Vec<ServiceObject>,
        buffer: Option<(bool, u64, u64)>,
    ) -> ServiceReply {
        let mut words = vec![
            4 | (u32::from(matches!(buffer, Some((true, ..)))) << 20)
                | (u32::from(matches!(buffer, Some((false, ..)))) << 24),
            ((32 + data.len()).div_ceil(4) as u32) | 1 << 31,
            1,
            0x51,
            0,
        ];
        if let Some((_, address, size)) = buffer {
            words.extend([
                size as u32,
                address as u32,
                (((address >> 32) as u32 & 15) << 28) | (((address >> 36) as u32 & 7) << 2),
            ]);
        }
        words.resize(64, 0);
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let message = Message::decode(&bytes).unwrap();
        service.dispatch(&mut RequestContext {
            protocol: Protocol::Cmif,
            command_id: id,
            data,
            message: &message,
            objects: objects.into_iter().map(Some).collect(),
            buffers: vec![],
            receive_buffers: vec![],
            host: &mut self.receiver,
            publication: None,
        })
    }
    fn object(
        &mut self,
        service: &dyn Service,
        id: u32,
        data: &[u8],
        objects: Vec<ServiceObject>,
    ) -> ServiceObject {
        let mut reply = self.call(service, id, data, objects, None);
        assert!(reply.fault.is_none(), "{:?}", reply.fault);
        assert_eq!(reply.result, 0);
        reply.objects.remove(0).unwrap()
    }
    fn keyboard(&mut self) -> ServiceObject {
        let creator = self.creator.clone();
        let mut args = AppletId::SOFTWARE_KEYBOARD.0.to_le_bytes().to_vec();
        args.extend(0i32.to_le_bytes());
        self.object(&*creator, 0, &args, vec![])
    }
    /// `CreateStorage` and `IStorageAccessor.Write` from guest memory.
    fn storage(&mut self, data: &[u8]) -> ServiceObject {
        let creator = self.creator.clone();
        let storage = self.object(&*creator, 10, &(data.len() as u64).to_le_bytes(), vec![]);
        let accessor = self.object(&*storage, 0, &[], vec![]);
        let heap = self.receiver.heap;
        self.receiver.memory.write(heap, data).unwrap();
        let written = self.call(
            &*accessor,
            10,
            &0u64.to_le_bytes(),
            vec![],
            Some((true, heap, data.len() as u64)),
        );
        assert_eq!(written.result, 0);
        storage
    }
    fn push(&mut self, accessor: &ServiceObject, command: u32, data: &[u8]) -> ServiceReply {
        let storage = self.storage(data);
        self.call(&**accessor, command, &[], vec![storage], None)
    }
    /// Pops every storage queued on output command 101 (normal) or 104 (interactive).
    fn pop_all(&mut self, accessor: &ServiceObject, command: u32) -> Vec<Vec<u8>> {
        let mut popped = Vec::new();
        loop {
            let mut reply = self.call(&**accessor, command, &[], vec![], None);
            if reply.result != 0 {
                return popped;
            }
            let storage = reply.objects.remove(0).unwrap();
            let storage = (storage.as_ref() as &dyn std::any::Any)
                .downcast_ref::<StorageService>()
                .unwrap();
            popped.push(storage.data().lock().unwrap().clone());
        }
    }
    fn event(&mut self, accessor: &ServiceObject, command: u32) -> u32 {
        self.call(&**accessor, command, &[], vec![], None)
            .copy_handles[0]
    }
    fn signaled(&self, handle: u32) -> bool {
        self.receiver
            .server
            .readable_event_from_handle(handle)
            .unwrap()
            .is_signaled()
    }
}

fn utf16(text: &str) -> Vec<u8> {
    text.encode_utf16().flat_map(u16::to_le_bytes).collect()
}
/// A foreground configuration with UTF-16 strings and the initial text at
/// offset 0x10 of the work buffer.
fn config(header: &str, min: i32, max: i32, check_text: bool) -> Vec<u8> {
    let mut config = vec![0; types::CONFIG_SIZE];
    let header = utf16(header);
    config[36..36 + header.len()].copy_from_slice(&header);
    config[940..944].copy_from_slice(&max.to_le_bytes());
    config[944..948].copy_from_slice(&min.to_le_bytes());
    config[960..964].copy_from_slice(&0x10i32.to_le_bytes());
    config[964..968].copy_from_slice(&4i32.to_le_bytes());
    config[976] = u8::from(check_text);
    config
}
fn work_buffer() -> Vec<u8> {
    let mut buffer = vec![0; 0x40];
    buffer[0x10..0x18].copy_from_slice(&utf16("Link"));
    buffer
}
fn foreground_result(accepted: bool, text: &str) -> Vec<u8> {
    let mut expected = vec![0; 0x7D8];
    expected[0] = u8::from(!accepted);
    let text = utf16(text);
    expected[4..4 + text.len()].copy_from_slice(&text);
    expected
}

#[test]
fn foreground_keyboard_configuration_answers_through_proxy() {
    let mut guest = Guest::new(AppletAnswers {
        keyboard: vec![
            KeyboardAnswer {
                header: Some("Name your horse".into()),
                text: "Epona the Swift".into(),
            },
            KeyboardAnswer {
                header: None,
                text: "Zelda".into(),
            },
        ],
        ..AppletAnswers::default()
    });

    // CheckText: the text goes out on the interactive channel first; the game's
    // verdict releases the normal result.
    let accessor = guest.keyboard();
    for data in [
        vec![0; 0x88],
        config("Name your\u{13} horse\r\n", 0, 9, true),
        work_buffer(),
    ] {
        assert_eq!(guest.push(&accessor, 100, &data).result, 0);
    }
    let state = guest.event(&accessor, 0);
    let interactive = guest.event(&accessor, 106);
    assert_eq!(guest.call(&*accessor, 10, &[], vec![], None).result, 0);
    assert!(guest.signaled(interactive) && !guest.signaled(state));
    let mut validation = vec![0; 0x7D4];
    validation[..8].copy_from_slice(&26u64.to_le_bytes());
    validation[8..26].copy_from_slice(&utf16("Epona the"));
    assert_eq!(guest.pop_all(&accessor, 104), [validation]);
    assert!(guest.pop_all(&accessor, 101).is_empty());
    assert_eq!(guest.push(&accessor, 103, &[0; 8]).result, 0);
    assert!(guest.signaled(state));
    assert_eq!(
        guest.pop_all(&accessor, 101),
        [foreground_result(true, "Epona the")]
    );

    // A configured text shorter than the minimum cancels with the initial text.
    let accessor = guest.keyboard();
    for data in [vec![0; 0x88], config("Other", 6, 0, false), work_buffer()] {
        guest.push(&accessor, 100, &data);
    }
    assert_eq!(guest.call(&*accessor, 10, &[], vec![], None).result, 0);
    assert_eq!(
        guest.pop_all(&accessor, 101),
        [foreground_result(false, "Link")]
    );

    // A short configuration keeps the defaults; without a work buffer the
    // initial text is empty, and an interactive push repeats the result.
    let mut guest = Guest::new(AppletAnswers::default());
    let accessor = guest.keyboard();
    for data in [vec![0; 0x88], vec![0; 0x10]] {
        guest.push(&accessor, 100, &data);
    }
    assert_eq!(guest.call(&*accessor, 10, &[], vec![], None).result, 0);
    assert_eq!(
        guest.pop_all(&accessor, 101),
        [foreground_result(false, "")]
    );
    guest.push(&accessor, 103, &[0; 8]);
    assert_eq!(
        guest.pop_all(&accessor, 101),
        [foreground_result(false, "")]
    );
}

fn calc(flags: u64, text: &str, utf8: bool) -> Vec<u8> {
    let mut request = 0xAu32.to_le_bytes().to_vec();
    let mut calc = vec![0; types::CALC_EX_SIZE];
    calc[8..16].copy_from_slice(&flags.to_le_bytes());
    let text = utf16(text);
    calc[144..144 + text.len()].copy_from_slice(&text);
    calc[1156] = u8::from(utf8);
    request.extend(calc);
    request
}

#[test]
fn inline_keyboard_decides_on_show_and_draws_transparent_layer() {
    use super::responses::{
        InlineState::*, changed_string, decided_enter, default, finished_initialize,
    };
    use types::calc_flags::*;
    let mut guest = Guest::new(AppletAnswers {
        keyboard: vec![KeyboardAnswer {
            header: None,
            text: "Ganon".into(),
        }],
        ..AppletAnswers::default()
    });
    let accessor = guest.keyboard();
    guest.push(&accessor, 100, &[0; 0x88]);
    guest.push(&accessor, 100, &[0, 0, 0, 0, 1, 1, 0, 0]);
    let state = guest.event(&accessor, 0);
    assert_eq!(guest.call(&*accessor, 10, &[], vec![], None).result, 0);
    let layer = guest.call(&*accessor, 160, &[], vec![], None).data;
    let layer = guest
        .env
        .applets
        .layers
        .get(i64::from_le_bytes(layer.try_into().unwrap()) as i32)
        .unwrap();

    guest.push(&accessor, 103, &calc(INITIALIZE | SET_UTF8_MODE, "", false));
    assert_eq!(
        guest.pop_all(&accessor, 104),
        [finished_initialize(Uninitialized), default(Initialized)]
    );

    // The CLI frontend enters its text and accepts as soon as the keyboard shows.
    let guest_text: Vec<u16> = "Link".encode_utf16().collect();
    let entered: Vec<u16> = "Ganon".encode_utf16().collect();
    guest.push(&accessor, 103, &calc(SET_INPUT_TEXT | APPEAR, "Link", true));
    assert_eq!(
        guest.pop_all(&accessor, 104),
        [
            changed_string(&guest_text, 4, Shown, false),
            default(Shown),
            changed_string(&entered, 5, Shown, false),
            decided_enter(&entered, Disappearing, false),
            default(Disappearing),
            default(Initialized),
        ]
    );

    // Unknown requests answer with the default response; UTF-8 mode switches
    // the string responses.
    guest.push(&accessor, 103, &0x30u32.to_le_bytes());
    guest.push(
        &accessor,
        103,
        &calc(SET_UTF8_MODE | APPEAR_TRIGGER, "", true),
    );
    assert_eq!(
        guest.pop_all(&accessor, 104),
        [
            default(Initialized),
            changed_string(&entered, 5, Shown, true),
            default(Shown),
            changed_string(&entered, 5, Shown, true),
            decided_enter(&entered, Disappearing, true),
            default(Disappearing),
            default(Initialized),
        ]
    );

    // The layer image is transparent over whole rows.
    let surface = crate::applet::layers::LayerSurface {
        width: 1280,
        height: 720,
        pitch: 5120,
        size: 0x3C0000 + 0x1000,
    };
    let mut pixels = vec![0xAB; surface.size as usize];
    assert!(layer.draw(&surface, &mut pixels));
    let rows = 5120 * (surface.size as usize / 5120);
    assert!(pixels[..rows].iter().all(|&byte| byte == 0));
    assert!(pixels[rows..].iter().all(|&byte| byte == 0xAB));

    // Finalize destroys the frontend and signals the state change.
    assert!(!guest.signaled(state));
    guest.push(&accessor, 103, &4u32.to_le_bytes());
    assert!(guest.signaled(state));
    assert!(guest.pop_all(&accessor, 104).is_empty());
    assert!(!layer.draw(&surface, &mut pixels));
    let reply = guest.push(&accessor, 103, &calc(SET_INPUT_TEXT, "Zelda", false));
    assert!(reply.fault.is_some());

    // Without configured text the keyboard cancels.
    let mut guest = Guest::new(AppletAnswers::default());
    let accessor = guest.keyboard();
    guest.push(&accessor, 100, &[0; 0x88]);
    guest.push(&accessor, 100, &[0; 8]);
    guest.call(&*accessor, 10, &[], vec![], None);
    guest.push(&accessor, 103, &calc(APPEAR, "", false));
    assert_eq!(
        guest.pop_all(&accessor, 104),
        [
            changed_string(&[], 0, Shown, false),
            default(Shown),
            responses::decided_cancel(Disappearing),
            default(Disappearing),
            default(Initialized),
        ]
    );
}

mod options {
    use super::*;
    use crate::applet::provider::*;

    #[derive(Default)]
    struct Observed {
        foreground: Mutex<Vec<TextInputRequest>>,
        inline: Mutex<Vec<InlineKeyboardView>>,
        events: Mutex<Option<InlineEvents>>,
    }
    struct Provider(Arc<Observed>);
    impl AppletProvider for Provider {
        fn select_user(&self, _: UserSelectRequest, _: Reply<UserSelection>) {}
        fn controller_support(
            &self,
            _: ControllerSupportRequest,
            _: Reply<ControllerSupportAnswer>,
        ) {
        }
        fn text_input(&self, request: TextInputRequest, _: Reply<TextInputAnswer>) {
            self.0.foreground.lock().unwrap().push(request);
        }
        fn inline_keyboard(&self, _: InlineKeyboardOpen) -> Box<dyn InlineKeyboardFrontend> {
            Box::new(Inline(self.0.clone()))
        }
        fn show_error(&self, _: ErrorReport, _: Reply<ErrorAcknowledgement>) {}
        fn web_session(&self, _: WebRequest, _: Reply<WebExit>) {}
        fn amiibo_settings(&self, _: AmiiboSettingsRequest, _: Reply<AmiiboSettingsAnswer>) {}
    }
    struct Inline(Arc<Observed>);
    impl InlineKeyboardFrontend for Inline {
        fn update(&mut self, view: &InlineKeyboardView, events: &InlineEvents) {
            self.0.inline.lock().unwrap().push(view.clone());
            *self.0.events.lock().unwrap() = Some(events.clone());
        }
    }
    fn observed() -> (Guest, Arc<Observed>) {
        let observed = Arc::new(Observed::default());
        let provider = Arc::new(Provider(observed.clone()));
        (Guest::with_provider(|_| provider), observed)
    }

    #[test]
    fn foreground_wire_options_keep_versioned_cancellation() {
        let (mut guest, observed) = observed();
        for (version, size, expected_cancel) in [
            (0x8000du32, 0x4c8, true),
            (0x6000b, 0x4c8, false),
            (0x8000d, 0x3e0, false),
        ] {
            let accessor = guest.keyboard();
            let mut launch = vec![0; 32];
            launch[..4].copy_from_slice(&1u32.to_le_bytes());
            launch[4..8].copy_from_slice(&32u32.to_le_bytes());
            launch[8..12].copy_from_slice(&version.to_le_bytes());
            let mut data = config("", 0, 32, false);
            data.resize(size, 0);
            data[22..24].copy_from_slice(&u16::from(b'+').to_le_bytes());
            data[24..26].copy_from_slice(&0xd800u16.to_le_bytes());
            data[952..956].copy_from_slice(&1u32.to_le_bytes());
            data[956] = 1;
            if size > 0x4b5 {
                data[0x4b5] = 1;
            }
            for data in [launch, data, work_buffer()] {
                guest.push(&accessor, 100, &data);
            }
            assert_eq!(guest.call(&*accessor, 10, &[], vec![], None).result, 0);
            let requests = observed.foreground.lock().unwrap();
            let request = requests.last().unwrap();
            assert!(request.start_at_beginning && request.text_box && request.multiline);
            assert_eq!(request.numeric_symbols.chars().collect::<Vec<_>>(), ['+']);
            assert_eq!(request.cancel_disabled, expected_cancel);
        }
    }

    #[test]
    fn inline_wire_symbols_and_capacity_reach_frontend_and_guest() {
        let (mut guest, observed) = observed();
        let accessor = guest.keyboard();
        for data in [vec![0; 0x88], vec![0; 8]] {
            guest.push(&accessor, 100, &data);
        }
        guest.call(&*accessor, 10, &[], vec![], None);
        for size in [types::CALC_SIZE, types::CALC_EX_SIZE] {
            let mut request = vec![0; size + 4];
            request[..4].copy_from_slice(&0xau32.to_le_bytes());
            request[12..20].copy_from_slice(
                &(types::calc_flags::INITIALIZE | types::calc_flags::APPEAR).to_le_bytes(),
            );
            request[58..60].copy_from_slice(&u16::from(b'-').to_le_bytes());
            request[60..62].copy_from_slice(&u16::from(b'-').to_le_bytes());
            request[76] = 1;
            guest.push(&accessor, 103, &request);
            let views = observed.inline.lock().unwrap();
            let view = views.last().unwrap();
            assert_eq!(
                view.appearance.numeric_symbols.chars().collect::<Vec<_>>(),
                ['-']
            );
            assert!(view.appearance.new_line);
        }
        let events = observed.events.lock().unwrap().clone().unwrap();
        let text = format!("{}🎮", "x".repeat(499));
        events.change_text(&text, 501);
        let views = observed.inline.lock().unwrap();
        let view = views.last().unwrap();
        assert_eq!(view.text.encode_utf16().count(), 499);
        assert_eq!(view.cursor, 499);
        drop(views);
        assert!(!guest.pop_all(&accessor, 104).is_empty());
    }
}
