//! Library applet round trips: `appletOE` proxy as a domain, creator, input
//! storages written through `IStorageAccessor`, `Start`, events and popped
//! output read back through `IStorageAccessor`.
use super::{Fixture, domain_buffers};
use crate::applet::{
    configured::{AppletAnswers, ConfiguredProvider},
    library::AppletId,
    provider::*,
    result,
    seams::{
        AmiiboScan, AmiiboTags, NpadAssignment, NpadValidation, Seams, SystemContent, Unavailable,
    },
};
use crate::application::{AccountStore, UserId};
use crate::system::settings::language_code;
use jinnxd_ipc::{DispatchOutcome, ServiceFault, ServiceResponse, ServiceSession};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Send (type-A) and receive (type-B) buffers: fixture memory offset and size.
type Buffers<'a> = (&'a [(u32, u32)], &'a [(u32, u32)]);

/// A domain application proxy and its library applet creator.
struct Applets {
    proxy: ServiceSession,
    creator: u32,
}
impl Applets {
    fn open(f: &mut Fixture) -> Self {
        f.host.memory = vec![0; 0x4000];
        let mut proxy = f.proxy(b"appletOE", 0);
        // ConvertCurrentObjectToDomain.
        let mut control = vec![0; 8 + 32];
        control[..4].copy_from_slice(&5u32.to_le_bytes());
        control[4..8].copy_from_slice(&8u32.to_le_bytes());
        control[16..20].copy_from_slice(&0x49434653u32.to_le_bytes());
        let reply = super::domain_call(f, &mut proxy, &control);
        let root = u32::from_le_bytes(reply.reply.data[..4].try_into().unwrap());
        let mut applets = Self { proxy, creator: 0 };
        applets.creator = applets.object(f, root, 11, &[], &[]);
        applets
    }
    fn outcome(
        &mut self,
        f: &mut Fixture,
        target: u32,
        command: u32,
        data: &[u8],
        objects: &[u32],
        buffers: Buffers<'_>,
    ) -> DispatchOutcome {
        let bytes = domain_buffers(target, command, data, objects, buffers.0, buffers.1);
        let message = jinnxd_ipc::Message::decode(&bytes).unwrap();
        self.proxy.dispatch(
            &message,
            jinnxd_ipc::CmifAlignment::MessageStart,
            &mut f.host,
        )
    }
    fn request(
        &mut self,
        f: &mut Fixture,
        target: u32,
        command: u32,
        data: &[u8],
        objects: &[u32],
    ) -> ServiceResponse {
        match self.outcome(f, target, command, data, objects, (&[], &[])) {
            DispatchOutcome::Reply(reply) => reply,
            _ => panic!("expected a domain reply"),
        }
    }
    fn object(
        &mut self,
        f: &mut Fixture,
        target: u32,
        command: u32,
        data: &[u8],
        objects: &[u32],
    ) -> u32 {
        let reply = self.request(f, target, command, data, objects);
        assert_eq!(reply.reply.result, 0);
        reply.domain_objects.unwrap()[0]
    }
    fn create(&mut self, f: &mut Fixture, id: AppletId) -> u32 {
        let mut args = id.0.to_le_bytes().to_vec();
        args.extend(0i32.to_le_bytes());
        self.object(f, self.creator, 0, &args, &[])
    }
    /// `CreateStorage`, `Open`, `Write` and `PushInData`.
    fn push(&mut self, f: &mut Fixture, accessor: u32, data: &[u8]) {
        let storage = self.object(f, self.creator, 10, &(data.len() as u64).to_le_bytes(), &[]);
        let writer = self.object(f, storage, 0, &[], &[]);
        f.host.memory[..data.len()].copy_from_slice(data);
        let send = [(0, data.len() as u32)];
        let DispatchOutcome::Reply(written) =
            self.outcome(f, writer, 10, &0u64.to_le_bytes(), &[], (&send, &[]))
        else {
            panic!("storage write failed");
        };
        assert_eq!(written.reply.result, 0);
        assert_eq!(
            self.request(f, accessor, 100, &[], &[storage]).reply.result,
            0
        );
    }
    /// `PopOutData`, `Open`, `GetSize` and `Read`; `None` for `NotAvailable`.
    fn pop(&mut self, f: &mut Fixture, accessor: u32) -> Option<Vec<u8>> {
        let reply = self.request(f, accessor, 101, &[], &[]);
        if reply.reply.result == result::NOT_AVAILABLE {
            return None;
        }
        let storage = reply.domain_objects.unwrap()[0];
        let reader = self.object(f, storage, 0, &[], &[]);
        let size = i64::from_le_bytes(
            self.request(f, reader, 0, &[], &[]).reply.data[..8]
                .try_into()
                .unwrap(),
        );
        let receive = [(0, size as u32)];
        let DispatchOutcome::Reply(read) =
            self.outcome(f, reader, 11, &0u64.to_le_bytes(), &[], (&[], &receive))
        else {
            panic!("storage read failed");
        };
        assert_eq!(read.reply.result, 0);
        Some(f.host.memory[..size as usize].to_vec())
    }
    fn start(&mut self, f: &mut Fixture, accessor: u32) -> DispatchOutcome {
        self.outcome(f, accessor, 10, &[], &[], (&[], &[]))
    }
    fn started(&mut self, f: &mut Fixture, accessor: u32) {
        match self.start(f, accessor) {
            DispatchOutcome::Reply(reply) => assert_eq!(reply.reply.result, 0),
            _ => panic!("Start faulted"),
        }
    }
    /// Signalled state of the accessor's state-changed and output events.
    fn events(&mut self, f: &mut Fixture, accessor: u32) -> (bool, bool) {
        let state = self.request(f, accessor, 0, &[], &[]).reply.copy_handles[0];
        let output = self.request(f, accessor, 105, &[], &[]).reply.copy_handles[0];
        (
            f.readable(state).is_signaled(),
            f.readable(output).is_signaled(),
        )
    }
}

fn faulted_on(outcome: DispatchOutcome) -> String {
    match outcome {
        DispatchOutcome::Fault(ServiceFault::Native(error)) => {
            error.downcast_ref::<Unavailable>().unwrap().0.to_owned()
        }
        _ => panic!("expected a missing-owner fault"),
    }
}

fn common_arguments(applet_version: u32) -> Vec<u8> {
    let mut data = vec![0; 32];
    data[8..12].copy_from_slice(&applet_version.to_le_bytes());
    data
}

/// Records requests and answers like an interactive frontend would.
#[derive(Default)]
struct Recorder {
    errors: Mutex<Vec<ErrorReport>>,
    controller_requests: Mutex<Vec<ControllerSupportRequest>>,
    scan_prompts: Mutex<usize>,
    cancel_controller: bool,
    cancel_cabinet: bool,
    defer_cabinet: bool,
    cabinet: Mutex<Option<(AmiiboSettingsRequest, Reply<AmiiboSettingsAnswer>)>>,
}
impl AppletProvider for Recorder {
    fn select_user(&self, _: UserSelectRequest, reply: Reply<UserSelection>) {
        reply.send(UserSelection::Cancelled);
    }
    fn controller_support(
        &self,
        request: ControllerSupportRequest,
        reply: Reply<ControllerSupportAnswer>,
    ) {
        self.controller_requests.lock().unwrap().push(request);
        reply.send(if self.cancel_controller {
            ControllerSupportAnswer::Cancelled
        } else {
            ControllerSupportAnswer::Continued
        });
    }
    fn text_input(&self, _: TextInputRequest, _: Reply<TextInputAnswer>) {}
    fn inline_keyboard(&self, _: InlineKeyboardOpen) -> Box<dyn InlineKeyboardFrontend> {
        unimplemented!("no inline keyboard in these tests")
    }
    fn show_error(&self, report: ErrorReport, reply: Reply<ErrorAcknowledgement>) {
        self.errors.lock().unwrap().push(report);
        reply.send(ErrorAcknowledgement);
    }
    fn web_session(&self, _: WebRequest, reply: Reply<WebExit>) {
        reply.send(WebExit::cancelled());
    }
    fn amiibo_settings(&self, request: AmiiboSettingsRequest, reply: Reply<AmiiboSettingsAnswer>) {
        if self.defer_cabinet {
            *self.cabinet.lock().unwrap() = Some((request, reply));
            return;
        }
        if !self.cancel_cabinet {
            reply.send(AmiiboSettingsAnswer::Renamed {
                nickname: "Player".into(),
            });
        }
    }
    fn amiibo_scan_prompt(&self) {
        *self.scan_prompts.lock().unwrap() += 1;
    }
}
fn recording(seams: Seams) -> (Fixture, Arc<Recorder>) {
    let recorder = Arc::new(Recorder::default());
    let provider = recorder.clone();
    (
        Fixture::build(seams, None, move |_| provider as Arc<dyn AppletProvider>),
        recorder,
    )
}

#[test]
fn user_selection_returns_the_configured_user_through_the_proxy() {
    let user = UserId([5, 6]);
    let mut f = Fixture::build(
        Seams::default(),
        None,
        move |accounts: Arc<AccountStore>| {
            accounts.add_user(user, "Second", Vec::new()).unwrap();
            let answers = AppletAnswers {
                user: Some(user),
                ..AppletAnswers::default()
            };
            Arc::new(ConfiguredProvider::new(answers, accounts))
        },
    );
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::PLAYER_SELECT);
    applets.push(&mut f, accessor, &common_arguments(0x20000));
    applets.push(&mut f, accessor, &user_select_settings(0));
    let messages = f.env.state.message_event().clone();
    messages.clear();
    assert_eq!(applets.events(&mut f, accessor), (false, false));
    applets.started(&mut f, accessor);
    assert_eq!(applets.events(&mut f, accessor), (true, true));
    assert!(messages.is_signaled(), "focus returned");
    let mut expected = 0u64.to_le_bytes().to_vec();
    expected.extend(user.to_bytes());
    assert_eq!(applets.pop(&mut f, accessor), Some(expected));
    assert_eq!(applets.pop(&mut f, accessor), None);

    // A mode without a screen answers with the user the game started with,
    // without asking the provider (which would cancel).
    let (mut f, _) = recording(Seams::default());
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::PLAYER_SELECT);
    applets.push(&mut f, accessor, &common_arguments(0x20000));
    applets.push(&mut f, accessor, &user_select_settings(2));
    applets.started(&mut f, accessor);
    let mut expected = 0u64.to_le_bytes().to_vec();
    expected.extend(UserId::DEFAULT.to_bytes());
    assert_eq!(applets.pop(&mut f, accessor), Some(expected));
}

/// `PselUiSettings` for `mode` with no invalid users.
fn user_select_settings(mode: u32) -> Vec<u8> {
    let mut settings = vec![0; 0xa0];
    settings[..4].copy_from_slice(&mode.to_le_bytes());
    settings
}

struct Messages(HashMap<String, Vec<u8>>);
impl SystemContent for Messages {
    fn read_system_data(&self, title_id: u64, path: &str) -> Result<Option<Vec<u8>>, ServiceFault> {
        assert_eq!(title_id, 0x0100000000000801);
        Ok(self.0.get(path).cloned())
    }
}
fn utf16(text: &str) -> Vec<u8> {
    text.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

#[test]
fn error_applet_shows_message_and_details_through_the_proxy() {
    let messages = Messages(HashMap::from([
        (
            "/2162/0001/en-US_DlgMsg".to_owned(),
            utf16("Bad\u{1}xx thing\0"),
        ),
        ("/2162/0001/en-US_DlgBtn".to_owned(), utf16("Details\r\nOK")),
        ("/2162/0001/en-US_FlvMsg".to_owned(), utf16("More")),
    ]));
    let (mut f, recorder) = recording(Seams {
        system_content: Some(Arc::new(messages)),
        ..Seams::default()
    });
    f.env.settings.write().unwrap().language_code = language_code(1).unwrap();
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::ERROR);
    applets.push(&mut f, accessor, &common_arguments(0x20000));
    // ErrorCommonArg with MessageFlag 0: the result 0x2A2 selects 2162-0001.
    let mut error = vec![0; 8 + 12];
    error[8 + 8..].copy_from_slice(&0x2a2u32.to_le_bytes());
    applets.push(&mut f, accessor, &error);
    let messages = f.env.state.message_event().clone();
    messages.clear();
    applets.started(&mut f, accessor);
    assert_eq!(applets.events(&mut f, accessor), (true, false));
    assert_eq!(applets.pop(&mut f, accessor), None);
    assert!(!messages.is_signaled(), "the error applet returns no focus");
    let errors = recorder.errors.lock().unwrap();
    let kind = ErrorKind::Common {
        module: 2162,
        description: 1,
    };
    assert_eq!(
        *errors,
        [ErrorReport {
            kind,
            message: ErrorPage {
                title: "Error Code: 2162-0001".into(),
                message: "\nBad thing".into(),
                buttons: vec!["Details".into(), "OK".into()],
            },
            details: ErrorPage {
                title: "Details: 2162-0001".into(),
                message: "\nMore".into(),
                buttons: Vec::new(),
            },
            language: "en-US".into(),
        }]
    );
    drop(errors);

    // Without the system-content owner, starting the applet faults.
    let (mut f, _) = recording(Seams::default());
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::ERROR);
    applets.push(&mut f, accessor, &common_arguments(0));
    applets.push(&mut f, accessor, &error);
    assert_eq!(
        faulted_on(applets.start(&mut f, accessor)),
        "system content"
    );
}

#[test]
fn application_errors_offer_details_only_with_details_text() {
    for (details, buttons) in [("", vec!["OK"]), ("Why", vec!["Details", "OK"])] {
        let (mut f, recorder) = recording(Seams::default());
        let mut applets = Applets::open(&mut f);
        let accessor = applets.create(&mut f, AppletId::ERROR);
        applets.push(&mut f, accessor, &common_arguments(0x20000));
        // ErrorCommonHeader type 2, then ApplicationErrorArg (number, language
        // code, two 0x800 texts) 4508.
        let mut error = vec![0; 8 + 4 + 8 + 0x800 + 0x800];
        error[0] = 2;
        error[8..12].copy_from_slice(&4508u32.to_le_bytes());
        error[20..24].copy_from_slice(b"Lost");
        error[20 + 0x800..20 + 0x800 + details.len()].copy_from_slice(details.as_bytes());
        applets.push(&mut f, accessor, &error);
        applets.started(&mut f, accessor);
        assert_eq!(applets.events(&mut f, accessor), (true, false));
        let errors = recorder.errors.lock().unwrap();
        let [report] = errors.as_slice() else {
            panic!("one report: {errors:?}")
        };
        assert_eq!(report.kind, ErrorKind::Application { number: 4508 });
        assert_eq!(report.message.message, "\nLost");
        assert_eq!(report.message.buttons, buttons);
        assert_eq!(report.details.message, format!("\n{details}"));
        assert_eq!(report.details.buttons, buttons[1..]);
    }
}

#[test]
fn web_applets_report_the_exit_button_through_the_proxy() {
    let mut f = super::Fixture::new(Seams::default());
    let mut applets = Applets::open(&mut f);
    let url = b"https://example.invalid/";
    let mut arguments = vec![1, 0, 0, 0, 5, 0, 0, 0, 1, 0, url.len() as u8, 0, 0, 0, 0, 0];
    arguments.extend(url);
    // The guest's shim kind and applet version select the output format.
    for (id, shim, version, expected_len) in [
        (AppletId::LIB_APPLET_WEB, 5, 0x80000, 0x2000),
        (AppletId::LIB_APPLET_SHOP, 1, 0x80000, 0x1010),
    ] {
        arguments[4] = shim;
        let accessor = applets.create(&mut f, id);
        applets.push(&mut f, accessor, &common_arguments(version));
        applets.push(&mut f, accessor, &arguments);
        applets.started(&mut f, accessor);
        assert_eq!(applets.events(&mut f, accessor), (true, true));
        let output = applets.pop(&mut f, accessor).unwrap();
        assert_eq!(output.len(), expected_len);
        if expected_len == 0x2000 {
            // One ExitReason output with ExitButton for the web shim.
            assert_eq!(
                output[..20],
                [1, 0, 0, 0, 5, 0, 0, 0, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            );
        }
        assert!(output[20..].iter().all(|&b| b == 0));
    }
}

/// Always a valid assignment; counts the validations.
#[derive(Default)]
struct Npads(Mutex<u32>);
impl NpadAssignment for Npads {
    fn validate(&self, min: i32, max: i32, styles: u32) -> NpadValidation {
        assert_eq!((min, max, styles), (1, 1, 3));
        *self.0.lock().unwrap() += 1;
        NpadValidation {
            valid: true,
            configured_count: 1,
            primary_index: 8,
        }
    }
    fn supported_players(&self) -> Vec<u32> {
        vec![0, 8]
    }
}

#[test]
fn controller_prompt_checks_continue_and_rejects_unknown_args() {
    let npads = Arc::new(Npads::default());
    let (mut f, recorder) = recording(Seams {
        npads: Some(npads.clone()),
        ..Seams::default()
    });
    f.env.settings.write().unwrap().docked = true;
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::CONTROLLER);
    let mut private = vec![0; 20];
    private[4..8].copy_from_slice(&540u32.to_le_bytes());
    private[12..16].copy_from_slice(&3u32.to_le_bytes());
    // Pre-7 argument: players 2..4 in single mode (clamped to 1..1), with
    // identification colours and explanation texts.
    let mut arg = vec![0; 540];
    arg[..7].copy_from_slice(&[2, 4, 0, 0, 0, 1, 1]);
    arg[7..11].copy_from_slice(&0x80ff_0000u32.to_le_bytes());
    arg[23] = 1;
    arg[24..29].copy_from_slice(b"Mario");
    for data in [&[0u8; 8][..], &private, &arg] {
        applets.push(&mut f, accessor, data);
    }
    applets.started(&mut f, accessor);
    // Asked although the assignment is already valid; validated only after
    // Continue.
    assert_eq!(*npads.0.lock().unwrap(), 1);
    let requests = recorder.controller_requests.lock().unwrap().clone();
    assert_eq!(
        requests,
        [ControllerSupportRequest {
            min_players: 1,
            max_players: 1,
            single_mode: true,
            supported_styles: 3,
            supported_players: vec![0, 8],
            docked: true,
            identification_colors: vec![0x80ff_0000, 0, 0, 0],
            explain_texts: vec!["Mario".into(), String::new(), String::new(), String::new()],
        }]
    );
    let output = applets.pop(&mut f, accessor).unwrap();
    // Count 1, handheld (NpadIdType 0x20), result 0, in 144 bytes.
    assert_eq!(output.len(), 144);
    assert_eq!(output[..12], [1, 0, 0, 0, 0x20, 0, 0, 0, 0, 0, 0, 0]);

    // An argument of another size is cancelled without asking.
    let accessor = applets.create(&mut f, AppletId::CONTROLLER);
    let mut unknown = private.clone();
    unknown[4..8].copy_from_slice(&541u32.to_le_bytes());
    for data in [&[0u8; 8][..], &unknown, &arg] {
        applets.push(&mut f, accessor, data);
    }
    applets.started(&mut f, accessor);
    let output = applets.pop(&mut f, accessor).unwrap();
    assert_eq!(output[..12], [0, 0, 0, 0, 0x10, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(recorder.controller_requests.lock().unwrap().len(), 1);
    assert_eq!(*npads.0.lock().unwrap(), 1);

    // Without the HID owner, validation faults instead of reporting success.
    let (mut f, _) = recording(Seams::default());
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::CONTROLLER);
    for data in [&[0u8; 8][..], &private, &arg] {
        applets.push(&mut f, accessor, data);
    }
    assert_eq!(
        faulted_on(applets.start(&mut f, accessor)),
        "controller assignment (HID)"
    );
}

/// Reports `configured` controllers, never a valid assignment.
struct Configured {
    configured: i32,
    validated: Mutex<Vec<(i32, i32)>>,
}
impl NpadAssignment for Configured {
    fn validate(&self, min: i32, max: i32, _: u32) -> NpadValidation {
        self.validated.lock().unwrap().push((min, max));
        NpadValidation {
            valid: false,
            configured_count: self.configured,
            primary_index: 0,
        }
    }
    fn supported_players(&self) -> Vec<u32> {
        (0..8).collect()
    }
}

#[test]
fn controller_request_caps_version_and_answers_continue_once() {
    // (argument size, header min, header max) and the range the screen gets.
    for ((size, min, max), (expected_min, expected_max)) in [
        ((540, 2, 6), (2, 4)),
        ((1072, 3, 0), (1, 1)),
        ((1072, -1, 9), (0, 8)),
    ] {
        let npads = Arc::new(Configured {
            configured: 6,
            validated: Mutex::new(Vec::new()),
        });
        let (mut f, recorder) = recording(Seams {
            npads: Some(npads.clone()),
            ..Seams::default()
        });
        let mut applets = Applets::open(&mut f);
        let accessor = applets.create(&mut f, AppletId::CONTROLLER);
        let mut private = vec![0; 20];
        private[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        private[12..16].copy_from_slice(&1u32.to_le_bytes());
        let mut arg = vec![0; size];
        arg[..2].copy_from_slice(&[min as u8, max as u8]);
        for data in [&[0u8; 8][..], &private, &arg] {
            applets.push(&mut f, accessor, data);
        }
        applets.started(&mut f, accessor);
        let requests = recorder.controller_requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 1, "Continue never shows the screen again");
        assert_eq!(
            (requests[0].min_players, requests[0].max_players),
            (expected_min, expected_max)
        );
        assert_eq!(
            *npads.validated.lock().unwrap(),
            [(expected_min, expected_max)]
        );
        let output = applets.pop(&mut f, accessor).unwrap();
        assert_eq!(i32::from(output[0]), 6.min(expected_max));
    }
}

/// Holds the scan reply for the test.
#[derive(Default)]
struct Tags {
    search: Mutex<Option<Reply<AmiiboScan>>>,
    renamed: Mutex<Vec<(String, String)>>,
    ended: Mutex<usize>,
}
impl AmiiboTags for Tags {
    fn open_settings(&self) -> Result<u64, ServiceFault> {
        Ok(1)
    }
    fn complete_settings(
        &self,
        _: u64,
        _: AmiiboOperation,
        _: &str,
        _: Option<&str>,
    ) -> Result<Vec<u8>, ServiceFault> {
        unreachable!("legacy nickname test")
    }
    fn close_settings(&self, _: u64) {}
    fn begin_search(&self, found: Reply<AmiiboScan>) -> Result<(), ServiceFault> {
        *self.search.lock().unwrap() = Some(found);
        Ok(())
    }
    fn update_nickname(&self, amiibo_id: &str, nickname: &str) -> Result<(), ServiceFault> {
        self.renamed
            .lock()
            .unwrap()
            .push((amiibo_id.into(), nickname.into()));
        Ok(())
    }
    fn end_search(&self) -> Result<(), ServiceFault> {
        *self.ended.lock().unwrap() += 1;
        Ok(())
    }
}

#[test]
fn cabinet_renames_the_scanned_amiibo_after_start_returns() {
    let tags = Arc::new(Tags::default());
    let (mut f, recorder) = recording(Seams {
        amiibo: Some(tags.clone()),
        ..Seams::default()
    });
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::CABINET);
    let mut start = vec![0; 424];
    start[100..104].copy_from_slice(&[9, 9, 9, 9]);
    applets.push(&mut f, accessor, &[0; 8]);
    applets.push(&mut f, accessor, &start);
    applets.started(&mut f, accessor);
    // Waiting for the scan: no output, no completion, no busy service thread.
    assert_eq!(applets.events(&mut f, accessor), (false, false));
    assert_eq!(*recorder.scan_prompts.lock().unwrap(), 1);
    let reply = tags.search.lock().unwrap().take().unwrap();
    std::thread::spawn(move || reply.send(AmiiboScan::Found("tag".into())))
        .join()
        .unwrap();
    assert_eq!(applets.events(&mut f, accessor), (true, true));
    // A real nickname answer is applied only after a scan.
    assert_eq!(
        *tags.renamed.lock().unwrap(),
        [("tag".to_owned(), "Player".to_owned())]
    );
    let output = applets.pop(&mut f, accessor).unwrap();
    assert_eq!((output.len(), output[0]), (392, 4));
    assert_eq!(output[100..104], [9, 9, 9, 9]);
    assert_eq!(&output[100 + 0x5c..100 + 0x5c + 7], b"Player\0");
    assert_eq!(
        applets.request(&mut f, accessor, 30, &[], &[]).reply.result,
        0
    );
    assert_eq!(*tags.ended.lock().unwrap(), 1);

    // A configured nickname answer cannot confirm an erase operation.
    let accessor = applets.create(&mut f, AppletId::CABINET);
    start[1] = 1;
    applets.push(&mut f, accessor, &[0; 8]);
    applets.push(&mut f, accessor, &start);
    applets.started(&mut f, accessor);
    let output = applets.pop(&mut f, accessor).unwrap();
    assert!(output.iter().all(|&b| b == 0));

    // Without the NFP owner the nickname flow faults instead of waiting.
    let (mut f, _) = recording(Seams::default());
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::CABINET);
    start[1] = 0;
    applets.push(&mut f, accessor, &[0; 8]);
    applets.push(&mut f, accessor, &start);
    assert_eq!(
        faulted_on(applets.start(&mut f, accessor)),
        "amiibo tags (NFP)"
    );
}

#[test]
fn cabinet_confirmed_answer_mutates_target_and_returns_tag() {
    use crate::nfc::NfcState;
    let root = std::env::temp_dir().join(format!("cabinet-target-{}", std::process::id()));
    let accounts = Arc::new(AccountStore::open(&root, None).unwrap());
    let nfc = Arc::new(NfcState::new(&root, root.join("key_retail.bin"), accounts).unwrap());
    let recorder = Arc::new(Recorder {
        defer_cabinet: true,
        ..Default::default()
    });
    let provider = recorder.clone();
    let mut f = Fixture::build(
        Seams {
            amiibo: Some(nfc.clone()),
            ..Default::default()
        },
        None,
        move |_| provider,
    );
    let mut applets = Applets::open(&mut f);
    let figure = "0123456789ABCDEF";
    for (mode, expected) in [(0, 6), (3, 2)] {
        let accessor = applets.create(&mut f, AppletId::CABINET);
        let mut start = vec![0; 424];
        start[1] = mode;
        applets.push(&mut f, accessor, &[0; 8]);
        applets.push(&mut f, accessor, &start);
        applets.started(&mut f, accessor);
        assert_eq!(applets.events(&mut f, accessor), (false, false));
        let (request, reply) = recorder.cabinet.lock().unwrap().take().unwrap();
        nfc.scan_settings(request.target, figure, None).unwrap();
        reply.send(AmiiboSettingsAnswer::Done {
            figure: figure.into(),
            nickname: (mode == 0).then(|| "Name🎮".into()),
        });
        assert_eq!(applets.events(&mut f, accessor), (true, true));
        let output = applets.pop(&mut f, accessor).unwrap();
        assert_eq!((output.len(), output[0], output[22]), (392, expected, 9));
        assert_eq!(&output[44..52], &[255; 8]);
        assert!(nfc.settings_figure(request.target).is_err());
    }
    let saved: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join(format!("system/amiibo/{figure}.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(saved["Unregistered"], true);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn interactive_cancel_skips_scanning_and_renaming() {
    let tags = Arc::new(Tags::default());
    let recorder = Arc::new(Recorder {
        cancel_controller: true,
        cancel_cabinet: true,
        ..Recorder::default()
    });
    let provider = recorder.clone();
    let mut f = Fixture::build(
        Seams {
            npads: Some(Arc::new(Npads::default())),
            amiibo: Some(tags.clone()),
            ..Seams::default()
        },
        None,
        move |_| provider,
    );
    let mut applets = Applets::open(&mut f);
    let accessor = applets.create(&mut f, AppletId::CONTROLLER);
    let mut private = vec![0; 20];
    private[4..8].copy_from_slice(&540u32.to_le_bytes());
    private[12..16].copy_from_slice(&3u32.to_le_bytes());
    let mut arg = vec![0; 540];
    arg[0] = 1;
    arg[1] = 1;
    for data in [&[0u8; 8][..], &private, &arg] {
        applets.push(&mut f, accessor, data);
    }
    applets.started(&mut f, accessor);
    let output = applets.pop(&mut f, accessor).unwrap();
    assert_eq!(u32::from_le_bytes(output[8..12].try_into().unwrap()), 2);
    let accessor = applets.create(&mut f, AppletId::CABINET);
    applets.push(&mut f, accessor, &[0; 8]);
    applets.push(&mut f, accessor, &[0; 424]);
    applets.started(&mut f, accessor);
    assert!(
        applets
            .pop(&mut f, accessor)
            .unwrap()
            .iter()
            .all(|&b| b == 0)
    );
    assert!(tags.search.lock().unwrap().is_none());
    assert!(tags.renamed.lock().unwrap().is_empty());
    assert_eq!(*recorder.scan_prompts.lock().unwrap(), 0);
    assert_eq!(
        applets.request(&mut f, accessor, 30, &[], &[]).reply.result,
        0
    );
    assert_eq!(*tags.ended.lock().unwrap(), 0);
}
