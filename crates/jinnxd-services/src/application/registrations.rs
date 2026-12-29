use super::{
    AccountAccess, AccountService, AccountStore, CloudSaveService, NgctService,
    NotificationApplicationService, NotificationSystemService, ParentalFactory, TelemetryService,
    aoc::AddOnContentService,
    empty::EmptyService,
    fonts::{FontStore, SharedFontService},
    mii::{MiiDatabase, MiiImageService, MiiStaticService},
    ns::{ApplicationManagerService, NsGetterService},
    pdm::PlayStatisticsService,
};
use crate::filesystem::LoadedPrograms;
use jinnxd_catalog::AddOnContentCatalog;
use jinnxd_ipc::{ServiceObject, sm::ServiceName};
use jinnxd_kernel::service_host::{HostedService, SmServiceFactory};
use std::sync::{Arc, Mutex};

/// Constructs fresh HLE roots over the application's existing boot owners.
/// Fonts must use kernel boot memory; Mii is initialized before service lookup.
/// SDK ARP, Friends and Ngc have their own receiving processes and startup APIs.
/// `user_creation`: the frontend creates users for games that ask. `target` selects the
/// commands each service serves.
#[expect(
    clippy::too_many_arguments,
    reason = "the application's boot owners and launch facts each enter the service roots once"
)]
pub fn hle_factories(
    wake: jinnxd_kernel::SchedulerWake,
    accounts: Arc<AccountStore>,
    programs: Arc<LoadedPrograms>,
    addons: Arc<Mutex<AddOnContentCatalog>>,
    fonts: Arc<FontStore>,
    mii: Arc<MiiDatabase>,
    user_creation: bool,
    target: jinnxd_content::GuestTarget,
) -> Vec<(ServiceName, SmServiceFactory)> {
    let mut factories = Vec::new();
    for (name, access) in [
        (ServiceName(*b"acc:u0\0\0"), AccountAccess::Application),
        (ServiceName(*b"acc:u1\0\0"), AccountAccess::System),
        (ServiceName(*b"acc:su\0\0"), AccountAccess::Administrator),
    ] {
        let accounts = accounts.clone();
        let programs = programs.clone();
        factories.push((
            name,
            common(move || {
                Arc::new(AccountService::new(
                    accounts.clone(),
                    access,
                    programs.clone(),
                    user_creation,
                ))
            }),
        ));
    }
    for (name, permission) in [
        (ServiceName(*b"pctl\0\0\0\0"), 0x303),
        (ServiceName(*b"pctl:a\0\0"), 0x83be),
        (ServiceName(*b"pctl:r\0\0"), 0x8040),
        (ServiceName(*b"pctl:s\0\0"), 0x838e),
    ] {
        let programs = programs.clone();
        factories.push((
            name,
            common(move || Arc::new(ParentalFactory::new(programs.clone(), permission))),
        ));
    }
    for name in [
        ServiceName(*b"ns:am2\0\0"),
        ServiceName(*b"ns:ec\0\0\0"),
        ServiceName(*b"ns:rid\0\0"),
        ServiceName(*b"ns:rt\0\0\0"),
        ServiceName(*b"ns:web\0\0"),
    ] {
        let programs = programs.clone();
        factories.push((
            name,
            common(move || Arc::new(NsGetterService::new(programs.clone()))),
        ));
    }
    let manager_programs = programs.clone();
    factories.push((
        ServiceName(*b"ns:am\0\0\0"),
        common(move || Arc::new(ApplicationManagerService::new(manager_programs.clone()))),
    ));
    let play_accounts = accounts.clone();
    let play_programs = programs.clone();
    factories.push((
        ServiceName(*b"pdm:qry\0"),
        common(move || {
            Arc::new(PlayStatisticsService::new(
                play_accounts.clone(),
                play_programs.clone(),
            ))
        }),
    ));
    factories.push((
        ServiceName(*b"aoc:u\0\0\0"),
        common(move || {
            Arc::new(AddOnContentService::new(
                &wake,
                addons.clone(),
                programs.clone(),
            ))
        }),
    ));
    for name in [ServiceName(*b"pl:u\0\0\0\0"), ServiceName(*b"pl:s\0\0\0\0")] {
        let fonts = fonts.clone();
        factories.push((
            name,
            common(move || Arc::new(SharedFontService::new(fonts.clone(), target))),
        ));
    }
    for (name, system) in [
        (ServiceName(*b"mii:e\0\0\0"), true),
        (ServiceName(*b"mii:u\0\0\0"), false),
    ] {
        let mii = mii.clone();
        factories.push((
            name,
            common(move || Arc::new(MiiStaticService::new(mii.clone(), system))),
        ));
    }
    factories.push((
        ServiceName(*b"miiimg\0\0"),
        common(|| Arc::new(MiiImageService::new())),
    ));
    for name in [ServiceName(*b"ngct:u\0\0"), ServiceName(*b"ngct:s\0\0")] {
        factories.push((name, common(|| Arc::new(NgctService))));
    }
    factories.push((
        ServiceName(*b"olsc:u\0\0"),
        common(|| Arc::new(CloudSaveService::default())),
    ));
    factories.push((
        ServiceName(*b"notif:a\0"),
        common(|| Arc::new(NotificationApplicationService)),
    ));
    factories.push((
        ServiceName(*b"notif:s\0"),
        common(|| Arc::new(NotificationSystemService)),
    ));
    factories.push((
        ServiceName(*b"mnpp:app"),
        common(|| Arc::new(TelemetryService)),
    ));
    // These registered interfaces expose no commands.
    for name in [
        ServiceName(*b"acc:aa\0\0"),
        ServiceName(*b"dauth:0\0"),
        ServiceName(*b"ns:dev\0\0"),
        ServiceName(*b"ns:su\0\0\0"),
        ServiceName(*b"ns:vm\0\0\0"),
        ServiceName(*b"pdm:ntfy"),
        ServiceName(*b"avm\0\0\0\0\0"),
        ServiceName(*b"news:a\0\0"),
        ServiceName(*b"news:c\0\0"),
        ServiceName(*b"news:m\0\0"),
        ServiceName(*b"news:p\0\0"),
        ServiceName(*b"news:v\0\0"),
        ServiceName(*b"npns:u\0\0"),
        ServiceName(*b"npns:s\0\0"),
        ServiceName(*b"olsc:s\0\0"),
        ServiceName(*b"mig:usr\0"),
    ] {
        factories.push((name, common(|| Arc::new(EmptyService))));
    }
    factories
}
fn common(make: impl Fn() -> ServiceObject + Send + Sync + 'static) -> SmServiceFactory {
    Arc::new(move |_| {
        Ok(HostedService {
            object: make(),
            server: None,
        })
    })
}
