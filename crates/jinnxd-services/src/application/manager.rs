use super::{AccountStore, UserId, wire};
use base64ct::{Base64UrlUnpadded, Encoding};
use jinnxd_ipc::{CommandSpec, Protocol, RequestContext, Service, ServiceFault, ServiceReply};
use jinnxd_kernel::{ReadableEvent, event_pair};
use rsa::{
    RsaPrivateKey,
    pkcs1v15::SigningKey,
    signature::{SignatureEncoding, Signer},
};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, SystemTime},
};

const NETWORK_SERVICE_ACCOUNT_ID: i64 = 0xcafe;

pub(super) struct ManagerService {
    accounts: Arc<AccountStore>,
    _user_id: UserId,
    application: bool,
    token: Mutex<Option<(SystemTime, Vec<u8>)>>,
}
impl ManagerService {
    pub(super) fn new(accounts: Arc<AccountStore>, user_id: UserId, application: bool) -> Self {
        Self {
            accounts,
            _user_id: user_id,
            application,
            token: Mutex::new(None),
        }
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => {
                crate::stub!(class "ServiceAcc", "CheckAvailability");
                ServiceReply::default()
            }
            1 | 130 => {
                crate::stub!(
                    class "ServiceAcc",
                    if c.command_id == 1 {
                        "GetAccountId"
                    } else {
                        "GetNintendoAccountUserResourceCacheForApplication"
                    },
                    "NetworkServiceAccountId" = NETWORK_SERVICE_ACCOUNT_ID
                );
                wire::data(NETWORK_SERVICE_ACCOUNT_ID.to_le_bytes())
            }
            2 | 170 => {
                if c.command_id == 170 {
                    crate::stub!(class "ServiceAcc", "LoadNetworkServiceLicenseKindAsync");
                }
                wire::object(Arc::new(AsyncContext::spawn(
                    &crate::receiving_host(c.host)?.scheduler_wake(),
                    c.command_id == 170,
                    "EnsureIdTokenCacheAsyncImpl",
                )?))
            }
            3 | 4 => {
                let range = wire::receive_alias(c, 0)?;
                crate::stub!(class "ServiceAcc", "LoadIdTokenCache");
                let now = SystemTime::now();
                let mut cache = self.token.lock().unwrap();
                if cache.as_ref().is_none_or(|(expiry, _)| now > *expiry) {
                    let expiry = now + Duration::from_secs(10800);
                    *cache = Some((expiry, id_token()?));
                }
                let bytes = &cache.as_ref().unwrap().1;
                // Token writes are not limited by the advertised buffer size.
                c.host
                    .write(range.address, bytes)
                    .map_err(ServiceFault::Host)?;
                wire::data((bytes.len() as i32).to_le_bytes())
            }
            160 => {
                self.accounts.store_opened_users();
                ServiceReply::default()
            }
            _ => unreachable!(),
        })
    }
}
impl Service for ManagerService {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif
            && (matches!(id, 0..=4) || self.application && matches!(id, 130 | 160 | 170)))
        .then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
fn random_hex() -> Result<String, ServiceFault> {
    use std::fmt::Write;
    let mut bytes = [0; 16];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| ServiceFault::Native(Box::new(std::io::Error::other(e))))?;
    let mut s = String::with_capacity(32);
    for b in bytes {
        write!(s, "{b:02x}").unwrap();
    }
    Ok(s)
}
fn id_token() -> Result<Vec<u8>, ServiceFault> {
    let key = RsaPrivateKey::new(&mut rand_core::OsRng, 2048)
        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
    let issuer = "https://e0d67c509fb203858ebcb2fe3f88c2aa.baas.nintendo.com";
    let header = serde_json::json!({"alg":"RS256","typ":"id_token","kid":"System.Security.Cryptography.RSAParameters"});
    let subject = random_hex()?;
    let device = random_hex()?;
    let device_account = random_hex()?;
    let issued_at = chrono::Utc::now().timestamp();
    let expiry = chrono::Utc::now().timestamp() + 10800;
    // The token becomes valid at creation time.
    let not_before = chrono::Utc::now().timestamp();
    let payload = serde_json::json!({"sub":subject,"di":device,"bs:did":device_account,"sn":"XAW10000000000","aud":"ed9e2f05d286f7b8","iss":issuer,"jku":format!("{issuer}/1.0.0/certificates"),"iat":issued_at,"nbf":not_before,"exp":expiry});
    let header = serde_json::to_vec(&header).map_err(|e| ServiceFault::Native(Box::new(e)))?;
    let payload = serde_json::to_vec(&payload).map_err(|e| ServiceFault::Native(Box::new(e)))?;
    let input = format!(
        "{}.{}",
        Base64UrlUnpadded::encode_string(&header),
        Base64UrlUnpadded::encode_string(&payload)
    );
    let signature = SigningKey::<sha2_legacy::Sha256>::new(key).sign(input.as_bytes());
    Ok(format!(
        "{input}.{}",
        Base64UrlUnpadded::encode_string(&signature.to_bytes())
    )
    .into_bytes())
}
/// The current asynchronous operations run a completed native stub task and signal a real kernel event.
pub(super) struct AsyncContext {
    event: ReadableEvent,
    license: bool,
}
impl AsyncContext {
    /// `task` names the stub operation logged before the event is signaled.
    pub(super) fn spawn(
        wake: &jinnxd_kernel::SchedulerWake,
        license: bool,
        task: &'static str,
    ) -> Result<Self, ServiceFault> {
        let (event, writable) = event_pair(wake);
        std::thread::Builder::new()
            .spawn(move || {
                crate::stub!(class "ServiceAcc", task);
                writable.signal()
            })
            .map_err(|e| ServiceFault::Native(Box::new(e)))?;
        Ok(Self { event, license })
    }
    fn handle(&self, c: &mut RequestContext<'_>) -> Result<ServiceReply, ServiceFault> {
        Ok(match c.command_id {
            0 => {
                let handle = crate::receiving_host(c.host)?
                    .export_readable_event(&self.event)
                    .map_err(|_| wire::native("service handle table is full"))?;
                ServiceReply {
                    copy_handles: vec![handle],
                    ..ServiceReply::default()
                }
            }
            1 => ServiceReply::default(),
            2 => wire::data([u8::from(self.event.is_signaled())]),
            3 | 100 => {
                if !self.event.is_signaled() {
                    ServiceReply::error(0x527c)
                } else if c.command_id == 100 {
                    wire::data(1u32.to_le_bytes())
                } else {
                    ServiceReply::default()
                }
            }
            _ => unreachable!(),
        })
    }
}
impl Service for AsyncContext {
    fn command(&self, p: Protocol, id: u32) -> Option<CommandSpec> {
        (p == Protocol::Cmif && (id <= 3 || self.license && id == 100)).then(CommandSpec::default)
    }
    fn dispatch(&self, c: &mut RequestContext<'_>) -> ServiceReply {
        self.handle(c).unwrap_or_else(crate::fault_reply)
    }
}
