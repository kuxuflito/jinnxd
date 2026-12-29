use super::cpu::dispatch::{
    lifecycle::CpuEngine,
    persistence_session::{PersistenceSession, PersistentPaths, PtcCacheInfo},
};
use std::{
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

pub struct Cache {
    root: PathBuf,
    pub paths: PersistentPaths,
}
impl Cache {
    pub fn new(name: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("jinnxd-session-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let paths = Self::paths(&root, "1");
        Self { root, paths }
    }
    fn paths(root: &Path, version: &str) -> PersistentPaths {
        PersistentPaths::initialize(
            root,
            PtcCacheInfo::new(
                1,
                "0000000000000001".into(),
                "0000000000000001".into(),
                0,
                version.into(),
                "Application".into(),
                "default".into(),
            ),
            true,
        )
        .unwrap()
        .unwrap()
    }
    /// The title's later starts name its version `version`.
    #[allow(
        dead_code,
        reason = "only the precompile test target renames the version"
    )]
    pub fn rename_version(&mut self, version: &str) {
        self.paths = Self::paths(&self.root, version);
    }
    pub fn start(
        &self,
        engine: CpuEngine,
        code: Range<u64>,
    ) -> (Arc<CpuEngine>, PersistenceSession) {
        engine
            .prepare_code_range(code.start, code.end - code.start)
            .unwrap();
        let engine = Arc::new(engine);
        let session = PersistenceSession::start(engine.clone(), self.paths.clone()).unwrap();
        (engine, session)
    }
}
impl Drop for Cache {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
