use super::{
    memory::DeviceMemory,
    nvdec::{Contexts, Nvdec},
};
use crate::nv::wire::fault;
use jinnxd_gpu::SyncpointManager;
use jinnxd_ipc::ServiceFault;
use jinnxd_vic::{ConfigStruct, PlaneOffsets, Vic};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[derive(Default)]
struct Increments {
    next: u32,
    pending: VecDeque<(u32, u32, bool)>,
    delivering: bool,
    failed: bool,
}
impl Increments {
    fn add(&mut self, point: u32, done: bool) -> u32 {
        let handle = if done {
            0
        } else {
            let id = self.next;
            self.next = self.next.wrapping_add(1);
            id
        };
        self.pending.push_back((handle, point, done));
        handle
    }
    fn finish(&mut self, handle: u32) {
        if let Some(increment) = self.pending.iter_mut().find(|i| i.0 == handle) {
            increment.2 = true;
        }
    }
}
struct Completion {
    queue: Mutex<Increments>,
    sync: SyncpointManager,
}
impl Completion {
    fn add(&self, point: u32, done: bool) -> Result<u32, ServiceFault> {
        let handle = {
            let mut queue = self.queue.lock().unwrap();
            if queue.failed {
                return Err(fault("Host1x syncpoint completion failed"));
            }
            queue.add(point, done)
        };
        self.deliver()?;
        Ok(handle)
    }
    fn done(&self, handle: u32) -> Result<(), ServiceFault> {
        {
            let mut queue = self.queue.lock().unwrap();
            if queue.failed {
                return Err(fault("Host1x syncpoint completion failed"));
            }
            queue.finish(handle);
        }
        self.deliver()
    }
    fn deliver(&self) -> Result<(), ServiceFault> {
        {
            let mut queue = self.queue.lock().unwrap();
            if queue.failed {
                return Err(fault("Host1x syncpoint completion failed"));
            }
            if queue.delivering {
                return Ok(());
            }
            queue.delivering = true;
        }
        loop {
            let point = {
                let mut queue = self.queue.lock().unwrap();
                if !queue.pending.front().is_some_and(|increment| increment.2) {
                    queue.delivering = false;
                    return Ok(());
                }
                queue.pending.pop_front().unwrap().1
            };
            // One publisher owns the FIFO until it is drained. Syncpoint
            // callbacks run without this lock, so reentry can enqueue work
            // without publishing a later point ahead of the current callback.
            if let Err(error) = self.sync.increment(point) {
                let mut queue = self.queue.lock().unwrap();
                queue.failed = true;
                queue.delivering = false;
                return Err(ServiceFault::Native(Box::new(error)));
            }
        }
    }
}
fn log_failure(queue: &'static str, error: &ServiceFault) {
    log::error!(target: "ServiceNv", "Host1x {queue} failed: {error:?}");
}
enum Action {
    Method(u64, u32, u32),
    Done(u64, u32),
    Stop,
    Retire,
}

enum Command {
    Submit(u64, Vec<u32>),
    Stop,
}
/// The VIC registers and the converter they drive.
struct VicDevice {
    vic: Vic,
    registers: [u32; 0x7a0 / 4],
}
impl VicDevice {
    /// The register whose write executes the configured conversion.
    const EXECUTE: u32 = 0x300;
    fn write(
        &mut self,
        memory: &mut DeviceMemory,
        offset: u32,
        value: u32,
    ) -> Result<(), ServiceFault> {
        let Some(register) = self.registers.get_mut((offset / 4) as usize) else {
            return Ok(());
        };
        *register = value;
        if offset == Self::EXECUTE {
            self.execute(memory)
        } else {
            Ok(())
        }
    }
    fn execute(&mut self, memory: &mut DeviceMemory) -> Result<(), ServiceFault> {
        let registers = &self.registers;
        let mut bytes = [0; ConfigStruct::SIZE];
        memory
            .read(u64::from(registers[0x708 / 4]) << 8, &mut bytes)
            .map_err(|e| ServiceFault::Native(Box::new(jinnxd_vic::VicError::Memory(e))))?;
        let config = ConfigStruct::from_bytes(&bytes);
        let planes = |index: usize| PlaneOffsets {
            luma: registers[index],
            chroma_u: registers[index + 1],
            chroma_v: registers[index + 2],
        };
        let slots = std::array::from_fn(|slot| {
            std::array::from_fn(|surface| planes(0x400 / 4 + (slot * 8 + surface) * 3))
        });
        self.vic
            .execute(memory, &config, &slots, &planes(0x720 / 4))
            .map_err(|e| ServiceFault::Native(Box::new(e)))
    }
}
/// The engine a THI execution queue drives.
enum Device {
    Nvdec {
        nvdec: Box<Nvdec>,
        /// The context bound last.
        bound: u64,
    },
    Vic(Box<VicDevice>),
}
impl Device {
    fn name(&self) -> &'static str {
        match self {
            Device::Nvdec { .. } => "NVDEC",
            Device::Vic(_) => "VIC",
        }
    }
    fn bind(&mut self, context: u64) {
        if let Device::Nvdec { nvdec, bound } = self
            && *bound != context
        {
            nvdec.bind(context);
            *bound = context;
        }
    }
    fn method(
        &mut self,
        memory: &mut DeviceMemory,
        context: u64,
        offset: u32,
        value: u32,
    ) -> Result<(), ServiceFault> {
        self.bind(context);
        match self {
            Device::Nvdec { nvdec, .. } => nvdec.write(offset, value, memory),
            Device::Vic(vic) => vic.write(memory, offset, value),
        }
    }
    fn retire(&mut self) {
        if let Device::Nvdec { nvdec, .. } = self {
            nvdec.retire();
        }
    }
    /// Runs the queue until it stops or its completion fails. A failed
    /// method leaves its output unwritten and the queue running, so the
    /// guest's fences still complete; only its first failure is logged.
    fn run(
        mut self,
        mut memory: DeviceMemory,
        receiver: mpsc::Receiver<Action>,
        complete: &Completion,
        stopped: &AtomicBool,
    ) {
        let mut logged = false;
        while let Ok(action) = receiver.recv() {
            if stopped.load(Ordering::Acquire) {
                break;
            }
            let result = match action {
                Action::Stop => break,
                Action::Retire => Ok(()),
                Action::Done(context, handle) => {
                    self.bind(context);
                    if let Err(error) = complete.done(handle) {
                        log_failure(self.name(), &error);
                        break;
                    }
                    Ok(())
                }
                Action::Method(context, offset, value) => {
                    self.method(&mut memory, context, offset, value)
                }
            };
            self.retire();
            if let Err(error) = result
                && !logged
            {
                logged = true;
                log_failure(self.name(), &error);
            }
        }
    }
}
/// A Host1x parser queue and one THI execution queue per engine.
/// Those CPU media queues use the GPU runtime's hardware syncpoints.
pub(super) struct Engine {
    pub memory: DeviceMemory,
    contexts: Arc<Contexts>,
    sender: mpsc::Sender<Command>,
    retire: mpsc::Sender<Action>,
    stopped: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
}
impl Engine {
    pub fn new(memory: DeviceMemory, sync: SyncpointManager) -> Result<Self, ServiceFault> {
        let contexts = Arc::new(Contexts::default());
        let stopped = Arc::new(AtomicBool::new(false));
        let complete = Arc::new(Completion {
            queue: Mutex::default(),
            sync,
        });
        let (nvtx, nvrx) = mpsc::channel();
        let (vctx, vcrx) = mpsc::channel();
        let (sender, rx) = mpsc::channel();
        let mut workers = Vec::new();
        let devices = [
            (
                Device::Nvdec {
                    nvdec: Box::new(Nvdec::new(contexts.clone())),
                    bound: u64::MAX,
                },
                nvrx,
            ),
            (
                Device::Vic(Box::new(VicDevice {
                    vic: Vic::new(),
                    registers: [0; 0x7a0 / 4],
                })),
                vcrx,
            ),
        ];
        for (device, receiver) in devices {
            let complete = complete.clone();
            let memory = memory.clone();
            let stopped = stopped.clone();
            workers.push(
                thread::Builder::new()
                    .name(format!("jinnxd.{}", device.name()))
                    .spawn(move || device.run(memory, receiver, &complete, &stopped))
                    .map_err(|e| ServiceFault::Native(Box::new(e)))?,
            );
        }
        let stop_parser = stopped.clone();
        let retire = nvtx.clone();
        workers.push(
            thread::Builder::new()
                .name("jinnxd.Host1x".into())
                .spawn(move || {
                    let mut parser = Parser::default();
                    while let Ok(command) = rx.recv() {
                        if stop_parser.load(Ordering::Acquire) {
                            break;
                        }
                        let Command::Submit(context, words) = command else {
                            break;
                        };
                        // A word that cannot be framed leaves the rest of
                        // the stream unreadable, so the parser stops.
                        if let Err(error) = words.into_iter().try_for_each(|word| {
                            parser.step(context, word, &complete, &nvtx, &vctx)
                        }) {
                            log_failure("parser", &error);
                            break;
                        }
                    }
                    let _ = nvtx.send(Action::Stop);
                    let _ = vctx.send(Action::Stop);
                })
                .map_err(|e| ServiceFault::Native(Box::new(e)))?,
        );
        Ok(Self {
            memory,
            contexts,
            sender,
            retire,
            stopped,
            workers,
        })
    }
    pub fn create(&self) -> u64 {
        self.contexts.create()
    }
    pub fn destroy(&self, id: u64) {
        self.contexts.destroy(id);
        // Wake an idle device worker so inactive decoder/cache resources do
        // not depend on another guest execute for retirement.
        if self.retire.send(Action::Retire).is_err() {
            self.contexts.release_retired();
        }
    }
    pub fn submit(&self, id: u64, words: Vec<u32>) -> Result<(), ServiceFault> {
        self.sender
            .send(Command::Submit(id, words))
            .map_err(|_| fault("Host1x processor stopped"))
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        let _ = self.sender.send(Command::Stop);
        // Parser owns the THI senders: stop it before joining device workers.
        if let Some(worker) = self.workers.pop() {
            let _ = worker.join();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
struct Parser {
    class: u32,
    count: u32,
    offset: u32,
    mask: u32,
    incrementing: bool,
    payload: u32,
    thi: [[u32; 0x88 / 4]; 2],
}
impl Default for Parser {
    fn default() -> Self {
        Self {
            class: 0,
            count: 0,
            offset: 0,
            mask: 0,
            incrementing: false,
            payload: 0,
            thi: [[0; 0x88 / 4]; 2],
        }
    }
}
impl Parser {
    fn step(
        &mut self,
        context: u64,
        value: u32,
        complete: &Completion,
        nv: &mpsc::Sender<Action>,
        vic: &mpsc::Sender<Action>,
    ) -> Result<(), ServiceFault> {
        if self.mask != 0 {
            let bit = self.mask.trailing_zeros();
            self.mask &= !(1 << bit);
            return self.write(context, self.offset + bit, value, complete, nv, vic);
        }
        if self.count != 0 {
            self.count -= 1;
            let offset = self.offset;
            if self.incrementing {
                self.offset += 1;
            }
            return self.write(context, offset, value, complete, nv, vic);
        }
        match value >> 28 {
            0 => {
                self.mask = value & 0x3f;
                self.class = (value >> 6) & 0x3ff;
                self.offset = (value >> 16) & 0xfff;
            }
            op @ (1 | 2) => {
                self.count = value & 0xffff;
                self.offset = (value >> 16) & 0xfff;
                self.incrementing = op == 1;
            }
            3 => {
                self.mask = value & 0xffff;
                self.offset = (value >> 16) & 0xfff;
            }
            4 => {
                self.offset = (value >> 16) & 0xfff;
                self.write(context, self.offset, value & 0xfff, complete, nv, vic)?;
            }
            _ => {}
        }
        Ok(())
    }
    fn write(
        &mut self,
        context: u64,
        offset: u32,
        value: u32,
        complete: &Completion,
        nv: &mpsc::Sender<Action>,
        vic: &mpsc::Sender<Action>,
    ) -> Result<(), ServiceFault> {
        if self.class == 1 {
            match offset {
                0x4e => self.payload = value,
                0x50 => {
                    let _ = complete
                        .sync
                        .wait(value & 255, self.payload, Duration::from_secs(1))
                        .map_err(|e| ServiceFault::Native(Box::new(e)))?;
                }
                _ => {}
            }
            return Ok(());
        }
        let (index, sender, context) = match self.class {
            0xf0 => (0, nv, context),
            0x5d => (1, vic, 0),
            _ => return Ok(()),
        };
        let Some(register) = self.thi[index].get_mut(offset as usize) else {
            return Ok(());
        };
        *register = value;
        let action = match offset {
            0 => {
                let point = value & 255;
                if (value >> 8) & 255 == 0 {
                    complete.add(point, true)?;
                    return Ok(());
                }
                Action::Done(context, complete.add(point, false)?)
            }
            0x11 => Action::Method(context, self.thi[index][0x10].wrapping_mul(4), value),
            _ => return Ok(()),
        };
        sender
            .send(action)
            .map_err(|_| fault("Host1x device processor stopped"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completion_publication_keeps_fifo_during_reentry() {
        let sync = SyncpointManager::new();
        let completion = Arc::new(Completion {
            queue: Mutex::default(),
            sync: sync.clone(),
        });
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let order = Arc::new(Mutex::new(Vec::new()));
        let observed = order.clone();
        let second = sync
            .register(2, 1, move || observed.lock().unwrap().push(2))
            .unwrap();
        let observed = order.clone();
        let third = sync
            .register(3, 1, move || observed.lock().unwrap().push(3))
            .unwrap();
        let weak = Arc::downgrade(&completion);
        let waiter = sync
            .register(1, 1, move || {
                // Reentrant enqueue must not deadlock or publish point3 yet.
                weak.upgrade().unwrap().add(3, true).unwrap();
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
            .unwrap();
        let first = completion.clone();
        let publisher = thread::spawn(move || first.add(1, true));
        entered_rx.recv().unwrap();
        completion.add(2, true).unwrap();
        let held = (sync.value(2).unwrap(), sync.value(3).unwrap());
        release_tx.send(()).unwrap();
        publisher.join().unwrap().unwrap();
        assert_eq!(held, (0, 0));
        assert_eq!(
            (
                sync.value(1).unwrap(),
                sync.value(2).unwrap(),
                sync.value(3).unwrap()
            ),
            (1, 1, 1)
        );
        assert_eq!(*order.lock().unwrap(), [3, 2]);
        drop(waiter);
        drop((second, third));
    }
}
