//! A message queue and a response queue that each hold
//! one entry, so a sender blocks until the previous entry was taken.
use std::sync::{
    Mutex,
    mpsc::{Receiver, SyncSender, sync_channel},
};

/// The other end of a mailbox is gone: its thread ended without the stop
/// handshake.
#[derive(Debug)]
pub(super) struct Disconnected;

impl std::fmt::Display for Disconnected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("audio processor mailbox disconnected")
    }
}

impl std::error::Error for Disconnected {}

/// The side that sends messages and receives responses. Responses are
/// received by the manager thread and, before and after it runs, by start
/// and stop; the lock makes the receiver shareable between them.
pub(super) struct Mailbox<T> {
    messages: SyncSender<T>,
    responses: Mutex<Receiver<T>>,
}

/// The side that receives messages and sends responses, owned by the
/// processor thread. Dropping either side disconnects the other.
pub(super) struct MailboxReceiver<T> {
    messages: Receiver<T>,
    responses: SyncSender<T>,
}

pub(super) fn mailbox<T>() -> (Mailbox<T>, MailboxReceiver<T>) {
    let (message_sender, messages) = sync_channel(1);
    let (responses, response_receiver) = sync_channel(1);
    (
        Mailbox {
            messages: message_sender,
            responses: Mutex::new(response_receiver),
        },
        MailboxReceiver {
            messages,
            responses,
        },
    )
}

impl<T> Mailbox<T> {
    pub(super) fn send_message(&self, message: T) -> Result<(), Disconnected> {
        self.messages.send(message).map_err(|_| Disconnected)
    }

    pub(super) fn receive_response(&self) -> Result<T, Disconnected> {
        self.responses
            .lock()
            .unwrap()
            .recv()
            .map_err(|_| Disconnected)
    }
}

impl<T> MailboxReceiver<T> {
    pub(super) fn receive_message(&self) -> Result<T, Disconnected> {
        self.messages.recv().map_err(|_| Disconnected)
    }

    pub(super) fn send_response(&self, response: T) -> Result<(), Disconnected> {
        self.responses.send(response).map_err(|_| Disconnected)
    }
}
