//! Call frames: each call runs its own copy of the callee's blocks, so a
//! callee shared by several calls does not join their control flow. The
//! guest reconverges each divergent call at its return site; a shared copy
//! would instead form a loop whose iterations differ between invocations,
//! and a barrier after the calls would then be reached in different
//! iterations.
use std::collections::BTreeMap;

/// Frames a program may expand to, the entry frame included, before
/// translation fails. Each call instruction reached in a frame opens a new
/// frame, so the limit counts expanded calls, not call instructions.
const MAX_FRAMES: usize = 256;

/// One emitted copy of a guest block.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Instance {
    pub(super) frame: usize,
    pub(super) block: usize,
}

struct Frame {
    callee: usize,
    parent: Option<usize>,
    /// The caller's return site: its address and its block in the parent
    /// frame.
    return_site: Option<(u64, usize)>,
}

/// How a guest block's last instruction leaves it.
pub(super) enum Exit {
    /// Successors in the same frame.
    Local([Option<usize>; 2]),
    /// The jump table targets of an indirect branch, and the fallthrough of
    /// a guarded one, in the same frame.
    Indirect {
        targets: Vec<usize>,
        fallthrough: Option<usize>,
    },
    /// A call of `callee` returning to `site` at `address`; a guarded call
    /// also falls through to the site.
    Call {
        callee: usize,
        site: usize,
        address: u64,
        guarded: bool,
    },
    /// A return, and the fallthrough of a guarded one.
    Return { fallthrough: Option<usize> },
}

pub(super) struct Frames {
    frames: Vec<Frame>,
    /// The instances in emission order, each callee copy after its call.
    instances: Vec<Instance>,
    positions: BTreeMap<Instance, usize>,
    calls: BTreeMap<Instance, usize>,
}

/// A call that would recurse, or more frames than a program may use.
pub(super) struct Recursion {
    pub(super) block: usize,
}

/// Orders each frame's blocks by address and places a callee's blocks right
/// after the call, so that returns, like other forward control flow, reach a
/// later block and only loops branch back.
fn inline_order(
    instances: impl Iterator<Item = Instance>,
    calls: &BTreeMap<Instance, usize>,
) -> Vec<Instance> {
    let mut blocks: BTreeMap<usize, Vec<Instance>> = BTreeMap::new();
    for instance in instances {
        blocks.entry(instance.frame).or_default().push(instance);
    }
    let mut order = Vec::new();
    let mut pending = vec![blocks.get(&0).map_or(&[][..], Vec::as_slice)];
    while let Some(remaining) = pending.last_mut() {
        let Some((&instance, rest)) = remaining.split_first() else {
            pending.pop();
            continue;
        };
        *remaining = rest;
        order.push(instance);
        if let Some(frame) = calls.get(&instance) {
            pending.push(blocks.get(frame).map_or(&[][..], Vec::as_slice));
        }
    }
    order
}

impl Frames {
    /// Expands the program's calls from block 0, given each block's exit.
    pub(super) fn expand(exits: &[Exit]) -> Result<Self, Recursion> {
        let mut frames = vec![Frame {
            callee: 0,
            parent: None,
            return_site: None,
        }];
        let mut calls = BTreeMap::new();
        let mut seen = BTreeMap::new();
        let mut pending = vec![Instance { frame: 0, block: 0 }];
        while let Some(instance) = pending.pop() {
            if seen.insert(instance, ()).is_some() {
                continue;
            }
            let local = |block: usize| Instance {
                frame: instance.frame,
                block,
            };
            match exits[instance.block] {
                Exit::Local(successors) => {
                    pending.extend(successors.into_iter().flatten().map(local))
                }
                Exit::Indirect {
                    ref targets,
                    fallthrough,
                } => pending.extend(targets.iter().copied().chain(fallthrough).map(local)),
                Exit::Call {
                    callee,
                    site,
                    address,
                    guarded,
                } => {
                    let recursive = ancestors(&frames, instance.frame)
                        .any(|frame| frames[frame].callee == callee);
                    if recursive || frames.len() == MAX_FRAMES {
                        return Err(Recursion {
                            block: instance.block,
                        });
                    }
                    let frame = frames.len();
                    frames.push(Frame {
                        callee,
                        parent: Some(instance.frame),
                        return_site: Some((address, site)),
                    });
                    calls.insert(instance, frame);
                    pending.push(Instance {
                        frame,
                        block: callee,
                    });
                    if guarded {
                        pending.push(local(site));
                    }
                }
                Exit::Return { fallthrough } => {
                    pending.extend(ancestors(&frames, instance.frame).map(|frame| {
                        let (_, site) = frames[frame].return_site.expect("a callee has a site");
                        Instance {
                            frame: frames[frame].parent.expect("a callee has a caller"),
                            block: site,
                        }
                    }));
                    pending.extend(fallthrough.map(local));
                }
            }
        }
        let instances = inline_order(seen.into_keys(), &calls);
        let positions = instances
            .iter()
            .enumerate()
            .map(|(position, &instance)| (instance, position))
            .collect();
        Ok(Self {
            frames,
            instances,
            positions,
            calls,
        })
    }

    pub(super) fn instances(&self) -> &[Instance] {
        &self.instances
    }

    /// The emitted block of `block` in `frame`.
    pub(super) fn position(&self, frame: usize, block: usize) -> usize {
        self.positions[&Instance { frame, block }]
    }

    /// The emitted callee entry of the call that ends `instance`.
    pub(super) fn callee(&self, instance: Instance, callee: usize) -> usize {
        self.position(self.calls[&instance], callee)
    }

    /// The return address and emitted return site of each call enclosing
    /// `frame`, innermost first. A call that keeps no stack may be left by a
    /// return to an outer caller's site.
    pub(super) fn return_sites(&self, frame: usize) -> Vec<(u64, usize)> {
        ancestors(&self.frames, frame)
            .map(|frame| {
                let frame = &self.frames[frame];
                let (address, site) = frame.return_site.expect("a callee has a site");
                (
                    address,
                    self.position(frame.parent.expect("a callee has a caller"), site),
                )
            })
            .collect()
    }
}

/// `frame` and the frames that called it, innermost first, without the
/// entry frame.
fn ancestors(frames: &[Frame], frame: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(frame), |&frame| frames[frame].parent)
        .take_while(|&frame| frame != 0)
}
