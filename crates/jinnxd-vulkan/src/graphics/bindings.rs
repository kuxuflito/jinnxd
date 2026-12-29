use super::{
    DescriptorBinding, DescriptorElement,
    descriptor::{DescriptorRef, DescriptorSetUpdater},
};

/// A helper operation's descriptor bindings, sorted by set and binding,
/// applied to its pipeline when recorded.
pub(crate) struct DescriptorBindings {
    bindings: BindingStorage,
}
enum BindingStorage {
    Table(Vec<DescriptorBinding>),
    Buffers([(u32, u32, DescriptorElement); 3]),
}
impl Default for DescriptorBindings {
    fn default() -> Self {
        Self {
            bindings: BindingStorage::Table(Vec::new()),
        }
    }
}
impl From<Vec<DescriptorBinding>> for DescriptorBindings {
    fn from(mut bindings: Vec<DescriptorBinding>) -> Self {
        bindings.sort_unstable_by_key(|binding| (binding.set, binding.binding));
        Self {
            bindings: BindingStorage::Table(bindings),
        }
    }
}
impl DescriptorBindings {
    pub(super) fn buffers(mut bindings: [(u32, u32, super::BufferRange); 3]) -> Self {
        bindings.sort_unstable_by_key(|(set, binding, _)| (*set, *binding));
        Self {
            bindings: BindingStorage::Buffers(
                bindings
                    .map(|(set, binding, range)| (set, binding, DescriptorElement::Buffer(range))),
            ),
        }
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, u32, &[DescriptorElement])> {
        let (table, buffers): (&[_], &[_]) = match &self.bindings {
            BindingStorage::Table(table) => (table, &[]),
            BindingStorage::Buffers(buffers) => (&[], buffers),
        };
        table
            .iter()
            .map(|binding| (binding.set, binding.binding, binding.elements.as_slice()))
            .chain(
                buffers
                    .iter()
                    .map(|(set, binding, element)| (*set, *binding, std::slice::from_ref(element))),
            )
    }
    fn elements(&self, set: u32, binding: u32) -> &[DescriptorElement] {
        match &self.bindings {
            BindingStorage::Table(bindings) => {
                match bindings
                    .binary_search_by_key(&(set, binding), |bound| (bound.set, bound.binding))
                {
                    Ok(index) => &bindings[index].elements,
                    Err(_) => &[],
                }
            }
            BindingStorage::Buffers(bindings) => {
                match bindings
                    .binary_search_by_key(&(set, binding), |(set, binding, _)| (*set, *binding))
                {
                    Ok(index) => std::slice::from_ref(&bindings[index].2),
                    Err(_) => &[],
                }
            }
        }
    }
}
/// The bindings a draw or dispatch reads.
#[derive(Clone, Copy)]
pub(crate) enum BindingsRef<'a> {
    /// Bindings the operation sets on its pipeline when recorded.
    Table(&'a DescriptorBindings),
    /// The references held by the renderer's binding table of the
    /// operation's bind point: the graphics or the compute updater.
    Renderer,
}
impl<'a> BindingsRef<'a> {
    /// The bindings, with the renderer's read from `updater`.
    pub(crate) fn view(self, updater: &'a DescriptorSetUpdater) -> BindingsView<'a> {
        match self {
            Self::Table(table) => BindingsView::Table(table),
            Self::Renderer => BindingsView::Renderer(updater),
        }
    }
}
/// A draw's or dispatch's bindings.
#[derive(Clone, Copy)]
pub(crate) enum BindingsView<'a> {
    Table(&'a DescriptorBindings),
    Renderer(&'a DescriptorSetUpdater),
}
impl<'a> BindingsView<'a> {
    /// The resources bound at `set`/`binding`; missing references have none.
    pub(crate) fn elements(self, set: u32, binding: u32) -> Elements<'a> {
        match self {
            Self::Table(table) => Elements::Table(table.elements(set, binding).iter()),
            Self::Renderer(updater) => Elements::Refs(updater.refs(set, binding).iter()),
        }
    }
}
/// The resources of one binding.
pub(crate) enum Elements<'a> {
    Table(std::slice::Iter<'a, DescriptorElement>),
    Refs(std::slice::Iter<'a, DescriptorRef>),
}
impl<'a> Iterator for Elements<'a> {
    type Item = &'a DescriptorElement;
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Table(elements) => elements.next(),
            Self::Refs(refs) => refs.find_map(DescriptorRef::element),
        }
    }
}
