//! UPnP device descriptions and SOAP replies, with entity declarations ignored.
//!
//! quick-xml reads each reply in one streaming pass, retaining the text of the
//! child elements the UPnP code uses. Unknown entity references read as empty
//! with a document type declaration and fail without one; nothing is expanded
//! or fetched. Character references keep their meaning.
//!
//! Text and CDATA remain separate nodes. Whitespace-only text is dropped outside
//! `xml:space="preserve"`, and received line endings are preserved. The parser
//! also enforces document rules left to quick-xml's caller: one root element,
//! no text outside it, and every element closed.
use quick_xml::{
    NsReader,
    escape::resolve_xml_entity,
    events::{BytesDecl, BytesRef, BytesStart, Event},
    name::{Namespace, NamespaceResolver, ResolveResult},
};
use std::{fmt, ops::Range};

/// The deepest element nesting read.
const MAX_DEPTH: usize = 128;

#[derive(Debug)]
pub(super) enum XmlError {
    /// quick-xml rejected the document.
    Malformed(quick_xml::Error),
    /// A version other than 1.0, a standalone value other than yes or no, or
    /// pseudo-attributes that cannot be read.
    Declaration,
    /// A document type declaration after another one or after the root
    /// element.
    Doctype,
    /// No root element, a second one, or text, a reference or a CDATA section
    /// outside it.
    Root,
    /// An element that does not close before the document ends.
    Unclosed,
    /// A reference to an entity other than the predefined ones in a reply
    /// without a document type declaration.
    UnknownEntity,
    /// An element or attribute name with a prefix bound to no namespace.
    UnknownPrefix,
    /// Elements nest deeper than [`MAX_DEPTH`].
    Depth,
    /// A processing instruction named `xml` in any letter case, or an XML
    /// declaration that does not start the document.
    ReservedTarget,
    /// An `xml:space` value other than `preserve` or `default`.
    XmlSpace,
    /// A prefix bound to an empty namespace name (`xmlns:p=""`).
    EmptyNamespace,
}
impl fmt::Display for XmlError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(error) => write!(formatter, "invalid UPnP XML: {error}"),
            Self::Declaration => formatter.write_str("invalid UPnP XML declaration"),
            Self::Doctype => formatter.write_str("misplaced UPnP XML document type"),
            Self::Root => formatter.write_str("UPnP XML without exactly one root element"),
            Self::Unclosed => formatter.write_str("unclosed UPnP XML element"),
            Self::UnknownEntity => formatter.write_str("undeclared UPnP XML entity"),
            Self::UnknownPrefix => formatter.write_str("unbound UPnP XML namespace prefix"),
            Self::Depth => write!(formatter, "UPnP XML nests elements deeper than {MAX_DEPTH}"),
            Self::ReservedTarget => {
                formatter.write_str("UPnP XML processing instruction named xml")
            }
            Self::XmlSpace => formatter.write_str("invalid UPnP XML xml:space value"),
            Self::EmptyNamespace => formatter.write_str("UPnP XML prefix bound to no namespace"),
        }
    }
}
impl std::error::Error for XmlError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Malformed(error) => Some(error),
            _ => None,
        }
    }
}

/// Select elements by namespace and name, then collect the text of the first
/// child with each qualified name in `children`.
pub(super) struct Query<const N: usize> {
    pub(super) namespace: &'static str,
    pub(super) name: &'static str,
    pub(super) children: [&'static str; N],
}

/// The children's text of the elements a [`Query`] selects.
pub(super) struct Reply<const N: usize> {
    /// Element text in document order; each element occupies one range.
    text: String,
    /// `N` ranges in `text` per selected element, in document order; `None`
    /// for a missing child.
    children: Vec<Option<Range<usize>>>,
    ignored_entities: bool,
}
impl<const N: usize> Reply<N> {
    pub(super) fn read(text: &str, query: &Query<N>) -> Result<Self, XmlError> {
        let reading = read(
            text,
            Selection {
                namespace: query.namespace,
                name: query.name,
                children: &query.children,
            },
        )?;
        Ok(Self {
            text: reading.text,
            children: reading.children,
            ignored_entities: reading.ignored_entities,
        })
    }
    /// Whether the reply referred to entities, which read as empty.
    pub(super) fn ignored_entities(&self) -> bool {
        self.ignored_entities
    }
    /// For each selected element in document order, its children's text,
    /// empty for a missing child.
    pub(super) fn elements(&self) -> impl Iterator<Item = [&str; N]> {
        self.children.chunks_exact(N).map(|children| {
            std::array::from_fn(|index| {
                children[index]
                    .clone()
                    .map_or("", |range| &self.text[range])
            })
        })
    }
}

/// A [`Query`] without its child count, so that one reader serves every
/// query.
#[derive(Clone, Copy)]
struct Selection<'q> {
    namespace: &'q str,
    name: &'q str,
    children: &'q [&'q str],
}

/// The state of one pass over a reply.
#[derive(Default)]
struct Reading {
    text: String,
    children: Vec<Option<Range<usize>>>,
    ignored_entities: bool,
    /// The open elements, innermost last.
    open: Vec<Open>,
    /// Character data since the last markup.
    run: String,
    /// Whether `run` consists of whitespace to discard outside preserved space.
    whitespace: bool,
    root: bool,
    doctype: bool,
}

struct Open {
    /// Whether whitespace-only text inside is kept (`xml:space`).
    preserve: bool,
    /// The first of this element's slots in `children` when the query selects
    /// it.
    selected: Option<usize>,
    /// The slot in `children` this element's text fills, from `start` in
    /// `text`.
    slot: Option<usize>,
    start: usize,
}

fn read(source: &str, selection: Selection<'_>) -> Result<Reading, XmlError> {
    let mut reader = NsReader::from_str(source);
    reader.config_mut().check_comments = true;
    let mut reading = Reading {
        whitespace: true,
        ..Reading::default()
    };
    let mut first = true;
    loop {
        let event = reader.read_event().map_err(XmlError::Malformed)?;
        if !matches!(event, Event::Text(_) | Event::GeneralRef(_)) {
            reading.end_run();
        }
        match event {
            Event::Decl(declaration) if first => check_declaration(&declaration)?,
            Event::Decl(_) => return Err(XmlError::ReservedTarget),
            Event::PI(instruction) if instruction.target().eq_ignore_ascii_case("xml") => {
                return Err(XmlError::ReservedTarget);
            }
            Event::PI(_) | Event::Comment(_) => {}
            Event::DocType(_) => {
                if reading.root || reading.doctype {
                    return Err(XmlError::Doctype);
                }
                reading.doctype = true;
            }
            Event::Start(start) => reading.start(&start, reader.resolver(), selection, false)?,
            Event::Empty(start) => reading.start(&start, reader.resolver(), selection, true)?,
            Event::End(_) => reading.end(),
            Event::Text(text) => reading.literal(&text)?,
            Event::GeneralRef(reference) => reading.reference(&reference)?,
            Event::CData(data) => {
                if reading.open.is_empty() {
                    return Err(XmlError::Root);
                }
                reading.text.push_str(&data);
            }
            Event::Eof => return reading.finish(),
        }
        first = false;
    }
}

impl Reading {
    fn start(
        &mut self,
        start: &BytesStart<'_>,
        resolver: &NamespaceResolver,
        selection: Selection<'_>,
        empty: bool,
    ) -> Result<(), XmlError> {
        if self.open.len() == MAX_DEPTH {
            return Err(XmlError::Depth);
        }
        if self.open.is_empty() {
            if self.root {
                return Err(XmlError::Root);
            }
            self.root = true;
        }
        let space = self.attributes(start, resolver)?;
        let parent = self.open.last();
        let preserve = space.unwrap_or(parent.is_some_and(|parent| parent.preserve));
        let slot = parent.and_then(|parent| {
            let first = parent.selected?;
            let child = selection
                .children
                .iter()
                .position(|child| *child == start.name().as_ref())?;
            self.children[first + child]
                .is_none()
                .then_some(first + child)
        });
        let selected = match resolver.resolve_element(start.name()) {
            (ResolveResult::Unknown(_), _) => return Err(XmlError::UnknownPrefix),
            (ResolveResult::Bound(Namespace(namespace)), name)
                if namespace == selection.namespace && name.as_ref() == selection.name =>
            {
                let first = self.children.len();
                self.children.resize(first + selection.children.len(), None);
                Some(first)
            }
            _ => None,
        };
        let start = self.text.len();
        if empty {
            if let Some(slot) = slot {
                self.children[slot] = Some(start..start);
            }
        } else {
            self.open.push(Open {
                preserve,
                selected,
                slot,
                start,
            });
        }
        Ok(())
    }
    /// Checks the attributes of `start` and returns its `xml:space` value.
    fn attributes(
        &mut self,
        start: &BytesStart<'_>,
        resolver: &NamespaceResolver,
    ) -> Result<Option<bool>, XmlError> {
        let mut space = None;
        for attribute in start.attributes() {
            let attribute = attribute.map_err(|error| XmlError::Malformed(error.into()))?;
            let name = attribute.key.as_ref();
            if attribute.key.as_namespace_binding().is_none()
                && let (ResolveResult::Unknown(_), _) = resolver.resolve_attribute(attribute.key)
            {
                return Err(XmlError::UnknownPrefix);
            }
            let value = attribute
                .normalized_value_with(quick_xml::XmlVersion::Implicit1_0, 1, |entity| {
                    self.entity(entity)
                })
                .map_err(XmlError::Malformed)?;
            if name == "xml:space" {
                space = Some(xml_space(&value).ok_or(XmlError::XmlSpace)?);
            }
            if name.starts_with("xmlns:") && value.is_empty() {
                return Err(XmlError::EmptyNamespace);
            }
        }
        Ok(space)
    }
    fn end(&mut self) {
        let Some(open) = self.open.pop() else {
            return;
        };
        if let Some(slot) = open.slot {
            self.children[slot] = Some(open.start..self.text.len());
        }
    }
    fn literal(&mut self, text: &str) -> Result<(), XmlError> {
        let whitespace = text.chars().all(is_space);
        if self.open.is_empty() && !whitespace {
            return Err(XmlError::Root);
        }
        self.run.push_str(text);
        self.whitespace &= whitespace;
        Ok(())
    }
    fn reference(&mut self, reference: &BytesRef<'_>) -> Result<(), XmlError> {
        if self.open.is_empty() {
            return Err(XmlError::Root);
        }
        if let Some(character) = reference.resolve_char_ref().map_err(XmlError::Malformed)? {
            // Decimal character references count as text even when they encode whitespace.
            self.whitespace &= reference.starts_with("#x") && is_space(character);
            self.run.push(character);
            return Ok(());
        }
        let value = self.entity(reference).ok_or(XmlError::UnknownEntity)?;
        if !value.is_empty() {
            self.whitespace = false;
            self.run.push_str(value);
        }
        Ok(())
    }
    /// The replacement text of a reference to the entity `name`: a predefined
    /// entity's character, or empty for any other entity when the reply has a
    /// document type declaration.
    fn entity(&mut self, name: &str) -> Option<&'static str> {
        resolve_xml_entity(name).or_else(|| {
            self.ignored_entities |= self.doctype;
            self.doctype.then_some("")
        })
    }
    /// Adds the character data since the last markup to `text`, without
    /// whitespace-only text outside `xml:space="preserve"`.
    fn end_run(&mut self) {
        if let Some(open) = self.open.last()
            && (open.preserve || !self.whitespace)
        {
            self.text.push_str(&self.run);
        }
        self.run.clear();
        self.whitespace = true;
    }
    fn finish(self) -> Result<Self, XmlError> {
        if !self.open.is_empty() {
            return Err(XmlError::Unclosed);
        }
        if !self.root {
            return Err(XmlError::Root);
        }
        Ok(self)
    }
}

/// Accept version 1.0 and a standalone value of yes or no, ignoring the
/// encoding of text that is already decoded.
fn check_declaration(declaration: &BytesDecl<'_>) -> Result<(), XmlError> {
    let version = declaration.version().map_err(|_| XmlError::Declaration)?;
    let encoding = declaration.encoding().transpose();
    let standalone = declaration
        .standalone()
        .transpose()
        .map_err(|_| XmlError::Declaration)?;
    let valid = version == "1.0"
        && encoding.is_ok()
        && standalone
            .as_deref()
            .is_none_or(|value| matches!(value, "yes" | "no"));
    if valid {
        Ok(())
    } else {
        Err(XmlError::Declaration)
    }
}

/// Trim XML whitespace from an `xml:space` value: `Some(true)` for
/// `preserve`, `Some(false)` for `default`.
fn xml_space(value: &str) -> Option<bool> {
    match value.trim_matches(is_space) {
        "preserve" => Some(true),
        "default" => Some(false),
        _ => None,
    }
}

fn is_space(character: char) -> bool {
    matches!(character, ' ' | '\t' | '\n' | '\r')
}
