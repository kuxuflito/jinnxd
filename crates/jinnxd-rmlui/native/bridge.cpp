#include "bridge.h"
#include <RmlUi/Core.h>
#include <lunasvg.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
std::atomic_flag occupied = ATOMIC_FLAG_INIT;
void Require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::filesystem::path Relative(const char *text) {
    Require(text && *text, "asset path must not be empty");
    const auto path = std::filesystem::u8path(text);
    Require(!path.is_absolute() && !path.has_root_name(), "asset path must be relative");
    for (const auto &part : path)
        Require(part != "..", "asset path must stay inside the asset directory");
    Require(std::string(text).find(':') == std::string::npos &&
                std::string(text).find('\\') == std::string::npos,
            "asset paths must use relative forward-slash paths");
    return path;
}
class Files final : public Rml::FileInterface {
    std::filesystem::path root;

  public:
    explicit Files(const char *path) : root(std::filesystem::u8path(path)) {
        Require(std::filesystem::is_directory(root), "asset directory does not exist");
    }
    Rml::FileHandle Open(const Rml::String &name) override {
        std::filesystem::path path;
        try {
            path = root / Relative(name.c_str());
        } catch (const std::exception &) {
            return 0;
        }
#ifdef _WIN32
        return reinterpret_cast<Rml::FileHandle>(_wfopen(path.c_str(), L"rb"));
#else
        return reinterpret_cast<Rml::FileHandle>(std::fopen(path.c_str(), "rb"));
#endif
    }
    void Close(Rml::FileHandle handle) override { std::fclose(reinterpret_cast<FILE *>(handle)); }
    size_t Read(void *data, size_t size, Rml::FileHandle handle) override {
        return std::fread(data, 1, size, reinterpret_cast<FILE *>(handle));
    }
    bool Seek(Rml::FileHandle handle, long offset, int origin) override {
        return std::fseek(reinterpret_cast<FILE *>(handle), offset, origin) == 0;
    }
    size_t Tell(Rml::FileHandle handle) override {
        const auto p = std::ftell(reinterpret_cast<FILE *>(handle));
        return p < 0 ? 0 : size_t(p);
    }
};
class System final : public Rml::SystemInterface {
  public:
    double elapsed = 0;
    std::string error;
    double GetElapsedTime() override { return elapsed; }
    bool LogMessage(Rml::Log::Type type, const Rml::String &text) override {
        if (type <= Rml::Log::LT_ASSERT && error.empty())
            error = text;
        return true;
    }
};
struct Mesh {
    uint64_t id;
    std::vector<JrVertex> vertices;
    std::vector<uint32_t> indices;
};
struct Texture {
    uint64_t id;
    uint32_t width, height;
    std::vector<uint8_t> rgba;
};
struct Draw {
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<Texture> texture;
    JrDraw view{};
};
struct Command {
    JrCommand view{};
    std::vector<float> sigmas;
};
class Render final : public Rml::RenderInterface {
    uint64_t next_id = 1;
    uint32_t next_layer = 1;
    std::vector<uint32_t> layers{0};
    std::unordered_map<std::string, std::shared_ptr<Texture>> registered;
    JrDecode decode = nullptr;
    JrReleaseDecoded release = nullptr;
    Command &Add(uint32_t tag) {
        Require(commands.size() < 65536, "RmlUi command limit exceeded");
        commands.emplace_back();
        auto &command = commands.back();
        command.view.tag = tag;
        command.view.has_scissor = scissors;
        std::copy(scissor.begin(), scissor.end(), command.view.scissor);
        return command;
    }
    bool scissors = false;
    std::array<int32_t, 4> scissor{};
    Rml::Matrix4f transform = Rml::Matrix4f::Identity();
    void Unsupported(const char *feature) {
        if (error.empty())
            error = std::string("unsupported RmlUi rendering: ") + feature;
    }

  public:
    std::string error;
    std::vector<Draw> frame;
    std::vector<JrDraw> views;
    std::vector<Command> commands;
    std::vector<JrCommand> command_views;
    Render(JrDecode decoder, JrReleaseDecoded releaser) : decode(decoder), release(releaser) {}
    bool layers_balanced() const { return layers.size() == 1; }
    void Unregister(const char *name) {
        Relative(name);
        registered.erase(name);
    }
    void Register(const std::string &name, const uint8_t *pixels, size_t count, uint32_t width,
                  uint32_t height) {
        Relative(name.c_str());
        Require(width && height && width <= 4096 && height <= 4096 &&
                    uint64_t(width) * height * 4 == count,
                "invalid registered texture");
        auto found = registered.find(name);
        if (found != registered.end()) {
            const auto &old = *found->second;
            Require(old.width == width && old.height == height && old.rgba.size() == count &&
                        std::equal(old.rgba.begin(), old.rgba.end(), pixels),
                    "registered texture names are immutable; use a new versioned name");
            return;
        }
        size_t bytes = count;
        for (const auto &entry : registered)
            bytes += entry.second->rgba.size();
        Require(bytes <= 64 * 1024 * 1024, "registered textures exceed 64 MiB");
        registered[name] =
            std::make_shared<Texture>(Texture{next_id++, width, height, {pixels, pixels + count}});
    }
    void Begin() {
        frame.clear();
        views.clear();
        commands.clear();
        command_views.clear();
        layers = {0};
        next_layer = 1;
        scissors = false;
        transform = Rml::Matrix4f::Identity();
    }
    Rml::CompiledGeometryHandle CompileGeometry(Rml::Span<const Rml::Vertex> vertices,
                                                Rml::Span<const int> indices) override {
        auto mesh = std::make_shared<Mesh>();
        mesh->id = next_id++;
        mesh->vertices.reserve(vertices.size());
        for (const auto &v : vertices)
            mesh->vertices.push_back({{v.position.x, v.position.y},
                                      {v.colour.red, v.colour.green, v.colour.blue, v.colour.alpha},
                                      {v.tex_coord.x, v.tex_coord.y}});
        for (int index : indices) {
            Require(index >= 0 && size_t(index) < vertices.size(),
                    "RmlUi produced an invalid geometry index");
            mesh->indices.push_back(uint32_t(index));
        }
        return reinterpret_cast<Rml::CompiledGeometryHandle>(
            new std::shared_ptr<Mesh>(std::move(mesh)));
    }
    void ReleaseGeometry(Rml::CompiledGeometryHandle handle) override {
        delete reinterpret_cast<std::shared_ptr<Mesh> *>(handle);
    }
    void RenderGeometry(Rml::CompiledGeometryHandle handle, Rml::Vector2f translation,
                        Rml::TextureHandle texture) override {
        Draw draw;
        draw.mesh = *reinterpret_cast<std::shared_ptr<Mesh> *>(handle);
        if (texture)
            draw.texture = *reinterpret_cast<std::shared_ptr<Texture> *>(texture);
        auto &v = draw.view;
        v.mesh_id = draw.mesh->id;
        v.vertices = draw.mesh->vertices.data();
        v.vertex_count = draw.mesh->vertices.size();
        v.indices = draw.mesh->indices.data();
        v.index_count = draw.mesh->indices.size();
        if (draw.texture) {
            v.texture_id = draw.texture->id;
            v.width = draw.texture->width;
            v.height = draw.texture->height;
            v.rgba = draw.texture->rgba.data();
            v.rgba_count = draw.texture->rgba.size();
        }
        v.translation[0] = translation.x;
        v.translation[1] = translation.y;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                v.transform[c * 4 + r] = transform.GetColumn(c)[r];
        v.has_scissor = scissors;
        std::copy(scissor.begin(), scissor.end(), v.scissor);
        frame.push_back(std::move(draw));
        Add(0).view.draw = frame.size() - 1;
    }
    Rml::TextureHandle LoadTexture(Rml::Vector2i &size, const Rml::String &source) override {
        auto found = registered.find(source);
        std::shared_ptr<Texture> texture;
        if (found != registered.end())
            texture = found->second;
        else {
            JrDecoded decoded{};
            struct Release {
                JrDecoded &value;
                JrReleaseDecoded release;
                ~Release() {
                    if (value.pixels)
                        release(value.pixels, value.count);
                }
            } guard{decoded, release};
            auto *files = Rml::GetFileInterface();
            auto handle = files->Open(source);
            std::vector<uint8_t> encoded;
            if (handle) {
                struct Close {
                    Rml::FileInterface *files;
                    Rml::FileHandle handle;
                    ~Close() { files->Close(handle); }
                } close{files, handle};
                if (files->Seek(handle, 0, SEEK_END)) {
                    const size_t length = files->Tell(handle);
                    if (length && length <= 16 * 1024 * 1024 && files->Seek(handle, 0, SEEK_SET)) {
                        encoded.resize(length);
                        if (files->Read(encoded.data(), length, handle) != length)
                            encoded.clear();
                    }
                }
            }
            if (!encoded.empty() && decode(encoded.data(), encoded.size(), &decoded) == 0) {
                Require(decoded.width && decoded.height && decoded.width <= 4096 &&
                            decoded.height <= 4096 &&
                            uint64_t(decoded.width) * decoded.height * 4 == decoded.count &&
                            decoded.pixels,
                        "invalid decoded texture");
                texture = std::make_shared<Texture>(
                    Texture{next_id++,
                            decoded.width,
                            decoded.height,
                            {decoded.pixels, decoded.pixels + decoded.count}});
            } else {
                // Missing or corrupt artwork is visible without disabling the document.
                texture = std::make_shared<Texture>(
                    Texture{next_id++,
                            2,
                            2,
                            {96, 32, 96, 255, 32, 32, 32, 255, 32, 32, 32, 255, 96, 32, 96, 255}});
            }
        }
        size = {int(texture->width), int(texture->height)};
        return reinterpret_cast<Rml::TextureHandle>(
            new std::shared_ptr<Texture>(std::move(texture)));
    }
    Rml::TextureHandle GenerateTexture(Rml::Span<const Rml::byte> data,
                                       Rml::Vector2i size) override {
        Require(size.x > 0 && size.y > 0 && uint64_t(size.x) * uint64_t(size.y) * 4 == data.size(),
                "invalid generated texture dimensions");
        auto texture = std::make_shared<Texture>(
            Texture{next_id++, uint32_t(size.x), uint32_t(size.y), {data.begin(), data.end()}});
        return reinterpret_cast<Rml::TextureHandle>(
            new std::shared_ptr<Texture>(std::move(texture)));
    }
    void ReleaseTexture(Rml::TextureHandle handle) override {
        delete reinterpret_cast<std::shared_ptr<Texture> *>(handle);
    }
    void EnableScissorRegion(bool enabled) override { scissors = enabled; }
    void SetScissorRegion(Rml::Rectanglei region) override {
        scissor = {region.Left(), region.Top(), region.Width(), region.Height()};
    }
    void SetTransform(const Rml::Matrix4f *matrix) override {
        transform = matrix ? *matrix : Rml::Matrix4f::Identity();
    }
    void EnableClipMask(bool enabled) override { Add(4).view.operation = enabled; }
    void RenderToClipMask(Rml::ClipMaskOperation operation, Rml::CompiledGeometryHandle geometry,
                          Rml::Vector2f translation) override {
        RenderGeometry(geometry, translation, 0);
        auto &command = commands.back().view;
        command.tag = 5;
        if (operation == Rml::ClipMaskOperation::Set)
            command.operation = 0;
        else if (operation == Rml::ClipMaskOperation::SetInverse)
            command.operation = 1;
        else if (operation == Rml::ClipMaskOperation::Intersect)
            command.operation = 2;
        else
            Unsupported("unknown clip operation");
    }
    Rml::LayerHandle PushLayer() override {
        Require(layers.size() < 32, "RmlUi layer depth exceeds limit");
        const uint32_t id = next_layer++;
        layers.push_back(id);
        Add(1).view.source = id;
        return id;
    }
    void PopLayer() override {
        Require(layers.size() > 1, "unbalanced RmlUi layers");
        layers.pop_back();
        Add(2);
    }
    void CompositeLayers(Rml::LayerHandle source, Rml::LayerHandle destination,
                         Rml::BlendMode blend,
                         Rml::Span<const Rml::CompiledFilterHandle> filters) override {
        auto &command = Add(3);
        command.view.source = uint32_t(source);
        command.view.destination = uint32_t(destination);
        command.view.operation = blend == Rml::BlendMode::Replace ? 1 : 0;
        for (auto handle : filters)
            command.sigmas.push_back(*reinterpret_cast<float *>(handle));
    }
    Rml::TextureHandle SaveLayerAsTexture() override {
        Unsupported("layer textures");
        return 0;
    }
    Rml::CompiledFilterHandle SaveLayerAsMaskImage() override {
        Unsupported("mask images");
        return 0;
    }
    Rml::CompiledFilterHandle CompileFilter(const Rml::String &name,
                                            const Rml::Dictionary &parameters) override {
        if (name != "blur") {
            Unsupported("filter other than blur");
            return 0;
        }
        // The renderer validates the sigma range it supports when it receives the frame.
        float sigma = Rml::Get(parameters, "sigma", 0.f);
        return reinterpret_cast<Rml::CompiledFilterHandle>(new float(sigma));
    }
    void ReleaseFilter(Rml::CompiledFilterHandle filter) override {
        delete reinterpret_cast<float *>(filter);
    }
    Rml::CompiledShaderHandle CompileShader(const Rml::String &, const Rml::Dictionary &) override {
        Unsupported("shaders");
        return 0;
    }
    void RenderShader(Rml::CompiledShaderHandle, Rml::CompiledGeometryHandle, Rml::Vector2f,
                      Rml::TextureHandle) override {
        Unsupported("shaders");
    }
};
// Long titles scroll inside their clipping line: hold at the start, ease to the end at an average
// speed, hold, ease back, repeat. The timing and speed are the ten-foot UI's.
constexpr double kMarqueeHold = 1.5;
constexpr double kMarqueeSpeed = 35;
// How far (px, >= 0) the text is shifted left `elapsed` seconds into its cycle; 0 when it fits.
double MarqueeOffset(double overflow, double speed, double elapsed) {
    if (!(overflow >= 1) || !(speed > 0) || !(elapsed >= 0) || !std::isfinite(overflow) ||
        !std::isfinite(elapsed))
        return 0;
    const double move = overflow / speed, period = 2 * kMarqueeHold + 2 * move;
    double t = std::fmod(elapsed, period);
    auto ease = [](double x) { return x * x * (3 - 2 * x); };
    if (t < kMarqueeHold)
        return 0;
    t -= kMarqueeHold;
    if (t < move)
        return overflow * ease(t / move);
    t -= move;
    if (t < kMarqueeHold)
        return overflow;
    t -= kMarqueeHold;
    return overflow * (1 - ease(std::min(1.0, t / move)));
}
// Seconds from `elapsed` until the offset next changes: 0 while it moves, the rest of the hold
// while it holds, infinity when the text fits.
double MarqueeWait(double overflow, double speed, double elapsed) {
    if (!(overflow >= 1))
        return INFINITY;
    const double move = overflow / speed, period = 2 * kMarqueeHold + 2 * move;
    const double t = std::fmod(elapsed, period);
    if (t < kMarqueeHold)
        return kMarqueeHold - t;
    if (t >= kMarqueeHold + move && t < 2 * kMarqueeHold + move)
        return 2 * kMarqueeHold + move - t;
    return 0;
}
template <class F> int Guard(char *error, size_t capacity, F function) noexcept {
    if (error && capacity)
        *error = 0;
    try {
        function();
        return 0;
    } catch (const std::exception &e) {
        if (error && capacity)
            std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        if (error && capacity)
            std::snprintf(error, capacity, "%s", "unknown native RmlUi failure");
    }
    return 1;
}
} // namespace
struct JrSession {
    Files files;
    System system;
    Render render;
    bool initialized = false, poisoned = false;
    Rml::Context *context = nullptr;
    std::vector<Rml::ElementDocument *> documents;
    // Focus groups whose selected element is scrolled into view after the next layout.
    struct Scroll {
        size_t document;
        std::string container, name;
    };
    std::vector<Scroll> scrolls;
    // RmlUi rounds offsets to whole pixels; keep subpixel input on its scroll container.
    Rml::ObserverPtr<Rml::Element> pointer_scroll;
    Rml::Vector2f scroll_remainder{}, scroll_position{};
    // Documents whose `#entry-caret` is scrolled into view after the next layout: new content
    // of an element holding it moves the caret.
    std::vector<size_t> carets;
    // A `.marquee` element in a shown document. The text hands the cycle to an element that
    // replaces one with the same text, so rewriting a slot does not restart its title.
    struct Marquee {
        Rml::ObserverPtr<Rml::Element> element;
        Rml::String text;
        float overflow = 0;
        double start = 0;
        float offset = 0;
        bool measured = false;
        // The line had no layout at the last pass: not displayed, or no width.
        bool hidden = false;
    };
    std::vector<Marquee> marquees, next_marquees;
    // Reused by every pass, so a pass allocates only for new or changed titles.
    std::vector<Rml::Element *> walk;
    Rml::String markup;
    explicit JrSession(const char *assets, JrDecode decode, JrReleaseDecoded release)
        : files(assets), render(decode, release) {}
    ~JrSession() noexcept {
        // Keep callback objects alive until the process-global RmlUi state is gone.
        try {
            if (initialized)
                Rml::Shutdown();
            Rml::SetFileInterface(nullptr);
            Rml::SetSystemInterface(nullptr);
            Rml::SetRenderInterface(nullptr);
        } catch (...) {
        }
    }
    void Check() { Require(!poisoned, "native session is unusable after a failed update/render"); }
    void CheckErrors() {
        Require(render.error.empty(), render.error);
        Require(system.error.empty(), system.error);
    }
    Rml::ElementDocument *Document(size_t document) {
        Check();
        Require(document < documents.size(), "unknown document");
        return documents[document];
    }
    Rml::Element *Element(size_t document, const char *id) {
        Require(id && *id, "element id must not be empty");
        auto *element = Document(document)->GetElementById(id);
        Require(element, std::string("document has no element #") + id);
        return element;
    }
    // The elements of a focus group. RmlUi gathers them breadth first; when every one carries
    // `data-nav-index`, as the avatar picker's controls do, they are ordered by it.
    static Rml::ElementList Group(Rml::Element *container, const char *name) {
        Rml::ElementList elements;
        container->GetElementsByClassName(elements, name);
        const auto index = [](Rml::Element *element) {
            return element->GetAttribute<int>("data-nav-index", -1);
        };
        if (!elements.empty() &&
            std::all_of(elements.begin(), elements.end(), [&](auto *e) { return index(e) >= 0; }))
            std::stable_sort(elements.begin(), elements.end(),
                             [&](auto *a, auto *b) { return index(a) < index(b); });
        return elements;
    }
    // Scrolls each `.marquee` element of the shown documents inside its parent, the clipping
    // line, by the width it overflows that line. Runs before the frame's layout and measures the
    // previous one: a new element waits a frame for its layout, inside the opening hold. A changed
    // text or overflow starts the cycle over. Returns the elapsed time at which an offset next
    // changes, infinity when none will.
    double UpdateMarquees(double now, float dp) {
        walk.clear();
        for (auto *document : documents)
            if (document->IsVisible())
                walk.push_back(document);
        next_marquees.clear();
        double due = INFINITY;
        while (!walk.empty()) {
            auto *element = walk.back();
            walk.pop_back();
            for (int i = element->GetNumChildren() - 1; i >= 0; --i)
                walk.push_back(element->GetChild(i));
            if (element->IsClassSet("marquee"))
                due = std::min(due, UpdateMarquee(element, now, dp));
        }
        marquees.swap(next_marquees);
        return due;
    }
    // A title's text: its text node's own string, read without a copy; markup inside the title
    // is serialised into the reused buffer.
    const Rml::String &Text(Rml::Element *element) {
        if (element->GetNumChildren() == 1)
            if (auto *node = rmlui_dynamic_cast<Rml::ElementText *>(element->GetChild(0)))
                return node->GetText();
        markup.clear();
        element->GetInnerRML(markup);
        return markup;
    }
    double UpdateMarquee(Rml::Element *element, double now, float dp) {
        auto *line = element->GetParentNode();
        if (!line)
            return INFINITY;
        const Rml::String &text = Text(element);
        auto same = [&](const Marquee &marquee) {
            return marquee.element.get() == element && marquee.text == text;
        };
        auto found = std::find_if(marquees.begin(), marquees.end(), same);
        const bool fresh = found == marquees.end();
        Marquee marquee;
        if (!fresh)
            marquee = std::move(*found);
        else {
            auto predecessor = std::find_if(marquees.begin(), marquees.end(),
                                            [&](const Marquee &m) { return m.text == text; });
            if (predecessor != marquees.end())
                marquee = *predecessor;
            else
                marquee = {{}, text, 0, now, 0, false};
            marquee.element = element->GetObserverPtr();
        }
        // RmlUi keeps the last box of an element that is no longer displayed.
        const float client = line->IsVisible(true) ? line->GetClientWidth() : 0.f;
        marquee.hidden = client <= 0;
        // A new element has no layout of its own until this frame's update.
        if (!fresh && !marquee.hidden) {
            const float width = std::max(line->GetScrollWidth(),
                                         element->GetBox().GetSize(Rml::BoxArea::Border).x);
            const float overflow = std::max(0.f, width - client);
            if (std::fabs(overflow - marquee.overflow) >= 0.5f) {
                marquee.overflow = overflow;
                marquee.start = now;
            }
            marquee.measured = true;
        }
        const double speed = kMarqueeSpeed * dp, elapsed = now - marquee.start;
        const float offset = float(MarqueeOffset(marquee.overflow, speed, elapsed));
        if (offset != marquee.offset || fresh) {
            element->SetProperty(Rml::PropertyId::Transform,
                                 Rml::Transform::MakeProperty({Rml::Transforms::TranslateX(-offset)}));
            marquee.offset = offset;
        }
        // A new element is measured in the next frame. One whose line has no layout asks for no
        // frame, measured before or not: `ShownMarquees` asks for one when the line is laid out.
        const double due = fresh ? now
                           : !marquee.hidden && marquee.measured
                               ? now + MarqueeWait(marquee.overflow, speed, elapsed)
                               : INFINITY;
        next_marquees.push_back(std::move(marquee));
        return due;
    }
    // Runs after the frame's update, which computes the styles set since the pass: a frame now
    // when the line of a marquee without layout is displayed again.
    double ShownMarquees(double now) const {
        for (const auto &marquee : marquees)
            if (marquee.hidden && marquee.element)
                if (auto *line = marquee.element->GetParentNode();
                    line && line->IsVisible(true) && line->GetClientWidth() > 0)
                    return now;
        return INFINITY;
    }
    // Rows that scroll (`setting-row`, `scroll-row`) and the entry caret come into view at the
    // nearest edge.
    bool ScrollFocus() {
        bool scrolled = false;
        const Rml::ScrollIntoViewOptions nearest{Rml::ScrollAlignment::Nearest,
                                                 Rml::ScrollAlignment::Nearest,
                                                 Rml::ScrollBehavior::Instant,
                                                 Rml::ScrollParentage::Closest};
        for (const auto &scroll : scrolls) {
            auto *container = documents[scroll.document]->GetElementById(scroll.container);
            if (!container)
                continue;
            for (auto *element : Group(container, scroll.name.c_str()))
                if (element->IsClassSet("selected") &&
                    (element->IsClassSet("setting-row") || element->IsClassSet("scroll-row"))) {
                    element->ScrollIntoView(nearest);
                    scrolled = true;
                }
            for (auto *element : Group(container, "scenery"))
                if (element->IsClassSet("selected") && element->IsClassSet("amiibo-anchor")) {
                    element->ScrollIntoView(nearest);
                    scrolled = true;
                }
        }
        scrolls.clear();
        for (const size_t document : carets) {
            if (auto *caret = documents[document]->GetElementById("entry-caret")) {
                caret->ScrollIntoView(nearest);
                scrolled = true;
            }
        }
        carets.clear();
        return scrolled;
    }
};
extern "C" int jr_create(const char *assets, const char *const *documents, size_t count,
                         JrDecode decode, JrReleaseDecoded release, JrSession **out, char *error,
                         size_t capacity) {
    *out = nullptr;
    return Guard(error, capacity, [&] {
        Require(assets && decode && release, "asset directory and decoder are required");
        Require(documents && count > 0 && count <= 64, "between 1 and 64 documents are required");
        for (size_t i = 0; i < count; ++i)
            Relative(documents[i]);
        Require(!occupied.test_and_set(), "RmlUi already has an active session in this process");
        struct Release {
            bool armed = true;
            ~Release() {
                if (armed)
                    occupied.clear();
            }
        } singleton_release;
        auto session = std::make_unique<JrSession>(assets, decode, release);
        Rml::SetFileInterface(&session->files);
        Rml::SetSystemInterface(&session->system);
        Rml::SetRenderInterface(&session->render);
        session->initialized = Rml::Initialise();
        Require(session->initialized, "could not initialize RmlUi");
        Require(Rml::LoadFontFace("font.ttf"), "missing or invalid font.ttf");
        Require(Rml::LoadFontFace("font-bold.ttf"), "missing or invalid font-bold.ttf");
        Require(Rml::LoadFontFace("cinzel.ttf"), "missing or invalid cinzel.ttf");
        Require(Rml::LoadFontFace("emoji.ttf", true), "missing or invalid emoji.ttf");
        Require(Rml::LoadFontFace("cjk.otf", true, Rml::Style::FontWeight::Normal),
                "missing or invalid cjk.otf");
        session->context = Rml::CreateContext("jinnxd", {1, 1});
        Require(session->context, "could not create RmlUi context");
        for (size_t i = 0; i < count; ++i) {
            auto *document = session->context->LoadDocument(documents[i]);
            Require(document, std::string("could not load RmlUi document ") + documents[i]);
            session->CheckErrors();
            document->Show(Rml::ModalFlag::None, Rml::FocusFlag::None);
            session->documents.push_back(document);
        }
        *out = session.release();
        singleton_release.armed = false;
    });
}
extern "C" int jr_content(JrSession *s, size_t document, const char *id, const char *markup,
                          char *error, size_t capacity) {
    return Guard(error, capacity, [&] {
        Require(markup, "markup is required");
        auto *element = s->Element(document, id);
        element->SetInnerRML(markup);
        for (auto *caret = s->Document(document)->GetElementById("entry-caret"); caret;
             caret = caret->GetParentNode())
            if (caret == element) {
                s->carets.push_back(document);
                break;
            }
        s->CheckErrors();
    });
}
extern "C" int jr_class(JrSession *s, size_t document, const char *id, const char *name,
                        uint8_t enabled, char *error, size_t capacity) {
    return Guard(error, capacity, [&] {
        Require(name && *name, "class name must not be empty");
        s->Element(document, id)->SetClass(name, enabled != 0);
        s->CheckErrors();
    });
}
extern "C" int jr_property(JrSession *s, size_t document, const char *id, const char *name,
                           const char *value, char *error, size_t capacity) {
    return Guard(error, capacity, [&] {
        Require(name && *name, "property name must not be empty");
        auto *element = s->Element(document, id);
        if (value)
            Require(element->SetProperty(name, value),
                    std::string("invalid value for property ") + name);
        else
            element->RemoveProperty(name);
        s->CheckErrors();
    });
}
extern "C" int jr_show(JrSession *s, size_t document, uint8_t visible, char *error,
                       size_t capacity) {
    return Guard(error, capacity, [&] {
        auto *element = s->Document(document);
        if (visible)
            element->Show(Rml::ModalFlag::None, Rml::FocusFlag::None);
        else
            element->Hide();
    });
}
extern "C" int jr_focus(JrSession *s, size_t document, const char *container, const char *name,
                        int64_t index, uint8_t reveal, char *error, size_t capacity) {
    return Guard(error, capacity, [&] {
        Require(name && *name, "focus class must not be empty");
        auto elements = JrSession::Group(s->Element(document, container), name);
        Require(index < int64_t(elements.size()), "focus index outside its group");
        for (size_t i = 0; i < elements.size(); ++i)
            elements[i]->SetClass("selected", int64_t(i) == index);
        if (reveal)
            s->scrolls.push_back({document, container, name});
    });
}
extern "C" int jr_pick(JrSession *s, size_t document, const char *container, const char *name,
                       float x, float y, JrPick *out, uint8_t *found, char *error,
                       size_t capacity) {
    *found = 0;
    return Guard(error, capacity, [&] {
        s->Check();
        Require(name && *name, "focus class must not be empty");
        auto elements = JrSession::Group(s->Element(document, container), name);
        s->poisoned = true;
        Require(s->context->Update(), "RmlUi document update failed");
        if (s->ScrollFocus())
            Require(s->context->Update(), "RmlUi document update failed");
        s->CheckErrors();
        s->poisoned = false;
        Rml::Element *hit = s->context->GetElementAtPoint({x, y});
        Rml::Element *selected = nullptr;
        int64_t index = -1;
        for (size_t i = 0; i < elements.size(); ++i) {
            if (elements[i]->IsClassSet("selected"))
                selected = elements[i];
            for (auto *element = hit; element && index < 0; element = element->GetParentNode())
                if (element == elements[i])
                    index = int64_t(i);
        }
        if (index < 0)
            return;
        *out = {index, elements.size(), 0, 0};
        if (selected) {
            auto *target = elements[size_t(index)];
            const auto centre = target->GetAbsoluteOffset(Rml::BoxArea::Border) +
                                target->GetBox().GetSize(Rml::BoxArea::Border) * 0.5f;
            const auto start = selected->GetAbsoluteOffset(Rml::BoxArea::Border);
            const auto end = start + selected->GetBox().GetSize(Rml::BoxArea::Border);
            const auto side = [](float point, float low, float high) -> int8_t {
                return point < low ? -1 : point > high ? 1 : 0;
            };
            out->vertical = side(centre.y, start.y, end.y);
            out->horizontal = side(centre.x, start.x, end.x);
        }
        *found = 1;
    });
}
extern "C" int jr_scroll(JrSession *s, size_t document, float x, float y, float dx, float dy,
                         uint8_t *handled, char *error, size_t capacity) {
    *handled = 0;
    return Guard(error, capacity, [&] {
        auto *owner = s->Document(document);
        Require(std::isfinite(x) && std::isfinite(y) && std::isfinite(dx) && std::isfinite(dy),
                "invalid scroll coordinates");
        s->poisoned = true;
        Require(s->context->Update(), "RmlUi document update failed");
        if (s->ScrollFocus())
            Require(s->context->Update(), "RmlUi document update failed");
        s->CheckErrors();
        s->poisoned = false;
        auto *hit = s->context->GetElementAtPoint({x, y});
        if (!hit || hit->GetOwnerDocument() != owner)
            return;
        for (auto *element = hit; element && element->GetOwnerDocument() == owner;
             element = element->GetParentNode()) {
            const auto &style = element->GetComputedValues();
            const auto scrollable = [](Rml::Style::Overflow overflow) {
                return overflow == Rml::Style::Overflow::Auto ||
                       overflow == Rml::Style::Overflow::Scroll;
            };
            const bool horizontal = dx != 0 && scrollable(style.overflow_x()) &&
                                    element->GetScrollWidth() > element->GetClientWidth();
            const bool vertical = dy != 0 && scrollable(style.overflow_y()) &&
                                  element->GetScrollHeight() > element->GetClientHeight();
            if (!horizontal && !vertical)
                continue;
            const Rml::Vector2f before(element->GetScrollLeft(), element->GetScrollTop());
            if (s->pointer_scroll.get() != element || s->scroll_position != before) {
                s->pointer_scroll = element->GetObserverPtr();
                s->scroll_remainder = {};
            }
            const auto advance = [](float before, float delta, float maximum, float &remainder) {
                const float desired = before + delta + remainder;
                const float clipped = std::clamp(desired, 0.f, maximum);
                const float rounded = std::round(clipped);
                remainder = desired == clipped ? clipped - rounded : 0;
                return rounded;
            };
            if (horizontal)
                element->SetScrollLeft(
                    advance(before.x, dx, element->GetScrollWidth() - element->GetClientWidth(),
                            s->scroll_remainder.x));
            if (vertical)
                element->SetScrollTop(
                    advance(before.y, dy, element->GetScrollHeight() - element->GetClientHeight(),
                            s->scroll_remainder.y));
            s->scroll_position = {element->GetScrollLeft(), element->GetScrollTop()};
            *handled = 1;
            s->CheckErrors();
            return;
        }
    });
}
#ifdef JR_INSPECT
extern "C" int jr_box(JrSession *s, size_t document, const char *id, uint8_t selected,
                      JrBox *out, uint8_t *found, char *error, size_t capacity) {
    *found = 0;
    return Guard(error, capacity, [&] {
        Rml::Element *element = s->Element(document, id);
        if (selected) {
            Rml::ElementList list;
            element->GetElementsByClassName(list, "selected");
            element = list.empty() ? nullptr : list.front();
        }
        if (!element)
            return;
        const auto offset = element->GetAbsoluteOffset(Rml::BoxArea::Border);
        const auto size = element->GetBox().GetSize(Rml::BoxArea::Border);
        *out = {offset.x, offset.y, size.x, size.y, element->GetScrollTop(),
                element->GetClientHeight()};
        *found = 1;
    });
}
#endif
extern "C" int jr_render(JrSession *s, uint32_t width, uint32_t height, float dp, double elapsed,
                         const JrDraw **draws, size_t *count, const JrCommand **commands,
                         size_t *command_count, double *motion, char *error, size_t capacity) {
    *draws = nullptr;
    *count = 0;
    *commands = nullptr;
    *command_count = 0;
    *motion = INFINITY;
    return Guard(error, capacity, [&] {
        s->Check();
        Require(width > 0 && height > 0 && width <= INT32_MAX && height <= INT32_MAX,
                "invalid render dimensions");
        Require(std::isfinite(dp) && dp > 0 && std::isfinite(elapsed) && elapsed >= 0,
                "invalid render scale/time");
        s->poisoned = true;
        s->render.Begin();
        s->system.elapsed = elapsed;
        s->context->SetDimensions({int(width), int(height)});
        s->context->SetDensityIndependentPixelRatio(dp);
        *motion = s->UpdateMarquees(elapsed, dp);
        Require(s->context->Update(), "RmlUi document update failed");
        if (s->ScrollFocus())
            Require(s->context->Update(), "RmlUi document update failed");
        *motion = std::min(*motion, s->ShownMarquees(elapsed));
        Require(s->context->Render(), "RmlUi document render failed");
        s->CheckErrors();
        for (const auto &draw : s->render.frame)
            s->render.views.push_back(draw.view);
        *draws = s->render.views.data();
        *count = s->render.views.size();
        Require(s->render.layers_balanced(), "unbalanced RmlUi layer stream");
        for (auto &command : s->render.commands) {
            command.view.sigmas = command.sigmas.data();
            command.view.filter_count = command.sigmas.size();
            s->render.command_views.push_back(command.view);
        }
        *commands = s->render.command_views.data();
        *command_count = s->render.command_views.size();
        s->poisoned = false;
    });
}
extern "C" void jr_destroy(JrSession *session) {
    if (session) {
        delete session;
        occupied.clear();
    }
}

extern "C" int jr_texture(JrSession *session, const char *name, const uint8_t *rgba, size_t count,
                          uint32_t width, uint32_t height, char *error, size_t capacity) {
    return Guard(error, capacity, [&] {
        session->Check();
        Require(name && rgba, "texture data required");
        session->render.Register(name, rgba, count, width, height);
    });
}

extern "C" int jr_release_texture(JrSession *session, const char *name, char *error,
                                  size_t capacity) {
    return Guard(error, capacity, [&] {
        session->Check();
        Require(name, "texture name required");
        session->render.Unregister(name);
        Rml::ReleaseTexture(name, &session->render);
    });
}
extern "C" int jr_rasterize_svg(const char *svg, size_t length, uint32_t size, uint8_t *out,
                                char *error, size_t capacity) {
    return Guard(error, capacity, [&] {
        Require(svg && out, "SVG rasterisation needs its text and pixels");
        Require(size > 0 && size <= 4096, "SVG raster size outside 1..4096");
        auto document = lunasvg::Document::loadFromData(svg, length);
        Require(document != nullptr, "could not parse the SVG document");
        const float width = document->width(), height = document->height();
        Require(width > 0.f && height > 0.f, "the SVG document has no size");
        const float side = float(size), scale = std::min(side / width, side / height);
        lunasvg::Bitmap bitmap{int(size), int(size)};
        Require(!bitmap.isNull(), "could not allocate the SVG bitmap");
        bitmap.clear(0);
        document->render(bitmap, lunasvg::Matrix(scale, 0, 0, scale, (side - width * scale) / 2,
                                                 (side - height * scale) / 2));
        // LunaSVG stores premultiplied ARGB32 in native byte order.
        for (uint32_t y = 0; y < size; ++y) {
            const auto *row = reinterpret_cast<const uint32_t *>(bitmap.data() + size_t(y) * bitmap.stride());
            uint8_t *target = out + size_t(y) * size * 4;
            for (uint32_t x = 0; x < size; ++x, target += 4) {
                const uint32_t pixel = row[x], alpha = pixel >> 24;
                uint32_t rgb[3] = {(pixel >> 16) & 0xFF, (pixel >> 8) & 0xFF, pixel & 0xFF};
                for (auto &channel : rgb)
                    channel = alpha == 0 ? 0 : std::min(255u, (channel * 255 + alpha / 2) / alpha);
                target[0] = uint8_t(rgb[0]);
                target[1] = uint8_t(rgb[1]);
                target[2] = uint8_t(rgb[2]);
                target[3] = uint8_t(alpha);
            }
        }
    });
}
