#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct JrSession JrSession;
typedef struct {
    float position[2];
    uint8_t color[4];
    float tex_coord[2];
} JrVertex;
typedef struct {
    uint64_t mesh_id, texture_id;
    const JrVertex *vertices;
    size_t vertex_count;
    const uint32_t *indices;
    size_t index_count;
    const uint8_t *rgba;
    size_t rgba_count;
    uint32_t width, height;
    float translation[2], transform[16];
    int32_t scissor[4];
    uint8_t has_scissor;
} JrDraw;
typedef struct {
    uint32_t tag, source, destination, operation;
    size_t draw;
    const float *sigmas;
    size_t filter_count;
    int32_t scissor[4];
    uint8_t has_scissor;
} JrCommand;
typedef struct {
    uint8_t *pixels;
    size_t count;
    uint32_t width, height;
} JrDecoded;
typedef int (*JrDecode)(const uint8_t *, size_t, JrDecoded *);
typedef void (*JrReleaseDecoded)(uint8_t *, size_t);
/* All functions catch C++ exceptions. Paths and strings are UTF-8, NUL
   terminated. The session and borrowed draw/command views stay on the creating thread.
   Draw/command views are valid until the next render or session destruction. No caller
   pointers retained. */
/* Loads `count` documents in stacking order and shows them; documents are addressed by index. */
int jr_create(const char *assets, const char *const *documents, size_t count, JrDecode decode,
              JrReleaseDecoded release, JrSession **out, char *error, size_t capacity);
int jr_content(JrSession *, size_t document, const char *id, const char *markup, char *error,
               size_t capacity);
int jr_class(JrSession *, size_t document, const char *id, const char *name, uint8_t enabled,
             char *error, size_t capacity);
/* A null value removes the element's own declaration. */
int jr_property(JrSession *, size_t document, const char *id, const char *name, const char *value,
                char *error, size_t capacity);
int jr_show(JrSession *, size_t document, uint8_t visible, char *error, size_t capacity);
/* Gives `selected` to element `index` of the elements with class `name` inside #container, in
   RmlUi's breadth-first order or, when every one carries `data-nav-index`, in that order, and
   removes it from the others; a negative index clears the group. The next
   render scrolls a selected scrolling row into view when reveal is set. */
int jr_focus(JrSession *, size_t document, const char *container, const char *name, int64_t index,
             uint8_t reveal, char *error, size_t capacity);
typedef struct {
    int64_t index;
    size_t count;
    /* Where the element lies from the group's selected element: -1 above or left of its border
       box, 1 below or right of it, 0 overlapping it on that axis or with no selected element. */
    int8_t vertical, horizontal;
} JrPick;
/* Lays out the shown documents and finds the topmost element at pixel (x, y). When it is or lies
   inside element `index` of the focus group that jr_focus names, writes that element to `out` and
   sets `*found`. */
int jr_pick(JrSession *, size_t document, const char *container, const char *name, float x,
            float y, JrPick *out, uint8_t *found, char *error, size_t capacity);
/* Scrolls the nearest overflow:auto/scroll ancestor of the topmost hit, only
   within document. No input event is dispatched. `handled` is set for a scroll
   container, including at its edge. */
int jr_scroll(JrSession *, size_t document, float x, float y, float dx, float dy, uint8_t *handled,
              char *error, size_t capacity);
#ifdef JR_INSPECT
typedef struct {
    float x, y, width, height, scroll_top, client_height;
} JrBox;
/* The laid-out border box of #id, or of the first `selected` element inside it. */
int jr_box(JrSession *, size_t document, const char *id, uint8_t selected, JrBox *out,
           uint8_t *found, char *error, size_t capacity);
#endif
/* Lays out and draws the shown documents at `elapsed` seconds. A `.marquee` element wider than its
   parent scrolls inside it; `*motion` is the elapsed time at which a marquee next moves, infinity
   when none will. */
int jr_render(JrSession *, uint32_t width, uint32_t height, float dp, double elapsed,
              const JrDraw **draws, size_t *count, const JrCommand **commands,
              size_t *command_count, double *motion, char *error, size_t capacity);
int jr_texture(JrSession *, const char *name, const uint8_t *rgba, size_t count, uint32_t width,
               uint32_t height, char *error, size_t capacity);
int jr_release_texture(JrSession *, const char *name, char *error, size_t capacity);
void jr_destroy(JrSession *);
/* Renders `svg` (`length` bytes) into `size` x `size` straight RGBA at `out`, the document's
   intrinsic box fitted and centred. Needs no session; any thread. */
int jr_rasterize_svg(const char *svg, size_t length, uint32_t size, uint8_t *out, char *error,
                     size_t capacity);
#ifdef __cplusplus
}
#endif
