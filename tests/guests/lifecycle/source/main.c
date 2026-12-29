// The lifecycle test guest: a deko3d application that draws a square whose
// size, place and colour change every frame, writes a marker file once it has
// presented MARKER_FRAME frames, and then runs until it is stopped, exits or
// aborts, as GUEST_ENDING selects at build time. Tests read the marker to know
// that the guest, the GPU thread and guest presentation are all live.

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <sys/stat.h>

#include <deko3d.h>
#include <switch.h>

#define GUEST_ENDING_RUN 0
#define GUEST_ENDING_EXIT 1
#define GUEST_ENDING_ABORT 2
#define GUEST_ENDING_PARK 3
#ifndef GUEST_ENDING
#error "GUEST_ENDING must select RUN, EXIT, ABORT or PARK"
#endif

#define SCREEN_WIDTH 1920
#define SCREEN_HEIGHT 1080
#define SCREEN_IMAGES 3

// The workspace memory holds one command region per screen image, then the
// uniform data the shaders read. A region is rewritten only once the fence of
// the frame that last used it has signalled.
#define REGION_SIZE 0x4000
#define PULSE_OFFSET (SCREEN_IMAGES * REGION_SIZE)
#define WORKSPACE_SIZE (PULSE_OFFSET + DK_UNIFORM_BUF_ALIGNMENT)
#define SHADER_MEMORY_SIZE 0x8000

// Presented frames before the marker is written, and after it before the exit
// and abort builds end.
#define MARKER_FRAME 60
#define FRAMES_AFTER_MARKER 30
#define MARKER_DIRECTORY "sdmc:/jinnxd-lifecycle"
#define MARKER_PATH MARKER_DIRECTORY "/presented"
// The marker is written here first and renamed, so it appears complete.
#define MARKER_TEMPORARY_PATH MARKER_DIRECTORY "/presented.partial"

// Frames per colour cycle and per sweep of the square across the screen.
#define COLOUR_PERIOD 90
#define SWEEP_PERIOD 240

// The result the abort build ends with, and the one a failed setup ends with,
// so that a broken guest also fails its session instead of hanging.
#define REQUESTED_ABORT MAKERESULT(Module_Libnx, LibnxError_ShouldNotHappen)
#define SETUP_FAILED MAKERESULT(Module_Libnx, LibnxError_IoError)

// The uniform block both shaders read (std140).
struct Pulse {
    float colour[4];
    // x: the square's horizontal centre; y: half its side.
    float placement[4];
};

struct Screen {
    DkMemBlock memory;
    DkImage images[SCREEN_IMAGES];
    DkSwapchain swapchain;
    // Signalled when the frame last drawn into each image's command region
    // is done.
    DkFence region_free[SCREEN_IMAGES];
    bool region_used[SCREEN_IMAGES];
};

struct Gpu {
    DkDevice device;
    DkQueue queue;
    struct Screen screen;
    DkMemBlock workspace;
    DkCmdBuf recorder;
    DkMemBlock shader_memory;
    DkShader vertex;
    DkShader fragment;
};

static void require(bool condition) {
    if (!condition) {
        diagAbortWithResult(SETUP_FAILED);
    }
}

static uint32_t round_up(uint32_t value, uint32_t multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

static DkMemBlock allocate(DkDevice device, uint32_t size, uint32_t flags) {
    DkMemBlockMaker maker;
    dkMemBlockMakerDefaults(&maker, device, round_up(size, DK_MEMBLOCK_ALIGNMENT));
    maker.flags = flags;
    return dkMemBlockCreate(&maker);
}

// Reads the compiled shader at `path` into shader memory at `*used` and
// advances `*used` to the next aligned offset.
static void read_shader(struct Gpu *gpu, DkShader *shader, const char *path, uint32_t *used) {
    struct stat info;
    require(stat(path, &info) == 0 && info.st_size > 0);
    uint32_t size = (uint32_t)info.st_size;
    require(*used + size <= SHADER_MEMORY_SIZE - DK_SHADER_CODE_UNUSABLE_SIZE);
    FILE *file = fopen(path, "rb");
    require(file != NULL);
    uint8_t *destination = (uint8_t *)dkMemBlockGetCpuAddr(gpu->shader_memory) + *used;
    size_t read = fread(destination, 1, size, file);
    fclose(file);
    require(read == size);
    DkShaderMaker maker;
    dkShaderMakerDefaults(&maker, gpu->shader_memory, *used);
    dkShaderInitialize(shader, &maker);
    require(dkShaderIsValid(shader));
    *used = round_up(*used + size, DK_SHADER_CODE_ALIGNMENT);
}

static void open_screen(struct Gpu *gpu) {
    struct Screen *screen = &gpu->screen;
    DkImageLayoutMaker layout_maker;
    dkImageLayoutMakerDefaults(&layout_maker, gpu->device);
    layout_maker.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent;
    layout_maker.format = DkImageFormat_RGBA8_Unorm;
    layout_maker.dimensions[0] = SCREEN_WIDTH;
    layout_maker.dimensions[1] = SCREEN_HEIGHT;
    DkImageLayout layout;
    dkImageLayoutInitialize(&layout, &layout_maker);
    uint32_t stride =
        round_up((uint32_t)dkImageLayoutGetSize(&layout), dkImageLayoutGetAlignment(&layout));
    screen->memory = allocate(gpu->device, SCREEN_IMAGES * stride,
                              DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image);
    DkImage const *presentable[SCREEN_IMAGES];
    for (uint32_t image = 0; image < SCREEN_IMAGES; image++) {
        dkImageInitialize(&screen->images[image], &layout, screen->memory, image * stride);
        presentable[image] = &screen->images[image];
    }
    DkSwapchainMaker maker;
    dkSwapchainMakerDefaults(&maker, gpu->device, nwindowGetDefault(), presentable,
                             SCREEN_IMAGES);
    screen->swapchain = dkSwapchainCreate(&maker);
}

static void start_gpu(struct Gpu *gpu) {
    DkDeviceMaker device_maker;
    dkDeviceMakerDefaults(&device_maker);
    gpu->device = dkDeviceCreate(&device_maker);

    DkQueueMaker queue_maker;
    dkQueueMakerDefaults(&queue_maker, gpu->device);
    queue_maker.flags = DkQueueFlags_Graphics;
    gpu->queue = dkQueueCreate(&queue_maker);

    gpu->workspace = allocate(gpu->device, WORKSPACE_SIZE,
                              DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached);
    DkCmdBufMaker recorder_maker;
    dkCmdBufMakerDefaults(&recorder_maker, gpu->device);
    gpu->recorder = dkCmdBufCreate(&recorder_maker);

    gpu->shader_memory =
        allocate(gpu->device, SHADER_MEMORY_SIZE,
                 DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_Code);
    require(R_SUCCEEDED(romfsInit()));
    uint32_t used = 0;
    read_shader(gpu, &gpu->vertex, "romfs:/gpu/pulse_vertex.dksh", &used);
    read_shader(gpu, &gpu->fragment, "romfs:/gpu/pulse_fragment.dksh", &used);
    romfsExit();

    open_screen(gpu);
}

static void stop_gpu(struct Gpu *gpu) {
    dkQueueWaitIdle(gpu->queue);
    dkSwapchainDestroy(gpu->screen.swapchain);
    dkQueueDestroy(gpu->queue);
    dkCmdBufDestroy(gpu->recorder);
    dkMemBlockDestroy(gpu->screen.memory);
    dkMemBlockDestroy(gpu->shader_memory);
    dkMemBlockDestroy(gpu->workspace);
    dkDeviceDestroy(gpu->device);
}

// A value that rises from 0 to 1 and falls back over `period` frames,
// starting `offset` frames in.
static float wave(uint32_t frame, uint32_t offset, uint32_t period) {
    uint32_t half = period / 2;
    uint32_t phase = (frame + offset) % period;
    uint32_t distance = phase < half ? phase : period - phase;
    return (float)distance / (float)half;
}

static struct Pulse pulse_at(uint32_t frame) {
    struct Pulse pulse = {
        .colour = {wave(frame, 0, COLOUR_PERIOD), wave(frame, COLOUR_PERIOD / 3, COLOUR_PERIOD),
                   wave(frame, 2 * COLOUR_PERIOD / 3, COLOUR_PERIOD), 1.0f},
        .placement = {wave(frame, 0, SWEEP_PERIOD) - 0.5f,
                      0.1f + 0.15f * wave(frame, 0, COLOUR_PERIOD), 0.0f, 0.0f},
    };
    return pulse;
}

// Records into `image`'s command region: the frame's uniform data, a dark
// background and the square as a four-vertex strip.
static void draw(struct Gpu *gpu, int image, uint32_t frame) {
    DkCmdBuf recorder = gpu->recorder;
    dkCmdBufClear(recorder);
    dkCmdBufAddMemory(recorder, gpu->workspace, (uint32_t)image * REGION_SIZE, REGION_SIZE);

    DkGpuAddr pulse_address = dkMemBlockGetGpuAddr(gpu->workspace) + PULSE_OFFSET;
    struct Pulse pulse = pulse_at(frame);
    dkCmdBufPushConstants(recorder, pulse_address, DK_UNIFORM_BUF_ALIGNMENT, 0, sizeof(pulse),
                          &pulse);
    dkCmdBufBindUniformBuffer(recorder, DkStage_Vertex, 0, pulse_address,
                              DK_UNIFORM_BUF_ALIGNMENT);
    dkCmdBufBindUniformBuffer(recorder, DkStage_Fragment, 0, pulse_address,
                              DK_UNIFORM_BUF_ALIGNMENT);

    DkImageView target;
    dkImageViewDefaults(&target, &gpu->screen.images[image]);
    dkCmdBufBindRenderTarget(recorder, &target, NULL);
    DkViewport viewport = {0.0f, 0.0f, (float)SCREEN_WIDTH, (float)SCREEN_HEIGHT, 0.0f, 1.0f};
    dkCmdBufSetViewports(recorder, 0, &viewport, 1);
    DkScissor scissor = {0, 0, SCREEN_WIDTH, SCREEN_HEIGHT};
    dkCmdBufSetScissors(recorder, 0, &scissor, 1);
    dkCmdBufClearColorFloat(recorder, 0, DkColorMask_RGBA, 0.05f, 0.05f, 0.08f, 1.0f);

    // The vertex shader places the corners from the vertex index alone.
    dkCmdBufBindVtxAttribState(recorder, NULL, 0);
    dkCmdBufBindVtxBufferState(recorder, NULL, 0);
    DkShader const *stages[] = {&gpu->vertex, &gpu->fragment};
    dkCmdBufBindShaders(recorder, DkStageFlag_GraphicsMask, stages, 2);
    DkColorWriteState writes;
    dkColorWriteStateDefaults(&writes);
    dkCmdBufBindColorWriteState(recorder, &writes);
    DkColorState blending;
    dkColorStateDefaults(&blending);
    dkCmdBufBindColorState(recorder, &blending);
    DkRasterizerState raster;
    dkRasterizerStateDefaults(&raster);
    raster.cullMode = DkFace_None;
    dkCmdBufBindRasterizerState(recorder, &raster);
    dkCmdBufDraw(recorder, DkPrimitive_TriangleStrip, 4, 1, 0, 0);
}

static void show_frame(struct Gpu *gpu, uint32_t frame) {
    struct Screen *screen = &gpu->screen;
    int image = dkQueueAcquireImage(gpu->queue, screen->swapchain);
    if (screen->region_used[image]) {
        dkFenceWait(&screen->region_free[image], -1);
    }
    draw(gpu, image, frame);
    dkCmdBufSignalFence(gpu->recorder, &screen->region_free[image], false);
    dkQueueSubmitCommands(gpu->queue, dkCmdBufFinishList(gpu->recorder));
    screen->region_used[image] = true;
    dkQueuePresentImage(gpu->queue, screen->swapchain, image);
}

static void write_marker(uint32_t frames) {
    require(mkdir(MARKER_DIRECTORY, 0777) == 0 || errno == EEXIST);
    FILE *marker = fopen(MARKER_TEMPORARY_PATH, "w");
    require(marker != NULL);
    fprintf(marker, "%u\n", (unsigned)frames);
    require(fclose(marker) == 0);
    require(rename(MARKER_TEMPORARY_PATH, MARKER_PATH) == 0);
}

// Reserve a channel fence without its producer, then submit a wait for it.
// The guest retains the channel until the host stops the process.
static void park_gpu(void) {
    static NvAddressSpace address_space;
    static NvGpuChannel channel;
    const uint32_t page_size = 64 * 1024;
    const uint32_t reserve_fence = 1u << 8;
    const uint32_t wait_fence = 1u;
    require(R_SUCCEEDED(nvAddressSpaceCreate(&address_space, page_size)));
    require(R_SUCCEEDED(nvGpuChannelCreate(&channel, &address_space, NvChannelPriority_Medium)));
    NvFence fence = {.value = 1};
    require(R_SUCCEEDED(nvioctlChannel_KickoffPb(channel.base.fd, channel.entries, 0,
                                                reserve_fence, &fence)));
    require(fence.id == nvGpuChannelGetSyncpointId(&channel));
    require(fence.value == channel.fence.value + 1);
    require(R_SUCCEEDED(nvioctlChannel_KickoffPb(channel.base.fd, channel.entries, 0,
                                                wait_fence, &fence)));
}

int main(void) {
    // Xvfb runs no window manager, so the window may never gain focus.
    appletSetFocusHandlingMode(AppletFocusHandlingMode_NoSuspend);
    static struct Gpu gpu;
    start_gpu(&gpu);
    uint32_t frames = 0;
    while (appletMainLoop()) {
        show_frame(&gpu, frames);
        frames++;
        if (frames == MARKER_FRAME) {
            if (GUEST_ENDING == GUEST_ENDING_PARK) {
                park_gpu();
            }
            write_marker(frames);
            if (GUEST_ENDING == GUEST_ENDING_PARK) {
                for (;;) {
                    svcSleepThread(1000000000);
                }
            }
        }
        if (GUEST_ENDING != GUEST_ENDING_RUN && frames == MARKER_FRAME + FRAMES_AFTER_MARKER) {
            if (GUEST_ENDING == GUEST_ENDING_ABORT) {
                diagAbortWithResult(REQUESTED_ABORT);
            }
            break;
        }
    }
    stop_gpu(&gpu);
    return 0;
}
