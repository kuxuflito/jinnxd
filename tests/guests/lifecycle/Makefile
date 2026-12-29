# Builds the lifecycle test guest into OUTPUT_DIRECTORY: four NROs that differ
# only in how they end (see source/main.c).
#
#   make -C tests/guests/lifecycle OUTPUT_DIRECTORY=DIRECTORY
#
# DEVKITPRO names the root of the AArch64 Switch toolchain (compiler, libnx,
# deko3d and tools); libnx's link specification reads it from the environment.

ifeq ($(strip $(DEVKITPRO)),)
$(error DEVKITPRO must name the toolchain root)
endif
ifeq ($(strip $(OUTPUT_DIRECTORY)),)
$(error OUTPUT_DIRECTORY must name the build directory)
endif
export DEVKITPRO

LIBNX := $(DEVKITPRO)/libnx
TOOLS := $(DEVKITPRO)/tools/bin
CC := $(DEVKITPRO)/devkitA64/bin/aarch64-none-elf-gcc

ARCH := -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE
CFLAGS := -std=gnu11 -O2 -Wall -Wextra -Werror -ffunction-sections $(ARCH) \
	-D__SWITCH__ -I$(LIBNX)/include
LDFLAGS := -specs=$(LIBNX)/switch.specs $(ARCH) -L$(LIBNX)/lib
LIBS := -ldeko3d -lnx

OUT := $(abspath $(OUTPUT_DIRECTORY))
ROMFS := $(OUT)/romfs
SHADERS := $(ROMFS)/gpu/pulse_vertex.dksh $(ROMFS)/gpu/pulse_fragment.dksh
NACP := $(OUT)/lifecycle-guest.nacp
SOURCE := source/main.c

.PHONY: all clean
all: $(OUT)/lifecycle-guest.nro $(OUT)/lifecycle-guest-exit.nro $(OUT)/lifecycle-guest-abort.nro $(OUT)/lifecycle-guest-park.nro

$(ROMFS)/gpu/%_vertex.dksh: shaders/%_vertex.glsl
	@mkdir -p $(@D)
	$(TOOLS)/uam -s vert -o $@ $<

$(ROMFS)/gpu/%_fragment.dksh: shaders/%_fragment.glsl
	@mkdir -p $(@D)
	$(TOOLS)/uam -s frag -o $@ $<

$(NACP): Makefile
	@mkdir -p $(@D)
	$(TOOLS)/nacptool --create "jinnxd lifecycle guest" "jinnxd" "1.0.0" $@

# $(1): the NRO's name, $(2): the GUEST_ENDING value it is built with.
define guest
$(OUT)/$(1).elf: $(SOURCE) Makefile
	@mkdir -p $$(@D)
	$(CC) $(CFLAGS) -DGUEST_ENDING=$(2) $(LDFLAGS) -Wl,-Map,$$@.map $(SOURCE) $(LIBS) -o $$@

$(OUT)/$(1).nro: $(OUT)/$(1).elf $(NACP) $(SHADERS)
	$(TOOLS)/elf2nro $$< $$@ --nacp=$(NACP) --romfsdir=$(ROMFS)
endef

$(eval $(call guest,lifecycle-guest,GUEST_ENDING_RUN))
$(eval $(call guest,lifecycle-guest-exit,GUEST_ENDING_EXIT))
$(eval $(call guest,lifecycle-guest-abort,GUEST_ENDING_ABORT))
$(eval $(call guest,lifecycle-guest-park,GUEST_ENDING_PARK))

clean:
	rm -rf $(OUT)
