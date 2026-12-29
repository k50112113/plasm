# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Fused TP4 mHC. See MHC.md for the launch contract.
LLVM_BIN ?= /opt/rocm/llvm/bin
NASM ?= nasm
BUILD ?= build
CO2PLASM ?= ../../tools/co2plasm.py
KERNEL := dsv41f_mhc_post_pre_cluster
SMALL := dsv41f_mhc_post_pre_small
FULL := $(KERNEL) $(KERNEL)_tail
TILES := $(SMALL)_tg1 $(SMALL)_tg4
VARIANTS := $(FULL) $(TILES)

.PHONY: mhc mhc-cluster mhc-small
mhc: mhc-cluster mhc-small
mhc-cluster: $(FULL:%=$(BUILD)/%.bin)
mhc-small: $(TILES:%=$(BUILD)/%.bin)

$(BUILD)/mhc:
	mkdir -p $@

$(BUILD)/mhc/$(KERNEL)_tail.o: MHC_FLAGS := --defsym=MHC_TAIL=1
$(BUILD)/mhc/$(SMALL)_tg1.o: MHC_FLAGS := --defsym=TG=1
$(BUILD)/mhc/$(SMALL)_tg4.o: MHC_FLAGS := --defsym=TG=4
$(VARIANTS:%=$(BUILD)/mhc/%.o): kernels/$(KERNEL).s | $(BUILD)/mhc
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 $(MHC_FLAGS) -filetype=obj $< -o $@

$(BUILD)/mhc/%.co: $(BUILD)/mhc/%.o
	$(LLVM_BIN)/ld.lld -shared $< -o $@

$(FULL:%=$(BUILD)/%.bin): SYMBOL := $(KERNEL)
$(TILES:%=$(BUILD)/%.bin): SYMBOL := $(SMALL)
$(VARIANTS:%=$(BUILD)/%.bin): $(BUILD)/%.bin: $(BUILD)/mhc/%.co $(CO2PLASM)
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $(SYMBOL) $(BUILD)/mhc/$*.asm \
		--objdump $(LLVM_BIN)/llvm-objdump --blob $@ --verify
