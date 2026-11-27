MODEL  ?= models/qwen3-0.6b-q8_0.asmbin
SMP    ?= 8
RAM    ?= 2G
PYTHON ?= python3
QEMU   ?= qemu-system-aarch64

.PHONY: all run test check clean

all: build/llm-arm64-os.bin

build/llm-arm64-os.bin: kernel.S math.S matmul.S tokenizer.S transformer.S
	@mkdir -p build
	clang --target=aarch64-none-elf -march=armv8.4-a+dotprod+fp16 -c kernel.S -o build/kernel.o
	@$(PYTHON) -c "\
import struct; \
data = open('build/kernel.o', 'rb').read(); \
e_shoff = struct.unpack_from('<Q', data, 40)[0]; \
e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', data, 58); \
shstr_off = struct.unpack_from('<Q', data, e_shoff + e_shstrndx * e_shentsize + 24)[0]; \
text = next(data[sh_off:sh_off+sh_sz] for i in range(e_shnum) \
  for sh_name, _, _, _, sh_off, sh_sz in [struct.unpack_from('<IIQQQQ', data, e_shoff + i*e_shentsize)] \
  if data[shstr_off+sh_name:data.index(b'\x00', shstr_off+sh_name)] == b'.text'); \
trimmed = text.rstrip(b'\x00'); \
aligned_len = (len(trimmed) + 63) & ~63; \
open('build/llm-arm64-os.bin', 'wb').write(text[:aligned_len]); \
print(f'Built build/llm-arm64-os.bin: {aligned_len} bytes ({aligned_len/1024:.2f} KiB)')"

run: build/llm-arm64-os.bin
	$(QEMU) \
		-accel hvf -machine virt -cpu host -m $(RAM) -smp $(SMP) \
		-kernel build/llm-arm64-os.bin \
		-initrd $(MODEL) \
		-nographic

test:
	$(PYTHON) verify_m2.py --model $(MODEL)

check: build/llm-arm64-os.bin
	ls -lh build/llm-arm64-os.bin
	wc -l kernel.S math.S matmul.S tokenizer.S transformer.S

clean:
	rm -rf build
