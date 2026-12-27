CC := clang
CFLAGS := -std=c11 -O3 -Wall -Wextra -Wno-unused-parameter -D_DARWIN_C_SOURCE -Isrc -pthread \
	-DRVS_DEFAULT_SHADER=\"$(CURDIR)/src/rvs_kernels.metal\"
OBJCFLAGS := -fobjc-arc -O3 -Wall -Wno-unused-parameter -Isrc
FRAMEWORKS := -framework Foundation -framework Metal -framework CoreGraphics \
	-framework ImageIO -framework UniformTypeIdentifiers
LDLIBS := $(FRAMEWORKS) -lm -pthread

all: build/relayvsr-c build/test_gemm

build:
	mkdir -p build

build/rvs_metal.o: src/rvs_metal.m src/rvs_metal.h | build
	$(CC) $(OBJCFLAGS) -c $< -o $@
build/rvs_util.o: src/rvs_util.c src/rvs_util.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/rvs_ops.o: src/rvs_ops.c src/rvs_common.h src/rvs_metal.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/rvs_gen.o: src/rvs_gen.c src/rvs_gen.h src/rvs_common.h src/rvs_util.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/rvs_dec.o: src/rvs_dec.c src/rvs_dec.h src/rvs_common.h src/rvs_util.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/rvs_pipe.o: src/rvs_pipe.c src/rvs_gen.h src/rvs_dec.h src/rvs_util.h | build
	$(CC) $(CFLAGS) -c $< -o $@
build/rvs_image.o: src/rvs_image.m src/rvs_util.h | build
	$(CC) $(OBJCFLAGS) -c $< -o $@

CORE_OBJS := build/rvs_metal.o build/rvs_util.o build/rvs_ops.o build/rvs_image.o

build/relayvsr-c: build/rvs_pipe.o build/rvs_gen.o build/rvs_dec.o $(CORE_OBJS)
	$(CC) -o $@ $^ $(LDLIBS)

build/test_gemm: tests/test_gemm.c $(CORE_OBJS)
	$(CC) $(CFLAGS) $< $(CORE_OBJS) -o $@ $(LDLIBS)

build/test_gen: tests/test_gen.c build/rvs_gen.o $(CORE_OBJS)
	$(CC) $(CFLAGS) $< build/rvs_gen.o $(CORE_OBJS) -o $@ $(LDLIBS)

build/test_dec: tests/test_dec.c build/rvs_dec.o $(CORE_OBJS)
	$(CC) $(CFLAGS) $< build/rvs_dec.o $(CORE_OBJS) -o $@ $(LDLIBS)

clean:
	rm -rf build
