# ==========================================
#  TopOpt Multi-GPU 极简版 Makefile (Fix for 4090)
# ==========================================

# 1. 编译器与核心参数
CC      = nvc
# 关键修复：
# - 去掉了 -march=native (修复 llc 报错)
# - 强制指定 -gpu=cc80 (兼容 4090 和旧版 nvhpc)
# - 必须保留 -mp=gpu (启用 OpenMP Offloading)
CFLAGS  = -O3 -std=c17 -mp=gpu -gpu=cc89,cuda12.2 -gpu=fastmath -DDTU_HPC

# 2. 依赖库路径 (指向你的 local_512)
SS_DIR  = $(HOME)/local_512
INCPATH = -I$(SS_DIR)/include
# 链接库：显式列出所有需要的库
LIBS    = -L$(SS_DIR)/lib -lcholmod -lsuitesparseconfig -lamd -lcolamd -lopenblas -lm

# 3. 宏定义 (对应原 Makefile 的逻辑)
# USE_CHOLMOD=1: 开启直接求解器
# MFLEVELS=2: 多重网格层级
# ENABLE_MIXED_PRECISION: 启用混合精度 (1=启用, 0=禁用)
ENABLE_MP ?= 1
MFLEVELS  ?= 2
USE_CHOLMOD ?= 1

# 条件定义USE_CHOLMOD（只有值为1时才定义）
ifeq ($(USE_CHOLMOD),1)
CHOLMOD_DEF = -DUSE_CHOLMOD
else
CHOLMOD_DEF =
endif

DEFS    = $(CHOLMOD_DEF) -DMFLEVELS=$(MFLEVELS) \
          -DENABLE_MIXED_PRECISION=$(ENABLE_MP)

# 4. 源文件列表 (照搬原 Makefile)
OBJFILES = stencil_methods.o stencil_assembly.o stencil_solvers.o \
           stencil_grid_utility.o stencil_optimization.o local_matrix.o \
           eightColor_methods.o gpu_grid.o gpu_methods.o level_set_optimization.o
OBJ      = $(addprefix lib/,$(OBJFILES))

# ==========================================
#  编译规则
# ==========================================

# 默认目标
all: top3d

# 链接主程序
top3d: top3d.o $(OBJ)
	@echo "Linking top3d..."
	$(CC) $(CFLAGS) -o $@ $^ $(LIBS)

# 编译主文件
top3d.o: top3d.c
	@echo "Compiling top3d.c..."
	$(CC) $(CFLAGS) $(INCPATH) $(DEFS) -c $< -o $@

# 编译 lib/ 下的子模块
lib/%.o: src/%.c
	@echo "Compiling $<..."
	$(CC) $(CFLAGS) $(INCPATH) $(DEFS) -c $< -o $@

# 清理规则
clean:
	rm -f top3d *.o lib/*.o

.PHONY: clean all