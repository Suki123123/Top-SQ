# ==========================================
#  TopOpt Multi-GPU Makefile
# ==========================================

# 1. 编译器与核心参数
CC      = nvc
CFLAGS  = -O3 -std=c17 -mp=gpu -gpu=cc89,cuda12.2 -gpu=fastmath -DDTU_HPC

# 2. 依赖库路径
SS_DIR  = $(HOME)/local_512
CUDA_DIR = /usr/local/cuda
INCPATH = -I$(SS_DIR)/include -I$(CUDA_DIR)/include

# 3. 配置选项
# USE_CHOLMOD=1: 使用CHOLMOD直接求解器
# USE_CUSOLVER=1: 使用cuSOLVER直接求解器（替代CHOLMOD）
# MFLEVELS=2: 多重网格层级
# ENABLE_MIXED_PRECISION: 启用混合精度 (1=启用, 0=禁用)
ENABLE_MP ?= 1
MFLEVELS  ?= 2
USE_CHOLMOD ?= 1
USE_CUSOLVER ?= 0

# 4. 条件编译定义
ifeq ($(USE_CHOLMOD),1)
CHOLMOD_DEF = -DUSE_CHOLMOD
CHOLMOD_LIBS = -L$(SS_DIR)/lib -lcholmod -lsuitesparseconfig -lamd -lcolamd
else
CHOLMOD_DEF =
CHOLMOD_LIBS =
endif

ifeq ($(USE_CUSOLVER),1)
CUSOLVER_DEF = -DUSE_CUSOLVER
# 使用LAPACK替代cuSOLVER，避免CUDA上下文冲突
CUSOLVER_LIBS = 
CUSOLVER_OBJ = 
else
CUSOLVER_DEF =
CUSOLVER_LIBS =
CUSOLVER_OBJ =
endif

DEFS = $(CHOLMOD_DEF) $(CUSOLVER_DEF) -DMFLEVELS=$(MFLEVELS) \
       -DENABLE_MIXED_PRECISION=$(ENABLE_MP)

# 5. 链接库
LIBS = $(CHOLMOD_LIBS) $(CUSOLVER_LIBS) -lopenblas -lm

# 6. 源文件列表
OBJFILES = stencil_methods.o stencil_assembly.o stencil_solvers.o \
           stencil_grid_utility.o stencil_optimization.o local_matrix.o \
           eightColor_methods.o gpu_grid.o gpu_methods.o
OBJ = $(addprefix lib/,$(OBJFILES)) $(CUSOLVER_OBJ)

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

# ==========================================
#  使用说明
# ==========================================
# 使用CHOLMOD（默认）:
#   make clean && make
#
# 使用LAPACK替代CHOLMOD（无需SuiteSparse依赖）:
#   make clean && make USE_CHOLMOD=0 USE_CUSOLVER=1
#
# 注意：USE_CUSOLVER选项实际上使用LAPACK进行粗网格求解，
# 因为cuSOLVER与OpenMP target存在CUDA上下文冲突。
# 对于小规模粗网格（通常<1000自由度），LAPACK性能足够好。