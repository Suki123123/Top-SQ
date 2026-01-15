# MPI+CUDA 多GPU拓扑优化 - 开发进展

## 当前状态：基本功能完成 ✅

**日期**: 2026-01-15  
**分支**: `mpi-cuda`  
**最新提交**: MPI+CUDA版本基本功能完成 - 使用Jacobi预条件器

---

## 已完成的工作

### 1. 核心架构
- 创建了MPI+CUDA混合并行架构
- 每个MPI进程控制一个GPU
- 沿x方向进行域分解
- 实现了Halo交换机制

### 2. 主要文件

| 文件 | 说明 |
|------|------|
| `src/top3d_mpi_cuda_v3.c` | **当前使用的主程序**，使用Jacobi预条件器 |
| `src/cuda_kernels.cu` | CUDA核函数实现 |
| `src/mpi_cuda_grid.c` | MPI+CUDA网格管理 |
| `include/mpi_cuda_grid.h` | 数据结构定义 |
| `include/cuda_kernels.h` | CUDA核函数声明 |
| `Makefile.mpi_cuda` | 编译配置 |
| `src/top3d_mpi_cuda_v2.c` | 带V-cycle预条件器的版本（未完成） |
| `src/vcycle_precond.cu` | cuSOLVER粗网格求解器（未完成） |

### 3. 修复的关键问题

1. **nvcc找不到MPI头文件**
   - 解决方案：在Makefile中添加MPI包含路径
   ```makefile
   MPI_INCLUDE = $(shell mpicc --showme:compile 2>/dev/null | sed 's/-pthread//g')
   INCPATH = -I$(CUDA_DIR)/include -Iinclude $(MPI_INCLUDE)
   ```

2. **类型不匹配问题 (CTYPE vs STYPE)**
   - `d_u` 是 `STYPE`（double），但 `cuda_set_zero` 和 `cuda_norm2` 使用 `CTYPE`（float）
   - 解决方案：添加了 `cuda_set_zero_stype` 和 `cuda_norm2_stype` 函数

### 4. 测试结果

**测试配置**: 32x16x16网格，5次优化迭代

| 版本 | 目标函数 | 时间 | CG迭代次数 |
|------|----------|------|------------|
| 原始代码 | 1.079e+05 | 72.8秒 | ~20次 |
| MPI+CUDA | 1.099e+05 | 3.5秒 | 73-119次 |

- **加速比**: ~20倍
- **目标函数差异**: ~2%

---

## 下一步优化计划

### 优先级1：实现V-cycle多重网格预条件器

**目标**: 减少CG迭代次数（从73-119次降到~20次）

**实现方案**:
1. 使用 `src/vcycle_precond.cu` 中的cuSOLVER粗网格求解器
2. 参考原始代码 `src/stencil_solvers.c` 中的 `VcyclePreconditioner` 函数

**V-cycle流程**:
```
下行（细→粗）:
  for l = 0 to num_levels-1:
    z[l] = 0
    if l < num_levels-1:
      Jacobi平滑: z = z + ω*invD*(r - A*z)
      计算残差: d = A*z - r
      限制: r[l+1] = Restrict(d)
    else:
      直接求解（cuSOLVER）

上行（粗→细）:
  for l = num_levels-2 to 0:
    延拓: z[l] += Prolongate(z[l+1])
    Jacobi平滑
```

**关键代码位置**:
- `src/vcycle_precond.cu`: cuSOLVER粗网格求解器（已创建，需要调试）
- `src/top3d_mpi_cuda_v2.c`: 带V-cycle的主程序（需要修复）

**已知问题**:
- 粗网格层的密度场 `d_x` 需要正确处理（限制操作）
- 原始代码在粗网格层使用预先组装的稀疏矩阵

### 优先级2：多GPU测试

**测试命令**:
```bash
mpirun -np 2 ./top3d_mpi 64 32 32 0.12 1.5 10 3 1
```

**需要验证**:
- Halo交换正确性
- 全局归约正确性
- 负载均衡

### 优先级3：性能优化

1. **异步Halo交换**: 使用CUDA流重叠计算和通信
2. **共享内存优化**: 在stencil操作中使用共享内存
3. **混合精度**: CG迭代使用float，最终结果使用double

---

## 关键技术细节

### 节点索引顺序
原始代码使用 **x, z, y** 顺序：
```c
节点索引: i * wrapy * wrapz + k * wrapy + j
单元索引: i * (wrapy-1) * (wrapz-1) + k * (wrapy-1) + j
```

### 节点编号映射（getEdof_halo）
```
节点0: (ei, ej+1, ek)     -> ox=0, oy=1, oz=0
节点1: (ei+1, ej+1, ek)   -> ox=1, oy=1, oz=0
节点2: (ei+1, ej, ek)     -> ox=1, oy=0, oz=0
节点3: (ei, ej, ek)       -> ox=0, oy=0, oz=0
节点4: (ei, ej+1, ek+1)   -> ox=0, oy=1, oz=1
节点5: (ei+1, ej+1, ek+1) -> ox=1, oy=1, oz=1
节点6: (ei+1, ej, ek+1)   -> ox=1, oy=0, oz=1
节点7: (ei, ej, ek+1)     -> ox=0, oy=0, oz=1
```

### 数据类型
```c
CTYPE = float   // CG迭代向量
STYPE = double  // 位移场
MTYPE = double  // 刚度矩阵
DTYPE = float   // 密度场
```

### 边界条件
- 固定边界：x=0处（i=1）的所有节点
- 载荷：x=nelx处，z=1处的y方向节点线，z方向载荷

---

## 编译和运行命令

```bash
# 编译MPI+CUDA版本
make -f Makefile.mpi_cuda clean
make -f Makefile.mpi_cuda

# 运行（单GPU）
mpirun -np 1 ./top3d_mpi 32 16 16 0.12 1.5 5 3 1

# 运行（多GPU）
mpirun -np 2 ./top3d_mpi 64 32 32 0.12 1.5 10 3 1

# 参数说明
# nelx nely nelz volfrac rmin max_iter num_levels verbose

# 编译原始代码（对比用）
make clean && make

# 运行原始代码
./top3d 32 16 16 0.12 1.5 5 3 1
```

---

## 参考文件

### 原始代码V-cycle实现
- `src/stencil_solvers.c`: `VcyclePreconditioner` 函数
- `src/gpu_methods.c`: GPU版本的V-cycle实现

### 原始代码灵敏度计算
- `src/gpu_methods.c`: `getComplianceAndSensetivity_halo_gpu_kernel` 函数

### 原始代码状态算子
- `src/stencil_methods.c`: `applyStateOperatorSubspace_halo` 函数

---

## Git信息

```bash
# 当前分支
git branch  # mpi-cuda

# 查看提交历史
git log --oneline -5

# 推送到远程
git push mysq mpi-cuda
```

**远程仓库**: https://github.com/Suki123123/Top-SQ.git (remote名: mysq)
