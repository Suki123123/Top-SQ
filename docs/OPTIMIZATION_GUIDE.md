# 多GPU拓扑优化代码 - 混合精度与负载均衡优化指南

## 概述

本文档介绍了针对多GPU拓扑优化代码的两个主要优化方向：
1. **混合精度计算** - 在保证收敛性的前提下加速计算
2. **负载均衡** - 优化多GPU间的工作分配

## 1. 混合精度优化

### 1.1 当前精度配置分析

```c
// definitions.h 中的类型定义
typedef double MTYPE;  // 矩阵/刚度矩阵类型
typedef double STYPE;  // 解向量类型
typedef float CTYPE;   // CG计算类型
typedef float DTYPE;   // 设计变量类型
```

### 1.2 混合精度策略

| 计算阶段 | 建议精度 | 原因 |
|---------|---------|------|
| Stencil计算 | FP32 | 计算密集，精度要求适中 |
| Jacobi平滑 | FP32/FP64混合 | 中间计算用FP64避免累积误差 |
| 归约操作 | FP64 | 避免大规模求和的精度损失 |
| 粗网格求解 | FP64 | 保证收敛性 |

### 1.3 关键优化点

**Kahan补偿求和**：减少浮点累加误差
```c
double kahan_sum_gpu(const float* arr, int start, int end, int device_id);
```

**混合精度内积**：输入FP32，累加FP64
```c
double mixed_precision_dot_product(const float* x, const float* y, ...);
```

### 1.4 使用方法

```c
#include "mixed_precision.h"

// 获取默认配置
MixedPrecisionConfig cfg = get_default_mp_config();

// 自定义配置
cfg.use_fp64_reduction = 1;  // 归约使用FP64
cfg.adaptive_precision = 1;   // 启用自适应精度
```

## 2. 负载均衡优化

### 2.1 当前分区策略分析

原始代码使用简单均匀分区：
```c
int nelx_block = nelx / num_devices;
```

**问题**：
- 不考虑GPU计算能力差异
- 不考虑通信开销
- 无法适应运行时负载变化

### 2.2 优化策略

#### 策略0：均匀分配
适用于同构GPU环境。

#### 策略1：加权分配
根据GPU计算能力分配工作量：
```c
probe_gpu_capabilities(&lb_state, test_size);
compute_weighted_partition(&lb_state, nelx, &config);
```

#### 策略2：动态分配
运行时监测性能并调整：
```c
if (should_rebalance(&lb_state, &config)) {
    update_weights_from_stats(&lb_state);
    compute_weighted_partition(&lb_state, nelx, &config);
}
```

### 2.3 通信感知分区

确保分区边界对齐，减少通信开销：
```c
config.communication_aware = 1;
// 分区大小对齐到8个元素
```

### 2.4 性能监测

```c
// 记录每个GPU的计算和通信时间
start_gpu_timing(&lb_state.perf_stats[gpu_id]);
// ... 计算 ...
end_gpu_timing(&lb_state.perf_stats[gpu_id]);
record_comm_time(&lb_state.perf_stats[gpu_id], comm_time);
```

## 3. 集成指南

### 3.1 修改 gpu_grid.c

在 `init_gpu_grid` 函数中集成负载均衡：

```c
// 替换原有的均匀分区
// int nelx_block = nelx / num_devices;

// 使用负载均衡分区
LoadBalanceState lb_state;
LoadBalanceConfig lb_config = get_default_lb_config();
init_load_balance_state(&lb_state, num_devices);
probe_gpu_capabilities(&lb_state, 1000000);
compute_weighted_partition(&lb_state, nelx, &lb_config);

// 使用 lb_state.partition_sizes[i] 替代 nelx_block
```

### 3.2 修改求解器

在CG迭代中使用混合精度：

```c
// 替换原有的内积计算
// CTYPE val = reduce_inner_product(r, z, node, 0);

// 使用混合精度内积
double val = mixed_precision_dot_product(r, z, start, end, device_id);
```

## 4. 预期性能提升

| 优化项 | 预期提升 | 适用场景 |
|-------|---------|---------|
| 混合精度归约 | 5-10% | 大规模问题 |
| 自适应精度 | 10-20% | 迭代收敛良好时 |
| 加权负载均衡 | 15-30% | 异构GPU环境 |
| 通信感知分区 | 5-15% | 多GPU通信密集 |

## 5. 注意事项

1. **精度验证**：启用混合精度后需验证收敛性
2. **GPU探测开销**：`probe_gpu_capabilities` 有一定开销，建议只在初始化时调用
3. **重均衡频率**：过于频繁的重均衡会增加开销
4. **内存对齐**：确保数据结构满足GPU内存对齐要求
