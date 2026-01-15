# 调试和测试指南

## 1. 编译选项

### 1.1 基本编译
```bash
# 清理并重新编译（启用所有优化）
make clean && make

# 禁用负载均衡编译
make clean && make ENABLE_LB=0

# 禁用混合精度编译
make clean && make ENABLE_MP=0

# 使用均匀分区策略
make clean && make LB_STRAT=0

# 完全禁用优化（回退到原始版本）
make clean && make ENABLE_LB=0 ENABLE_MP=0
```

### 1.2 调试编译
```bash
# 添加调试信息
make clean && make CFLAGS="-O0 -g -std=c17 -mp=gpu -gpu=cc89,cuda12.2"
```

## 2. 运行测试

### 2.1 基本测试
```bash
# 小规模测试（快速验证）
./top3d 32 32 32 1 0 5

# 中等规模测试
./top3d 64 32 32 1 0 10

# 大规模测试
./top3d 128 64 64 1 0 25
```

### 2.2 参数说明
```
./top3d nelx nely nelz verbose write_file max_iterations [num_layers] [cgtol]

- nelx, nely, nelz: 网格尺寸
- verbose: 0=静默, 1=基本输出, 2=详细输出
- write_file: 0=不写文件, 1=写VTK文件
- max_iterations: 最大优化迭代次数
- num_layers: 多重网格层数（可选）
- cgtol: CG收敛容差（可选）
```

## 3. 验证步骤

### 3.1 功能验证
```bash
# 步骤1: 先用原始版本运行，记录结果
make clean && make ENABLE_LB=0 ENABLE_MP=0
./top3d 64 32 32 1 0 10 > baseline.log 2>&1

# 步骤2: 用优化版本运行
make clean && make
./top3d 64 32 32 1 0 10 > optimized.log 2>&1

# 步骤3: 比较结果
# 检查目标函数值(Obj)和体积(Vol)是否接近
diff baseline.log optimized.log
```

### 3.2 性能验证
```bash
# 运行性能测试
./top3d 128 64 64 1 0 25

# 观察输出中的：
# - Wall time: 总运行时间
# - GPU weights: 各GPU的计算能力权重
# - Partition sizes: 各GPU的分区大小
```

### 3.3 数值精度验证
```bash
# 比较混合精度和纯双精度的收敛行为
# 使用verbose=2查看每次CG迭代的残差

# 混合精度版本
make clean && make ENABLE_MP=1
./top3d 64 32 32 2 0 5 > mp_residuals.log

# 禁用混合精度
make clean && make ENABLE_MP=0
./top3d 64 32 32 2 0 5 > fp_residuals.log

# 比较残差收敛曲线
```

## 4. 常见问题排查

### 4.1 编译错误

**问题**: `undefined reference to 'probe_gpu_capabilities'`
**解决**: 确保 `include/load_balancing.h` 存在且被正确包含

**问题**: `implicit declaration of function`
**解决**: 检查头文件包含顺序，确保 `definitions.h` 在其他头文件之前

### 4.2 运行时错误

**问题**: 程序崩溃或结果异常
**排查步骤**:
```bash
# 1. 禁用所有优化，确认基线版本正常
make clean && make ENABLE_LB=0 ENABLE_MP=0
./top3d 32 32 32 1 0 3

# 2. 只启用负载均衡
make clean && make ENABLE_LB=1 ENABLE_MP=0
./top3d 32 32 32 1 0 3

# 3. 只启用混合精度
make clean && make ENABLE_LB=0 ENABLE_MP=1
./top3d 32 32 32 1 0 3

# 4. 启用所有优化
make clean && make
./top3d 32 32 32 1 0 3
```

### 4.3 负载不均衡

**问题**: 某个GPU负载明显高于其他
**排查**:
```bash
# 使用verbose=1查看分区信息
./top3d 128 64 64 1 0 10

# 检查输出中的:
# [LoadBalance] GPU weights: GPU0=1.000 GPU1=0.950 ...
# [LoadBalance] Partition sizes: GPU0=64 GPU1=64 ...
```

### 4.4 收敛问题

**问题**: CG迭代次数增加或不收敛
**可能原因**:
1. 混合精度导致精度损失
2. 负载均衡分区边界处理问题

**解决**:
```bash
# 禁用混合精度测试
make clean && make ENABLE_MP=0
./top3d 64 32 32 2 0 10
```

## 5. 性能分析

### 5.1 使用NVIDIA Nsight
```bash
# 性能分析
nsys profile ./top3d 64 32 32 0 0 5

# 查看报告
nsys stats report.nsys-rep
```

### 5.2 使用环境变量
```bash
# 显示OpenMP offload信息
export OMP_TARGET_OFFLOAD=MANDATORY
export LIBOMPTARGET_INFO=4

./top3d 64 32 32 1 0 5
```

## 6. 预期输出示例

正常运行时应看到类似输出：
```
OpenMP enabled with 16 threads and 2 devices.
[LoadBalance] Probing GPU capabilities...
[LoadBalance] GPU weights: GPU0=1.000 GPU1=0.987 
[LoadBalance] Partition sizes: GPU0=65 GPU1=63 
It.:   1 Obj.:1.234e+02 Vol.:0.120 ch.:0.88 relres: 9.87e-05 iters:   12 time:  1.234 
It.:   2 Obj.:9.876e+01 Vol.:0.120 ch.:0.45 relres: 8.76e-05 iters:   10 time:  2.345 
...
```

## 7. 回退方案

如果优化版本出现问题，可以快速回退：
```bash
# 完全禁用优化
make clean && make ENABLE_LB=0 ENABLE_MP=0
```

这将使用原始的均匀分区和单精度计算。
