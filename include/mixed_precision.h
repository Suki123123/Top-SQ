/**
 * @file mixed_precision.h
 * @brief 混合精度优化模块
 * 
 * 策略说明：
 * 1. 外层CG迭代使用单精度(float)加速计算
 * 2. 内层多重网格平滑使用双精度(double)保证收敛
 * 3. 残差计算和关键归约使用双精度避免精度损失
 * 4. 提供精度自适应切换机制
 */

#ifndef MIXED_PRECISION_H
#define MIXED_PRECISION_H

#include "definitions.h"
#include "gpu_grid.h"

// 混合精度配置
typedef struct {
    int use_fp16_stencil;      // 是否在stencil计算中使用FP16
    int use_fp32_smoother;     // 是否在平滑器中使用FP32
    int use_fp64_reduction;    // 是否在归约中使用FP64
    float precision_threshold; // 精度切换阈值
    int adaptive_precision;    // 是否启用自适应精度
} MixedPrecisionConfig;

// 默认配置
static inline MixedPrecisionConfig get_default_mp_config() {
    MixedPrecisionConfig cfg = {
        .use_fp16_stencil = 0,      // 默认关闭FP16 stencil
        .use_fp32_smoother = 1,     // 默认使用FP32平滑器
        .use_fp64_reduction = 1,    // 默认使用FP64归约
        .precision_threshold = 1e-3f,
        .adaptive_precision = 1
    };
    return cfg;
}

// ============================================================================
// 精度转换工具函数
// ============================================================================

/**
 * @brief 将double数组转换为float数组 (GPU版本)
 */
static inline void convert_double_to_float_gpu(
    const double* __restrict__ src, 
    float* __restrict__ dst, 
    const int n, 
    const int device_id) 
{
    #pragma omp target teams distribute parallel for device(device_id)
    for (int i = 0; i < n; i++) {
        dst[i] = (float)src[i];
    }
}

/**
 * @brief 将float数组转换为double数组 (GPU版本)
 */
static inline void convert_float_to_double_gpu(
    const float* __restrict__ src, 
    double* __restrict__ dst, 
    const int n, 
    const int device_id) 
{
    #pragma omp target teams distribute parallel for device(device_id)
    for (int i = 0; i < n; i++) {
        dst[i] = (double)src[i];
    }
}

// ============================================================================
// 混合精度Kahan求和 - 提高归约精度
// ============================================================================

/**
 * @brief Kahan补偿求和，减少浮点累加误差
 */
static inline double kahan_sum_gpu(
    const float* __restrict__ arr, 
    const int start, 
    const int end, 
    const int device_id) 
{
    double sum = 0.0;
    double c = 0.0;  // 补偿项
    
    #pragma omp target teams distribute parallel for \
        reduction(+:sum) device(device_id)
    for (int i = start; i < end; i++) {
        double y = (double)arr[i] - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

// ============================================================================
// 混合精度内积计算
// ============================================================================

/**
 * @brief 混合精度内积：输入float，累加用double
 */
static inline double mixed_precision_dot_product(
    const float* __restrict__ x, 
    const float* __restrict__ y, 
    const int start, 
    const int end, 
    const int device_id) 
{
    double val = 0.0;
    
    #pragma omp target teams distribute parallel for \
        reduction(+:val) map(always,tofrom:val) device(device_id)
    for (int i = start; i < end; i++) {
        val += (double)x[i] * (double)y[i];
    }
    return val;
}

/**
 * @brief 多GPU混合精度内积
 */
static inline double mixed_precision_dot_product_multi_gpu(
    gpuGrid* gpu_grid,
    float** x_ptrs,
    float** y_ptrs,
    const int level)
{
    double total = 0.0;
    double partial[gpu_grid->num_targets];
    
    #pragma omp parallel num_threads(gpu_grid->num_targets)
    {
        int tid = omp_get_thread_num();
        gpuNode* node = &(gpu_grid->targets[tid]);
        const int start = node->dims.offset[level];
        const int end = start + node->dims.length[level];
        
        partial[tid] = mixed_precision_dot_product(
            x_ptrs[tid], y_ptrs[tid], start, end, node->id);
    }
    
    // 使用Kahan求和合并各GPU结果
    double c = 0.0;
    for (int i = 0; i < gpu_grid->num_targets; i++) {
        double y = partial[i] - c;
        double t = total + y;
        c = (t - total) - y;
        total = t;
    }
    
    return total;
}

// ============================================================================
// 自适应精度控制
// ============================================================================

typedef struct {
    double current_residual;
    double previous_residual;
    int iteration;
    int precision_level;  // 0=FP64, 1=FP32, 2=FP16
} AdaptivePrecisionState;

/**
 * @brief 根据收敛状态决定是否切换精度
 * @return 建议的精度级别
 */
static inline int adaptive_precision_decision(
    AdaptivePrecisionState* state,
    const MixedPrecisionConfig* config)
{
    if (!config->adaptive_precision) {
        return state->precision_level;
    }
    
    double convergence_rate = state->previous_residual > 0 ? 
        state->current_residual / state->previous_residual : 1.0;
    
    // 如果收敛变慢，提升精度
    if (convergence_rate > 0.95 && state->precision_level > 0) {
        state->precision_level--;
    }
    // 如果收敛良好且残差较大，可以降低精度加速
    else if (convergence_rate < 0.5 && 
             state->current_residual > config->precision_threshold &&
             state->precision_level < 2) {
        state->precision_level++;
    }
    
    return state->precision_level;
}

// ============================================================================
// 混合精度Jacobi平滑器
// ============================================================================

/**
 * @brief 混合精度阻尼Jacobi平滑器
 * 使用FP32进行主要计算，FP64进行关键更新
 */
static inline void smoothDampedJacobi_mixed_precision(
    gpuNode* node,
    const int l,
    const float omega,
    const int xmin,
    const int xmax)
{
    // 使用当前定义的类型
    const MTYPE* invD = node->solver.mg[l].invD;
    CTYPE* z = node->solver.mg[l].z;
    const CTYPE* r = node->solver.mg[l].r;
    CTYPE* d = node->solver.mg[l].d;
    
    const uint_fast32_t nely = node->dims.nely[l];
    const uint_fast32_t nelz = node->dims.nelz[l];
    const uint_fast32_t wrapy = node->dims.wrapy[l];
    const uint_fast32_t wrapz = node->dims.wrapz[l];

    // 使用double进行中间计算，减少累积误差
    #pragma omp target teams distribute parallel for collapse(3) \
        schedule(static) device(node->id)
    for (int i = xmin; i < xmax; i++) {
        for (int k = 1; k < nelz + 2; k++) {
            for (int j = 1; j < nely + 2; j++) {
                const int nidx = i * wrapy * wrapz + wrapy * k + j;
                for (int ii = 0; ii < 3; ii++) {
                    const uint32_t idx = 3 * nidx + ii;
                    // 使用double进行计算，然后转回float存储
                    double update = (double)omega * invD[idx] * 
                                   ((double)r[idx] - (double)d[idx]);
                    z[idx] += (CTYPE)update;
                }
            }
        }
    }
}

#endif // MIXED_PRECISION_H
