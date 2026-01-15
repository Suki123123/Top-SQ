/**
 * CUDA核函数声明
 */

#ifndef CUDA_KERNELS_H
#define CUDA_KERNELS_H

#include <cuda_runtime.h>
#include "definitions.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 向量操作核函数
// ============================================================================

// 向量置零
void cuda_set_zero(CTYPE *d_vec, uint64_t n, cudaStream_t stream);

// 向量置零 (STYPE版本)
void cuda_set_zero_stype(STYPE *d_vec, uint64_t n, cudaStream_t stream);

// 向量加法: y = y + alpha * x
void cuda_axpy(CTYPE alpha, CTYPE *d_x, CTYPE *d_y, uint64_t n, cudaStream_t stream);

// 向量缩放: x = alpha * x
void cuda_scale(CTYPE alpha, CTYPE *d_x, uint64_t n, cudaStream_t stream);

// 向量复制: y = x
void cuda_copy(CTYPE *d_x, CTYPE *d_y, uint64_t n, cudaStream_t stream);

// 内积（返回设备端结果）
void cuda_dot(CTYPE *d_x, CTYPE *d_y, double *d_result, uint64_t n, cudaStream_t stream);

// 范数
void cuda_norm2(CTYPE *d_x, double *d_result, uint64_t n, cudaStream_t stream);

// 范数 (STYPE版本)
void cuda_norm2_stype(STYPE *d_x, double *d_result, uint64_t n, cudaStream_t stream);

// ============================================================================
// 状态算子核函数
// ============================================================================

// 应用状态算子（stencil操作）
void cuda_apply_stencil(
    const DTYPE *d_x,           // 密度场
    const CTYPE *d_in,          // 输入向量
    CTYPE *d_out,               // 输出向量
    const MTYPE *d_ke,          // 单元刚度矩阵
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin,
    cudaStream_t stream
);

// 组装对角线逆
void cuda_assemble_inv_diagonal(
    const DTYPE *d_x,
    MTYPE *d_invD,
    const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin,
    cudaStream_t stream
);

// ============================================================================
// Jacobi平滑核函数
// ============================================================================

void cuda_jacobi_smooth(
    const DTYPE *d_x,
    const MTYPE *d_invD,
    const CTYPE *d_r,
    CTYPE *d_z,
    CTYPE *d_d,
    const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin,
    CTYPE omega,
    cudaStream_t stream
);

// ============================================================================
// 多重网格核函数
// ============================================================================

// 限制算子（细网格到粗网格）
void cuda_restrict(
    const CTYPE *d_fine,
    CTYPE *d_coarse,
    uint32_t fine_nelx, uint32_t fine_nely, uint32_t fine_nelz,
    uint32_t fine_wrapx, uint32_t fine_wrapy, uint32_t fine_wrapz,
    uint32_t coarse_wrapx, uint32_t coarse_wrapy, uint32_t coarse_wrapz,
    cudaStream_t stream
);

// 延拓算子（粗网格到细网格）
void cuda_prolongate(
    const CTYPE *d_coarse,
    CTYPE *d_fine,
    uint32_t fine_nelx, uint32_t fine_nely, uint32_t fine_nelz,
    uint32_t fine_wrapx, uint32_t fine_wrapy, uint32_t fine_wrapz,
    uint32_t coarse_wrapx, uint32_t coarse_wrapy, uint32_t coarse_wrapz,
    cudaStream_t stream
);

// ============================================================================
// 灵敏度计算核函数
// ============================================================================

void cuda_compute_compliance_sensitivity(
    const DTYPE *d_x,
    const STYPE *d_u,
    DTYPE *d_dc,
    double *d_compliance,
    const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin,
    cudaStream_t stream
);

// ============================================================================
// 密度更新核函数
// ============================================================================

void cuda_oc_update(
    DTYPE *d_x,
    DTYPE *d_xnew,
    const DTYPE *d_dc,
    const DTYPE *d_dv,
    DTYPE lambda,
    DTYPE move,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

// 计算体积
void cuda_compute_volume(
    const DTYPE *d_x,
    double *d_volume,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

// 计算变化量
void cuda_compute_change(
    const DTYPE *d_x,
    const DTYPE *d_xnew,
    double *d_change,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

// ============================================================================
// 密度滤波核函数
// ============================================================================

void cuda_density_filter(
    const DTYPE *d_rho_in,
    DTYPE *d_rho_out,
    DTYPE rmin,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

void cuda_density_filter_gradient(
    DTYPE *d_v,
    DTYPE rmin,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

// ============================================================================
// Halo操作核函数
// ============================================================================

// 打包halo数据到发送缓冲区
void cuda_pack_halo(
    const CTYPE *d_field,
    CTYPE *d_halo_left,
    CTYPE *d_halo_right,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    int has_left, int has_right,
    cudaStream_t stream
);

// 从接收缓冲区解包halo数据
void cuda_unpack_halo(
    CTYPE *d_field,
    const CTYPE *d_halo_left,
    const CTYPE *d_halo_right,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    int has_left, int has_right,
    cudaStream_t stream
);

// ============================================================================
// CG辅助核函数
// ============================================================================

// r = f - r
void cuda_r_equals_f_minus_r(CTYPE *d_r, const CTYPE *d_f, uint64_t n, cudaStream_t stream);

// p = z + beta * p
void cuda_p_equals_z_plus_beta_p(CTYPE *d_p, const CTYPE *d_z, CTYPE beta, uint64_t n, cudaStream_t stream);

// u = u + alpha * p; r = r - alpha * q
void cuda_cg_update(STYPE *d_u, CTYPE *d_r, const CTYPE *d_p, const CTYPE *d_q, 
                    CTYPE alpha, uint64_t n, cudaStream_t stream);

// Jacobi更新: z = z + omega * invD * (r - d)
void cuda_jacobi_update(
    const MTYPE *d_invD,
    const CTYPE *d_r,
    const CTYPE *d_d,
    CTYPE *d_z,
    CTYPE omega,
    uint64_t n,
    cudaStream_t stream
);

// 应用边界条件: out[idx] = in[idx] 对于固定自由度
// 对于x=0处的所有节点（i=1）
void cuda_apply_boundary_conditions(
    CTYPE *d_out,
    const CTYPE *d_in,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

// 设置对角线逆的边界条件（固定自由度的对角线逆设为1）
void cuda_set_boundary_inv_diagonal(
    MTYPE *d_invD,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

// 设置边界条件向量为零（固定自由度设为0）
void cuda_set_boundary_zero(
    CTYPE *d_vec,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif // CUDA_KERNELS_H
