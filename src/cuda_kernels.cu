/**
 * CUDA核函数实现
 */

#include "../include/cuda_kernels.h"
#include <stdio.h>

// 块大小
#define BLOCK_SIZE 256
#define BLOCK_SIZE_3D_X 8
#define BLOCK_SIZE_3D_Y 8
#define BLOCK_SIZE_3D_Z 4

// ============================================================================
// 向量操作核函数
// ============================================================================

__global__ void kernel_set_zero(CTYPE *vec, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        vec[idx] = 0.0f;
    }
}

void cuda_set_zero(CTYPE *d_vec, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_set_zero<<<blocks, BLOCK_SIZE, 0, stream>>>(d_vec, n);
}

__global__ void kernel_set_zero_stype(STYPE *vec, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        vec[idx] = 0.0;
    }
}

void cuda_set_zero_stype(STYPE *d_vec, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_set_zero_stype<<<blocks, BLOCK_SIZE, 0, stream>>>(d_vec, n);
}

__global__ void kernel_axpy(CTYPE alpha, CTYPE *x, CTYPE *y, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] += alpha * x[idx];
    }
}

void cuda_axpy(CTYPE alpha, CTYPE *d_x, CTYPE *d_y, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_axpy<<<blocks, BLOCK_SIZE, 0, stream>>>(alpha, d_x, d_y, n);
}

__global__ void kernel_scale(CTYPE alpha, CTYPE *x, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] *= alpha;
    }
}

void cuda_scale(CTYPE alpha, CTYPE *d_x, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_scale<<<blocks, BLOCK_SIZE, 0, stream>>>(alpha, d_x, n);
}

__global__ void kernel_copy(CTYPE *x, CTYPE *y, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = x[idx];
    }
}

void cuda_copy(CTYPE *d_x, CTYPE *d_y, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_copy<<<blocks, BLOCK_SIZE, 0, stream>>>(d_x, d_y, n);
}

// 使用共享内存的归约内积
__global__ void kernel_dot(CTYPE *x, CTYPE *y, double *result, uint64_t n) {
    __shared__ double sdata[BLOCK_SIZE];
    
    uint64_t tid = threadIdx.x;
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double sum = 0.0;
    while (idx < n) {
        sum += (double)x[idx] * (double)y[idx];
        idx += blockDim.x * gridDim.x;
    }
    sdata[tid] = sum;
    __syncthreads();
    
    // 归约
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}

void cuda_dot(CTYPE *d_x, CTYPE *d_y, double *d_result, uint64_t n, cudaStream_t stream) {
    cudaMemsetAsync(d_result, 0, sizeof(double), stream);
    int blocks = min((int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE), 1024);
    kernel_dot<<<blocks, BLOCK_SIZE, 0, stream>>>(d_x, d_y, d_result, n);
}

void cuda_norm2(CTYPE *d_x, double *d_result, uint64_t n, cudaStream_t stream) {
    cuda_dot(d_x, d_x, d_result, n, stream);
}

// STYPE版本的内积
__global__ void kernel_dot_stype(STYPE *x, STYPE *y, double *result, uint64_t n) {
    __shared__ double sdata[BLOCK_SIZE];
    
    uint64_t tid = threadIdx.x;
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    double sum = 0.0;
    while (idx < n) {
        sum += x[idx] * y[idx];
        idx += blockDim.x * gridDim.x;
    }
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}

void cuda_norm2_stype(STYPE *d_x, double *d_result, uint64_t n, cudaStream_t stream) {
    cudaMemsetAsync(d_result, 0, sizeof(double), stream);
    int blocks = min((int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE), 1024);
    kernel_dot_stype<<<blocks, BLOCK_SIZE, 0, stream>>>(d_x, d_x, d_result, n);
}

// ============================================================================
// Halo操作核函数
// ============================================================================

__global__ void kernel_pack_halo_left(const CTYPE *field, CTYPE *halo,
                                       uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (j < wrapy && k < wrapz) {
        // 打包第2层（发送给左邻居）
        uint64_t field_idx = 2 * wrapy * wrapz + k * wrapy + j;
        uint64_t halo_idx = k * wrapy + j;
        
        for (int d = 0; d < 3; d++) {
            halo[3 * halo_idx + d] = field[3 * field_idx + d];
        }
        
        // 打包第3层
        field_idx = 3 * wrapy * wrapz + k * wrapy + j;
        halo_idx += wrapy * wrapz;
        for (int d = 0; d < 3; d++) {
            halo[3 * halo_idx + d] = field[3 * field_idx + d];
        }
    }
}

__global__ void kernel_pack_halo_right(const CTYPE *field, CTYPE *halo,
                                        uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (j < wrapy && k < wrapz) {
        // 打包倒数第4层（发送给右邻居）
        uint64_t field_idx = (wrapx - 4) * wrapy * wrapz + k * wrapy + j;
        uint64_t halo_idx = k * wrapy + j;
        
        for (int d = 0; d < 3; d++) {
            halo[3 * halo_idx + d] = field[3 * field_idx + d];
        }
        
        // 打包倒数第3层
        field_idx = (wrapx - 3) * wrapy * wrapz + k * wrapy + j;
        halo_idx += wrapy * wrapz;
        for (int d = 0; d < 3; d++) {
            halo[3 * halo_idx + d] = field[3 * field_idx + d];
        }
    }
}

void cuda_pack_halo(const CTYPE *d_field, CTYPE *d_halo_left, CTYPE *d_halo_right,
                    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
                    int has_left, int has_right, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((wrapy + 15) / 16, (wrapz + 15) / 16);
    
    if (has_left) {
        kernel_pack_halo_left<<<grid, block, 0, stream>>>(d_field, d_halo_left, wrapx, wrapy, wrapz);
    }
    if (has_right) {
        kernel_pack_halo_right<<<grid, block, 0, stream>>>(d_field, d_halo_right, wrapx, wrapy, wrapz);
    }
}

__global__ void kernel_unpack_halo_left(CTYPE *field, const CTYPE *halo,
                                         uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (j < wrapy && k < wrapz) {
        // 解包到第0层
        uint64_t field_idx = 0 * wrapy * wrapz + k * wrapy + j;
        uint64_t halo_idx = k * wrapy + j;
        
        for (int d = 0; d < 3; d++) {
            field[3 * field_idx + d] = halo[3 * halo_idx + d];
        }
        
        // 解包到第1层
        field_idx = 1 * wrapy * wrapz + k * wrapy + j;
        halo_idx += wrapy * wrapz;
        for (int d = 0; d < 3; d++) {
            field[3 * field_idx + d] = halo[3 * halo_idx + d];
        }
    }
}

__global__ void kernel_unpack_halo_right(CTYPE *field, const CTYPE *halo,
                                          uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (j < wrapy && k < wrapz) {
        // 解包到倒数第2层
        uint64_t field_idx = (wrapx - 2) * wrapy * wrapz + k * wrapy + j;
        uint64_t halo_idx = k * wrapy + j;
        
        for (int d = 0; d < 3; d++) {
            field[3 * field_idx + d] = halo[3 * halo_idx + d];
        }
        
        // 解包到倒数第1层
        field_idx = (wrapx - 1) * wrapy * wrapz + k * wrapy + j;
        halo_idx += wrapy * wrapz;
        for (int d = 0; d < 3; d++) {
            field[3 * field_idx + d] = halo[3 * halo_idx + d];
        }
    }
}

void cuda_unpack_halo(CTYPE *d_field, const CTYPE *d_halo_left, const CTYPE *d_halo_right,
                      uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
                      int has_left, int has_right, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((wrapy + 15) / 16, (wrapz + 15) / 16);
    
    if (has_left) {
        kernel_unpack_halo_left<<<grid, block, 0, stream>>>(d_field, d_halo_left, wrapx, wrapy, wrapz);
    }
    if (has_right) {
        kernel_unpack_halo_right<<<grid, block, 0, stream>>>(d_field, d_halo_right, wrapx, wrapy, wrapz);
    }
}

// ============================================================================
// CG辅助核函数
// ============================================================================

__global__ void kernel_r_equals_f_minus_r(CTYPE *r, const CTYPE *f, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        r[idx] = f[idx] - r[idx];
    }
}

void cuda_r_equals_f_minus_r(CTYPE *d_r, const CTYPE *d_f, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_r_equals_f_minus_r<<<blocks, BLOCK_SIZE, 0, stream>>>(d_r, d_f, n);
}

__global__ void kernel_p_equals_z_plus_beta_p(CTYPE *p, const CTYPE *z, CTYPE beta, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        p[idx] = z[idx] + beta * p[idx];
    }
}

void cuda_p_equals_z_plus_beta_p(CTYPE *d_p, const CTYPE *d_z, CTYPE beta, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_p_equals_z_plus_beta_p<<<blocks, BLOCK_SIZE, 0, stream>>>(d_p, d_z, beta, n);
}

__global__ void kernel_cg_update(STYPE *u, CTYPE *r, const CTYPE *p, const CTYPE *q, 
                                  CTYPE alpha, uint64_t n) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        u[idx] += alpha * p[idx];
        r[idx] -= alpha * q[idx];
    }
}

void cuda_cg_update(STYPE *d_u, CTYPE *d_r, const CTYPE *d_p, const CTYPE *d_q, 
                    CTYPE alpha, uint64_t n, cudaStream_t stream) {
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_cg_update<<<blocks, BLOCK_SIZE, 0, stream>>>(d_u, d_r, d_p, d_q, alpha, n);
}

// ============================================================================
// 状态算子核函数
// ============================================================================

// 设备端函数：获取节点在单元中的局部索引
// 输入: 节点相对于单元的偏移 (ox, oy, oz)，其中 ox, oy, oz ∈ {0, 1}
// 输出: 局部节点索引 0-7
__device__ __forceinline__ int getLocalNodeIndex_device(int ox, int oy, int oz) {
    // 根据 getEdof_halo 的节点顺序:
    // 节点0: (ei, ej+1, ek)     -> ox=0, oy=1, oz=0
    // 节点1: (ei+1, ej+1, ek)   -> ox=1, oy=1, oz=0
    // 节点2: (ei+1, ej, ek)     -> ox=1, oy=0, oz=0
    // 节点3: (ei, ej, ek)       -> ox=0, oy=0, oz=0
    // 节点4: (ei, ej+1, ek+1)   -> ox=0, oy=1, oz=1
    // 节点5: (ei+1, ej+1, ek+1) -> ox=1, oy=1, oz=1
    // 节点6: (ei+1, ej, ek+1)   -> ox=1, oy=0, oz=1
    // 节点7: (ei, ej, ek+1)     -> ox=0, oy=0, oz=1
    
    if (oz == 0) {
        if (oy == 1) {
            return (ox == 0) ? 0 : 1;  // 节点0或1
        } else {
            return (ox == 0) ? 3 : 2;  // 节点3或2
        }
    } else {
        if (oy == 1) {
            return (ox == 0) ? 4 : 5;  // 节点4或5
        } else {
            return (ox == 0) ? 7 : 6;  // 节点7或6
        }
    }
}

__global__ void kernel_apply_stencil(
    const DTYPE *x, const CTYPE *in, CTYPE *out, const MTYPE *ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin) {
    
    // 每个线程处理一个节点（中心节点）
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    if (i > nelx + 1 || j > nely + 1 || k > nelz + 1) return;
    
    uint64_t nidx = i * wrapy * wrapz + k * wrapy + j;
    
    double out_x = 0.0, out_y = 0.0, out_z = 0.0;
    
    // 使用与原始代码相同的"spoke"方法
    // 遍历所有27个相邻节点（包括自身）
    for (int node_di = -1; node_di <= 1; node_di++) {
        for (int node_dk = -1; node_dk <= 1; node_dk++) {
            for (int node_dj = -1; node_dj <= 1; node_dj++) {
                // 发送节点坐标
                int ni = i + node_di;
                int nj = j + node_dj;
                int nk = k + node_dk;
                
                // 注意：不检查发送节点是否在有效范围内
                // 原始代码会读取halo区域的值，然后通过设置elementScale = 0来处理边界情况
                
                uint64_t neighbor_idx = ni * wrapy * wrapz + nk * wrapy + nj;
                CTYPE in_x = in[3 * neighbor_idx + 0];
                CTYPE in_y = in[3 * neighbor_idx + 1];
                CTYPE in_z = in[3 * neighbor_idx + 2];
                
                // 遍历中心节点和发送节点共享的单元
                // 单元偏移范围: elementOffset ∈ {-1, 0} 对于每个维度
                // 但需要满足: 中心节点和发送节点都属于该单元
                for (int elem_di = -1; elem_di <= 0; elem_di++) {
                    for (int elem_dk = -1; elem_dk <= 0; elem_dk++) {
                        for (int elem_dj = -1; elem_dj <= 0; elem_dj++) {
                            // 单元坐标（相对于中心节点）
                            int ei = i + elem_di;
                            int ej = j + elem_dj;
                            int ek = k + elem_dk;
                            
                            // 检查单元是否在有效范围内
                            if (ei < 1 || ei > (int)nelx || 
                                ej < 1 || ej > (int)nely || 
                                ek < 1 || ek > (int)nelz) continue;
                            
                            // 计算中心节点相对于单元的偏移
                            // recievingNodeOffset = -elementOffset
                            int recv_ox = -elem_di;  // 0 或 1
                            int recv_oy = -elem_dj;  // 0 或 1
                            int recv_oz = -elem_dk;  // 0 或 1
                            
                            // 计算发送节点相对于单元的偏移
                            // nodeOffsetFromElement = nodeOffset - elementOffset
                            int send_ox = node_di - elem_di;
                            int send_oy = node_dj - elem_dj;
                            int send_oz = node_dk - elem_dk;
                            
                            // 检查发送节点是否属于该单元（偏移必须在0-1范围内）
                            if (send_ox < 0 || send_ox > 1 ||
                                send_oy < 0 || send_oy > 1 ||
                                send_oz < 0 || send_oz > 1) continue;
                            
                            // 获取局部节点索引
                            int localRecvIdx = getLocalNodeIndex_device(recv_ox, recv_oy, recv_oz);
                            int localSendIdx = getLocalNodeIndex_device(send_ox, send_oy, send_oz);
                            
                            // 获取单元密度和刚度缩放因子
                            uint64_t elem_idx = ei * (wrapy - 1) * (wrapz - 1) + ek * (wrapy - 1) + ej;
                            DTYPE rho = x[elem_idx];
                            MTYPE scale = Emin + rho * rho * rho * (E0 - Emin);
                            
                            // 计算刚度矩阵索引
                            int recv_dof_base = localRecvIdx * 3;
                            int send_dof_base = localSendIdx * 3;
                            
                            // 累加贡献: out += scale * KE[recv_dof, send_dof] * in
                            out_x += scale * (
                                ke[(recv_dof_base + 0) * 24 + send_dof_base + 0] * in_x +
                                ke[(recv_dof_base + 0) * 24 + send_dof_base + 1] * in_y +
                                ke[(recv_dof_base + 0) * 24 + send_dof_base + 2] * in_z);
                            out_y += scale * (
                                ke[(recv_dof_base + 1) * 24 + send_dof_base + 0] * in_x +
                                ke[(recv_dof_base + 1) * 24 + send_dof_base + 1] * in_y +
                                ke[(recv_dof_base + 1) * 24 + send_dof_base + 2] * in_z);
                            out_z += scale * (
                                ke[(recv_dof_base + 2) * 24 + send_dof_base + 0] * in_x +
                                ke[(recv_dof_base + 2) * 24 + send_dof_base + 1] * in_y +
                                ke[(recv_dof_base + 2) * 24 + send_dof_base + 2] * in_z);
                        }
                    }
                }
            }
        }
    }
    
    out[3 * nidx + 0] = (CTYPE)out_x;
    out[3 * nidx + 1] = (CTYPE)out_y;
    out[3 * nidx + 2] = (CTYPE)out_z;
}

void cuda_apply_stencil(
    const DTYPE *d_x, const CTYPE *d_in, CTYPE *d_out, const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin, cudaStream_t stream) {
    
    dim3 block(BLOCK_SIZE_3D_X, BLOCK_SIZE_3D_Y, BLOCK_SIZE_3D_Z);
    dim3 grid((nelx + 1 + block.x - 1) / block.x,
              (nely + 1 + block.y - 1) / block.y,
              (nelz + 1 + block.z - 1) / block.z);
    
    kernel_apply_stencil<<<grid, block, 0, stream>>>(
        d_x, d_in, d_out, d_ke, nelx, nely, nelz, wrapx, wrapy, wrapz, E0, Emin);
}

// ============================================================================
// 对角线组装核函数
// ============================================================================

__global__ void kernel_assemble_inv_diagonal(
    const DTYPE *x, MTYPE *invD, const MTYPE *ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin) {
    
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t k = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    if (i > nelx + 1 || j > nely + 1 || k > nelz + 1) return;
    
    uint64_t nidx = i * wrapy * wrapz + k * wrapy + j;
    
    double diag_x = 0.0, diag_y = 0.0, diag_z = 0.0;
    
    // 遍历当前节点所属的8个单元
    for (int elem_di = -1; elem_di <= 0; elem_di++) {
        for (int elem_dk = -1; elem_dk <= 0; elem_dk++) {
            for (int elem_dj = -1; elem_dj <= 0; elem_dj++) {
                int ei = i + elem_di;
                int ej = j + elem_dj;
                int ek = k + elem_dk;
                
                if (ei < 1 || ei > (int)nelx || ej < 1 || ej > (int)nely || ek < 1 || ek > (int)nelz) continue;
                
                uint64_t elem_idx = ei * (wrapy - 1) * (wrapz - 1) + ek * (wrapy - 1) + ej;
                DTYPE rho = x[elem_idx];
                MTYPE scale = Emin + rho * rho * rho * (E0 - Emin);
                
                // 计算当前节点相对于单元的偏移
                int recv_ox = -elem_di;  // 0 或 1
                int recv_oy = -elem_dj;  // 0 或 1
                int recv_oz = -elem_dk;  // 0 或 1
                
                int localNodeIdx = getLocalNodeIndex_device(recv_ox, recv_oy, recv_oz);
                int local_dof_base = localNodeIdx * 3;
                
                diag_x += scale * ke[(local_dof_base + 0) * 24 + local_dof_base + 0];
                diag_y += scale * ke[(local_dof_base + 1) * 24 + local_dof_base + 1];
                diag_z += scale * ke[(local_dof_base + 2) * 24 + local_dof_base + 2];
            }
        }
    }
    
    invD[3 * nidx + 0] = (diag_x > 1e-12) ? (MTYPE)(1.0 / diag_x) : 0.0;
    invD[3 * nidx + 1] = (diag_y > 1e-12) ? (MTYPE)(1.0 / diag_y) : 0.0;
    invD[3 * nidx + 2] = (diag_z > 1e-12) ? (MTYPE)(1.0 / diag_z) : 0.0;
}

void cuda_assemble_inv_diagonal(
    const DTYPE *d_x, MTYPE *d_invD, const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin, cudaStream_t stream) {
    
    dim3 block(BLOCK_SIZE_3D_X, BLOCK_SIZE_3D_Y, BLOCK_SIZE_3D_Z);
    dim3 grid((nelx + 1 + block.x - 1) / block.x,
              (nely + 1 + block.y - 1) / block.y,
              (nelz + 1 + block.z - 1) / block.z);
    
    kernel_assemble_inv_diagonal<<<grid, block, 0, stream>>>(
        d_x, d_invD, d_ke, nelx, nely, nelz, wrapx, wrapy, wrapz, E0, Emin);
}

// ============================================================================
// Jacobi平滑核函数
// ============================================================================

__global__ void kernel_jacobi_update(
    const MTYPE *invD, const CTYPE *r, const CTYPE *d, CTYPE *z,
    CTYPE omega, uint64_t n) {
    
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        z[idx] += omega * invD[idx] * (r[idx] - d[idx]);
    }
}

void cuda_jacobi_smooth(
    const DTYPE *d_x, const MTYPE *d_invD, const CTYPE *d_r,
    CTYPE *d_z, CTYPE *d_d, const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin, CTYPE omega, cudaStream_t stream) {
    
    uint64_t ndof = 3 * wrapx * wrapy * wrapz;
    
    // d = A * z
    cuda_apply_stencil(d_x, d_z, d_d, d_ke, nelx, nely, nelz, 
                       wrapx, wrapy, wrapz, E0, Emin, stream);
    
    // 注意：边界条件需要在调用者处理，因为这里没有输入向量的信息
    // 对于固定自由度: d[idx] = z[idx]
    
    // z = z + omega * invD * (r - d)
    int blocks = (ndof + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_jacobi_update<<<blocks, BLOCK_SIZE, 0, stream>>>(
        d_invD, d_r, d_d, d_z, omega, ndof);
}

// Jacobi更新的包装函数
void cuda_jacobi_update(
    const MTYPE *d_invD, const CTYPE *d_r, const CTYPE *d_d, CTYPE *d_z,
    CTYPE omega, uint64_t n, cudaStream_t stream) {
    
    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_jacobi_update<<<blocks, BLOCK_SIZE, 0, stream>>>(
        d_invD, d_r, d_d, d_z, omega, n);
}

// ============================================================================
// 多重网格核函数
// ============================================================================

__global__ void kernel_restrict(
    const CTYPE *fine, CTYPE *coarse,
    uint32_t fine_nelx, uint32_t fine_nely, uint32_t fine_nelz,
    uint32_t fine_wrapx, uint32_t fine_wrapy, uint32_t fine_wrapz,
    uint32_t coarse_wrapx, uint32_t coarse_wrapy, uint32_t coarse_wrapz) {
    
    uint32_t ci = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t cj = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t ck = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    uint32_t coarse_nelx = fine_nelx / 2;
    uint32_t coarse_nely = fine_nely / 2;
    uint32_t coarse_nelz = fine_nelz / 2;
    
    if (ci > coarse_nelx + 1 || cj > coarse_nely + 1 || ck > coarse_nelz + 1) return;
    
    uint64_t coarse_idx = ci * coarse_wrapy * coarse_wrapz + ck * coarse_wrapy + cj;
    
    // 细网格对应位置
    uint32_t fi = 2 * (ci - 1) + 1;
    uint32_t fj = 2 * (cj - 1) + 1;
    uint32_t fk = 2 * (ck - 1) + 1;
    
    // 简单的全权重限制
    for (int d = 0; d < 3; d++) {
        double sum = 0.0;
        double weight_sum = 0.0;
        
        for (int di = 0; di <= 1; di++) {
            for (int dj = 0; dj <= 1; dj++) {
                for (int dk = 0; dk <= 1; dk++) {
                    uint32_t ni = fi + di;
                    uint32_t nj = fj + dj;
                    uint32_t nk = fk + dk;
                    
                    if (ni <= fine_nelx + 1 && nj <= fine_nely + 1 && nk <= fine_nelz + 1) {
                        uint64_t fine_idx = ni * fine_wrapy * fine_wrapz + nk * fine_wrapy + nj;
                        sum += fine[3 * fine_idx + d];
                        weight_sum += 1.0;
                    }
                }
            }
        }
        
        coarse[3 * coarse_idx + d] = (weight_sum > 0) ? (CTYPE)(sum / weight_sum) : 0.0f;
    }
}

void cuda_restrict(
    const CTYPE *d_fine, CTYPE *d_coarse,
    uint32_t fine_nelx, uint32_t fine_nely, uint32_t fine_nelz,
    uint32_t fine_wrapx, uint32_t fine_wrapy, uint32_t fine_wrapz,
    uint32_t coarse_wrapx, uint32_t coarse_wrapy, uint32_t coarse_wrapz,
    cudaStream_t stream) {
    
    uint32_t coarse_nelx = fine_nelx / 2;
    uint32_t coarse_nely = fine_nely / 2;
    uint32_t coarse_nelz = fine_nelz / 2;
    
    dim3 block(BLOCK_SIZE_3D_X, BLOCK_SIZE_3D_Y, BLOCK_SIZE_3D_Z);
    dim3 grid((coarse_nelx + 1 + block.x - 1) / block.x,
              (coarse_nely + 1 + block.y - 1) / block.y,
              (coarse_nelz + 1 + block.z - 1) / block.z);
    
    kernel_restrict<<<grid, block, 0, stream>>>(
        d_fine, d_coarse, fine_nelx, fine_nely, fine_nelz,
        fine_wrapx, fine_wrapy, fine_wrapz,
        coarse_wrapx, coarse_wrapy, coarse_wrapz);
}

__global__ void kernel_prolongate(
    const CTYPE *coarse, CTYPE *fine,
    uint32_t fine_nelx, uint32_t fine_nely, uint32_t fine_nelz,
    uint32_t fine_wrapx, uint32_t fine_wrapy, uint32_t fine_wrapz,
    uint32_t coarse_wrapx, uint32_t coarse_wrapy, uint32_t coarse_wrapz) {
    
    uint32_t fi = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t fj = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t fk = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    if (fi > fine_nelx + 1 || fj > fine_nely + 1 || fk > fine_nelz + 1) return;
    
    uint64_t fine_idx = fi * fine_wrapy * fine_wrapz + fk * fine_wrapy + fj;
    
    // 粗网格对应位置（使用线性插值）
    uint32_t ci = (fi - 1) / 2 + 1;
    uint32_t cj = (fj - 1) / 2 + 1;
    uint32_t ck = (fk - 1) / 2 + 1;
    
    uint32_t coarse_nelx = fine_nelx / 2;
    uint32_t coarse_nely = fine_nely / 2;
    uint32_t coarse_nelz = fine_nelz / 2;
    
    // 简单的最近邻插值
    if (ci <= coarse_nelx + 1 && cj <= coarse_nely + 1 && ck <= coarse_nelz + 1) {
        uint64_t coarse_idx = ci * coarse_wrapy * coarse_wrapz + ck * coarse_wrapy + cj;
        
        for (int d = 0; d < 3; d++) {
            fine[3 * fine_idx + d] += coarse[3 * coarse_idx + d];
        }
    }
}

void cuda_prolongate(
    const CTYPE *d_coarse, CTYPE *d_fine,
    uint32_t fine_nelx, uint32_t fine_nely, uint32_t fine_nelz,
    uint32_t fine_wrapx, uint32_t fine_wrapy, uint32_t fine_wrapz,
    uint32_t coarse_wrapx, uint32_t coarse_wrapy, uint32_t coarse_wrapz,
    cudaStream_t stream) {
    
    dim3 block(BLOCK_SIZE_3D_X, BLOCK_SIZE_3D_Y, BLOCK_SIZE_3D_Z);
    dim3 grid((fine_nelx + 1 + block.x - 1) / block.x,
              (fine_nely + 1 + block.y - 1) / block.y,
              (fine_nelz + 1 + block.z - 1) / block.z);
    
    kernel_prolongate<<<grid, block, 0, stream>>>(
        d_coarse, d_fine, fine_nelx, fine_nely, fine_nelz,
        fine_wrapx, fine_wrapy, fine_wrapz,
        coarse_wrapx, coarse_wrapy, coarse_wrapz);
}

// ============================================================================
// 灵敏度计算核函数
// ============================================================================

__global__ void kernel_compute_compliance_sensitivity(
    const DTYPE *x, const STYPE *u, DTYPE *dc, double *compliance,
    const MTYPE *ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin) {
    
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t ej = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t ek = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    if (ei > nelx || ej > nely || ek > nelz) return;
    
    uint64_t elem_idx = ei * (wrapy - 1) * (wrapz - 1) + ek * (wrapy - 1) + ej;
    
    // 获取单元位移（按照getEdof_halo的节点顺序）
    // 节点0: (ei, ej+1, ek)
    // 节点1: (ei+1, ej+1, ek)
    // 节点2: (ei+1, ej, ek)
    // 节点3: (ei, ej, ek)
    // 节点4: (ei, ej+1, ek+1)
    // 节点5: (ei+1, ej+1, ek+1)
    // 节点6: (ei+1, ej, ek+1)
    // 节点7: (ei, ej, ek+1)
    STYPE ue[24];
    int node_offsets[8][3] = {
        {0, 1, 0},   // 节点0
        {1, 1, 0},   // 节点1
        {1, 0, 0},   // 节点2
        {0, 0, 0},   // 节点3
        {0, 1, 1},   // 节点4
        {1, 1, 1},   // 节点5
        {1, 0, 1},   // 节点6
        {0, 0, 1}    // 节点7
    };
    
    for (int n = 0; n < 8; n++) {
        uint32_t ni = ei + node_offsets[n][0];
        uint32_t nj = ej + node_offsets[n][1];
        uint32_t nk = ek + node_offsets[n][2];
        uint64_t nidx = ni * wrapy * wrapz + nk * wrapy + nj;
        
        ue[3 * n + 0] = u[3 * nidx + 0];
        ue[3 * n + 1] = u[3 * nidx + 1];
        ue[3 * n + 2] = u[3 * nidx + 2];
    }
    
    // 计算 ue^T * ke * ue
    double ce = 0.0;
    for (int i = 0; i < 24; i++) {
        double sum = 0.0;
        for (int j = 0; j < 24; j++) {
            sum += ke[i * 24 + j] * ue[j];
        }
        ce += ue[i] * sum;
    }
    
    DTYPE rho = x[elem_idx];
    MTYPE scale = Emin + rho * rho * rho * (E0 - Emin);
    
    // 柔度贡献
    double elem_compliance = scale * ce;
    atomicAdd(compliance, elem_compliance);
    
    // 灵敏度: -3 * rho^2 * (E0 - Emin) * ue^T * ke * ue
    dc[elem_idx] = (DTYPE)(-3.0 * rho * rho * (E0 - Emin) * ce);
}

void cuda_compute_compliance_sensitivity(
    const DTYPE *d_x, const STYPE *d_u, DTYPE *d_dc, double *d_compliance,
    const MTYPE *d_ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    MTYPE E0, MTYPE Emin, cudaStream_t stream) {
    
    cudaMemsetAsync(d_compliance, 0, sizeof(double), stream);
    
    dim3 block(BLOCK_SIZE_3D_X, BLOCK_SIZE_3D_Y, BLOCK_SIZE_3D_Z);
    dim3 grid((nelx + block.x - 1) / block.x,
              (nely + block.y - 1) / block.y,
              (nelz + block.z - 1) / block.z);
    
    kernel_compute_compliance_sensitivity<<<grid, block, 0, stream>>>(
        d_x, d_u, d_dc, d_compliance, d_ke,
        nelx, nely, nelz, wrapx, wrapy, wrapz, E0, Emin);
}

// ============================================================================
// 密度更新核函数
// ============================================================================

__global__ void kernel_oc_update(
    DTYPE *x, DTYPE *xnew, const DTYPE *dc, const DTYPE *dv,
    DTYPE lambda, DTYPE move,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t ej = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t ek = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    if (ei > nelx || ej > nely || ek > nelz) return;
    
    uint64_t idx = ei * (wrapy - 1) * (wrapz - 1) + ek * (wrapy - 1) + ej;
    
    DTYPE xold = x[idx];
    DTYPE Be = -dc[idx] / (lambda * dv[idx]);
    Be = sqrtf(Be);
    
    DTYPE xnew_val = xold * Be;
    
    // 应用移动限制
    xnew_val = fmaxf(xnew_val, xold - move);
    xnew_val = fminf(xnew_val, xold + move);
    xnew_val = fmaxf(xnew_val, 0.0f);
    xnew_val = fminf(xnew_val, 1.0f);
    
    xnew[idx] = xnew_val;
}

void cuda_oc_update(
    DTYPE *d_x, DTYPE *d_xnew, const DTYPE *d_dc, const DTYPE *d_dv,
    DTYPE lambda, DTYPE move,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream) {
    
    dim3 block(BLOCK_SIZE_3D_X, BLOCK_SIZE_3D_Y, BLOCK_SIZE_3D_Z);
    dim3 grid((nelx + block.x - 1) / block.x,
              (nely + block.y - 1) / block.y,
              (nelz + block.z - 1) / block.z);
    
    kernel_oc_update<<<grid, block, 0, stream>>>(
        d_x, d_xnew, d_dc, d_dv, lambda, move,
        nelx, nely, nelz, wrapx, wrapy, wrapz);
}

__global__ void kernel_compute_volume(
    const DTYPE *x, double *volume,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    
    __shared__ double sdata[BLOCK_SIZE];
    
    uint32_t tid = threadIdx.x;
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    uint64_t nelem = nelx * nely * nelz;
    
    double sum = 0.0;
    while (idx < nelem) {
        // 转换线性索引到3D索引
        uint32_t ei = idx / (nely * nelz) + 1;
        uint32_t rem = idx % (nely * nelz);
        uint32_t ek = rem / nely + 1;
        uint32_t ej = rem % nely + 1;
        
        uint64_t elem_idx = ei * (wrapy - 1) * (wrapz - 1) + ek * (wrapy - 1) + ej;
        sum += x[elem_idx];
        
        idx += blockDim.x * gridDim.x;
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        atomicAdd(volume, sdata[0]);
    }
}

void cuda_compute_volume(
    const DTYPE *d_x, double *d_volume,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream) {
    
    cudaMemsetAsync(d_volume, 0, sizeof(double), stream);
    
    uint64_t nelem = nelx * nely * nelz;
    int blocks = min((int)((nelem + BLOCK_SIZE - 1) / BLOCK_SIZE), 1024);
    
    kernel_compute_volume<<<blocks, BLOCK_SIZE, 0, stream>>>(
        d_x, d_volume, nelx, nely, nelz, wrapx, wrapy, wrapz);
}

// ============================================================================
// 边界条件核函数
// ============================================================================

__global__ void kernel_apply_boundary_conditions(
    CTYPE *out, const CTYPE *in,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    
    // 固定x=0处（i=1）的所有节点
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    
    if (j > nely + 1 || k > nelz + 1) return;
    
    uint32_t i = 1;  // x=0处
    uint64_t nidx = i * wrapy * wrapz + k * wrapy + j;
    
    // 对于固定自由度: out = in
    out[3 * nidx + 0] = in[3 * nidx + 0];
    out[3 * nidx + 1] = in[3 * nidx + 1];
    out[3 * nidx + 2] = in[3 * nidx + 2];
}

void cuda_apply_boundary_conditions(
    CTYPE *d_out, const CTYPE *d_in,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream) {
    
    dim3 block(16, 16);
    dim3 grid((nely + 1 + block.x - 1) / block.x,
              (nelz + 1 + block.y - 1) / block.y);
    
    kernel_apply_boundary_conditions<<<grid, block, 0, stream>>>(
        d_out, d_in, nely, nelz, wrapx, wrapy, wrapz);
}

__global__ void kernel_set_boundary_inv_diagonal(
    MTYPE *invD,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    
    if (j > nely + 1 || k > nelz + 1) return;
    
    uint32_t i = 1;  // x=0处
    uint64_t nidx = i * wrapy * wrapz + k * wrapy + j;
    
    // 对于固定自由度: invD = 1 (因为对角线是1)
    invD[3 * nidx + 0] = 1.0;
    invD[3 * nidx + 1] = 1.0;
    invD[3 * nidx + 2] = 1.0;
}

void cuda_set_boundary_inv_diagonal(
    MTYPE *d_invD,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream) {
    
    dim3 block(16, 16);
    dim3 grid((nely + 1 + block.x - 1) / block.x,
              (nelz + 1 + block.y - 1) / block.y);
    
    kernel_set_boundary_inv_diagonal<<<grid, block, 0, stream>>>(
        d_invD, nely, nelz, wrapx, wrapy, wrapz);
}

__global__ void kernel_set_boundary_zero(
    CTYPE *vec,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz) {
    
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y + 1;
    
    if (j > nely + 1 || k > nelz + 1) return;
    
    uint32_t i = 1;  // x=0处
    uint64_t nidx = i * wrapy * wrapz + k * wrapy + j;
    
    // 对于固定自由度: vec = 0
    vec[3 * nidx + 0] = 0.0f;
    vec[3 * nidx + 1] = 0.0f;
    vec[3 * nidx + 2] = 0.0f;
}

void cuda_set_boundary_zero(
    CTYPE *d_vec,
    uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    cudaStream_t stream) {
    
    dim3 block(16, 16);
    dim3 grid((nely + 1 + block.x - 1) / block.x,
              (nelz + 1 + block.y - 1) / block.y);
    
    kernel_set_boundary_zero<<<grid, block, 0, stream>>>(
        d_vec, nely, nelz, wrapx, wrapy, wrapz);
}
