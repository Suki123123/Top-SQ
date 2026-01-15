/**
 * MPI + CUDA 多GPU拓扑优化
 * 
 * 架构说明：
 * - 每个MPI进程控制一个GPU
 * - 使用MPI进行进程间通信（halo交换、全局归约）
 * - 使用CUDA进行GPU计算
 * - 域分解：沿x方向分割网格
 */

#ifndef MPI_CUDA_GRID_H
#define MPI_CUDA_GRID_H

#include <mpi.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include "definitions.h"

// CUDA错误检查宏
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            MPI_Abort(MPI_COMM_WORLD, 1); \
        } \
    } while(0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", \
                    __FILE__, __LINE__, status); \
            MPI_Abort(MPI_COMM_WORLD, 1); \
        } \
    } while(0)

// Halo交换方向
#define HALO_LEFT  0
#define HALO_RIGHT 1

// MPI标签
#define TAG_HALO_LEFT  100
#define TAG_HALO_RIGHT 101

// 本地GPU网格数据结构
typedef struct {
    // MPI信息
    int rank;           // 当前进程rank
    int nprocs;         // 总进程数
    int left_rank;      // 左邻居rank (-1表示无)
    int right_rank;     // 右邻居rank (-1表示无)
    
    // CUDA句柄
    cudaStream_t stream;
    cudaStream_t halo_stream;  // 用于halo交换的流
    cublasHandle_t cublas;
    
    // 本地网格尺寸
    uint32_t local_nelx;    // 本地x方向单元数
    uint32_t nely;          // y方向单元数（全局）
    uint32_t nelz;          // z方向单元数（全局）
    uint32_t wrapx, wrapy, wrapz;  // 带padding的尺寸
    
    // 全局偏移
    uint32_t global_x_offset;  // 在全局网格中的x偏移
    
    // 自由度信息
    uint64_t local_ndof;    // 本地自由度数
    uint64_t local_nelem;   // 本地单元数
    
    // 设备内存指针
    DTYPE *d_x;         // 密度场
    DTYPE *d_xnew;      // 新密度场
    DTYPE *d_dc;        // 灵敏度
    DTYPE *d_dv;        // 体积灵敏度
    
    STYPE *d_u;         // 位移场
    CTYPE *d_f;         // 力向量
    CTYPE *d_r;         // 残差
    CTYPE *d_z;         // 预条件后的向量
    CTYPE *d_p;         // CG搜索方向
    CTYPE *d_q;         // A*p
    CTYPE *d_d;         // 临时向量
    
    MTYPE *d_invD;      // 对角线逆
    MTYPE *d_ke;        // 单元刚度矩阵
    
    // Halo缓冲区（设备端）
    CTYPE *d_halo_send_left;
    CTYPE *d_halo_send_right;
    CTYPE *d_halo_recv_left;
    CTYPE *d_halo_recv_right;
    
    // Halo缓冲区（主机端，用于MPI通信）
    CTYPE *h_halo_send_left;
    CTYPE *h_halo_send_right;
    CTYPE *h_halo_recv_left;
    CTYPE *h_halo_recv_right;
    
    // Halo尺寸
    uint64_t halo_size;  // 每个halo层的大小
    
    // 多重网格层级数据
    int num_levels;
    struct MGLevel *mg_levels;
    
} MPICudaGrid;

// 多重网格层级数据
typedef struct MGLevel {
    uint32_t nelx, nely, nelz;
    uint32_t wrapx, wrapy, wrapz;
    uint64_t ndof;
    uint64_t halo_size;
    
    CTYPE *d_r;     // 残差
    CTYPE *d_z;     // 解
    CTYPE *d_d;     // 临时
    MTYPE *d_invD;  // 对角线逆
    
    // Halo缓冲区
    CTYPE *d_halo_send_left;
    CTYPE *d_halo_send_right;
    CTYPE *d_halo_recv_left;
    CTYPE *d_halo_recv_right;
    CTYPE *h_halo_send_left;
    CTYPE *h_halo_send_right;
    CTYPE *h_halo_recv_left;
    CTYPE *h_halo_recv_right;
    
    // 粗网格矩阵（CSR格式）
    int *d_csr_row_ptr;
    int *d_csr_col_ind;
    MTYPE *d_csr_val;
    int csr_nrows;
    uint64_t csr_nnz;
    
} MGLevel;

// 粗网格求解器数据
typedef struct {
    // 使用LAPACK在CPU上求解
    int nrows;
    int nnz;
    int *h_csr_row_ptr;
    int *h_csr_col_ind;
    double *h_csr_val;
    double *h_b;
    double *h_x;
} CoarseSolver;

// ============================================================================
// 函数声明
// ============================================================================

// 初始化和清理
void mpi_cuda_init(MPICudaGrid *grid, int argc, char **argv,
                   uint32_t nelx, uint32_t nely, uint32_t nelz, int num_levels);
void mpi_cuda_finalize(MPICudaGrid *grid);

// 内存分配
void allocate_device_memory(MPICudaGrid *grid);
void free_device_memory(MPICudaGrid *grid);
void allocate_mg_level(MPICudaGrid *grid, int level);
void free_mg_level(MPICudaGrid *grid, int level);

// 数据传输
void copy_to_device(MPICudaGrid *grid, DTYPE *h_x, CTYPE *h_f);
void copy_from_device(MPICudaGrid *grid, STYPE *h_u, DTYPE *h_dc);

// Halo交换
void exchange_halo(MPICudaGrid *grid, CTYPE *d_field, int level);
void exchange_halo_async_start(MPICudaGrid *grid, CTYPE *d_field, int level, MPI_Request *requests);
void exchange_halo_async_wait(MPICudaGrid *grid, CTYPE *d_field, int level, MPI_Request *requests);

// 全局归约
double mpi_reduce_sum(MPICudaGrid *grid, double local_val);
double mpi_reduce_max(MPICudaGrid *grid, double local_val);

// 状态算子
void apply_state_operator(MPICudaGrid *grid, CTYPE *d_in, CTYPE *d_out);
void apply_state_operator_level(MPICudaGrid *grid, int level, CTYPE *d_in, CTYPE *d_out);

// 多重网格
void mg_restrict(MPICudaGrid *grid, int fine_level, CTYPE *d_fine, CTYPE *d_coarse);
void mg_prolongate(MPICudaGrid *grid, int fine_level, CTYPE *d_coarse, CTYPE *d_fine);
void jacobi_smooth(MPICudaGrid *grid, int level, int nswp, CTYPE omega);
void vcycle_preconditioner(MPICudaGrid *grid, int num_levels, int nswp, CTYPE omega);

// CG求解器
int solve_cg(MPICudaGrid *grid, int num_levels, CTYPE tol, int max_iter, int nswp, int verbose);

// 灵敏度计算
void compute_compliance_sensitivity(MPICudaGrid *grid, DTYPE *compliance);

// 密度更新
void update_density(MPICudaGrid *grid, DTYPE volfrac, DTYPE *volume, DTYPE *change);

// 密度滤波
void apply_density_filter(MPICudaGrid *grid, DTYPE rmin, DTYPE *d_rho_in, DTYPE *d_rho_out);
void apply_density_filter_gradient(MPICudaGrid *grid, DTYPE rmin, DTYPE *d_v);

// 粗网格求解
void init_coarse_solver(MPICudaGrid *grid, CoarseSolver *solver, int level);
void solve_coarse_grid(MPICudaGrid *grid, CoarseSolver *solver, int level);
void free_coarse_solver(CoarseSolver *solver);

// 工具函数
void print_grid_info(MPICudaGrid *grid);

#endif // MPI_CUDA_GRID_H
