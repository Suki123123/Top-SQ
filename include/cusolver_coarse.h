/**
 * @file cusolver_coarse.h
 * @brief cuSOLVER粗网格求解器接口
 * 
 * 使用cuSOLVER替代CHOLMOD，提供更高效的稀疏Cholesky分解
 * 
 * 注意：由于当前代码使用OpenMP target offloading，
 * 我们使用cuSOLVER的Host版本API来避免复杂的CUDA/OpenMP混合编译
 */

#ifndef CUSOLVER_COARSE_H
#define CUSOLVER_COARSE_H

#include "definitions.h"

#ifdef USE_CUSOLVER

#include <cusolverSp.h>
#include <cusparse.h>

// cuSOLVER粗网格求解器数据结构
typedef struct {
    // cuSOLVER句柄
    cusolverSpHandle_t cusolverHandle;
    
    // 矩阵描述符
    cusparseMatDescr_t descrA;
    
    // CSR格式矩阵（主机内存）
    int *h_csrRowPtr;
    int *h_csrColInd;
    double *h_csrVal;
    
    // 右端项和解向量（主机内存）
    double *h_b;
    double *h_x;
    
    // 矩阵维度
    int nrows;
    int nnz;
    
    // 重排序类型: 0=none, 1=symrcm, 2=symamd, 3=metis
    int reorder;
    
    // 奇异性检测
    int singularity;
    
} CuSolverCoarseData;

// ============================================================================
// 初始化和清理
// ============================================================================

/**
 * @brief 初始化cuSOLVER粗网格求解器
 */
void initCuSolverCoarse(CuSolverCoarseData *solver, 
                        int nrows, int nnz,
                        const int *h_csrRowPtr,
                        const int *h_csrColInd);

/**
 * @brief 释放cuSOLVER资源
 */
void freeCuSolverCoarse(CuSolverCoarseData *solver);

// ============================================================================
// 分解和求解
// ============================================================================

/**
 * @brief 更新矩阵数值（每次密度更新后调用）
 */
void updateCuSolverCoarseValues(CuSolverCoarseData *solver,
                                const double *h_csrVal);

/**
 * @brief 求解线性系统 Ax = b
 */
void solveCuSolverCoarse(CuSolverCoarseData *solver,
                         const double *h_b,
                         double *h_x);

// ============================================================================
// 错误检查宏
// ============================================================================

#define CUSOLVER_CHECK(call) \
    do { \
        cusolverStatus_t status = call; \
        if (status != CUSOLVER_STATUS_SUCCESS) { \
            fprintf(stderr, "cuSOLVER error at %s:%d: %d\n", \
                    __FILE__, __LINE__, status); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CUSPARSE_CHECK(call) \
    do { \
        cusparseStatus_t status = call; \
        if (status != CUSPARSE_STATUS_SUCCESS) { \
            fprintf(stderr, "cuSPARSE error at %s:%d: %d\n", \
                    __FILE__, __LINE__, status); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#endif // USE_CUSOLVER

#endif // CUSOLVER_COARSE_H
