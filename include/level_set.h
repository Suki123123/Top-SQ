/**
 * @file level_set.h
 * @brief 参数化水平集方法模块
 * 
 * 实现基于紧支撑径向基函数(CSRBF)的参数化水平集方法
 * 
 * 水平集函数表示: φ(x) = Σ αᵢ · Φᵢ(x)
 * 等效密度: ρ = H(φ)，其中H为光滑Heaviside函数
 */

#ifndef LEVEL_SET_H
#define LEVEL_SET_H

#include "definitions.h"
#include <math.h>

// ============================================================================
// 参数化水平集配置
// ============================================================================

typedef struct {
    int rbf_spacing;           // RBF控制点间距（单元数）
    DTYPE rbf_radius;          // RBF支撑半径
    DTYPE heaviside_beta;      // Heaviside函数陡峭度参数
    DTYPE heaviside_eta;       // Heaviside函数阈值（通常0.5）
    int continuation_steps;    // beta延续步数
    DTYPE beta_init;           // 初始beta值
    DTYPE beta_max;            // 最大beta值
} LevelSetConfig;

// 水平集数据结构
typedef struct {
    int num_rbf_x;             // X方向RBF控制点数
    int num_rbf_y;             // Y方向RBF控制点数
    int num_rbf_z;             // Z方向RBF控制点数
    int num_rbf_total;         // 总RBF控制点数
    
    DTYPE *alpha;              // RBF系数（设计变量）
    DTYPE *phi;                // 水平集函数值
    DTYPE *dphi_dalpha;        // φ对α的导数（稀疏，按需计算）
    
    // RBF控制点坐标
    DTYPE *rbf_x;
    DTYPE *rbf_y;
    DTYPE *rbf_z;
    
    LevelSetConfig config;
} LevelSetData;

// ============================================================================
// 默认配置
// ============================================================================

static inline LevelSetConfig get_default_ls_config() {
    LevelSetConfig cfg = {
        .rbf_spacing = 4,          // 每4个单元一个控制点
        .rbf_radius = 6.0,         // 支撑半径
        .heaviside_beta = 1.0,     // 初始beta
        .heaviside_eta = 0.5,      // 阈值
        .continuation_steps = 5,   // 延续步数
        .beta_init = 1.0,
        .beta_max = 64.0
    };
    return cfg;
}

// ============================================================================
// 紧支撑径向基函数 (Wendland's C2)
// ============================================================================

/**
 * @brief Wendland C2紧支撑径向基函数
 * Φ(r) = (1 - r)^4 * (4r + 1), r ∈ [0,1]
 *      = 0, r > 1
 */
static inline DTYPE wendland_c2(DTYPE r) {
    if (r >= 1.0) return 0.0;
    DTYPE t = 1.0 - r;
    return t * t * t * t * (4.0 * r + 1.0);
}

/**
 * @brief Wendland C2的导数
 * dΦ/dr = -20r(1-r)^3
 */
static inline DTYPE wendland_c2_derivative(DTYPE r) {
    if (r >= 1.0) return 0.0;
    DTYPE t = 1.0 - r;
    return -20.0 * r * t * t * t;
}

// ============================================================================
// 光滑Heaviside函数
// ============================================================================

/**
 * @brief 光滑Heaviside函数
 * H(φ) = 0,                                    φ < -η
 *      = 1/2 + φ/(2η) + 1/(2π)sin(πφ/η),      -η ≤ φ ≤ η  
 *      = 1,                                    φ > η
 * 
 * 使用tanh近似版本更适合GPU计算:
 * H(φ) = (tanh(β·φ) + 1) / 2
 */
static inline DTYPE smooth_heaviside(DTYPE phi, DTYPE beta) {
    return 0.5 * (tanh(beta * phi) + 1.0);
}

/**
 * @brief Heaviside函数的导数 (Dirac delta近似)
 * dH/dφ = β/2 * sech²(β·φ) = β/2 * (1 - tanh²(β·φ))
 */
static inline DTYPE smooth_heaviside_derivative(DTYPE phi, DTYPE beta) {
    DTYPE t = tanh(beta * phi);
    return 0.5 * beta * (1.0 - t * t);
}

// ============================================================================
// 初始化和内存管理
// ============================================================================

/**
 * @brief 初始化水平集数据结构
 */
static inline void init_level_set_data(
    LevelSetData *ls,
    const int nelx, const int nely, const int nelz,
    const LevelSetConfig *config)
{
    ls->config = *config;
    
    // 计算RBF控制点数量
    ls->num_rbf_x = (nelx / config->rbf_spacing) + 1;
    ls->num_rbf_y = (nely / config->rbf_spacing) + 1;
    ls->num_rbf_z = (nelz / config->rbf_spacing) + 1;
    ls->num_rbf_total = ls->num_rbf_x * ls->num_rbf_y * ls->num_rbf_z;
    
    // 分配内存
    ls->alpha = (DTYPE*)calloc(ls->num_rbf_total, sizeof(DTYPE));
    ls->rbf_x = (DTYPE*)malloc(ls->num_rbf_total * sizeof(DTYPE));
    ls->rbf_y = (DTYPE*)malloc(ls->num_rbf_total * sizeof(DTYPE));
    ls->rbf_z = (DTYPE*)malloc(ls->num_rbf_total * sizeof(DTYPE));
    
    // 设置RBF控制点坐标
    int idx = 0;
    for (int i = 0; i < ls->num_rbf_x; i++) {
        for (int k = 0; k < ls->num_rbf_z; k++) {
            for (int j = 0; j < ls->num_rbf_y; j++) {
                ls->rbf_x[idx] = i * config->rbf_spacing + 0.5;
                ls->rbf_y[idx] = j * config->rbf_spacing + 0.5;
                ls->rbf_z[idx] = k * config->rbf_spacing + 0.5;
                idx++;
            }
        }
    }
    
    ls->phi = NULL;  // 按需分配
    ls->dphi_dalpha = NULL;
}

/**
 * @brief 释放水平集数据
 */
static inline void free_level_set_data(LevelSetData *ls) {
    free(ls->alpha);
    free(ls->rbf_x);
    free(ls->rbf_y);
    free(ls->rbf_z);
    if (ls->phi) free(ls->phi);
    if (ls->dphi_dalpha) free(ls->dphi_dalpha);
}

// ============================================================================
// 核心计算函数
// ============================================================================

/**
 * @brief 计算单元中心的水平集函数值
 * φ(x_e) = Σ αᵢ · Φ(||x_e - xᵢ|| / R)
 */
static inline void compute_phi_from_alpha(
    const LevelSetData *ls,
    const struct gridContext *gc,
    DTYPE *phi)  // 输出：每个单元的φ值
{
    const int nelx = gc->nelx;
    const int nely = gc->nely;
    const int nelz = gc->nelz;
    const int elWrapy = gc->wrapy - 1;
    const int elWrapz = gc->wrapz - 1;
    const DTYPE R = ls->config.rbf_radius;
    const DTYPE invR = 1.0 / R;
    
    #pragma omp parallel for collapse(3)
    for (int i = 1; i < nelx + 1; i++) {
        for (int k = 1; k < nelz + 1; k++) {
            for (int j = 1; j < nely + 1; j++) {
                const int e_idx = i * elWrapy * elWrapz + k * elWrapy + j;
                
                // 单元中心坐标
                DTYPE ex = i - 0.5;
                DTYPE ey = j - 0.5;
                DTYPE ez = k - 0.5;
                
                DTYPE phi_val = 0.0;
                
                // 遍历所有RBF控制点（可优化为只遍历邻近点）
                for (int rbf_idx = 0; rbf_idx < ls->num_rbf_total; rbf_idx++) {
                    DTYPE dx = ex - ls->rbf_x[rbf_idx];
                    DTYPE dy = ey - ls->rbf_y[rbf_idx];
                    DTYPE dz = ez - ls->rbf_z[rbf_idx];
                    DTYPE dist = sqrt(dx*dx + dy*dy + dz*dz);
                    DTYPE r = dist * invR;
                    
                    if (r < 1.0) {
                        phi_val += ls->alpha[rbf_idx] * wendland_c2(r);
                    }
                }
                
                phi[e_idx] = phi_val;
            }
        }
    }
}

/**
 * @brief 从水平集函数计算等效密度
 * ρ = H(φ)
 */
static inline void compute_density_from_phi(
    const DTYPE *phi,
    DTYPE *rho,
    const struct gridContext *gc,
    const DTYPE beta)
{
    const int nelx = gc->nelx;
    const int nely = gc->nely;
    const int nelz = gc->nelz;
    const int elWrapy = gc->wrapy - 1;
    const int elWrapz = gc->wrapz - 1;
    
    #pragma omp parallel for collapse(3)
    for (int i = 1; i < nelx + 1; i++) {
        for (int k = 1; k < nelz + 1; k++) {
            for (int j = 1; j < nely + 1; j++) {
                const int e_idx = i * elWrapy * elWrapz + k * elWrapy + j;
                rho[e_idx] = smooth_heaviside(phi[e_idx], beta);
            }
        }
    }
}

/**
 * @brief 计算敏度的链式法则转换
 * ∂J/∂αᵢ = Σₑ (∂J/∂ρₑ) · (∂ρₑ/∂φₑ) · (∂φₑ/∂αᵢ)
 *        = Σₑ dc[e] · H'(φₑ) · Φ(||xₑ - xᵢ||/R)
 */
static inline void compute_alpha_sensitivity(
    const LevelSetData *ls,
    const struct gridContext *gc,
    const DTYPE *phi,
    const DTYPE *dc,      // 输入：∂J/∂ρ
    DTYPE *dalpha,        // 输出：∂J/∂α
    const DTYPE beta)
{
    const int nelx = gc->nelx;
    const int nely = gc->nely;
    const int nelz = gc->nelz;
    const int elWrapy = gc->wrapy - 1;
    const int elWrapz = gc->wrapz - 1;
    const DTYPE R = ls->config.rbf_radius;
    const DTYPE invR = 1.0 / R;
    
    // 初始化
    #pragma omp parallel for
    for (int i = 0; i < ls->num_rbf_total; i++) {
        dalpha[i] = 0.0;
    }
    
    // 对每个RBF控制点累加敏度
    #pragma omp parallel for
    for (int rbf_idx = 0; rbf_idx < ls->num_rbf_total; rbf_idx++) {
        DTYPE rbf_x = ls->rbf_x[rbf_idx];
        DTYPE rbf_y = ls->rbf_y[rbf_idx];
        DTYPE rbf_z = ls->rbf_z[rbf_idx];
        
        DTYPE sum = 0.0;
        
        // 遍历RBF影响范围内的单元
        int i_min = MAX(1, (int)(rbf_x - R));
        int i_max = MIN(nelx, (int)(rbf_x + R) + 1);
        int j_min = MAX(1, (int)(rbf_y - R));
        int j_max = MIN(nely, (int)(rbf_y + R) + 1);
        int k_min = MAX(1, (int)(rbf_z - R));
        int k_max = MIN(nelz, (int)(rbf_z + R) + 1);
        
        for (int i = i_min; i < i_max + 1; i++) {
            for (int k = k_min; k < k_max + 1; k++) {
                for (int j = j_min; j < j_max + 1; j++) {
                    const int e_idx = i * elWrapy * elWrapz + k * elWrapy + j;
                    
                    DTYPE ex = i - 0.5;
                    DTYPE ey = j - 0.5;
                    DTYPE ez = k - 0.5;
                    
                    DTYPE dx = ex - rbf_x;
                    DTYPE dy = ey - rbf_y;
                    DTYPE dz = ez - rbf_z;
                    DTYPE dist = sqrt(dx*dx + dy*dy + dz*dz);
                    DTYPE r = dist * invR;
                    
                    if (r < 1.0) {
                        DTYPE dH_dphi = smooth_heaviside_derivative(phi[e_idx], beta);
                        DTYPE dphi_dalpha = wendland_c2(r);
                        sum += dc[e_idx] * dH_dphi * dphi_dalpha;
                    }
                }
            }
        }
        
        dalpha[rbf_idx] = sum;
    }
}

/**
 * @brief 计算当前体积分数
 */
static inline DTYPE compute_volume_fraction(
    const DTYPE *rho,
    const struct gridContext *gc)
{
    const int nelx = gc->nelx;
    const int nely = gc->nely;
    const int nelz = gc->nelz;
    const int elWrapy = gc->wrapy - 1;
    const int elWrapz = gc->wrapz - 1;
    
    DTYPE vol = 0.0;
    int count = 0;
    
    #pragma omp parallel for collapse(3) reduction(+:vol,count)
    for (int i = 1; i < nelx + 1; i++) {
        for (int k = 1; k < nelz + 1; k++) {
            for (int j = 1; j < nely + 1; j++) {
                const int e_idx = i * elWrapy * elWrapz + k * elWrapy + j;
                vol += rho[e_idx];
                count++;
            }
        }
    }
    
    return vol / count;
}

/**
 * @brief 体积约束的敏度
 * ∂V/∂αᵢ = Σₑ H'(φₑ) · Φ(||xₑ - xᵢ||/R) / N
 */
static inline void compute_volume_sensitivity(
    const LevelSetData *ls,
    const struct gridContext *gc,
    const DTYPE *phi,
    DTYPE *dvalpha,       // 输出：∂V/∂α
    const DTYPE beta)
{
    const int nelx = gc->nelx;
    const int nely = gc->nely;
    const int nelz = gc->nelz;
    const int elWrapy = gc->wrapy - 1;
    const int elWrapz = gc->wrapz - 1;
    const DTYPE R = ls->config.rbf_radius;
    const DTYPE invR = 1.0 / R;
    const DTYPE invN = 1.0 / (nelx * nely * nelz);
    
    #pragma omp parallel for
    for (int rbf_idx = 0; rbf_idx < ls->num_rbf_total; rbf_idx++) {
        DTYPE rbf_x = ls->rbf_x[rbf_idx];
        DTYPE rbf_y = ls->rbf_y[rbf_idx];
        DTYPE rbf_z = ls->rbf_z[rbf_idx];
        
        DTYPE sum = 0.0;
        
        int i_min = MAX(1, (int)(rbf_x - R));
        int i_max = MIN(nelx, (int)(rbf_x + R) + 1);
        int j_min = MAX(1, (int)(rbf_y - R));
        int j_max = MIN(nely, (int)(rbf_y + R) + 1);
        int k_min = MAX(1, (int)(rbf_z - R));
        int k_max = MIN(nelz, (int)(rbf_z + R) + 1);
        
        for (int i = i_min; i < i_max + 1; i++) {
            for (int k = k_min; k < k_max + 1; k++) {
                for (int j = j_min; j < j_max + 1; j++) {
                    const int e_idx = i * elWrapy * elWrapz + k * elWrapy + j;
                    
                    DTYPE ex = i - 0.5;
                    DTYPE ey = j - 0.5;
                    DTYPE ez = k - 0.5;
                    
                    DTYPE dx = ex - rbf_x;
                    DTYPE dy = ey - rbf_y;
                    DTYPE dz = ez - rbf_z;
                    DTYPE dist = sqrt(dx*dx + dy*dy + dz*dz);
                    DTYPE r = dist * invR;
                    
                    if (r < 1.0) {
                        DTYPE dH_dphi = smooth_heaviside_derivative(phi[e_idx], beta);
                        DTYPE dphi_dalpha = wendland_c2(r);
                        sum += dH_dphi * dphi_dalpha;
                    }
                }
            }
        }
        
        dvalpha[rbf_idx] = sum * invN;
    }
}

// ============================================================================
// 梯度下降优化器（带体积约束）
// ============================================================================

/**
 * @brief 使用投影梯度下降更新alpha（带体积约束）
 * 
 * 策略：
 * 1. 计算目标函数梯度方向
 * 2. 投影到体积约束可行域
 * 3. 使用线搜索确定步长
 */
static inline void projected_gradient_update_alpha(
    LevelSetData *ls,
    const DTYPE *dalpha,      // 目标函数敏度 ∂J/∂α (负值表示增加α减小J)
    const DTYPE *dvalpha,     // 体积敏度 ∂V/∂α (正值表示增加α增加V)
    const DTYPE volfrac,      // 目标体积分数
    const DTYPE current_vol,  // 当前体积分数
    const DTYPE move,         // 移动限制
    DTYPE *alpha_change)      // 输出：最大变化量
{
    const int n = ls->num_rbf_total;
    
    // 分配临时数组
    DTYPE *alpha_new = (DTYPE*)malloc(n * sizeof(DTYPE));
    DTYPE *search_dir = (DTYPE*)malloc(n * sizeof(DTYPE));
    
    // 计算敏度的缩放因子
    DTYPE max_abs_dalpha = 0.0;
    for (int i = 0; i < n; i++) {
        if (fabs(dalpha[i]) > max_abs_dalpha) max_abs_dalpha = fabs(dalpha[i]);
    }
    max_abs_dalpha = MAX(max_abs_dalpha, 1e-10);
    
    // 体积误差
    DTYPE vol_error = current_vol - volfrac;  // 正值表示需要减小体积
    
    // 计算搜索方向：目标函数梯度 + 体积约束修正
    // 使用拉格朗日乘子来平衡目标和约束
    DTYPE lambda = 0.0;
    
    // 二分法找拉格朗日乘子使得体积约束满足
    DTYPE l1 = -1e6, l2 = 1e6;
    
    for (int iter = 0; iter < 50; iter++) {
        lambda = 0.5 * (l1 + l2);
        
        DTYPE predicted_vol_change = 0.0;
        
        for (int i = 0; i < n; i++) {
            // 搜索方向：负梯度方向（最小化）
            // d = -∂J/∂α - λ * ∂V/∂α
            DTYPE d = -dalpha[i] / max_abs_dalpha - lambda * dvalpha[i];
            
            // 应用移动限制
            d = MAX(d, -move);
            d = MIN(d, move);
            
            // 检查边界
            DTYPE alpha_old = ls->alpha[i];
            DTYPE alpha_candidate = alpha_old + d;
            if (alpha_candidate < -3.0) d = -3.0 - alpha_old;
            if (alpha_candidate > 3.0) d = 3.0 - alpha_old;
            
            search_dir[i] = d;
            predicted_vol_change += dvalpha[i] * d;
        }
        
        // 预测的新体积
        DTYPE predicted_vol = current_vol + predicted_vol_change;
        
        if (fabs(predicted_vol - volfrac) < 0.001) break;
        
        if (predicted_vol > volfrac) {
            l1 = lambda;  // 需要更大的λ来减小体积
        } else {
            l2 = lambda;
        }
    }
    
    // 应用更新
    *alpha_change = 0.0;
    for (int i = 0; i < n; i++) {
        DTYPE alpha_old = ls->alpha[i];
        DTYPE alpha_candidate = alpha_old + search_dir[i];
        
        // 边界限制
        alpha_candidate = MAX(alpha_candidate, -3.0);
        alpha_candidate = MIN(alpha_candidate, 3.0);
        
        alpha_new[i] = alpha_candidate;
        
        DTYPE diff = fabs(alpha_candidate - alpha_old);
        if (diff > *alpha_change) *alpha_change = diff;
    }
    
    // 更新alpha
    for (int i = 0; i < n; i++) {
        ls->alpha[i] = alpha_new[i];
    }
    
    free(alpha_new);
    free(search_dir);
}

/**
 * @brief 初始化alpha使得初始体积分数接近目标值
 * 
 * 策略：初始化为略高于目标体积，让优化过程逐渐减小
 */
static inline void initialize_alpha_for_volume(
    LevelSetData *ls,
    const struct gridContext *gc,
    DTYPE *phi,
    DTYPE *rho,
    const DTYPE volfrac,
    const DTYPE beta)
{
    // 目标初始体积略高于目标值
    DTYPE target_init_vol = MIN(volfrac * 1.5, 0.5);
    
    // 使用均匀初始值，通过二分法找到合适的初始alpha
    DTYPE alpha_init = 0.0;
    DTYPE alpha_low = -2.0, alpha_high = 2.0;
    
    for (int iter = 0; iter < 50; iter++) {
        alpha_init = 0.5 * (alpha_low + alpha_high);
        
        // 设置所有alpha为相同值
        for (int i = 0; i < ls->num_rbf_total; i++) {
            ls->alpha[i] = alpha_init;
        }
        
        // 计算phi和rho
        compute_phi_from_alpha(ls, gc, phi);
        compute_density_from_phi(phi, rho, gc, beta);
        
        // 计算体积
        DTYPE vol = compute_volume_fraction(rho, gc);
        
        if (vol > target_init_vol) {
            alpha_high = alpha_init;
        } else {
            alpha_low = alpha_init;
        }
        
        if (fabs(vol - target_init_vol) < 0.001) break;
    }
    
    printf("[LevelSet] Initialized alpha=%.4f for initial volume %.3f (target: %.3f)\n", 
           alpha_init, target_init_vol, volfrac);
}

#endif // LEVEL_SET_H
